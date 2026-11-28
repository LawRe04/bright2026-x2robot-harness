"""Tool schema registry (OpenAI + Vertex AI) and async tool dispatcher for AMP1 Agent Harness."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any

from agent_harness.state import SessionLogger
from agent_harness.tools import crop_zoom_jpeg, overlay_region_grid, solve_hanoi_next_move

from .depth import BaseDepthProvider, query_depth_points, render_depth_colormap_jpeg
from .robot_bridge import RobotBridge


@dataclass
class ToolOutcome:
    """Structured result of executing one agent tool call."""

    payload: dict[str, Any]
    images: list[tuple[str, bytes]] = field(default_factory=list)
    finished: bool = False
    tag: str = ""


def build_tool_definitions(
    allow_direct_motion: bool = True,
    enable_depth: bool = False,
    depth_cameras: tuple[str, ...] = ("front",),
    enable_hanoi: bool = False,
    allow_vla: bool = True,
) -> list[dict[str, Any]]:
    """Canonical neutral JSON-schema tool definitions shared by OpenAI Astra and Vertex Argon."""
    tools: list[dict[str, Any]] = [
        {
            "name": "observe",
            "description": (
                "Inspect the current robot state without moving: returns 3 RGB views (front with LEFT/CENTER/RIGHT grid, "
                "left_wrist, right_wrist), exact 6-DoF end-effector poses (position in meters, rotation_rpy in radians, gripper), "
                "joint currents, and remaining competition time budget."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "include_depth_map": {
                        "type": "boolean",
                        "description": "If depth sensing is enabled, also attach a colorized front depth map.",
                    },
                },
                "required": [],
            },
        },
        {
            "name": "crop_zoom",
            "description": (
                "Zoom into a region of a camera image (0ms local crop + bicubic upscale) to read fine text labels, "
                "count beads, inspect dial marks, or verify peg alignment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {
                        "type": "string",
                        "enum": ["front", "left_wrist", "right_wrist"],
                        "description": "Which camera image to crop.",
                    },
                    "box": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "[ymin, xmin, ymax, xmax] in normalized 0..1000 image coordinates.",
                    },
                },
                "required": ["camera", "box"],
            },
        },
        {
            "name": "run_vla",
            "description": (
                "Invoke System 1 (WALL-OSS 1.0 VLA) as a closed-loop visuomotor skill for up to `max_chunks` chunks. "
                "Use short, everyday natural action phrases (e.g., '抓起深棕色圆碗放到木托盘里'); NEVER write low-level geometry "
                "like 'move fingertip 2cm above rim'. Reusing the exact same `instruction` string hits WALL-OSS prefix cache "
                "(~7s faster than rewording). Returns stop_reason, proprio delta, and post-execution 3-camera images."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "Short natural manipulation command for WALL-OSS 1.0 (8-20 Chinese chars or 6-14 English words).",
                    },
                    "max_chunks": {
                        "type": "integer",
                        "description": "Maximum VLA action chunks to execute before returning control to you (1..36, typical 6..14).",
                    },
                    "early_stop_condition": {
                        "type": "string",
                        "description": (
                            "Optional visual post-condition checked in background during rollout so run_vla stops early "
                            "once satisfied instead of overshooting. Leave empty to run full max_chunks / stall guard."
                        ),
                    },
                    "freeze_arm": {
                        "type": "string",
                        "enum": ["none", "left", "right"],
                        "description": (
                            "Default 'none' preserves natural bimanual coordination. Set 'left' or 'right' ONLY if the idle arm "
                            "keeps interfering with distractors."
                        ),
                    },
                },
                "required": ["instruction"],
            },
        },
        {
            "name": "update_memory",
            "description": (
                "Save structured facts into your persistent episode working memory (e.g., initial object positions/home poses, "
                "D2 drawer bottle slots before occlusion, bead counts, label identities)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "object",
                        "description": "JSON object of key-value pairs to merge into working_memory.",
                    },
                },
                "required": ["patch"],
            },
        },
        {
            "name": "finish_task",
            "description": (
                "Call immediately once you have visually verified that all required task objectives and hard rules are complete "
                "(and grippers are opened and lifted clear of objects). Triggers automatic safe homing (`home`) of both arms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise summary of verified final state across all scoring criteria.",
                    },
                },
                "required": ["summary"],
            },
        },
    ]

    if enable_depth:
        cam_list = list(depth_cameras) or ["front"]
        tools.append(
            {
                "name": "inspect_depth",
                "description": (
                    f"Query metric depth (and 3D camera-frame XYZ when intrinsics are available) on a depth-equipped camera ({', '.join(cam_list)}). "
                    "Pass `points` as [[y, x], ...] in 0..1000 coords (e.g. P0=gripper tip, P1=target object) to get exact "
                    "distances and pairwise 3D deltas from P0, plus a colorized depth map with labeled crosshairs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "camera": {
                            "type": "string",
                            "enum": cam_list,
                            "description": f"Depth-equipped camera to inspect ({', '.join(cam_list)} only).",
                        },
                        "points": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "minItems": 2,
                                "maxItems": 2,
                            },
                            "description": "List of [y, x] points in 0..1000 normalized image coordinates.",
                        },
                        "box": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "Optional [ymin, xmin, ymax, xmax] region (0..1000) for depth percentiles.",
                        },
                    },
                    "required": ["camera"],
                },
            }
        )

    if allow_direct_motion:
        tools.extend(
            [
                {
                    "name": "move_arm_delta",
                    "description": (
                        "Directly move one arm by a smooth, safety-clamped relative delta (0ms inference, bypasses VLA). "
                        "Ideal for precision fixes where VLA stalls or has bad priors: lifting clearance (+dz), retracting an idle "
                        "arm out of camera view, tilting wrist (droll/dpitch/dyaw) to finish pouring stuck beads, or small alignment nudges. "
                        "Deltas are in the end-effector state frame (meters / radians), the same frame as the `position` / `rotation_rpy` in the `proprio` you observe. "
                        "Axis directions are NOT assumed: verify them with a small probe move by comparing proprio_before/proprio_after and the images. "
                        "Max +-0.08m and +-0.55 rad per chunk."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "arm": {"type": "string", "enum": ["left", "right"]},
                            "dx": {"type": "number", "description": "Delta X in meters (proprio frame)."},
                            "dy": {"type": "number", "description": "Delta Y in meters (proprio frame)."},
                            "dz": {"type": "number", "description": "Delta Z in meters (+up / -down)."},
                            "droll": {"type": "number", "description": "Delta roll in radians."},
                            "dpitch": {"type": "number", "description": "Delta pitch in radians."},
                            "dyaw": {"type": "number", "description": "Delta yaw in radians."},
                            "gripper": {
                                "type": "number",
                                "description": "Optional target gripper value in 0..1.52 (gripper-g). Which end is open/closed must be verified from the wrist images and proprio gripper value.",
                            },
                            "chunks": {
                                "type": "integer",
                                "description": "Number of smooth chunks to split the move across (1..4, default 1).",
                            },
                        },
                        "required": ["arm"],
                    },
                },
                {
                    "name": "set_gripper",
                    "description": (
                        "Directly open or close one gripper smoothly while holding both arms fixed in place "
                        "(gripper-g range 0..1.52; verify from the wrist image and proprio which end is open and which is closed)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "arm": {"type": "string", "enum": ["left", "right"]},
                            "gripper": {"type": "number", "description": "Target gripper position."},
                            "chunks": {"type": "integer", "description": "1 or 2 chunks (default 1)."},
                        },
                        "required": ["arm", "gripper"],
                    },
                },
            ]
        )

    if enable_hanoi:
        tools.append(
            {
                "name": "solve_hanoi",
                "description": (
                    "Exact 0ms deterministic BFS shortest-path solver for D4 Tower of Hanoi. "
                    "Always call this before moving any disc so zero rule violations can occur."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pegs": {
                            "type": "object",
                            "description": "Map {\"left\": [...], \"middle\": [...], \"right\": [...]} ordered BOTTOM->TOP (1=small, 2=medium, 3=large).",
                        },
                        "target_peg": {
                            "type": "string",
                            "enum": ["left", "middle", "right"],
                        },
                    },
                    "required": ["pegs", "target_peg"],
                },
            }
        )

    if not allow_vla:
        tools = [t for t in tools if t["name"] != "run_vla"]
    return tools


def to_openai_tools(defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert tool definitions to OpenAI Responses API function tool schema."""
    return [
        {
            "type": "function",
            "name": d["name"],
            "description": d["description"],
            "parameters": d["parameters"],
        }
        for d in defs
    ]


def to_chat_completions_tools(defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert tool definitions to OpenAI Chat Completions function tool schema (e.g. DeepSeek-Flash)."""
    return [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": d["parameters"],
            },
        }
        for d in defs
    ]


def to_vertex_tools(defs: list[dict[str, Any]]) -> list[Any]:
    from google.genai import types

    decls = [
        types.FunctionDeclaration(
            name=d["name"],
            description=d["description"],
            parameters_json_schema=d["parameters"],
        )
        for d in defs
    ]
    return [types.Tool(function_declarations=decls)]


class ToolExecutor:
    """Executes AMP1 agent tool calls against RobotBridge, local perception tools, and depth provider."""

    def __init__(
        self,
        bridge: RobotBridge,
        logger: SessionLogger,
        started_at: float,
        time_budget_s: float = 480.0,
        use_grid_overlay: bool = True,
        allow_direct_motion: bool = True,
        depth_provider: BaseDepthProvider | None = None,
    ):
        self.bridge = bridge
        self.logger = logger
        self.started_at = started_at
        self.time_budget_s = time_budget_s
        self.use_grid_overlay = use_grid_overlay
        self.allow_direct_motion = allow_direct_motion
        self.depth_provider = depth_provider
        self.working_memory: dict[str, Any] = {}
        self.call_count: int = 0

    def _budget_info(self) -> dict[str, float]:
        elapsed = time.monotonic() - self.started_at
        return {
            "elapsed_sec": round(elapsed, 1),
            "remaining_sec": round(max(0.0, self.time_budget_s - elapsed), 1),
        }

    def _format_obs_images(self, images: dict[str, bytes]) -> list[tuple[str, bytes]]:
        front = overlay_region_grid(images["front"]) if self.use_grid_overlay else images["front"]
        return [
            ("front (yellow lines divide LEFT / CENTER / RIGHT)", front),
            ("left_wrist", images["left_wrist"]),
            ("right_wrist", images["right_wrist"]),
        ]

    async def execute(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        self.call_count += 1
        tag = f"t{self.call_count:02d}_{name}"
        outcome = await self._execute_inner(name, args, tag)
        outcome.tag = tag
        return outcome

    async def _execute_inner(self, name: str, args: dict[str, Any], tag: str) -> ToolOutcome:
        t0 = time.monotonic()

        if name == "observe":
            snap = self.bridge.current_observation()
            imgs = self._format_obs_images(snap.images)
            payload: dict[str, Any] = {
                "status": "ok",
                "total_chunks": self.bridge.total_chunks,
                "embodiment": snap.embodiment,
                "is_rtc": snap.is_rtc,
                "proprio": snap.proprio,
                "working_memory": self.working_memory,
                **self._budget_info(),
            }
            if args.get("include_depth_map") and self.depth_provider is not None:
                dframe = await asyncio.to_thread(self.depth_provider.get_depth, "front", snap.images["front"])
                dstats = query_depth_points(dframe)
                djpeg = render_depth_colormap_jpeg(dframe)
                payload["depth_summary"] = dstats
                imgs.append(("front_depth_colormap (warm=near, cool=far)", djpeg))
            self.logger.save_frames(tag, snap.images)
            return ToolOutcome(payload=payload, images=imgs)

        if name == "crop_zoom":
            cam = str(args["camera"])
            box = list(args["box"])
            snap = self.bridge.current_observation()
            if cam not in snap.images:
                raise ValueError(f"Unknown camera {cam!r}")
            zoomed = crop_zoom_jpeg(snap.images[cam], box)
            self.logger.save_frames(tag, {f"{cam}_crop": zoomed})
            return ToolOutcome(
                payload={"status": "ok", "camera": cam, "box": box, **self._budget_info()},
                images=[(f"crop_zoom {cam} box={box}", zoomed)],
            )

        if name == "inspect_depth":
            if self.depth_provider is None:
                raise RuntimeError("Depth provider is not configured (--depth-source is 'none')")
            cam = str(args.get("camera", "front"))
            points = args.get("points")
            box = args.get("box")
            snap = self.bridge.current_observation()
            if cam not in snap.images:
                raise ValueError(f"Unknown camera {cam!r}")
            dframe = await asyncio.to_thread(self.depth_provider.get_depth, cam, snap.images[cam])
            stats = query_depth_points(dframe, points_1000=points, box_1000=box)
            djpeg = render_depth_colormap_jpeg(dframe, points_1000=points, box_1000=box)
            self.logger.save_frames(tag, {f"{cam}_depth": djpeg})
            return ToolOutcome(
                payload={"status": "ok", "camera": cam, "depth": stats, **self._budget_info()},
                images=[(f"{cam}_depth_annotated (warm=near, cool=far)", djpeg)],
            )

        if name == "run_vla":
            res = await self.bridge.run_vla(
                instruction=str(args["instruction"]),
                max_chunks=int(args.get("max_chunks", 8)),
                early_stop_condition=str(args.get("early_stop_condition", "")),
                freeze_arm=str(args.get("freeze_arm", "none")),
            )
            self.logger.save_frames(tag, res.images_after)
            return ToolOutcome(
                payload={
                    "status": "ok",
                    "tool": "run_vla",
                    "stop_reason": res.stop_reason,
                    "chunks_executed": res.chunks_executed,
                    "elapsed_tool_s": res.elapsed_s,
                    "total_chunks": self.bridge.total_chunks,
                    "proprio_before": res.proprio_before,
                    "proprio_after": res.proprio_after,
                    "max_pos_delta_m": res.max_pos_delta_m,
                    "max_current": res.max_current,
                    "details": res.details,
                    **self._budget_info(),
                },
                images=self._format_obs_images(res.images_after),
            )

        if name == "move_arm_delta":
            if not self.allow_direct_motion:
                raise RuntimeError("Direct Cartesian motion is disabled (--vla-only)")
            res = await self.bridge.move_arm_delta(
                arm=str(args["arm"]),
                dx=float(args.get("dx", 0.0)),
                dy=float(args.get("dy", 0.0)),
                dz=float(args.get("dz", 0.0)),
                droll=float(args.get("droll", 0.0)),
                dpitch=float(args.get("dpitch", 0.0)),
                dyaw=float(args.get("dyaw", 0.0)),
                gripper=None if args.get("gripper") is None else float(args["gripper"]),
                chunks=int(args.get("chunks", 1)),
            )
            self.logger.save_frames(tag, res.images_after)
            return ToolOutcome(
                payload={
                    "status": "ok",
                    "tool": "move_arm_delta",
                    "stop_reason": res.stop_reason,
                    "chunks_executed": res.chunks_executed,
                    "elapsed_tool_s": res.elapsed_s,
                    "proprio_before": res.proprio_before,
                    "proprio_after": res.proprio_after,
                    "max_current": res.max_current,
                    "details": res.details,
                    **self._budget_info(),
                },
                images=self._format_obs_images(res.images_after),
            )

        if name == "set_gripper":
            if not self.allow_direct_motion:
                raise RuntimeError("Direct gripper motion is disabled (--vla-only)")
            res = await self.bridge.set_gripper(
                arm=str(args["arm"]),
                gripper=float(args["gripper"]),
                chunks=int(args.get("chunks", 1)),
            )
            self.logger.save_frames(tag, res.images_after)
            return ToolOutcome(
                payload={
                    "status": "ok",
                    "tool": "set_gripper",
                    "chunks_executed": res.chunks_executed,
                    "elapsed_tool_s": res.elapsed_s,
                    "proprio_after": res.proprio_after,
                    "details": res.details,
                    **self._budget_info(),
                },
                images=self._format_obs_images(res.images_after),
            )

        if name == "solve_hanoi":
            move = solve_hanoi_next_move(args["pegs"], target_peg=str(args.get("target_peg", "right")))
            return ToolOutcome(
                payload={
                    "status": "ok",
                    "solved": move is None,
                    "next_move": move,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                }
            )

        if name == "update_memory":
            patch = args.get("patch")
            if not isinstance(patch, dict):
                raise ValueError("update_memory.patch must be a JSON object")
            self.working_memory.update(patch)
            return ToolOutcome(payload={"status": "ok", "working_memory": self.working_memory})

        if name == "finish_task":
            summary = str(args.get("summary", "")).strip()
            return ToolOutcome(
                payload={"status": "task_completed", "summary": summary, **self._budget_info()},
                finished=True,
            )

        raise ValueError(f"Unknown tool name: {name!r}")
