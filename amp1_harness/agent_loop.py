"""AMP1-inspired multi-turn Agentic Loop: GPT-6.2 Astra / Gemini 4 Argon driving WALL-OSS VLA + tools."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any

import httpx
from openai import OpenAI

from agent_harness.openai_agent import _jpeg_data_url, _read_key_or_file
from agent_harness.state import SessionLogger, TaskSpec
from agent_harness.tools import overlay_region_grid
from agent_harness.vertex_agent import _parse_json_object

from .depth import BaseDepthProvider, render_depth_colormap_jpeg
from .robot_bridge import RobotBridge
from .tool_specs import ToolExecutor, build_tool_definitions, to_chat_completions_tools, to_openai_tools, to_vertex_tools


@dataclass
class AgentToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AgentStep:
    text: str
    tool_calls: list[AgentToolCall] = field(default_factory=list)


class FastEarlyStopVerifier:
    """Optional fast no-CoT DeepSeek-Flash verifier invoked *inside* `run_vla` when early_stop_condition is set."""

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        timeout_s: float = 12.0,
        use_grid_overlay: bool = True,
    ):
        self.model = model
        self.use_grid_overlay = use_grid_overlay
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.Client(proxy=None, trust_env=False, timeout=timeout_s),
        )

    def check(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        condition: str,
        start_front: bytes,
    ) -> dict[str, Any]:
        sys_prompt = (
            "You are a fast visual stop-gate inside a robot VLA rollout.\n"
            "Compare `start_front` with the current 3 views and proprio against `early_stop_condition`.\n"
            "Return STRICT JSON: {\"status\": \"in_progress\"|\"completed\"|\"failed\"|\"disturbed\", \"reason\": \"...\"}\n"
            "Be conservative: output `completed` ONLY when the condition is clearly satisfied."
        )
        start_bytes = overlay_region_grid(start_front) if self.use_grid_overlay else start_front
        front_bytes = overlay_region_grid(images["front"]) if self.use_grid_overlay else images["front"]
        content: list[dict[str, Any]] = [
            {"type": "text", "text": "Reference start_front:"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(start_bytes)}},
            {"type": "text", "text": json.dumps({"early_stop_condition": condition, "proprio": proprio}, ensure_ascii=False)},
            {"type": "text", "text": "Current front:"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(front_bytes)}},
            {"type": "text", "text": "Current left_wrist:"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(images["left_wrist"])}},
            {"type": "text", "text": "Current right_wrist:"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(images["right_wrist"])}},
        ]
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        text = resp.choices[0].message.content or ""
        return _parse_json_object(text) if text.strip() else {"status": "in_progress", "reason": ""}


class BaseAgentBackend:
    """Stateful multi-turn tool-calling LLM backend (Astra, Argon, or Mock)."""

    def start(self, system_prompt: str, initial_text: str, initial_images: list[tuple[str, bytes]]) -> None:
        raise NotImplementedError

    def next_step(self) -> AgentStep:
        raise NotImplementedError

    def append_tool_results(
        self,
        results: list[tuple[AgentToolCall, dict[str, Any], list[tuple[str, bytes]]]],
    ) -> None:
        raise NotImplementedError


def _openai_visual_blocks(header: str, images: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [{"type": "input_text", "text": header}]
    for label, data in images:
        blocks.append({"type": "input_text", "text": f"Image [{label}]:"})
        blocks.append({"type": "input_image", "image_url": _jpeg_data_url(data)})
    return blocks


def prune_openai_visual_messages(
    messages: list[Any],
    keep_recent_visual_turns: int = 2,
) -> list[Any]:
    """Keep initial frame + last `keep_recent_visual_turns` visual user messages; compact older images."""
    visual_indices: list[int] = []
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), list):
            if any(part.get("type") in ("input_image", "image_url") for part in msg["content"] if isinstance(part, dict)):
                visual_indices.append(idx)

    keep = set()
    if visual_indices:
        keep.add(visual_indices[0])  # pin initial scene frame for layout reference
        for idx in visual_indices[-keep_recent_visual_turns:]:
            keep.add(idx)

    pruned: list[Any] = []
    for idx, msg in enumerate(messages):
        if idx in visual_indices and idx not in keep:
            first_text = next(
                (p.get("text", "") for p in msg["content"] if isinstance(p, dict) and p.get("type") in ("input_text", "text")),
                "Earlier visual observation",
            )
            pruned.append(
                {
                    "role": "user",
                    "content": f"{first_text} [Earlier raw images compacted to save context; refer to tool JSON above.]",
                }
            )
        else:
            pruned.append(msg)
    return pruned


class OpenAIAgentBackend(BaseAgentBackend):
    """GPT-6.2 Astra native multi-turn function-calling backend via OpenAI Responses API (/v1/responses)."""

    def __init__(
        self,
        api_key: str,
        tool_defs: list[dict[str, Any]],
        model: str = "gpt-6.2-astra",
        base_url: str = "https://api.openai.com/v1",
        proxy: str | None = "http://127.0.0.1:7897",
        timeout_s: float = 90.0,
        reasoning_effort: str | None = "high",
        keep_recent_visual_turns: int = 2,
    ):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.keep_recent_visual_turns = keep_recent_visual_turns
        self.openai_tools = to_openai_tools(tool_defs)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.Client(
                proxy=proxy,
                trust_env=(proxy is None),
                timeout=timeout_s,
            ),
        )
        self.system_prompt: str = ""
        self.messages: list[Any] = []

    def start(self, system_prompt: str, initial_text: str, initial_images: list[tuple[str, bytes]]) -> None:
        self.system_prompt = system_prompt
        self.messages = [
            {"role": "user", "content": _openai_visual_blocks(initial_text, initial_images)},
        ]

    def next_step(self) -> AgentStep:
        outbound = prune_openai_visual_messages(self.messages, keep_recent_visual_turns=self.keep_recent_visual_turns)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": self.system_prompt,
            "input": outbound,
            "tools": self.openai_tools,
            "tool_choice": "auto",
            "store": False,
        }
        if self.reasoning_effort and self.reasoning_effort != "none":
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        resp = self.client.responses.create(**kwargs)

        texts: list[str] = []
        parsed_calls: list[AgentToolCall] = []
        for item in resp.output:
            # Preserve output items (reasoning, message, function_call) verbatim in history
            self.messages.append(item)
            item_type = getattr(item, "type", None)
            if item_type == "message":
                for part in getattr(item, "content", []) or []:
                    if getattr(part, "type", None) == "output_text" and getattr(part, "text", None):
                        texts.append(part.text)
            elif item_type == "function_call":
                raw_args = getattr(item, "arguments", "") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                parsed_calls.append(
                    AgentToolCall(
                        call_id=str(item.call_id),
                        name=str(item.name),
                        arguments=args,
                    )
                )

        return AgentStep(text="\n".join(texts).strip(), tool_calls=parsed_calls)

    def append_tool_results(
        self,
        results: list[tuple[AgentToolCall, dict[str, Any], list[tuple[str, bytes]]]],
    ) -> None:
        collected_images: list[tuple[str, bytes]] = []
        tags: list[str] = []
        for call, payload, images in results:
            self.messages.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(payload, ensure_ascii=False),
                }
            )
            if images:
                tags.append(call.name)
                collected_images.extend(images)
        if collected_images:
            self.messages.append(
                {
                    "role": "user",
                    "content": _openai_visual_blocks(
                        f"Visual observations after tool(s) {', '.join(tags)}:",
                        collected_images,
                    ),
                }
            )


def _chat_visual_blocks(header: str, images: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for label, data in images:
        blocks.append({"type": "text", "text": f"Image [{label}]:"})
        blocks.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(data)}})
    return blocks


class ChatCompletionsAgentBackend(BaseAgentBackend):
    """Multi-turn vision + function-calling backend via OpenAI-compatible /v1/chat/completions (e.g. DeepSeek-Flash)."""

    def __init__(
        self,
        api_key: str,
        tool_defs: list[dict[str, Any]],
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        proxy: str | None = None,
        timeout_s: float = 60.0,
        keep_recent_visual_turns: int = 2,
    ):
        self.model = model
        self.keep_recent_visual_turns = keep_recent_visual_turns
        self.chat_tools = to_chat_completions_tools(tool_defs)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.Client(
                proxy=proxy,
                trust_env=False,
                timeout=timeout_s,
            ),
        )
        self.messages: list[Any] = []

    def start(self, system_prompt: str, initial_text: str, initial_images: list[tuple[str, bytes]]) -> None:
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _chat_visual_blocks(initial_text, initial_images)},
        ]

    def next_step(self) -> AgentStep:
        outbound = prune_openai_visual_messages(self.messages, keep_recent_visual_turns=self.keep_recent_visual_turns)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=outbound,
            tools=self.chat_tools,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        text = (msg.content or "").strip()
        raw_calls = msg.tool_calls or []
        asst: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        rc = getattr(msg, "reasoning_content", None)
        if rc is not None:
            asst["reasoning_content"] = rc
        parsed_calls: list[AgentToolCall] = []
        if raw_calls:
            asst["tool_calls"] = []
            for tc in raw_calls:
                raw_args = tc.function.arguments or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                asst["tool_calls"].append(
                    {
                        "id": str(tc.id),
                        "type": "function",
                        "function": {"name": str(tc.function.name), "arguments": raw_args},
                    }
                )
                parsed_calls.append(
                    AgentToolCall(
                        call_id=str(tc.id),
                        name=str(tc.function.name),
                        arguments=args,
                    )
                )
        self.messages.append(asst)
        return AgentStep(text=text, tool_calls=parsed_calls)

    def append_tool_results(
        self,
        results: list[tuple[AgentToolCall, dict[str, Any], list[tuple[str, bytes]]]],
    ) -> None:
        collected_images: list[tuple[str, bytes]] = []
        tags: list[str] = []
        for call, payload, images in results:
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.call_id,
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
            if images:
                tags.append(call.name)
                collected_images.extend(images)
        if collected_images:
            self.messages.append(
                {
                    "role": "user",
                    "content": _chat_visual_blocks(
                        f"Visual observations after tool(s) {', '.join(tags)}:",
                        collected_images,
                    ),
                }
            )


class VertexAgentBackend(BaseAgentBackend):
    """Gemini 4 Argon native multi-turn function-calling backend via `google-genai` (preserves thought_signature)."""

    def __init__(
        self,
        tool_defs: list[dict[str, Any]],
        model: str = "gemini-4-argon",
        project: str | None = None,
        location: str | None = None,
        thinking_level: str | None = "MEDIUM",
        timeout_ms: int = 60_000,
        keep_recent_visual_turns: int = 2,
    ):
        from google import genai
        from google.genai import types

        proj = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        loc = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        if not proj:
            raise ValueError("Vertex AI requires GOOGLE_CLOUD_PROJECT env var or --vertex-project.")

        self.client = genai.Client(
            vertexai=True,
            project=proj,
            location=loc,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self.model = model
        self.thinking_level = thinking_level
        self.keep_recent_visual_turns = keep_recent_visual_turns
        self.vertex_tools = to_vertex_tools(tool_defs)
        self.system_prompt = ""
        self.contents: list[Any] = []
        self._call_seq = 0

    def _build_user_parts(self, text: str, images: list[tuple[str, bytes]]) -> list[Any]:
        from google.genai import types

        parts: list[Any] = [types.Part.from_text(text=text)]
        for label, data in images:
            parts.append(types.Part.from_text(text=f"Image [{label}]:"))
            parts.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))
        return parts

    def _pruned_contents(self) -> list[Any]:
        from google.genai import types

        visual_indices: list[int] = []
        for idx, content in enumerate(self.contents):
            if content.role == "user" and any(getattr(p, "inline_data", None) is not None for p in (content.parts or [])):
                visual_indices.append(idx)

        keep = set()
        if visual_indices:
            keep.add(visual_indices[0])
            for idx in visual_indices[-self.keep_recent_visual_turns :]:
                keep.add(idx)

        out: list[Any] = []
        for idx, content in enumerate(self.contents):
            if idx in visual_indices and idx not in keep:
                kept_parts = [p for p in (content.parts or []) if getattr(p, "inline_data", None) is None]
                kept_parts.append(types.Part.from_text(text="[Earlier raw images compacted to save context.]"))
                out.append(types.Content(role="user", parts=kept_parts))
            else:
                out.append(content)
        return out

    def start(self, system_prompt: str, initial_text: str, initial_images: list[tuple[str, bytes]]) -> None:
        from google.genai import types

        self.system_prompt = system_prompt
        self.contents = [
            types.Content(role="user", parts=self._build_user_parts(initial_text, initial_images))
        ]

    def next_step(self) -> AgentStep:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "system_instruction": self.system_prompt,
            "tools": self.vertex_tools,
            "temperature": 0.1,
        }
        if self.thinking_level:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level,
                include_thoughts=False,
            )

        resp = self.client.models.generate_content(
            model=self.model,
            contents=self._pruned_contents(),
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        candidate_content = resp.candidates[0].content
        # Preserve raw model Content verbatim (including any thought_signature on parts)
        self.contents.append(candidate_content)

        texts: list[str] = []
        calls: list[AgentToolCall] = []
        for part in candidate_content.parts or []:
            if getattr(part, "text", None):
                texts.append(part.text)
            fc = getattr(part, "function_call", None)
            if fc is not None:
                self._call_seq += 1
                calls.append(
                    AgentToolCall(
                        call_id=getattr(fc, "id", None) or f"vc_{self._call_seq}",
                        name=str(fc.name),
                        arguments=dict(fc.args or {}),
                    )
                )
        return AgentStep(text="\n".join(texts).strip(), tool_calls=calls)

    def append_tool_results(
        self,
        results: list[tuple[AgentToolCall, dict[str, Any], list[tuple[str, bytes]]]],
    ) -> None:
        from google.genai import types

        fn_parts: list[Any] = []
        collected_images: list[tuple[str, bytes]] = []
        tags: list[str] = []
        for call, payload, images in results:
            fn_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.call_id,
                        name=call.name,
                        response=payload,
                    )
                )
            )
            if images:
                tags.append(call.name)
                collected_images.extend(images)
        self.contents.append(types.Content(role="tool", parts=fn_parts))
        if collected_images:
            self.contents.append(
                types.Content(
                    role="user",
                    parts=self._build_user_parts(
                        f"Visual observations after tool(s) {', '.join(tags)}:",
                        collected_images,
                    ),
                )
            )


class MockAgentBackend(BaseAgentBackend):
    """Deterministic scripted tool-calling agent for offline full-stack verification."""

    def __init__(self, script: list[AgentStep]):
        self._script = list(script)
        self._cursor = 0
        self.seen_results: list[tuple[str, dict[str, Any], int]] = []

    def start(self, system_prompt: str, initial_text: str, initial_images: list[tuple[str, bytes]]) -> None:
        self.system_prompt = system_prompt
        self.initial_image_count = len(initial_images)

    def next_step(self) -> AgentStep:
        if self._cursor >= len(self._script):
            return AgentStep(text="done", tool_calls=[AgentToolCall("end", "finish_task", {"summary": "script done"})])
        step = self._script[self._cursor]
        self._cursor += 1
        return step

    def append_tool_results(
        self,
        results: list[tuple[AgentToolCall, dict[str, Any], list[tuple[str, bytes]]]],
    ) -> None:
        for call, payload, images in results:
            self.seen_results.append((call.name, payload, len(images)))


def build_amp1_system_prompt(
    task: TaskSpec,
    lang: str,
    learned_experience: dict[str, Any],
    allow_direct_motion: bool,
    enable_depth: bool,
    direct_first: bool = False,
    allow_vla: bool = True,
) -> str:
    if not allow_vla:
        lang_hint = "本轮纯直控模式（无 VLA），全程使用 `move_arm_delta`、`set_gripper`、`inspect_depth`、`crop_zoom` 闭环视觉伺服操作。"
        direct_hint = (
            "- You control the robot directly with 0ms precision motor tools (`move_arm_delta`, `set_gripper`).\n"
            "  Drive every pick, lift, pour, and place step yourself with closed-loop visual servoing and `inspect_depth`.\n"
        )
    else:
        lang_hint = (
            "向 `run_vla` 传入的 `instruction` 必须是简短自然的中文动作指令（8~20字，例如“抓起深棕色圆碗放到木托盘里”、“把白色小方盒倒扣把木珠全倒入深棕色圆碗”），严禁写底层几何坐标描述。"
            if lang == "zh"
            else "Pass short natural English manipulation phrases (6-14 words) to `run_vla`. Never write low-level kinematic phrasing."
        )
        direct_hint = (
            "- You ALSO have direct 0ms precision motor tools (`move_arm_delta`, `set_gripper`) that bypass WALL-OSS.\n"
            "  Use `run_vla` for rich vision-guided grasping/placing/pouring/sweeping/carrying, and use `move_arm_delta` / "
            "`set_gripper` whenever WALL-OSS stalls, hits a wrist-tilt limit, blocks the camera with an idle arm, "
            "needs a clean 5-8cm lift/retract/nudge, or has a wrong visual prior (e.g., nesting a box instead of pouring).\n"
            if allow_direct_motion
            else "- Direct Cartesian tools are disabled (`--vla-only`); drive all robot motion via `run_vla`.\n"
        )
    depth_hint = (
        "- Depth sensing is ENABLED! Whenever 3D alignment is ambiguous in RGB (e.g., gripper hovering in front of/above "
        "a target box, pouring over a narrow flask neck, or aligning a Hanoi disc over a peg), call `inspect_depth` with "
        "2+ points (e.g. P0=gripper tip, P1=target center) to read exact metric distances and 3D deltas before acting!\n"
        if enable_depth
        else ""
    )

    hanoi_hint = ""
    if task.demo_id == "D4":
        hanoi_hint = (
            "- D4 HANOI WORKFLOW: The official task instruction is verbatim \"把 A 柱的圆盘移到 C 柱。\". "
            "On turn 1, read the three pillars (use `crop_zoom` on any A/B/C marks), record the A/B/C -> left/middle/right mapping and the "
            "disc order per pillar (bottom->top, 1=small, 2=medium, 3=large) via `update_memory`. Before EVERY move call `solve_hanoi` "
            "with the current pegs and target_peg=C's position, then execute exactly that one move (in DIRECT-FIRST MODE with the direct pick-and-place sequence, otherwise with `run_vla`): `run_vla` with a short phrase like "
            "\"抓起左边柱子最上面的小圆盘套到右边柱子上\" (max_chunks 10-16), use `inspect_depth` (P0=disc/gripper, P1=target pillar top) "
            "when alignment over the pillar is unclear, and use `move_arm_delta` for small downward/alignment nudges. After each move, "
            "re-read the pillars from the images and re-run `solve_hanoi` (a disc may have been moved by a human). Never place a larger disc on a smaller one. "
            "Call `finish_task` only when all discs are fully seated on pillar C.\n"
        )

    d5_hint = ""
    if task.demo_id == "D5":
        d5_hint = (
            "- D5 BOTTLE WORKFLOW: identify the target bottle as stated in the task rules (if the rules name it by position/appearance, trust that and do not wait for a text label; otherwise read its TEXT label with `crop_zoom`, never by cap color alone) and record the bottle and cap-zone positions with `update_memory`. "
            "To unscrew: keep the bottle steady (hold it with the other arm if it moves), grasp the cap from the side, then rotate the wrist about the bottle's vertical axis "
            "(`droll`/`dpitch`/`dyaw` - find which one by a probe move and the wrist image; at most ~0.5 rad per chunk), release, regrasp, and repeat until the cap lifts off freely (watch the wrist image and the gripper value). "
            "Then lift the cap clear, carry it over the cap zone, lower it, open the gripper and retract. Do not touch other objects.\n"
        )

    no_vla_hint = (
        "- `run_vla` is DISABLED in this run (the tool does not exist). Ignore every mention of it in these instructions and control the robot only with "
        "`move_arm_delta` and `set_gripper`.\n"
        if not allow_vla
        else ""
    )
    direct_first_hint = ""
    if direct_first and allow_direct_motion:
        direct_first_hint = (
            "- DIRECT-FIRST MODE: avoid `run_vla` as much as possible (at most 1-2 calls in the whole episode, only as a last resort). "
            "Drive the robot yourself with `move_arm_delta` and `set_gripper` using closed-loop visual servoing: after every move read the returned "
            "proprio_before/proprio_after (exact end-effector pose and gripper value), the three images, and (when useful) `inspect_depth` / `crop_zoom`, then correct.\n"
            "  1) CALIBRATE FIRST (turn 1-3): with a small probe move (e.g. dx=+0.03, then dy=+0.03, then dz=+0.03 on the arm you will use) compare proprio_before/after and the front/wrist images to learn which proprio axis "
            "is forward/back, left/right (in the image) and up/down, and probe `set_gripper` to learn which gripper value is open and which is closed. Save the axis map and gripper convention with `update_memory`, then move the probe back.\n"
            "  2) Use `inspect_depth` with P0=gripper tip and P1=target (disc / pillar top): the camera-frame dxyz tells the remaining 3D offset; convert it to proprio-frame deltas with your calibration, "
            "and move in big steps (up to 0.08 m per chunk, `chunks` up to 4) while far from the target (>8 cm) and small steps (~0.02 m) only for the final alignment, re-checking after each step. To save time, batch several certain tool calls in one turn (e.g. `set_gripper` then `move_arm_delta`).\n"
            "  3) A pick-and-place is a sequence: open gripper -> move above the object -> descend -> close gripper -> lift clear -> move above the target -> descend -> open gripper -> lift/retract. "
            "Verify grasp (wrist image, gripper value) before lifting and verify seating before releasing.\n"
            "  4) Keep the idle arm out of the camera view and away from the objects.\n"
        )

    stages_guide = [
        {"stage_id": s.stage_id, "desc": s.description, "post_condition": s.post_condition}
        for s in task.stages
    ]
    return (
        "You are the PRIMARY AUTONOMOUS ROBOT AGENT (AMP1 Agentic Manipulation Harness) controlling a bimanual "
        "Quanta X1 Pro desktop robot. You are in direct command of the episode via tool calls.\n\n"
        f"## Task: {task.demo_id} — {task.name} (Case {task.case_id})\n"
        f"Goal: {task.goal_summary}\n"
        f"Hard Rules:\n" + "\n".join(f"- {r}" for r in task.hard_rules) + "\n"
        f"Known Distractors: {json.dumps(task.distractors, ensure_ascii=False)}\n"
        f"Suggested Stage Reference (flexible — adapt to live scene):\n{json.dumps(stages_guide, ensure_ascii=False)}\n\n"
        f"## Cross-Run Learned Experience\n{json.dumps(learned_experience, ensure_ascii=False)}\n\n"
        "## Operating Principles\n"
        f"- {lang_hint}\n"
        f"{direct_hint}"
        f"{depth_hint}"
        f"{hanoi_hint}{d5_hint}{no_vla_hint}{direct_first_hint}"
        "- On turn 1, inspect the initial 3 camera views and record key initial anchor positions (and occluded slots / home spots) "
        "via `update_memory` if useful, then immediately begin executing.\n"
        "- Prefix-cache awareness: changing `run_vla.instruction` costs ~5–7s on WALL-OSS; repeating the exact same instruction "
        "to continue an in-progress motion costs ~0.25s/chunk. Choose `max_chunks` thoughtfully (typically 10–16 for steady "
        "carrying/delicate tasks so objects don't tip; up to 24 for single-arm pick/place).\n"
        "- Never over-correct an already-satisfied subgoal (e.g., if an empty container is safely outside the tray and not blocking "
        "handles, advance immediately instead of nudging it toward the table edge).\n"
        "- Never assume an action succeeded: always verify visually from the returned post-execution 3-camera views (and `crop_zoom` "
        "for small text labels, bead counts, or dial marks).\n"
        "- Manage the 8-minute (480s) competition time budget actively; do not burn minutes on tiny stuck corner beads.\n"
        "- Call `finish_task` immediately once all required scoring items are verified complete (e.g., container emptied over the bowl "
        "with no spilled beads outside, container placed upright back on the table, gripper opened and lifted clear). Do NOT waste extra turns "
        "moving arms around to double-check dark bowl interiors or manually returning to home pose — calling `finish_task` automatically triggers safe robot homing (`home`)!\n"
    )


class AMP1EpisodeRunner:
    """Runs one complete AMP1 tool-calling episode from first robot observation to `finish_task`."""

    def __init__(
        self,
        task: TaskSpec,
        bridge: RobotBridge,
        backend: BaseAgentBackend,
        logger: SessionLogger,
        lang: str = "zh",
        learned_experience: dict[str, Any] | None = None,
        allow_direct_motion: bool = True,
        direct_first: bool = False,
        allow_vla: bool = True,
        depth_provider: BaseDepthProvider | None = None,
        use_grid_overlay: bool = True,
        max_turns: int = 40,
        time_budget_s: float = 480.0,
        on_task_completed: Any | None = None,
    ):
        self.task = task
        self.bridge = bridge
        self.backend = backend
        self.logger = logger
        self.lang = lang
        self.learned_experience = learned_experience or {}
        self.allow_direct_motion = allow_direct_motion
        self.direct_first = direct_first
        self.allow_vla = allow_vla
        self.depth_provider = depth_provider
        self.use_grid_overlay = use_grid_overlay
        self.max_turns = max_turns
        self.time_budget_s = time_budget_s
        self.on_task_completed = on_task_completed

    async def run(self) -> bool:
        started_at = time.monotonic()
        executor = ToolExecutor(
            bridge=self.bridge,
            logger=self.logger,
            started_at=started_at,
            time_budget_s=self.time_budget_s,
            use_grid_overlay=self.use_grid_overlay,
            allow_direct_motion=self.allow_direct_motion,
            depth_provider=self.depth_provider,
        )

        # Wait for first observation from robot client (robot sits safely stationary while agent starts)
        first_snap = await self.bridge.recv_next_observation()
        init_images = executor._format_obs_images(first_snap.images)
        if self.depth_provider is not None:
            dframe = await asyncio.to_thread(self.depth_provider.get_depth, "front", first_snap.images["front"])
            djpeg = render_depth_colormap_jpeg(dframe)
            self.logger.save_frames("chunk0", {"front_depth": djpeg})
            init_images.append(("front_depth_colormap (warm=near, cool=far)", djpeg))

        system_prompt = build_amp1_system_prompt(
            task=self.task,
            lang=self.lang,
            learned_experience=self.learned_experience,
            allow_direct_motion=self.allow_direct_motion,
            enable_depth=self.depth_provider is not None,
            direct_first=self.direct_first,
            allow_vla=self.allow_vla,
        )
        initial_text = json.dumps(
            {
                "event": "episode_start",
                "embodiment": first_snap.embodiment,
                "is_rtc": first_snap.is_rtc,
                "proprio": first_snap.proprio,
                "time_budget_sec": self.time_budget_s,
            },
            ensure_ascii=False,
        )
        self.backend.start(system_prompt, initial_text, init_images)
        self.logger.log_event("amp1_start", {"demo": self.task.demo_id, "case": self.task.case_id})

        finished = False
        for turn in range(1, self.max_turns + 1):
            elapsed = time.monotonic() - started_at
            if elapsed >= self.time_budget_s:
                print(f"[amp1] time budget ({self.time_budget_s}s) reached at turn {turn}.", flush=True)
                self.logger.log_event("amp1_budget_exhausted", {"turn": turn, "elapsed_s": round(elapsed, 1)})
                break

            t_think = time.monotonic()
            step = await asyncio.to_thread(self.backend.next_step)
            think_s = round(time.monotonic() - t_think, 2)
            self.logger.log_event(
                "agent_turn",
                {
                    "turn": turn,
                    "think_s": think_s,
                    "text": step.text,
                    "tool_calls": [{"name": tc.name, "args": tc.arguments} for tc in step.tool_calls],
                },
            )
            print(
                f"[amp1:turn {turn} | {think_s}s] calls={[tc.name for tc in step.tool_calls]} text={step.text[:120]!r}",
                flush=True,
            )

            if not step.tool_calls:
                reminder = "No tool was called. Call a tool (`move_arm_delta`, `set_gripper`, `inspect_depth`, `observe`, etc.) or `finish_task` when done."
                if isinstance(self.backend, (OpenAIAgentBackend, ChatCompletionsAgentBackend)):
                    self.backend.messages.append({"role": "user", "content": reminder})
                elif isinstance(self.backend, VertexAgentBackend):
                    from google.genai import types

                    self.backend.contents.append(
                        types.Content(role="user", parts=[types.Part.from_text(text=reminder)])
                    )
                continue

            turn_results: list[tuple[AgentToolCall, dict[str, Any], list[tuple[str, bytes]]]] = []
            for tc in step.tool_calls:
                print(f"  -> tool {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})", flush=True)
                outcome = await executor.execute(tc.name, tc.arguments)
                self.logger.log_event(
                    "tool_result",
                    {
                        "turn": turn,
                        "tag": outcome.tag,
                        "tool": tc.name,
                        "args": tc.arguments,
                        "result": outcome.payload,
                        "n_images": len(outcome.images),
                    },
                )
                print(
                    f"  <- {tc.name}: stop={outcome.payload.get('stop_reason', outcome.payload.get('status'))} "
                    f"chunks={outcome.payload.get('chunks_executed', 0)} imgs={len(outcome.images)}",
                    flush=True,
                )
                turn_results.append((tc, outcome.payload, outcome.images))
                if outcome.finished:
                    finished = True
                    break

            self.backend.append_tool_results(turn_results)
            if finished:
                self.logger.log_event("task_completed", {"turn": turn, "total_chunks": self.bridge.total_chunks})
                print(
                    f"[amp1] TASK COMPLETED at turn {turn} (total_chunks={self.bridge.total_chunks}). "
                    "Holding safe zero-motion pose until operator presses Ctrl+C on robot.",
                    flush=True,
                )
                if self.on_task_completed is not None:
                    asyncio.create_task(self.on_task_completed())
                await self.bridge.hold_until_disconnect()
                return True

        return finished


def build_openai_backend_from_env(
    tool_defs: list[dict[str, Any]],
    model: str = "gpt-6.2-astra",
    reasoning_effort: str | None = "high",
    keep_recent_visual_turns: int = 2,
) -> OpenAIAgentBackend:
    repo_root = Path(__file__).resolve().parent.parent
    api_key = _read_key_or_file("OPENAI_API_KEY", repo_root / "gptapinew.txt")
    proxy = os.environ.get("OPENAI_PROXY", os.environ.get("HTTPS_PROXY", "http://127.0.0.1:7897")).strip() or None
    return OpenAIAgentBackend(
        api_key=api_key,
        tool_defs=tool_defs,
        model=model,
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        proxy=proxy,
        reasoning_effort=reasoning_effort,
        keep_recent_visual_turns=keep_recent_visual_turns,
    )


def build_deepseek_backend_from_env(
    tool_defs: list[dict[str, Any]],
    model: str = "deepseek-flash",
    keep_recent_visual_turns: int = 2,
) -> ChatCompletionsAgentBackend:
    repo_root = Path(__file__).resolve().parent.parent
    ds_key = _read_key_or_file("DEEPSEEK_API_KEY", repo_root / "dsapi.txt")
    return ChatCompletionsAgentBackend(
        api_key=ds_key,
        tool_defs=tool_defs,
        model=model,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        proxy=None,
        keep_recent_visual_turns=keep_recent_visual_turns,
    )


def build_early_stop_verifier_from_env(
    model: str = "deepseek-flash",
    use_grid_overlay: bool = True,
) -> FastEarlyStopVerifier:
    repo_root = Path(__file__).resolve().parent.parent
    ds_key = _read_key_or_file("DEEPSEEK_API_KEY", repo_root / "dsapi.txt")
    return FastEarlyStopVerifier(
        api_key=ds_key,
        model=model,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        use_grid_overlay=use_grid_overlay,
    )
