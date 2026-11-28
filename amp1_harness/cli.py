"""CLI entrypoint for the AMP1-inspired Agent-Centric Harness (Astra / Argon -> WALL-OSS VLA tool)."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import time
from typing import Any

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from agent_harness.cli import load_upstream_headers
from agent_harness.experience import DEFAULT_EXPERIENCE_DIR, load_experience, summarize_run_and_update
from agent_harness.openai_agent import build_dual_openai_agent_from_env
from agent_harness.protocol import WatchdogConfig, unpack
from agent_harness.relay import MAX_FRAME_BYTES
from agent_harness.state import SessionLogger
from agent_harness.tasks import build_task_spec

from .agent_loop import (
    AMP1EpisodeRunner,
    AgentStep,
    AgentToolCall,
    BaseAgentBackend,
    MockAgentBackend,
    VertexAgentBackend,
    build_deepseek_backend_from_env,
    build_early_stop_verifier_from_env,
    build_openai_backend_from_env,
)
from .depth import BaseDepthProvider, MonocularDepthProvider, RosHttpDepthProvider
from .motion import MotionLimits
from .robot_bridge import RobotBridge
from .tool_specs import build_tool_definitions


def _build_depth_provider(args: argparse.Namespace) -> BaseDepthProvider | None:
    if args.depth_source == "none":
        return None
    if args.depth_source == "ros-http":
        if not args.depth_url:
            raise ValueError("--depth-url is required when --depth-source=ros-http (e.g. http://10.230.24.19:8090)")
        return RosHttpDepthProvider(base_url=args.depth_url)
    if args.depth_source == "monocular":
        return MonocularDepthProvider(model_id=args.depth_model, device=args.depth_device)
    raise ValueError(f"Unknown --depth-source: {args.depth_source}")


def _build_backend(args: argparse.Namespace, tool_defs: list[dict[str, Any]]) -> BaseAgentBackend:
    if args.mock_agent:
        return MockAgentBackend(
            script=[
                AgentStep(text="inspect", tool_calls=[AgentToolCall("c1", "observe", {})]),
                AgentStep(
                    text="run vla once",
                    tool_calls=[
                        AgentToolCall(
                            "c2",
                            "run_vla",
                            {"instruction": "抓起深棕色圆碗放到木托盘里", "max_chunks": 2},
                        )
                    ],
                ),
                AgentStep(text="complete", tool_calls=[AgentToolCall("c3", "finish_task", {"summary": "mock done"})]),
            ]
        )
    if args.backend == "openai":
        model = args.model or os.environ.get("OPENAI_PLANNER_MODEL", "gpt-6.2-astra")
        return build_openai_backend_from_env(
            tool_defs=tool_defs,
            model=model,
            reasoning_effort=args.reasoning_effort,
            keep_recent_visual_turns=args.keep_visual_turns,
        )
    if args.backend == "deepseek":
        model = args.model or os.environ.get("DEEPSEEK_VERIFIER_MODEL", "deepseek-flash")
        return build_deepseek_backend_from_env(
            tool_defs=tool_defs,
            model=model,
            keep_recent_visual_turns=args.keep_visual_turns,
        )
    if args.backend == "vertex":
        model = args.model or os.environ.get("VERTEX_PLANNER_MODEL", "gemini-4-argon")
        return VertexAgentBackend(
            tool_defs=tool_defs,
            model=model,
            project=args.vertex_project,
            location=args.vertex_location,
            thinking_level=args.vertex_thinking_level,
            keep_recent_visual_turns=args.keep_visual_turns,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


async def run_server(args: argparse.Namespace) -> None:
    task = build_task_spec(args.demo, case_id=args.case, custom_goal=args.goal)
    headers = load_upstream_headers(args.headers_file or os.environ.get("WALLX_HEADERS_FILE"))
    allow_direct_motion = not args.vla_only
    assert not (args.vla_only and args.no_vla), "--vla-only and --no-vla cannot be combined"
    depth_provider = _build_depth_provider(args)
    enable_hanoi = task.demo_id in ("D4", "CUSTOM")

    tool_defs = build_tool_definitions(
        allow_direct_motion=allow_direct_motion,
        enable_depth=depth_provider is not None,
        depth_cameras=depth_provider.available_cameras if depth_provider is not None else ("front",),
        enable_hanoi=enable_hanoi,
        allow_vla=not args.no_vla,
    )

    early_stop_fn = None
    if args.early_stop and not args.mock_agent:
        verifier = build_early_stop_verifier_from_env(
            model=args.verifier_model or os.environ.get("DEEPSEEK_VERIFIER_MODEL", "deepseek-flash"),
            use_grid_overlay=not args.no_grid,
        )
        early_stop_fn = verifier.check

    motion_limits = MotionLimits(
        max_pos_delta_m=args.max_delta_m,
        max_rot_delta_rad=args.max_delta_rad,
    )

    async def handle_client(downstream: Any) -> None:
        session_dir = None
        if not args.no_log:
            ts = time.strftime("%Y%m%d_%H%M%S")
            session_dir = Path(args.log_dir) / f"{ts}_amp1_{task.demo_id}_case{task.case_id}"
        logger = SessionLogger(session_dir)

        learned_exp: dict[str, Any] = {}
        if not args.no_experience:
            learned_exp = load_experience(task.demo_id, Path(args.experience_dir))

        backend = _build_backend(args, tool_defs)
        summarize_started = False
        summarize_task: asyncio.Task[None] | None = None

        async def _run_auto_summarize() -> None:
            nonlocal summarize_started
            if summarize_started or not args.auto_summarize or args.no_experience or args.mock_agent or session_dir is None:
                return
            summarize_started = True
            summarizer_model = os.environ.get("OPENAI_PLANNER_MODEL", "gpt-6.2-astra")
            print(f"[amp1:experience] auto-summarizing {session_dir.name} -> {task.demo_id}.json ...", flush=True)
            agent = build_dual_openai_agent_from_env(
                planner_model=summarizer_model,
                planner_reasoning_effort="low",
            )
            updated = await asyncio.to_thread(
                summarize_run_and_update,
                session_dir,
                task.demo_id,
                agent.summarize_episode,
                Path(args.experience_dir),
            )
            logger.log_event(
                "auto_summarize",
                {
                    "demo_id": task.demo_id,
                    "lessons": len(updated.get("lessons", [])),
                    "pitfalls": len(updated.get("avoid_pitfalls", [])),
                },
            )
            print(
                f"[amp1:experience] updated {task.demo_id}.json "
                f"(lessons={len(updated.get('lessons', []))}, pitfalls={len(updated.get('avoid_pitfalls', []))})",
                flush=True,
            )

        try:
            async with connect(
                args.wallx_url,
                additional_headers=headers or None,
                proxy=None,
                ping_interval=None,
                compression=None,
                open_timeout=20,
                close_timeout=2,
                max_size=MAX_FRAME_BYTES,
            ) as upstream:
                meta_frame = await asyncio.wait_for(upstream.recv(), 60.0)
                meta = unpack(meta_frame)
                if "error" in meta:
                    raise RuntimeError(f"WALLX handshake error: {meta['error']}")
                await downstream.send(meta_frame)
                logger.log_event("handshake", {"model": meta.get("model"), "version": meta.get("model_version")})
                print(
                    f"[amp1] connected upstream model={meta.get('model')} demo={task.demo_id} "
                    f"case={task.case_id} tools={[t['name'] for t in tool_defs]}",
                    flush=True,
                )

                bridge = RobotBridge(
                    downstream_ws=downstream,
                    upstream_ws=upstream,
                    logger=logger,
                    watchdog_cfg=WatchdogConfig(
                        heartbeat_chunks=args.early_stop_every,
                        min_chunks_before_verify=2,
                    ),
                    motion_limits=motion_limits,
                    early_stop_fn=early_stop_fn,
                    early_stop_every=args.early_stop_every,
                )

                async def _on_complete() -> None:
                    nonlocal summarize_task
                    summarize_task = asyncio.create_task(_run_auto_summarize())

                runner = AMP1EpisodeRunner(
                    task=task,
                    bridge=bridge,
                    backend=backend,
                    logger=logger,
                    lang=args.lang,
                    learned_experience=learned_exp,
                    allow_direct_motion=allow_direct_motion,
                    direct_first=args.direct_first or args.no_vla,
                    allow_vla=not args.no_vla,
                    depth_provider=depth_provider,
                    use_grid_overlay=not args.no_grid,
                    max_turns=args.max_turns,
                    time_budget_s=args.time_budget,
                    on_task_completed=_on_complete if args.auto_summarize else None,
                )
                await runner.run()
        except ConnectionClosed:
            print("[amp1] robot client disconnected; confirm robot stopped/homed via Ctrl+C (--home-on-stop).", flush=True)
        finally:
            if summarize_task is not None and not summarize_task.done():
                await summarize_task
            elif not summarize_started and args.auto_summarize and not args.no_experience and not args.mock_agent and session_dir is not None:
                await _run_auto_summarize()

    async with serve(
        handle_client,
        args.host,
        args.port,
        ping_interval=None,
        compression=None,
        max_size=MAX_FRAME_BYTES,
    ):
        print(
            f"[amp1] listening at ws://{args.host}:{args.port} -> {args.wallx_url}\n"
            f"[amp1] demo={task.demo_id} ({task.name}) case={task.case_id} backend={args.backend} "
            f"effort={args.reasoning_effort} direct_motion={allow_direct_motion} depth={args.depth_source} "
            f"early_stop={args.early_stop} auto_summarize={args.auto_summarize}",
            flush=True,
        )
        await asyncio.Future()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AMP1 Agent-Centric Harness (Astra/Argon -> WALL-OSS VLA tool + Depth)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--wallx-url", default=os.environ.get("WALLX_ENDPOINT", "wss://maas-api.x2robot.com/v1/vla/wallx"))
    p.add_argument("--headers-file", default=None)

    p.add_argument("--demo", default="D3", help="D1, D2, D3, D4, D5, or CUSTOM")
    p.add_argument("--case", type=int, default=1)
    p.add_argument("--goal", default=None, help="Task goal when --demo CUSTOM")
    p.add_argument("--lang", choices=("zh", "en"), default="zh")

    p.add_argument("--backend", choices=("openai", "deepseek", "vertex"), default="openai", help="Primary agent backend (openai=Astra, deepseek=DeepSeek-Flash, vertex=Argon)")
    p.add_argument("--model", default=None, help="Override primary model (default: gpt-6.2-astra or gemini-4-argon)")
    p.add_argument("--reasoning-effort", default="high", help="OpenAI reasoning_effort (low|medium|high|xhigh)")
    p.add_argument("--vertex-project", default=None)
    p.add_argument("--vertex-location", default=None)
    p.add_argument("--vertex-thinking-level", choices=("LOW", "MEDIUM", "HIGH", "XHIGH"), default="MEDIUM")
    p.add_argument("--mock-agent", action="store_true", help="Run scripted offline MockAgentBackend")

    p.add_argument("--vla-only", action="store_true", help="Disable direct move_arm_delta / set_gripper tools")
    p.add_argument("--no-vla", action="store_true", help="Remove the run_vla tool entirely; the agent uses only direct tools")
    p.add_argument("--direct-first", action="store_true", help="Prompt the agent to avoid run_vla and drive with move_arm_delta / set_gripper visual servoing")
    p.add_argument("--max-delta-m", type=float, default=0.08, help="Per-chunk safety clamp for Cartesian delta (meters)")
    p.add_argument("--max-delta-rad", type=float, default=0.55, help="Per-chunk safety clamp for wrist RPY delta (rad)")

    p.add_argument("--depth-source", choices=("none", "ros-http", "monocular"), default="none", help="Depth provider source")
    p.add_argument("--depth-url", default="http://10.230.24.19:8090", help="ROS2 depth HTTP bridge URL (for ros-http)")
    p.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    p.add_argument("--depth-device", default="auto", help="auto|mps|cpu|0")

    p.add_argument("--early-stop", action="store_true", help="Enable fast DeepSeek-Flash early-stop gate inside run_vla")
    p.add_argument("--verifier-model", default=None, help="Fast early-stop verifier model (default: deepseek-flash)")
    p.add_argument("--early-stop-every", type=int, default=3, help="Chunks between early-stop checks inside run_vla")

    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--time-budget", type=float, default=480.0)
    p.add_argument("--keep-visual-turns", type=int, default=2, help="Sliding window of recent visual turns kept in context")
    p.add_argument("--no-grid", action="store_true")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--experience-dir", default=str(DEFAULT_EXPERIENCE_DIR))
    p.add_argument("--no-experience", action="store_true")
    p.add_argument("--auto-summarize", action="store_true", help="Auto-summarize run into experience/<DEMO>.json when episode ends")
    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        print("\n[amp1] exited. Confirm robot inference is stopped/homed in the robot terminal.")


if __name__ == "__main__":
    main()
