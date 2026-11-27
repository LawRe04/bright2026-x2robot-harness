"""CLI entrypoint for BRIGHT 2026 System 1 (WALL-OSS 1.0) + System 2 Harness."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from websockets.asyncio.server import serve

from .experience import DEFAULT_EXPERIENCE_DIR
from .openai_agent import build_dual_openai_agent_from_env
from .protocol import WatchdogConfig
from .relay import DualSystemHarness, MAX_FRAME_BYTES, RelayConfig
from .tasks import build_task_spec
from .vertex_agent import MockSystem2Agent, VertexSystem2Agent


def load_upstream_headers(headers_file: str | None) -> dict[str, str]:
    if headers_file:
        data = json.loads(Path(headers_file).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("WALLX_HEADERS_FILE must contain a JSON object")
        return {str(k): str(v) for k, v in data.items()}
    api_key = os.environ.get("WALLX_API_KEY", "").strip()
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


async def run_server(args: argparse.Namespace) -> None:
    task = build_task_spec(args.demo, case_id=args.case, custom_goal=args.goal)
    headers = load_upstream_headers(args.headers_file or os.environ.get("WALLX_HEADERS_FILE"))

    agent = None
    backend_desc = "passthrough"
    if not args.passthrough:
        if args.mock_agent:
            agent = MockSystem2Agent()
            backend_desc = "mock"
        elif args.backend == "dual-openai":
            planner_model = args.planner_model or os.environ.get("OPENAI_PLANNER_MODEL", "gpt-6.2-astra")
            verifier_model = args.verifier_model or os.environ.get("DEEPSEEK_VERIFIER_MODEL", "deepseek-flash")
            agent = build_dual_openai_agent_from_env(
                planner_model=planner_model,
                verifier_model=verifier_model,
                use_grid_overlay=not args.no_grid,
                allow_crop_zoom=not args.no_crop_zoom,
            )
            backend_desc = f"dual-openai (planner={planner_model}, verifier={verifier_model})"
        else:
            planner_model = args.planner_model or os.environ.get("VERTEX_PLANNER_MODEL")
            if not planner_model:
                raise ValueError("Set --planner-model or VERTEX_PLANNER_MODEL for --backend vertex.")
            verifier_model = args.verifier_model or os.environ.get("VERTEX_VERIFIER_MODEL") or planner_model
            agent = VertexSystem2Agent(
                planner_model=planner_model,
                verifier_model=verifier_model,
                project=args.vertex_project,
                location=args.vertex_location,
                planner_thinking_level=args.planner_thinking_level,
                verifier_thinking_level=args.verifier_thinking_level,
                use_grid_overlay=not args.no_grid,
                allow_crop_zoom=not args.no_crop_zoom,
            )
            backend_desc = f"vertex (planner={planner_model}, verifier={verifier_model})"

    wd_cfg = WatchdogConfig(
        heartbeat_chunks=args.heartbeat_chunks,
        min_chunks_before_verify=args.min_chunks,
    )
    cfg = RelayConfig(
        upstream_url=args.wallx_url,
        upstream_headers=headers,
        task=task,
        lang=args.lang,
        passthrough=args.passthrough,
        confirm_required=args.confirm_required,
        min_chunks_before_fail=args.min_chunks_before_fail,
        log_root=None if args.no_log else Path(args.log_dir),
        experience_dir=None if args.no_experience else Path(args.experience_dir),
        auto_summarize=not args.no_auto_summarize,
        watchdog=wd_cfg,
    )
    harness = DualSystemHarness(cfg, agent=agent)

    async with serve(
        harness.handle,
        args.host,
        args.port,
        ping_interval=None,
        compression=None,
        max_size=MAX_FRAME_BYTES,
    ):
        print(
            f"[harness] listening at ws://{args.host}:{args.port} -> {args.wallx_url}\n"
            f"[harness] demo={task.demo_id} ({task.name}) case={task.case_id} lang={args.lang} "
            f"stages={len(task.stages)} backend={backend_desc} auto_summarize={cfg.auto_summarize}",
            flush=True,
        )
        await asyncio.Future()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BRIGHT 2026 System 1 (WALL-OSS 1.0) + System 2 Harness")
    p.add_argument("--host", default="0.0.0.0", help="Local LAN IP to bind (do not pass localhost to robot)")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--wallx-url", default=os.environ.get("WALLX_ENDPOINT", "wss://maas-api.x2robot.com/v1/vla/wallx"))
    p.add_argument("--headers-file", default=None, help="JSON file with upstream handshake headers (else WALLX_API_KEY)")

    p.add_argument("--demo", default="D3", help="Demo ID: D1, D2, D3, D4, D5, or CUSTOM")
    p.add_argument("--case", type=int, default=1, help="Case index (1..6) for logging")
    p.add_argument("--goal", default=None, help="Goal description when --demo CUSTOM")
    p.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language of grounded instructions sent to WALL-OSS 1.0")

    p.add_argument("--backend", choices=("dual-openai", "vertex"), default="dual-openai")
    p.add_argument("--passthrough", action="store_true", help="Pure relay without calling System 2")
    p.add_argument("--mock-agent", action="store_true", help="Use offline deterministic MockSystem2Agent")

    p.add_argument("--planner-model", default=None, help="Planner model ID (default: gpt-6.2-astra for dual-openai)")
    p.add_argument("--verifier-model", default=None, help="Verifier model ID (default: deepseek-flash for dual-openai)")
    p.add_argument("--vertex-project", default=None, help="GCP project ID (for --backend vertex)")
    p.add_argument("--vertex-location", default=None, help="Vertex AI location (for --backend vertex)")
    p.add_argument("--planner-thinking-level", choices=("LOW", "MEDIUM", "HIGH", "XHIGH"), default="LOW")
    p.add_argument("--verifier-thinking-level", choices=("LOW", "MEDIUM", "HIGH", "XHIGH"), default="LOW")

    p.add_argument("--heartbeat-chunks", type=int, default=3, help="Max chunks between verification heartbeats")
    p.add_argument("--min-chunks", type=int, default=2, help="Warmup chunks before verifying a new stage")
    p.add_argument("--min-chunks-before-fail", type=int, default=6, help="Min chunks in stage before allowing non-stall failed replan")
    p.add_argument("--confirm-required", type=int, default=1, help="Consecutive completed verdicts required to trigger transition (no confidence threshold)")
    p.add_argument("--no-grid", action="store_true", help="Disable LEFT/CENTER/RIGHT overlay on front view sent to System 2")
    p.add_argument("--no-crop-zoom", action="store_true", help="Disable 1-shot AMP1 crop_zoom pass")
    p.add_argument("--log-dir", default="logs", help="Directory for JSONL + keyframe blackbox logs")
    p.add_argument("--no-log", action="store_true", help="Disable writing local blackbox logs")
    p.add_argument("--experience-dir", default=str(DEFAULT_EXPERIENCE_DIR), help="Directory for persistent per-demo experience JSON")
    p.add_argument("--no-experience", action="store_true", help="Disable loading/saving cross-run experience memory")
    p.add_argument("--no-auto-summarize", action="store_true", help="Disable automatic AMP1 self-summarization at session end")
    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        print("\n[harness] exited. Confirm robot inference is stopped/homed in the robot terminal.")


if __name__ == "__main__":
    main()
