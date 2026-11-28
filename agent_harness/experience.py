"""AMP1 / Embodied-Harness inspired cross-run experience memory and self-summarizer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

DEFAULT_EXPERIENCE_DIR = Path(__file__).resolve().parent / "experience"


def empty_experience(demo_id: str) -> dict[str, Any]:
    return {
        "demo_id": demo_id.upper(),
        "runs_summarized": [],
        "lessons": [],
        "proven_instructions": {},
        "avoid_pitfalls": [],
        "updated_at": "",
    }


def experience_path(demo_id: str, root: Path = DEFAULT_EXPERIENCE_DIR) -> Path:
    return root / f"{demo_id.upper()}.json"


def load_experience(demo_id: str, root: Path = DEFAULT_EXPERIENCE_DIR) -> dict[str, Any]:
    path = experience_path(demo_id, root)
    if not path.exists():
        return empty_experience(demo_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid experience JSON at {path}")
    return data


def save_experience(demo_id: str, data: dict[str, Any], root: Path = DEFAULT_EXPERIENCE_DIR) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = experience_path(demo_id, root)
    # Enforce compact bounds so System 2 prompts stay fast and focused
    data["demo_id"] = demo_id.upper()
    data["lessons"] = list(data.get("lessons", []))[-10:]
    data["avoid_pitfalls"] = list(data.get("avoid_pitfalls", []))[-8:]
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def compact_run_digest(run_dir: Path) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
    """Compress a run's events.jsonl + representative keyframes for self-summarization."""
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        raise FileNotFoundError(f"Missing events.jsonl in {run_dir}")

    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks = [e for e in events if e.get("event") == "chunk"]
    key_events: list[dict[str, Any]] = []
    for e in events:
        ev = e.get("event")
        if ev in (
            "sys2_init",
            "sys2_verify",
            "sys2_plan",
            "sys2_timeout",
            "task_completed",
            "wallx_error",
            "amp1_budget_exhausted",
        ):
            key_events.append(e)
        elif ev == "agent_turn":
            key_events.append(
                {
                    "event": "agent_turn",
                    "turn": e.get("turn"),
                    "think_s": e.get("think_s"),
                    "text": str(e.get("text") or "")[:240],
                    "tool_calls": [
                        {"name": c.get("name"), "args": c.get("args")}
                        for c in (e.get("tool_calls") or [])
                    ],
                }
            )
        elif ev == "tool_result":
            res = e.get("result") or {}
            key_events.append(
                {
                    "event": "tool_result",
                    "turn": e.get("turn"),
                    "tool": e.get("tool"),
                    "status": res.get("status"),
                    "stop_reason": res.get("stop_reason"),
                    "chunks_executed": res.get("chunks_executed"),
                    "elapsed_tool_s": res.get("elapsed_tool_s"),
                }
            )

    # Summarize chunk latency & stage/tool dwell times without flooding tokens
    stage_counts: dict[str, int] = {}
    slow_chunks: list[dict[str, Any]] = []
    for c in chunks:
        st = str(c.get("stage") or c.get("tool") or "")
        stage_counts[st] = stage_counts.get(st, 0) + 1
        if float(c.get("ms", 0)) >= 2500.0:
            slow_chunks.append({"chunk": c.get("chunk"), "ms": c.get("ms"), "instruction": c.get("instruction")})

    digest = {
        "run_name": run_dir.name,
        "total_chunks": len(chunks),
        "stage_chunk_counts": stage_counts,
        "completed": any(e.get("event") == "task_completed" for e in events),
        "slow_prefix_recompute_chunks": slow_chunks[:8],
        "key_events": key_events[-40:],
    }

    # Select up to 4 representative front keyframes (start, early/mid, late, final)
    frames_dir = run_dir / "frames"
    selected: list[tuple[str, bytes]] = []
    if frames_dir.exists():
        front_files = sorted(frames_dir.glob("*_front.jpg"), key=lambda p: p.stat().st_mtime)
        if front_files:
            picks: list[Path] = []
            if len(front_files) <= 4:
                picks = front_files
            else:
                idxs = [0, len(front_files) // 3, (2 * len(front_files)) // 3, len(front_files) - 1]
                for idx in idxs:
                    if front_files[idx] not in picks:
                        picks.append(front_files[idx])
            selected = [(p.name, p.read_bytes()) for p in picks]

    return digest, selected


def summarize_run_and_update(
    run_dir: Path,
    demo_id: str,
    summarizer_fn: Callable[[dict[str, Any], dict[str, Any], list[tuple[str, bytes]]], dict[str, Any]],
    root: Path = DEFAULT_EXPERIENCE_DIR,
) -> dict[str, Any]:
    """Run AMP1-style self-summarization on one completed run and persist merged lessons."""
    existing = load_experience(demo_id, root)
    digest, keyframes = compact_run_digest(run_dir)
    if digest["total_chunks"] == 0:
        return existing

    merged = summarizer_fn(existing, digest, keyframes)
    runs = list(existing.get("runs_summarized", []))
    if run_dir.name not in runs:
        runs.append(run_dir.name)
    merged["runs_summarized"] = runs
    save_experience(demo_id, merged, root)
    return merged


def main() -> None:
    """CLI tool to retroactively summarize past run logs into experience/<DEMO>.json."""
    from .openai_agent import build_dual_openai_agent_from_env

    parser = argparse.ArgumentParser(description="Summarize robot runs into persistent Harness experience")
    parser.add_argument("--demo", required=True, help="Demo ID (D1..D5)")
    parser.add_argument("--run-dir", nargs="+", required=True, help="One or more run directories under logs/")
    parser.add_argument("--planner-model", default=os.environ.get("OPENAI_PLANNER_MODEL", "gpt-6.2-astra"))
    args = parser.parse_args()

    agent = build_dual_openai_agent_from_env(planner_model=args.planner_model)
    for rd in args.run_dir:
        updated = summarize_run_and_update(Path(rd), args.demo, agent.summarize_episode)
        print(
            f"[experience] summarized {rd} -> {experience_path(args.demo)} "
            f"(lessons={len(updated.get('lessons', []))}, pitfalls={len(updated.get('avoid_pitfalls', []))})",
            flush=True,
        )


if __name__ == "__main__":
    main()
