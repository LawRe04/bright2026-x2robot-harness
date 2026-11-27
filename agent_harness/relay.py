"""Async Dual-Loop WebSocket Harness: non-blocking Fast Relay + background System 2."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .experience import DEFAULT_EXPERIENCE_DIR, load_experience, summarize_run_and_update
from .protocol import (
    ProprioWatchdog,
    WatchdogConfig,
    extract_images_jpeg,
    extract_proprio_summary,
    pack,
    unpack,
)
from .state import Blackboard, SessionLogger, TaskSpec
from .vertex_agent import BaseSystem2Agent

MAX_FRAME_BYTES = 64 * 1024 * 1024


@dataclass
class RelayConfig:
    upstream_url: str
    upstream_headers: dict[str, str]
    task: TaskSpec
    lang: str = "zh"
    passthrough: bool = False
    confirm_required: int = 1
    min_chunks_before_fail: int = 6
    ws_timeout_s: float = 60.0
    log_root: Path | None = None
    experience_dir: Path | None = DEFAULT_EXPERIENCE_DIR
    auto_summarize: bool = True
    watchdog: WatchdogConfig | None = None


class DualSystemHarness:
    """Client <-> Fast Relay (WALL-OSS 1.0) + Asynchronous Background System 2 (Vertex AI).

    - Preserves raw JPEG bytes OR Base64 strings intact when forwarding to WALL-OSS 1.0.
    - Preserves Sync AND TT-RTC (`use_rtc`, `inference_delay`, `prev_action_chunk`) payloads intact.
    - Never blocks the robot control loop while System 2 verifies progress in the background.
    """

    def __init__(self, config: RelayConfig, agent: BaseSystem2Agent | None = None):
        self.cfg = config
        self.agent = agent

    async def handle(self, downstream: Any) -> None:
        session_dir = None
        if self.cfg.log_root is not None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            session_dir = self.cfg.log_root / f"{ts}_{self.cfg.task.demo_id}_case{self.cfg.task.case_id}"
        logger = SessionLogger(session_dir)

        learned_exp = {}
        if self.cfg.experience_dir is not None:
            learned_exp = load_experience(self.cfg.task.demo_id, self.cfg.experience_dir)
        blackboard = Blackboard(task=self.cfg.task, lang=self.cfg.lang, learned_experience=learned_exp)
        watchdog = ProprioWatchdog(self.cfg.watchdog)
        sys2_task: asyncio.Task[None] | None = None
        init_grounded = False
        latest_obs: dict[str, Any] = {}
        planner_ready = asyncio.Event()
        planner_ready.set()

        try:
            async with connect(
                self.cfg.upstream_url,
                additional_headers=self.cfg.upstream_headers or None,
                proxy=None,
                ping_interval=None,
                compression=None,
                open_timeout=20,
                close_timeout=2,
                max_size=MAX_FRAME_BYTES,
            ) as upstream:
                # 1. WALLX handshake: read metadata first and relay intact
                metadata_frame = await asyncio.wait_for(upstream.recv(), self.cfg.ws_timeout_s)
                metadata = unpack(metadata_frame)
                if "error" in metadata:
                    raise RuntimeError(f"WALLX handshake error: {metadata['error']}")
                await downstream.send(metadata_frame)
                logger.log_event("handshake", {"model": metadata.get("model"), "version": metadata.get("model_version")})
                print(
                    f"[harness] connected upstream model={metadata.get('model')} "
                    f"version={metadata.get('model_version')} demo={self.cfg.task.demo_id} "
                    f"case={self.cfg.task.case_id} mode={'passthrough' if self.cfg.passthrough else 'system1+2'}",
                    flush=True,
                )

                async for frame in downstream:
                    started = time.monotonic()
                    request = unpack(frame)
                    is_rtc = bool(request.get("use_rtc", False))
                    images_jpeg = extract_images_jpeg(request)
                    proprio = extract_proprio_summary(request)
                    latest_obs["images"] = images_jpeg
                    latest_obs["proprio"] = proprio
                    if blackboard.stage_start_front is None:
                        blackboard.stage_start_front = images_jpeg["front"]

                    # 1.5 Save first observed 3-camera frame even in --passthrough for quick visual inspection
                    if blackboard.total_chunks == 0:
                        logger.save_frames("chunk0", images_jpeg)
                        wire_types = {
                            k: type(request["observation"]["images"][k]).__name__
                            for k in ("front", "left_wrist", "right_wrist")
                        }
                        extra_keys = sorted(request["observation"].get("extra_state", {}).keys())
                        byte_sizes = {k: len(v) for k, v in images_jpeg.items()}
                        print(
                            f"[harness:first_obs] wire={wire_types} bytes={byte_sizes} "
                            f"extra_state_keys={extra_keys} saved_to={session_dir / 'frames' if session_dir else None}",
                            flush=True,
                        )

                    # 2. One-shot initial grounding on first frame (before sending first chunk)
                    if not self.cfg.passthrough and self.agent is not None and not init_grounded:
                        init_grounded = True
                        logger.save_frames("init", images_jpeg)
                        plan = await asyncio.to_thread(
                            self.agent.ground_and_plan,
                            images_jpeg,
                            proprio,
                            blackboard,
                            "init",
                            None,
                        )
                        blackboard.patch_memory(plan.world_memory_patch)
                        blackboard.set_subgoal(
                            plan.vla_instruction,
                            plan.post_condition,
                            active_arm=plan.active_arm,
                        )
                        logger.log_event(
                            "sys2_init",
                            {
                                "stage": blackboard.current_stage.stage_id,
                                "active_arm": blackboard.active_arm,
                                "instruction": blackboard.current_instruction,
                                "memory": blackboard.world_memory,
                                "reason": plan.reason,
                            },
                        )
                        print(
                            f"[sys2:init] stage={blackboard.current_stage.stage_id} arm={blackboard.active_arm} "
                            f"instr={blackboard.current_instruction!r} reason={plan.reason}",
                            flush=True,
                        )

                    # 2.5 Hold gate: when Verifier passed (or triggered replan), pause VLA API calls
                    # until Planner produces the new instruction so the robot stays still.
                    if not self.cfg.passthrough and not planner_ready.is_set():
                        logger.log_event(
                            "vla_paused",
                            {"stage": blackboard.current_stage.stage_id, "epoch": blackboard.epoch},
                        )
                        print(
                            f"[harness:pause] VLA API paused while Planner thinks "
                            f"(stage={blackboard.current_stage.stage_id} epoch={blackboard.epoch})",
                            flush=True,
                        )
                        await planner_ready.wait()
                        if sys2_task is not None and sys2_task.done() and not sys2_task.cancelled():
                            exc = sys2_task.exception()
                            if exc is not None:
                                raise exc

                    # 3. Fast Relay: read current grounded subgoal from Blackboard (0ms, non-blocking)
                    if not self.cfg.passthrough:
                        request["instruction"] = blackboard.current_instruction
                        outbound_frame = pack(request)
                    else:
                        outbound_frame = frame

                    await asyncio.wait_for(upstream.send(outbound_frame), self.cfg.ws_timeout_s)
                    reply_frame = await asyncio.wait_for(upstream.recv(), self.cfg.ws_timeout_s)
                    reply = unpack(reply_frame)
                    await asyncio.wait_for(downstream.send(reply_frame), self.cfg.ws_timeout_s)

                    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                    blackboard.total_chunks += 1
                    blackboard.chunks_in_stage += 1

                    if "error" in reply:
                        logger.log_event("wallx_error", {"chunk": blackboard.total_chunks, "error": reply["error"]})
                        print(f"[wallx:error] chunk={blackboard.total_chunks} err={reply['error']}", flush=True)
                        continue

                    actions = reply.get("actions")
                    sig = watchdog.update(
                        proprio=proprio,
                        actions=actions,
                        chunks_in_stage=blackboard.chunks_in_stage,
                        is_rtc=is_rtc,
                    )

                    chunk_log = {
                        "chunk": blackboard.total_chunks,
                        "stage": blackboard.current_stage.stage_id,
                        "arm": blackboard.active_arm,
                        "epoch": blackboard.epoch,
                        "instruction": request.get("instruction"),
                        "rtc": is_rtc,
                        "tud": round(sig.tud_dispersion, 4),
                        "pos_delta": round(sig.pos_delta_m, 4),
                        "cur_max": round(sig.current_max_abs, 3),
                        "trigger": sig.reason if sig.should_trigger else "",
                        "ms": elapsed_ms,
                    }
                    logger.log_event("chunk", chunk_log)
                    print(json.dumps(chunk_log, ensure_ascii=False), flush=True)

                    # 4. Trigger asynchronous System 2 verifier / replanner without blocking Fast Loop
                    if self.cfg.passthrough or self.agent is None or blackboard.done:
                        continue

                    effective_max_chunks = blackboard.current_stage.max_chunks * (3 if is_rtc else 1)
                    stage_timeout = blackboard.chunks_in_stage >= effective_max_chunks
                    trigger_reason = "stage_max_chunks" if stage_timeout else (sig.reason if sig.should_trigger else "")

                    if trigger_reason and (sys2_task is None or sys2_task.done()):
                        # Surface any exception from a previous background System 2 task cleanly
                        if sys2_task is not None and sys2_task.done() and not sys2_task.cancelled():
                            exc = sys2_task.exception()
                            if exc is not None:
                                raise exc
                        if stage_timeout:
                            planner_ready.clear()
                        sys2_task = asyncio.create_task(
                            self._run_system2_cycle(
                                images=images_jpeg,
                                proprio=proprio,
                                latest_obs=latest_obs,
                                planner_ready=planner_ready,
                                blackboard=blackboard,
                                watchdog=watchdog,
                                logger=logger,
                                trigger_reason=trigger_reason,
                                force_replan=stage_timeout,
                            )
                        )
        except ConnectionClosed:
            print("[harness] client disconnected; confirm robot stopped/homed via Ctrl+C (--home-on-stop).", flush=True)
        finally:
            if sys2_task is not None and not sys2_task.done():
                sys2_task.cancel()
            if (
                self.cfg.auto_summarize
                and not self.cfg.passthrough
                and session_dir is not None
                and self.cfg.experience_dir is not None
                and blackboard.total_chunks >= 3
                and self.agent is not None
                and hasattr(self.agent, "summarize_episode")
            ):
                print(f"[experience] auto-summarizing run {session_dir.name} ...", flush=True)
                updated = await asyncio.to_thread(
                    summarize_run_and_update,
                    session_dir,
                    self.cfg.task.demo_id,
                    self.agent.summarize_episode,
                    self.cfg.experience_dir,
                )
                print(
                    f"[experience] saved {len(updated.get('lessons', []))} lessons, "
                    f"{len(updated.get('avoid_pitfalls', []))} pitfalls for {self.cfg.task.demo_id}",
                    flush=True,
                )

    async def _run_system2_cycle(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        latest_obs: dict[str, Any],
        planner_ready: asyncio.Event,
        blackboard: Blackboard,
        watchdog: ProprioWatchdog,
        logger: SessionLogger,
        trigger_reason: str,
        force_replan: bool,
    ) -> None:
        assert self.agent is not None
        req_epoch = blackboard.epoch
        tag = f"c{blackboard.total_chunks}_e{req_epoch}_{trigger_reason}"
        logger.save_frames(tag, images)

        if force_replan:
            planner_ready.clear()
            try:
                fresh_images = latest_obs.get("images", images)
                fresh_proprio = latest_obs.get("proprio", proprio)
                try:
                    plan = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.agent.ground_and_plan,
                            fresh_images,
                            fresh_proprio,
                            blackboard,
                            "replan",
                            f"exceeded max_chunks ({blackboard.current_stage.max_chunks})",
                        ),
                        timeout=90.0,
                    )
                except asyncio.TimeoutError:
                    logger.log_event("sys2_timeout", {"phase": "replan_timeout", "stage": blackboard.current_stage.stage_id})
                    print(f"[sys2:timeout] replan timed out (>90s) at stage={blackboard.current_stage.stage_id}; will retry next trigger", flush=True)
                    return
                if req_epoch != blackboard.epoch:
                    return
                self._apply_plan(plan, blackboard, watchdog, logger, "replan_timeout", latest_obs.get("images", fresh_images))
            finally:
                planner_ready.set()
            return

        try:
            verdict = await asyncio.wait_for(
                asyncio.to_thread(
                    self.agent.verify_option,
                    images,
                    proprio,
                    blackboard,
                    trigger_reason,
                ),
                timeout=20.0,
            )
        except asyncio.TimeoutError:
            logger.log_event("sys2_timeout", {"phase": "verify", "trigger": trigger_reason, "stage": blackboard.current_stage.stage_id})
            print(f"[sys2:timeout] verify timed out (>20s) at stage={blackboard.current_stage.stage_id}; will retry next trigger", flush=True)
            return
        # Epoch check: discard stale async responses
        if req_epoch != blackboard.epoch:
            logger.log_event("sys2_stale_dropped", {"req_epoch": req_epoch, "curr_epoch": blackboard.epoch})
            return

        blackboard.patch_memory(verdict.world_memory_patch)
        logger.log_event(
            "sys2_verify",
            {
                "stage": blackboard.current_stage.stage_id,
                "trigger": trigger_reason,
                "status": verdict.status,
                "holding": verdict.holding,
                "conf": verdict.confidence,
                "reason": verdict.reason,
            },
        )
        print(
            f"[sys2:verify] trigger={trigger_reason} status={verdict.status} "
            f"conf={verdict.confidence:.2f} holding={verdict.holding} reason={verdict.reason}",
            flush=True,
        )

        if verdict.status == "completed":
            blackboard.confirm_streak += 1
            if blackboard.confirm_streak < self.cfg.confirm_required:
                return

            # Verifier passed: immediately pause VLA API calls so the robot stays still
            # until Planner returns the next instruction.
            planner_ready.clear()
            try:
                fresh_images = latest_obs.get("images", images)
                fresh_proprio = latest_obs.get("proprio", proprio)
                try:
                    plan = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.agent.ground_and_plan,
                            fresh_images,
                            fresh_proprio,
                            blackboard,
                            "substep_done",
                            None,
                        ),
                        timeout=90.0,
                    )
                except asyncio.TimeoutError:
                    logger.log_event("sys2_timeout", {"phase": "substep_done", "stage": blackboard.current_stage.stage_id})
                    print(f"[sys2:timeout] substep_done planner timed out (>90s); will retry next trigger", flush=True)
                    return
                if req_epoch != blackboard.epoch:
                    return
                self._apply_plan(plan, blackboard, watchdog, logger, "stage_advance", latest_obs.get("images", fresh_images))
            finally:
                planner_ready.set()

        elif verdict.status in ("failed", "disturbed") or verdict.need_deep_planner:
            # Avoid churning WALL-OSS instruction string (which costs ~7s prefix recompute)
            # during the first few chunks unless physically stalled/spiked or disturbed.
            if (
                verdict.status == "failed"
                and not verdict.need_deep_planner
                and trigger_reason not in ("stalled", "current_spike")
                and blackboard.chunks_in_stage < self.cfg.min_chunks_before_fail
            ):
                logger.log_event(
                    "sys2_fail_deferred",
                    {"chunks_in_stage": blackboard.chunks_in_stage, "reason": verdict.reason},
                )
                return

            blackboard.confirm_streak = 0
            planner_ready.clear()
            try:
                fresh_images = latest_obs.get("images", images)
                fresh_proprio = latest_obs.get("proprio", proprio)
                try:
                    plan = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.agent.ground_and_plan,
                            fresh_images,
                            fresh_proprio,
                            blackboard,
                            "replan",
                            f"{verdict.status}: {verdict.reason}",
                        ),
                        timeout=90.0,
                    )
                except asyncio.TimeoutError:
                    logger.log_event("sys2_timeout", {"phase": "recover", "stage": blackboard.current_stage.stage_id})
                    print(f"[sys2:timeout] recover replan timed out (>90s); will retry next trigger", flush=True)
                    return
                if req_epoch != blackboard.epoch:
                    return
                self._apply_plan(plan, blackboard, watchdog, logger, f"recover_{verdict.status}", latest_obs.get("images", fresh_images))
            finally:
                planner_ready.set()
        else:
            blackboard.confirm_streak = 0

    def _apply_plan(
        self,
        plan: Any,
        blackboard: Blackboard,
        watchdog: ProprioWatchdog,
        logger: SessionLogger,
        source: str,
        current_images: dict[str, bytes] | None = None,
    ) -> None:
        blackboard.patch_memory(plan.world_memory_patch)
        blackboard.add_reflection(plan.reflection)

        if plan.task_completed:
            blackboard.done = True
            blackboard.set_subgoal(blackboard.task.idle_instruction(blackboard.lang), active_arm="both")
            watchdog.reset_stage()
            logger.log_event("task_completed", {"source": source, "total_chunks": blackboard.total_chunks})
            print(
                f"[harness] TASK COMPLETED via {source}. Holding safe idle; press Ctrl+C on robot terminal.",
                flush=True,
            )
            return

        if plan.next_stage_id and plan.next_stage_id != blackboard.current_stage.stage_id:
            if any(s.stage_id == plan.next_stage_id for s in blackboard.task.stages):
                blackboard.jump_to_stage(
                    plan.next_stage_id,
                    instruction=plan.vla_instruction,
                    post_condition=plan.post_condition,
                    active_arm=plan.active_arm,
                    is_retry=source.startswith("recover"),
                )
                if current_images is not None:
                    blackboard.stage_start_front = current_images["front"]
                watchdog.reset_stage()
            else:
                blackboard.set_subgoal(plan.vla_instruction, plan.post_condition, active_arm=plan.active_arm)
                watchdog.reset_stage()
        else:
            blackboard.set_subgoal(plan.vla_instruction, plan.post_condition, active_arm=plan.active_arm)
            if source.startswith("recover") or source.startswith("replan"):
                blackboard.retries_in_stage += 1
                blackboard.chunks_in_stage = 0
                watchdog.reset_stage()

        logger.log_event(
            "sys2_plan",
            {
                "source": source,
                "stage": blackboard.current_stage.stage_id,
                "active_arm": blackboard.active_arm,
                "epoch": blackboard.epoch,
                "instruction": blackboard.current_instruction,
                "post_condition": blackboard.current_post_condition,
                "reflection": plan.reflection,
                "reason": plan.reason,
            },
        )
        print(
            f"[sys2:{source}] stage={blackboard.current_stage.stage_id} arm={blackboard.active_arm} epoch={blackboard.epoch} "
            f"instr={blackboard.current_instruction!r} reason={plan.reason}",
            flush=True,
        )
