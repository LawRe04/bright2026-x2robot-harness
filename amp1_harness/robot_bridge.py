"""RobotBridge: WebSocket session bridge exposing WALL-OSS VLA and direct motion as awaitable tools."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import time
from typing import Any, Callable

import numpy as np
from websockets.exceptions import ConnectionClosed

from agent_harness.protocol import (
    ARMS,
    ProprioWatchdog,
    WatchdogConfig,
    extract_images_jpeg,
    extract_proprio_summary,
    freeze_idle_arm_actions,
    pack,
    unpack,
)
from agent_harness.state import SessionLogger

from .motion import MotionLimits, synthesize_delta_reply, synthesize_gripper_reply, synthesize_hold_reply


@dataclass
class ObservationSnapshot:
    frame_index: int
    raw_frame: bytes
    request: dict[str, Any]
    images: dict[str, bytes]
    proprio: dict[str, Any]
    embodiment: str
    is_rtc: bool
    received_at: float


@dataclass
class RolloutResult:
    tool: str
    stop_reason: str
    chunks_executed: int
    elapsed_s: float
    proprio_before: dict[str, Any]
    proprio_after: dict[str, Any]
    max_pos_delta_m: float
    max_current: float
    images_after: dict[str, bytes]
    details: dict[str, Any]


EarlyStopFn = Callable[[dict[str, bytes], dict[str, Any], str, bytes], dict[str, Any]]


class RobotBridge:
    """Imperative async driver over a live robot client WS <-> upstream WALL-OSS 1.0 WS.

    Protocol invariant:
    - The robot client sends one observation frame and blocks waiting for a 32-step action reply.
    - While Astra/Argon is reasoning (between tool calls), the latest observation stays held in
      `self.latest` and no reply is sent, so the robot remains safely stationary at rest.
    - Each motor tool (`run_vla`, `move_arm_delta`, `set_gripper`) consumes the held observation,
      sends 1..N action chunks, and leaves the fresh post-execution observation held in `self.latest`.
    """

    def __init__(
        self,
        downstream_ws: Any,
        upstream_ws: Any,
        logger: SessionLogger,
        ws_timeout_s: float = 60.0,
        watchdog_cfg: WatchdogConfig | None = None,
        motion_limits: MotionLimits | None = None,
        early_stop_fn: EarlyStopFn | None = None,
        early_stop_every: int = 3,
    ):
        self.downstream = downstream_ws
        self.upstream = upstream_ws
        self.logger = logger
        self.ws_timeout_s = ws_timeout_s
        self.watchdog = ProprioWatchdog(watchdog_cfg or WatchdogConfig())
        self.motion_limits = motion_limits or MotionLimits()
        self.early_stop_fn = early_stop_fn
        self.early_stop_every = max(1, early_stop_every)

        self.latest: ObservationSnapshot | None = None
        self.total_chunks: int = 0
        self.last_vla_instruction: str | None = None
        self.disconnected: bool = False
        self._cmd_pose: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    async def recv_next_observation(self) -> ObservationSnapshot:
        """Receive the next observation frame from the robot client."""
        try:
            raw_frame = await self.downstream.recv()
        except ConnectionClosed:
            self.disconnected = True
            raise
        if not isinstance(raw_frame, bytes):
            raise ValueError(f"Expected binary MessagePack frame from robot client, got {type(raw_frame).__name__}")
        request = unpack(raw_frame)
        images = extract_images_jpeg(request)
        proprio = extract_proprio_summary(request)
        snap = ObservationSnapshot(
            frame_index=self.total_chunks,
            raw_frame=raw_frame,
            request=request,
            images=images,
            proprio=proprio,
            embodiment=str(request.get("embodiment", "teletwin_desktop/gripper-g")),
            is_rtc=bool(request.get("use_rtc", False)),
            received_at=time.monotonic(),
        )
        self.latest = snap
        if self.total_chunks == 0:
            self.logger.save_frames("chunk0", images)
            wire_types = {
                k: type(request["observation"]["images"][k]).__name__
                for k in ("front", "left_wrist", "right_wrist")
            }
            extra_keys = sorted(request["observation"].get("extra_state", {}).keys())
            print(
                f"[amp1:first_obs] embodiment={snap.embodiment} rtc={snap.is_rtc} "
                f"wire={wire_types} extra_state_keys={extra_keys}",
                flush=True,
            )
        return snap

    def current_observation(self) -> ObservationSnapshot:
        if self.latest is None:
            raise RuntimeError("No robot observation has been received yet")
        return self.latest

    async def run_vla(
        self,
        instruction: str,
        max_chunks: int = 8,
        early_stop_condition: str = "",
        freeze_arm: str = "none",
        stop_on_stall: bool = True,
        stop_on_current_spike: bool = True,
    ) -> RolloutResult:
        """Execute WALL-OSS 1.0 VLA for up to `max_chunks` chunks with local & optional VLM guards."""
        instr = instruction.strip()
        if not instr:
            raise ValueError("run_vla requires a non-empty instruction")
        max_chunks = max(1, min(int(max_chunks), 36))
        freeze_norm = freeze_arm.strip().lower()
        if freeze_norm not in ("none", "left", "right"):
            raise ValueError(f"freeze_arm must be 'none', 'left', or 'right', got {freeze_arm!r}")

        start_snap = self.current_observation()
        start_front = start_snap.images["front"]
        proprio_before = start_snap.proprio
        t0 = time.monotonic()

        self.watchdog.reset_stage()
        self._cmd_pose = {}
        same_prefix = instr == self.last_vla_instruction
        self.last_vla_instruction = instr

        executed = 0
        stop_reason = "max_chunks"
        max_pos_delta = 0.0
        max_current = 0.0
        verifier_note = ""
        early_task: asyncio.Task[dict[str, Any]] | None = None
        last_verify_chunk = 0

        try:
            for step in range(1, max_chunks + 1):
                snap = self.current_observation()
                req = dict(snap.request)
                req["instruction"] = instr
                if step == 1:
                    # Re-anchor cleanly on rollout start: after an agent thinking pause or direct
                    # motion chunk, any client prev_action_chunk is expired/synthetic and causes
                    # WALL-OSS `cb_prefix_mismatch` unless stripped on step 1.
                    for rtc_key in ("use_rtc", "rtc_mode", "inference_delay", "num_flow_steps", "prev_action_chunk"):
                        req.pop(rtc_key, None)
                outbound = pack(req)

                c_t0 = time.monotonic()
                await asyncio.wait_for(self.upstream.send(outbound), self.ws_timeout_s)
                reply_frame = await asyncio.wait_for(self.upstream.recv(), self.ws_timeout_s)
                reply = unpack(reply_frame)

                if "error" in reply:
                    self.logger.log_event("wallx_error", {"chunk": self.total_chunks + 1, "error": reply["error"]})
                    stop_reason = f"wallx_error: {reply['error']}"
                    # Do not forward error blindly without stopping rollout; return hold to keep robot safe
                    hold = synthesize_hold_reply(snap.embodiment, snap.request["observation"]["state"])
                    await asyncio.wait_for(self.downstream.send(pack(hold)), self.ws_timeout_s)
                    await self.recv_next_observation()
                    break

                if freeze_norm in ("left", "right"):
                    active_arm = "right" if freeze_norm == "left" else "left"
                    reply = freeze_idle_arm_actions(reply, snap.request["observation"]["state"], active_arm=active_arm)
                    reply_frame = pack(reply)

                await asyncio.wait_for(self.downstream.send(reply_frame), self.ws_timeout_s)
                executed += 1
                self.total_chunks += 1
                elapsed_ms = round((time.monotonic() - c_t0) * 1000, 1)

                # Wait for robot to execute chunk and deliver post-chunk observation
                next_snap = await self.recv_next_observation()

                sig = self.watchdog.update(
                    proprio=next_snap.proprio,
                    actions=reply.get("actions"),
                    chunks_in_stage=step,
                    is_rtc=snap.is_rtc,
                )
                if step > 1:
                    max_pos_delta = max(max_pos_delta, sig.pos_delta_m)
                max_current = max(max_current, sig.current_max_abs)

                chunk_log = {
                    "chunk": self.total_chunks,
                    "tool": "run_vla",
                    "step": f"{step}/{max_chunks}",
                    "instruction": instr,
                    "freeze_arm": freeze_norm,
                    "rtc": snap.is_rtc,
                    "tud": round(sig.tud_dispersion, 4),
                    "pos_delta": round(sig.pos_delta_m, 4),
                    "cur_max": round(sig.current_max_abs, 3),
                    "watchdog": sig.reason,
                    "ms": elapsed_ms,
                }
                self.logger.log_event("chunk", chunk_log)
                print(json.dumps(chunk_log, ensure_ascii=False), flush=True)

                # Check background fast verifier completion first
                if early_task is not None and early_task.done():
                    verdict = early_task.result()
                    early_task = None
                    status = str(verdict.get("status", "in_progress"))
                    verifier_note = str(verdict.get("reason", ""))
                    self.logger.log_event(
                        "vla_early_verify",
                        {"chunk": self.total_chunks, "status": status, "reason": verifier_note},
                    )
                    if status in ("completed", "failed", "disturbed"):
                        stop_reason = f"early_stop_{status}"
                        break

                # Immediate physical safety / stall stops
                if stop_on_current_spike and sig.reason == "current_spike":
                    stop_reason = "current_spike"
                    break
                if stop_on_stall and sig.reason == "stalled":
                    stop_reason = "stalled"
                    break

                # Launch non-blocking fast early-stop check when requested
                if (
                    early_stop_condition.strip()
                    and self.early_stop_fn is not None
                    and step < max_chunks
                    and step >= 2
                    and (early_task is None or early_task.done())
                    and (step - last_verify_chunk >= self.early_stop_every or sig.should_trigger)
                ):
                    last_verify_chunk = step
                    early_task = asyncio.create_task(
                        asyncio.to_thread(
                            self.early_stop_fn,
                            next_snap.images,
                            next_snap.proprio,
                            early_stop_condition.strip(),
                            start_front,
                        )
                    )
        finally:
            if early_task is not None and not early_task.done():
                early_task.cancel()

        end_snap = self.current_observation()
        net_delta = {
            arm: round(
                float(
                    np.linalg.norm(
                        np.asarray(end_snap.proprio[arm]["position"]) - np.asarray(proprio_before[arm]["position"])
                    )
                ),
                4,
            )
            for arm in ARMS
        }
        return RolloutResult(
            tool="run_vla",
            stop_reason=stop_reason,
            chunks_executed=executed,
            elapsed_s=round(time.monotonic() - t0, 2),
            proprio_before=proprio_before,
            proprio_after=end_snap.proprio,
            max_pos_delta_m=round(max_pos_delta, 4),
            max_current=round(max_current, 3),
            images_after=end_snap.images,
            details={
                "instruction": instr,
                "prefix_cache_reused": same_prefix,
                "freeze_arm": freeze_norm,
                "net_ee_displacement_m": net_delta,
                "verifier_note": verifier_note,
            },
        )

    def _effective_state(self, snap: ObservationSnapshot) -> dict[str, Any]:
        """Observed state, with arms overridden by the last commanded pose.

        The client's observation after a chunk lags by one chunk, so consecutive direct commands
        must start from the commanded pose, not from the stale observation.
        """
        state = dict(snap.request["observation"]["state"])
        for key, (pos, rpy, grp) in self._cmd_pose.items():
            state[key] = {"position": pos, "rotation_rpy": rpy, "gripper": grp}
        return state

    def _remember_cmd(self, reply: dict[str, Any]) -> None:
        for key in ARMS:
            a = reply["actions"][key]
            self._cmd_pose[key] = (
                np.array(a["position"][-1], dtype=float),
                np.array(a["rotation_rpy"][-1], dtype=float),
                float(a["gripper"][-1]),
            )

    async def _settle(self, max_holds: int = 5, pos_tol: float = 0.004, grip_tol: float = 0.05) -> dict[str, Any]:
        """Hold the commanded pose until the observation converges to it (the robot lags the command by ~2 chunks).

        Returns the residual error. If it does not converge, the commanded pose is kept so the next
        direct command starts from it instead of from the lagging observation.
        """
        residual_pos = 0.0
        residual_grip = 0.0
        for n in range(1, max_holds + 1):
            snap = self.current_observation()
            hold = synthesize_hold_reply(snap.embodiment, self._effective_state(snap))
            await asyncio.wait_for(self.downstream.send(pack(hold)), self.ws_timeout_s)
            self.total_chunks += 1
            nxt = await self.recv_next_observation()
            state = nxt.request["observation"]["state"]
            residual_pos = max(
                float(np.linalg.norm(np.asarray(state[key]["position"], dtype=float) - pos))
                for key, (pos, _, _) in self._cmd_pose.items()
            )
            residual_grip = max(
                abs(float(np.asarray(state[key]["gripper"], dtype=float).item()) - grp)
                for key, (_, _, grp) in self._cmd_pose.items()
            )
            if residual_pos <= pos_tol and residual_grip <= grip_tol:
                self._cmd_pose = {}
                return {"settled": True, "holds": n, "residual_pos_m": round(residual_pos, 4), "residual_gripper": round(residual_grip, 3)}
        return {"settled": False, "holds": max_holds, "residual_pos_m": round(residual_pos, 4), "residual_gripper": round(residual_grip, 3)}

    async def move_arm_delta(
        self,
        arm: str,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        droll: float = 0.0,
        dpitch: float = 0.0,
        dyaw: float = 0.0,
        gripper: float | None = None,
        chunks: int = 1,
    ) -> RolloutResult:
        """Directly move one arm by a small safe Cartesian/wrist delta across 1..4 smooth chunks."""
        chunks = max(1, min(int(chunks), 4))
        start_snap = self.current_observation()
        proprio_before = start_snap.proprio
        t0 = time.monotonic()

        self.watchdog.reset_stage()
        per_dx, per_dy, per_dz = dx / chunks, dy / chunks, dz / chunks
        per_dr, per_dp, per_dyaw = droll / chunks, dpitch / chunks, dyaw / chunks

        executed = 0
        stop_reason = "completed"
        max_pos_delta = 0.0
        max_current = 0.0
        last_applied: dict[str, Any] = {}

        for step in range(1, chunks + 1):
            snap = self.current_observation()
            reply, applied = synthesize_delta_reply(
                embodiment=snap.embodiment,
                obs_state=self._effective_state(snap),
                arm=arm,
                dx=per_dx,
                dy=per_dy,
                dz=per_dz,
                droll=per_dr,
                dpitch=per_dp,
                dyaw=per_dyaw,
                gripper=gripper,
                limits=self.motion_limits,
                is_rtc=snap.is_rtc,
            )
            last_applied = applied
            self._remember_cmd(reply)
            c_t0 = time.monotonic()
            await asyncio.wait_for(self.downstream.send(pack(reply)), self.ws_timeout_s)
            executed += 1
            self.total_chunks += 1
            next_snap = await self.recv_next_observation()
            elapsed_ms = round((time.monotonic() - c_t0) * 1000, 1)

            sig = self.watchdog.update(
                proprio=next_snap.proprio,
                actions=reply.get("actions"),
                chunks_in_stage=step,
                is_rtc=snap.is_rtc,
            )
            if step > 1:
                max_pos_delta = max(max_pos_delta, sig.pos_delta_m)
            max_current = max(max_current, sig.current_max_abs)

            chunk_log = {
                "chunk": self.total_chunks,
                "tool": "move_arm_delta",
                "step": f"{step}/{chunks}",
                "arm": arm,
                "applied": applied,
                "cur_max": round(sig.current_max_abs, 3),
                "ms": elapsed_ms,
            }
            self.logger.log_event("chunk", chunk_log)
            print(json.dumps(chunk_log, ensure_ascii=False), flush=True)

            if sig.reason == "current_spike":
                stop_reason = "current_spike"
                break

        settle = await self._settle()
        end_snap = self.current_observation()
        return RolloutResult(
            tool="move_arm_delta",
            stop_reason=stop_reason,
            chunks_executed=executed,
            elapsed_s=round(time.monotonic() - t0, 2),
            proprio_before=proprio_before,
            proprio_after=end_snap.proprio,
            max_pos_delta_m=round(max_pos_delta, 4),
            max_current=round(max_current, 3),
            images_after=end_snap.images,
            details={"last_applied": last_applied, "settle": settle},
        )

    async def set_gripper(
        self,
        arm: str,
        gripper: float,
        chunks: int = 1,
    ) -> RolloutResult:
        """Open or close one gripper smoothly while holding arm pose fixed."""
        chunks = max(1, min(int(chunks), 2))
        start_snap = self.current_observation()
        proprio_before = start_snap.proprio
        t0 = time.monotonic()

        executed = 0
        last_applied: dict[str, Any] = {}
        for step in range(1, chunks + 1):
            snap = self.current_observation()
            reply, applied = synthesize_gripper_reply(
                embodiment=snap.embodiment,
                obs_state=self._effective_state(snap),
                arm=arm,
                gripper=gripper,
                limits=self.motion_limits,
                is_rtc=snap.is_rtc,
            )
            last_applied = applied
            self._remember_cmd(reply)
            await asyncio.wait_for(self.downstream.send(pack(reply)), self.ws_timeout_s)
            executed += 1
            self.total_chunks += 1
            await self.recv_next_observation()

        settle = await self._settle()
        end_snap = self.current_observation()
        return RolloutResult(
            tool="set_gripper",
            stop_reason="completed",
            chunks_executed=executed,
            elapsed_s=round(time.monotonic() - t0, 2),
            proprio_before=proprio_before,
            proprio_after=end_snap.proprio,
            max_pos_delta_m=0.0,
            max_current=0.0,
            images_after=end_snap.images,
            details={"last_applied": last_applied, "settle": settle},
        )

    async def hold_until_disconnect(self) -> None:
        """Keep sending safe zero-motion hold replies after finish_task until operator stops robot."""
        while not self.disconnected:
            snap = self.current_observation()
            hold = synthesize_hold_reply(snap.embodiment, snap.request["observation"]["state"])
            try:
                await asyncio.wait_for(self.downstream.send(pack(hold)), self.ws_timeout_s)
                await self.recv_next_observation()
            except ConnectionClosed:
                self.disconnected = True
                break
