"""WALLX MessagePack protocol helpers, TUD action dispersion, and proprioception watchdog."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from typing import Any

import msgpack
import msgpack_numpy
import numpy as np

ARMS = ("left_ee", "right_ee")
CAMERAS = ("front", "left_wrist", "right_wrist")


def unpack(frame: bytes) -> dict[str, Any]:
    if not isinstance(frame, bytes):
        raise ValueError("WALLX protocol requires a binary MessagePack frame")
    obj = msgpack.unpackb(frame, raw=False, object_hook=msgpack_numpy.decode)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict payload, got {type(obj).__name__}")
    return obj


def pack(value: dict[str, Any]) -> bytes:
    return msgpack.packb(value, default=msgpack_numpy.encode, use_bin_type=True)


def image_to_jpeg_bytes(value: Any) -> bytes:
    """Accept raw JPEG bytes (CLI default) or Base64 string (WebUI / data URI)."""
    if isinstance(value, (bytes, bytearray)):
        if not value:
            raise ValueError("Empty JPEG bytes")
        return bytes(value)
    if isinstance(value, str) and value:
        if value.startswith("data:image/"):
            _, b64 = value.split(",", 1)
        else:
            b64 = value
        return base64.b64decode(b64)
    raise ValueError(f"Unsupported image field type: {type(value).__name__}")


def extract_images_jpeg(request: dict[str, Any]) -> dict[str, bytes]:
    images = request["observation"]["images"]
    return {cam: image_to_jpeg_bytes(images[cam]) for cam in CAMERAS}


def extract_proprio_summary(request: dict[str, Any]) -> dict[str, Any]:
    obs = request["observation"]
    state = obs["state"]
    summary: dict[str, Any] = {}
    for arm in ARMS:
        arm_state = state[arm]
        pos = np.asarray(arm_state["position"], dtype=float).reshape(3)
        rpy = np.asarray(arm_state["rotation_rpy"], dtype=float).reshape(3)
        grp = float(np.asarray(arm_state["gripper"], dtype=float).item())
        summary[arm] = {
            "position": [round(float(x), 4) for x in pos],
            "rotation_rpy": [round(float(x), 3) for x in rpy],
            "gripper": round(grp, 4),
        }

    extra = obs.get("extra_state")
    if isinstance(extra, dict):
        currents: dict[str, Any] = {}
        for key in ("follow1_joints_cur", "follow2_joints_cur"):
            if key in extra:
                arr = np.asarray(extra[key], dtype=float)
                currents[key] = {
                    "l2": round(float(np.linalg.norm(arr)), 4),
                    "max_abs": round(float(np.max(np.abs(arr))), 4),
                    "gripper_cur": round(float(arr[-1]), 4) if arr.size > 0 else 0.0,
                }
        if currents:
            summary["currents"] = currents
    return summary


def freeze_idle_arm_actions(
    reply: dict[str, Any],
    obs_state: dict[str, Any],
    active_arm: str,
) -> dict[str, Any]:
    """Lock the idle arm's 32-step action trajectory to its current observation pose.

    Prevents WALL-OSS 1.0 from spontaneously activating the idle arm to grab nearby
    distractors during single-arm stages. No-op when `active_arm == "both"`.
    """
    if active_arm not in ("left", "right") or "actions" not in reply:
        return reply
    idle_arm = "right_ee" if active_arm == "left" else "left_ee"
    actions = reply.get("actions")
    if not isinstance(actions, dict) or idle_arm not in actions or idle_arm not in obs_state:
        return reply

    curr = obs_state[idle_arm]
    pos = np.asarray(curr["position"], dtype=float).reshape(3)
    rpy = np.asarray(curr["rotation_rpy"], dtype=float).reshape(3)
    grp = float(np.asarray(curr["gripper"], dtype=float).item())
    n_steps = len(actions[idle_arm]["gripper"])

    actions[idle_arm] = {
        "position": np.repeat(pos[None, :], n_steps, axis=0),
        "rotation_rpy": np.repeat(rpy[None, :], n_steps, axis=0),
        "gripper": np.full(n_steps, grp, dtype=float),
    }
    return reply


def compute_tud_dispersion(
    prev_actions: dict[str, Any] | None,
    curr_actions: dict[str, Any],
    is_rtc: bool,
    executed_steps: int = 6,
) -> float:
    """Compute cross-step action dispersion (NeurIPS 2026 TUD).

    - In RTC mode (`executed_steps < 32`), measures L2 dispersion across overlapping
      future slots between consecutive predicted 32-step chunks.
    - In Sync mode (no overlapping future horizon), measures chunk-to-chunk trajectory
      direction/magnitude divergence to detect policy hesitation or oscillation.
    """
    if prev_actions is None:
        return 0.0

    arm_scores: list[float] = []
    for arm in ARMS:
        p_prev = np.asarray(prev_actions[arm]["position"], dtype=float)
        p_curr = np.asarray(curr_actions[arm]["position"], dtype=float)
        g_prev = np.asarray(prev_actions[arm]["gripper"], dtype=float)
        g_curr = np.asarray(curr_actions[arm]["gripper"], dtype=float)

        if is_rtc and 0 < executed_steps < len(p_prev):
            overlap = min(len(p_prev) - executed_steps, len(p_curr))
            pos_disp = float(
                np.linalg.norm(p_curr[:overlap] - p_prev[executed_steps : executed_steps + overlap], axis=-1).mean()
            )
            grp_disp = float(
                np.abs(g_curr[:overlap] - g_prev[executed_steps : executed_steps + overlap]).mean()
            )
            arm_scores.append(pos_disp + 0.2 * grp_disp)
        else:
            # Sync mode: compare net displacement vectors and gripper trends
            d_prev = p_prev[-1] - p_prev[0]
            d_curr = p_curr[-1] - p_curr[0]
            vec_diff = float(np.linalg.norm(d_curr - d_prev))
            grp_diff = float(abs((g_curr[-1] - g_curr[0]) - (g_prev[-1] - g_prev[0])))
            arm_scores.append(vec_diff + 0.2 * grp_diff)

    return float(max(arm_scores)) if arm_scores else 0.0


@dataclass
class WatchdogConfig:
    tud_threshold_sync: float = 0.22
    tud_threshold_rtc: float = 0.035
    stall_pos_delta_m: float = 0.008
    stall_window_chunks: int = 3
    current_spike_ratio: float = 2.4
    current_min_abs: float = 0.8
    heartbeat_chunks: int = 4
    min_chunks_before_verify: int = 2


@dataclass
class WatchdogSignal:
    should_trigger: bool
    reason: str
    tud_dispersion: float
    pos_delta_m: float
    current_max_abs: float


class ProprioWatchdog:
    """Fast 0ms signal detector for System 2 triggering (TUD + stall + joint current)."""

    def __init__(self, config: WatchdogConfig | None = None):
        self.cfg = config or WatchdogConfig()
        self.prev_actions: dict[str, Any] | None = None
        self.prev_positions: dict[str, np.ndarray] | None = None
        self.stall_streak: int = 0
        self.current_baseline: deque[float] = deque(maxlen=16)

    def reset_stage(self) -> None:
        self.prev_actions = None
        self.stall_streak = 0

    def update(
        self,
        proprio: dict[str, Any],
        actions: dict[str, Any] | None,
        chunks_in_stage: int,
        is_rtc: bool,
    ) -> WatchdogSignal:
        # 1. End-effector motion delta
        curr_pos = {
            arm: np.asarray(proprio[arm]["position"], dtype=float)
            for arm in ARMS
        }
        if self.prev_positions is None:
            pos_delta = 1.0
        else:
            pos_delta = max(
                float(np.linalg.norm(curr_pos[arm] - self.prev_positions[arm]))
                for arm in ARMS
            )
        self.prev_positions = curr_pos

        stall_pos_thresh = self.cfg.stall_pos_delta_m * (0.4 if is_rtc else 1.0)
        if pos_delta < stall_pos_thresh:
            self.stall_streak += 1
        else:
            self.stall_streak = 0

        # 2. TUD dispersion
        tud = 0.0
        if actions is not None:
            tud = compute_tud_dispersion(self.prev_actions, actions, is_rtc=is_rtc)
            self.prev_actions = actions

        # 3. Joint current spike (pseudo-tactile contact/jam detection)
        cur_max = 0.0
        currents = proprio.get("currents")
        if isinstance(currents, dict):
            cur_max = max(float(v["max_abs"]) for v in currents.values())

        current_spike = False
        if cur_max > 0:
            if len(self.current_baseline) >= 4:
                median_cur = float(np.median(self.current_baseline))
                if cur_max >= self.cfg.current_min_abs and cur_max >= median_cur * self.cfg.current_spike_ratio:
                    current_spike = True
            self.current_baseline.append(cur_max)

        # 4. Decide trigger
        if chunks_in_stage < self.cfg.min_chunks_before_verify:
            return WatchdogSignal(False, "warmup", tud, pos_delta, cur_max)

        tud_thresh = self.cfg.tud_threshold_rtc if is_rtc else self.cfg.tud_threshold_sync
        stall_win = self.cfg.stall_window_chunks * (2 if is_rtc else 1)
        if current_spike:
            return WatchdogSignal(True, "current_spike", tud, pos_delta, cur_max)
        if self.stall_streak >= stall_win:
            return WatchdogSignal(True, "stalled", tud, pos_delta, cur_max)
        if tud >= tud_thresh:
            return WatchdogSignal(True, "tud_dispersion", tud, pos_delta, cur_max)
        if chunks_in_stage % self.cfg.heartbeat_chunks == 0:
            return WatchdogSignal(True, "heartbeat", tud, pos_delta, cur_max)

        return WatchdogSignal(False, "nominal", tud, pos_delta, cur_max)
