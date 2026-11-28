"""Safe 32-step Cartesian/wrist/gripper trajectory synthesis for direct AMP1 motor tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from agent_harness.protocol import ARMS

ACTION_HORIZON = 32


@dataclass(frozen=True)
class MotionLimits:
    """Per-chunk physical safety limits for direct end-effector commands."""

    max_pos_delta_m: float = 0.08
    max_rot_delta_rad: float = 0.55
    gripper_min: float = 0.0
    gripper_max_g: float = 1.52
    gripper_max_h: float = 4.60

    def gripper_upper(self, embodiment: str) -> float:
        return self.gripper_max_h if "gripper-h" in embodiment.lower() else self.gripper_max_g


def _smoothstep(n_steps: int, ramp_steps: int | None = None) -> np.ndarray:
    """Smooth cosine ease-in-out over `ramp_steps` frames, then hold 1.0 for the remaining horizon.

    Reaching the target within `ramp_steps` (e.g. 8 in TT-RTC execute_horizon=6, 16 in sync-fallback)
    ensures the robot actually traverses the commanded delta rather than stopping at 5% of a 32-step quintic.
    """
    r = n_steps if ramp_steps is None else max(2, min(int(ramp_steps), n_steps))
    t = np.linspace(0.0, 1.0, r, dtype=float)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    if r == n_steps:
        return ramp
    return np.concatenate([ramp, np.ones(n_steps - r, dtype=float)])


def _extract_arm_pose(obs_state: dict[str, Any], arm_key: str) -> tuple[np.ndarray, np.ndarray, float]:
    arm = obs_state[arm_key]
    pos = np.asarray(arm["position"], dtype=float).reshape(3)
    rpy = np.asarray(arm["rotation_rpy"], dtype=float).reshape(3)
    grp = float(np.asarray(arm["gripper"], dtype=float).item())
    return pos, rpy, grp


def _arm_key(arm: str) -> str:
    norm = arm.strip().lower()
    if norm in ("left", "left_ee"):
        return "left_ee"
    if norm in ("right", "right_ee"):
        return "right_ee"
    raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")


def _hold_block(pos: np.ndarray, rpy: np.ndarray, grp: float, n_steps: int = ACTION_HORIZON) -> dict[str, np.ndarray]:
    return {
        "position": np.repeat(pos[None, :], n_steps, axis=0),
        "rotation_rpy": np.repeat(rpy[None, :], n_steps, axis=0),
        "gripper": np.full(n_steps, grp, dtype=float),
    }


def synthesize_hold_reply(
    embodiment: str,
    obs_state: dict[str, Any],
    n_steps: int = ACTION_HORIZON,
) -> dict[str, Any]:
    """Build a 32-step zero-motion reply holding both arms at their live observed pose."""
    actions: dict[str, Any] = {}
    for key in ARMS:
        pos, rpy, grp = _extract_arm_pose(obs_state, key)
        actions[key] = _hold_block(pos, rpy, grp, n_steps=n_steps)
    return {"embodiment": embodiment, "actions": actions}


def synthesize_delta_reply(
    embodiment: str,
    obs_state: dict[str, Any],
    arm: str,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    droll: float = 0.0,
    dpitch: float = 0.0,
    dyaw: float = 0.0,
    gripper: float | None = None,
    limits: MotionLimits | None = None,
    n_steps: int = ACTION_HORIZON,
    is_rtc: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize a smooth 32-step relative move for one arm while holding the other arm still.

    Returns `(reply, applied_info)` where `applied_info` records any safety clamping applied.
    """
    lim = limits or MotionLimits()
    target_key = _arm_key(arm)
    s = _smoothstep(n_steps, ramp_steps=8 if is_rtc else 16)

    raw_dpos = np.array([float(dx), float(dy), float(dz)], dtype=float)
    raw_drot = np.array([float(droll), float(dpitch), float(dyaw)], dtype=float)

    dpos = np.clip(raw_dpos, -lim.max_pos_delta_m, lim.max_pos_delta_m)
    drot = np.clip(raw_drot, -lim.max_rot_delta_rad, lim.max_rot_delta_rad)
    clamped = not (np.allclose(raw_dpos, dpos) and np.allclose(raw_drot, drot))

    grp_upper = lim.gripper_upper(embodiment)
    actions: dict[str, Any] = {}
    target_summary: dict[str, Any] = {}

    for key in ARMS:
        pos, rpy, grp = _extract_arm_pose(obs_state, key)
        if key != target_key:
            actions[key] = _hold_block(pos, rpy, grp, n_steps=n_steps)
            continue

        if gripper is None:
            target_grp = grp
        else:
            target_grp = float(np.clip(float(gripper), lim.gripper_min, grp_upper))
            if not np.isclose(target_grp, float(gripper)):
                clamped = True

        pos_traj = pos[None, :] + s[:, None] * dpos[None, :]
        rpy_traj = rpy[None, :] + s[:, None] * drot[None, :]
        grp_traj = grp + s * (target_grp - grp)

        actions[key] = {
            "position": pos_traj,
            "rotation_rpy": rpy_traj,
            "gripper": grp_traj,
        }
        target_summary = {
            "arm": target_key,
            "applied_dpos": [round(float(x), 4) for x in dpos],
            "applied_drot": [round(float(x), 4) for x in drot],
            "target_position": [round(float(x), 4) for x in (pos + dpos)],
            "target_rpy": [round(float(x), 3) for x in (rpy + drot)],
            "target_gripper": round(target_grp, 4),
            "clamped": clamped,
        }

    return {"embodiment": embodiment, "actions": actions}, target_summary


def synthesize_gripper_reply(
    embodiment: str,
    obs_state: dict[str, Any],
    arm: str,
    gripper: float,
    limits: MotionLimits | None = None,
    n_steps: int = ACTION_HORIZON,
    is_rtc: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Open or close one gripper smoothly while holding both arms stationary in pose."""
    return synthesize_delta_reply(
        embodiment=embodiment,
        obs_state=obs_state,
        arm=arm,
        gripper=gripper,
        limits=limits,
        n_steps=n_steps,
        is_rtc=is_rtc,
    )
