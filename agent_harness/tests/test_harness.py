"""Offline tests for agent_harness (no live robot or Vertex AI credentials required)."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from agent_harness.experience import load_experience, summarize_run_and_update
from agent_harness.protocol import (
    ProprioWatchdog,
    WatchdogConfig,
    compute_tud_dispersion,
    extract_images_jpeg,
    extract_proprio_summary,
    freeze_idle_arm_actions,
    pack,
    unpack,
)
from agent_harness.relay import DualSystemHarness, RelayConfig
from agent_harness.tasks import build_task_spec
from agent_harness.tools import crop_zoom_jpeg, overlay_region_grid, solve_hanoi_next_move
from agent_harness.vertex_agent import MockSystem2Agent


def make_dummy_jpeg(width: int = 120, height: int = 90, color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def make_observation(
    jpeg_bytes: bytes,
    use_base64: bool = False,
    use_rtc: bool = False,
    pos_x: float = 0.35,
    joint_cur: float = 0.2,
) -> dict:
    img_val = base64.b64encode(jpeg_bytes).decode("ascii") if use_base64 else jpeg_bytes
    req = {
        "embodiment": "teletwin_desktop/gripper-g",
        "normalization": "provided",
        "instruction": "placeholder",
        "observation": {
            "images": {"front": img_val, "left_wrist": img_val, "right_wrist": img_val},
            "state": {
                "left_ee": {"position": [pos_x, 0.20, 0.40], "rotation_rpy": [0.0, 1.2, 0.0], "gripper": 0.5},
                "right_ee": {"position": [pos_x, -0.20, 0.40], "rotation_rpy": [0.0, 1.2, 0.0], "gripper": 0.5},
            },
            "extra_state": {
                "follow1_joints_cur": [joint_cur] * 7,
                "follow2_joints_cur": [joint_cur] * 7,
            },
        },
        "return_body": {"car_pose": False, "head_pose": False, "lift": False},
    }
    if use_rtc:
        req["use_rtc"] = True
        req["inference_delay"] = 4
        req["prev_action_chunk"] = {
            arm: {
                "position": np.zeros((27, 3)),
                "rotation_rpy": np.zeros((27, 3)),
                "gripper": np.zeros(27),
            }
            for arm in ("left_ee", "right_ee")
        }
    return req


def make_wallx_reply(delta_x: float = 0.01) -> dict:
    steps = np.linspace(0.0, delta_x, 32)
    pos = np.stack([0.35 + steps, np.full(32, 0.2), np.full(32, 0.4)], axis=-1)
    return {
        "embodiment": "teletwin_desktop/gripper-g",
        "actions": {
            arm: {
                "position": pos.copy(),
                "rotation_rpy": np.zeros((32, 3)),
                "gripper": np.full(32, 0.5),
            }
            for arm in ("left_ee", "right_ee")
        },
    }


class ToolAndWatchdogTests(unittest.TestCase):
    def test_hanoi_solver_normal_disturbed_and_invalid(self):
        # Standard 3-disc start: optimal first move to right is disc 1 -> right
        move = solve_hanoi_next_move({"left": [3, 2, 1], "middle": [], "right": []}, target_peg="right")
        self.assertEqual(move, {"disc": 1, "from_peg": "left", "to_peg": "right"})

        # Disturbed mid-game state (Case 5 human moved disc 2 to middle, disc 1 on right)
        move2 = solve_hanoi_next_move({"left": [3], "middle": [2], "right": [1]}, target_peg="right")
        self.assertEqual(move2["disc"], 1)
        self.assertEqual(move2["from_peg"], "right")

        # Already solved -> None
        self.assertIsNone(solve_hanoi_next_move({"left": [], "middle": [], "right": [3, 2, 1]}, target_peg="right"))

        # Rule violation (larger on smaller) -> raises ValueError
        with self.assertRaises(ValueError):
            solve_hanoi_next_move({"left": [1, 3], "middle": [2], "right": []})

    def test_crop_zoom_and_grid_overlay(self):
        jpg = make_dummy_jpeg(200, 150)
        zoomed = crop_zoom_jpeg(jpg, [200, 250, 600, 750])
        img = Image.open(BytesIO(zoomed))
        self.assertGreaterEqual(min(img.size), 320)

        gridded = overlay_region_grid(jpg)
        img2 = Image.open(BytesIO(gridded))
        self.assertEqual(img2.size, (200, 150))

    def test_tud_and_watchdog_triggers(self):
        # RTC TUD dispersion: identical shifted continuation -> near 0; diverging -> high
        a1 = make_wallx_reply(delta_x=0.05)["actions"]
        a2_div = make_wallx_reply(delta_x=-0.15)["actions"]
        self.assertGreater(compute_tud_dispersion(a1, a2_div, is_rtc=True, executed_steps=6), 0.05)

        # Current spike trigger
        wd = ProprioWatchdog(WatchdogConfig(min_chunks_before_verify=1, current_min_abs=0.8, current_spike_ratio=2.0))
        jpg = make_dummy_jpeg()
        for i in range(5):
            req = make_observation(jpg, pos_x=0.35 + i * 0.02, joint_cur=0.25)
            wd.update(extract_proprio_summary(req), a1, chunks_in_stage=i + 1, is_rtc=False)
        spike_req = make_observation(jpg, pos_x=0.47, joint_cur=1.5)
        sig = wd.update(extract_proprio_summary(spike_req), a1, chunks_in_stage=6, is_rtc=False)
        self.assertTrue(sig.should_trigger)
        self.assertEqual(sig.reason, "current_spike")


class DualSystemRelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_raw_bytes_and_rtc_and_async_stage_progression(self):
        jpg = make_dummy_jpeg()
        received_upstream: list[dict] = []
        meta_frame = pack({"model": "wall-x", "model_version": "2610-dualhead-v2"})
        reply_raw = make_wallx_reply()
        reply_frame = pack(reply_raw)

        async def mock_wallx(ws):
            self.assertEqual(ws.request.headers.get("Authorization"), "Bearer test-wallx-key")
            await ws.send(meta_frame)
            async for frame in ws:
                received_upstream.append(unpack(frame))
                await ws.send(reply_frame)

        task = build_task_spec("D3", case_id=1)  # 5 stages
        agent = MockSystem2Agent(complete_after_verifies=1, delay_sec=0.01)

        with tempfile.TemporaryDirectory() as tmpdir:
            async with serve(mock_wallx, "127.0.0.1", 0) as upstream:
                up_port = upstream.sockets[0].getsockname()[1]
                cfg = RelayConfig(
                    upstream_url=f"ws://127.0.0.1:{up_port}",
                    upstream_headers={"Authorization": "Bearer test-wallx-key"},
                    task=task,
                    lang="zh",
                    confirm_required=1,
                    log_root=Path(tmpdir),
                    experience_dir=None,
                    auto_summarize=False,
                    watchdog=WatchdogConfig(min_chunks_before_verify=1, heartbeat_chunks=1),
                )
                harness = DualSystemHarness(cfg, agent=agent)
                async with serve(harness.handle, "127.0.0.1", 0) as server:
                    port = server.sockets[0].getsockname()[1]
                    async with connect(f"ws://127.0.0.1:{port}") as client:
                        self.assertEqual(await client.recv(), meta_frame)

                        # Mix raw bytes + Base64 + RTC payload across chunks
                        for i in range(7):
                            req = make_observation(
                                jpg,
                                use_base64=(i == 1),
                                use_rtc=(i >= 2),
                                pos_x=0.35 + i * 0.02,
                            )
                            await client.send(pack(req))
                            out = await client.recv()
                            self.assertEqual(out, reply_frame)
                            await asyncio.sleep(0.05)

        # Verify raw bytes & RTC fields survived intact and stages advanced cleanly
            self.assertIsInstance(received_upstream[0]["observation"]["images"]["front"], bytes)
            self.assertIsInstance(received_upstream[1]["observation"]["images"]["front"], str)
            self.assertTrue(received_upstream[2].get("use_rtc"))
            instructions = [r["instruction"] for r in received_upstream]
            self.assertTrue(any("MOVE_BOWL_TO_TRAY" in s for s in instructions))
            self.assertTrue(any("POUR_GRAIN" in s for s in instructions))
            self.assertGreaterEqual(len(agent.plan_calls), 2)
            self.assertGreaterEqual(len(agent.verify_calls), 2)

    def test_freeze_idle_arm_actions(self):
        jpg = make_dummy_jpeg()
        obs = make_observation(jpg, pos_x=0.40)["observation"]["state"]
        reply = make_wallx_reply(delta_x=0.10)
        frozen = freeze_idle_arm_actions(reply, obs, active_arm="right")
        # Left arm must be locked to obs["left_ee"]["position"] across all 32 steps
        np.testing.assert_allclose(frozen["actions"]["left_ee"]["position"], np.tile([0.40, 0.20, 0.40], (32, 1)))
        # Right arm must remain free to move
        self.assertGreater(float(frozen["actions"]["right_ee"]["position"][-1][0] - frozen["actions"]["right_ee"]["position"][0][0]), 0.05)

    def test_experience_memory_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "20261127_test_D3"
            (run_dir / "frames").mkdir(parents=True)
            (run_dir / "frames" / "chunk0_front.jpg").write_bytes(make_dummy_jpeg())
            (run_dir / "events.jsonl").write_text(
                '{"event":"chunk","chunk":1,"stage":"POUR_GRAIN","ms":300}\n'
                '{"event":"sys2_verify","stage":"POUR_GRAIN","status":"completed"}\n',
                encoding="utf-8",
            )
            exp_root = root / "exp"

            def fake_summarizer(existing, digest, frames):
                self.assertEqual(digest["total_chunks"], 1)
                self.assertEqual(len(frames), 1)
                return {
                    "lessons": [{"stage_id": "POUR_GRAIN", "rule": "tilt fully", "evidence": "run1"}],
                    "proven_instructions": {"POUR_GRAIN": ["倒扣方罐"]},
                    "avoid_pitfalls": ["不要提左手"],
                }

            updated = summarize_run_and_update(run_dir, "D3", fake_summarizer, root=exp_root)
            self.assertEqual(updated["runs_summarized"], ["20261127_test_D3"])
            loaded = load_experience("D3", root=exp_root)
            self.assertEqual(loaded["avoid_pitfalls"], ["不要提左手"])


if __name__ == "__main__":
    unittest.main()
