"""Offline unit and end-to-end WebSocket tests for amp1_harness (no live robot or API keys required)."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from agent_harness.protocol import pack, unpack
from agent_harness.state import SessionLogger
from agent_harness.tasks import build_task_spec
from agent_harness.tests.test_harness import make_dummy_jpeg, make_observation, make_wallx_reply

from amp1_harness.agent_loop import (
    AMP1EpisodeRunner,
    AgentStep,
    AgentToolCall,
    MockAgentBackend,
    prune_openai_visual_messages,
)
from amp1_harness.depth import (
    BaseDepthProvider,
    CameraIntrinsics,
    DepthFrame,
    query_depth_points,
    render_depth_colormap_jpeg,
)
from amp1_harness.motion import MotionLimits, synthesize_delta_reply, synthesize_gripper_reply, synthesize_hold_reply
from amp1_harness.robot_bridge import RobotBridge
from amp1_harness.tool_specs import build_tool_definitions, to_openai_tools
from amp1_harness.web_console import parse_session_snapshot


class FakeDepthProvider(BaseDepthProvider):
    """Deterministic sloped depth plane for offline testing (left=0.40m -> right=0.80m)."""

    def __init__(self, with_intrinsics: bool = True):
        self.with_intrinsics = with_intrinsics

    def get_depth(self, camera: str, rgb_jpeg: bytes) -> DepthFrame:
        img = Image.open(BytesIO(rgb_jpeg))
        w, h = img.size
        xs = np.linspace(0.40, 0.80, w, dtype=np.float32)
        depth = np.tile(xs[None, :], (h, 1))
        intr = CameraIntrinsics(fx=300.0, fy=300.0, cx=w / 2.0, cy=h / 2.0, width=w, height=h) if self.with_intrinsics else None
        return DepthFrame(depth_m=depth, is_metric=True, source="fake", intrinsics=intr)


class MotionAndDepthTests(unittest.TestCase):
    def test_synthesize_delta_zero_jump_clamping_and_idle_hold(self):
        jpg = make_dummy_jpeg()
        obs_state = make_observation(jpg, pos_x=0.35)["observation"]["state"]
        lim = MotionLimits(max_pos_delta_m=0.08, max_rot_delta_rad=0.50)

        # Request oversized dz=0.25 (must clamp to 0.08) and droll=-0.90 (must clamp to -0.50)
        reply, info = synthesize_delta_reply(
            embodiment="teletwin_desktop/gripper-g",
            obs_state=obs_state,
            arm="right",
            dz=0.25,
            droll=-0.90,
            gripper=2.5,
            limits=lim,
        )
        self.assertTrue(info["clamped"])
        right = reply["actions"]["right_ee"]
        left = reply["actions"]["left_ee"]

        # Exact zero-jump start at frame 0
        np.testing.assert_allclose(right["position"][0], obs_state["right_ee"]["position"])
        # Clamped smooth end at frame 31
        np.testing.assert_allclose(right["position"][-1], [0.35, -0.20, 0.48], atol=1e-6)
        np.testing.assert_allclose(right["rotation_rpy"][-1], [-0.50, 1.2, 0.0], atol=1e-6)
        self.assertAlmostEqual(float(right["gripper"][-1]), lim.gripper_max_g, places=5)

        # Idle left arm must remain strictly stationary across all 32 steps
        np.testing.assert_allclose(left["position"], np.tile(obs_state["left_ee"]["position"], (32, 1)))

        # Hold reply holds both arms
        hold = synthesize_hold_reply("teletwin_desktop/gripper-g", obs_state)
        np.testing.assert_allclose(hold["actions"]["right_ee"]["position"], np.tile(obs_state["right_ee"]["position"], (32, 1)))

        # Gripper-only helper holds xyz fixed
        g_reply, _ = synthesize_gripper_reply("teletwin_desktop/gripper-g", obs_state, arm="left", gripper=1.2)
        np.testing.assert_allclose(g_reply["actions"]["left_ee"]["position"], np.tile(obs_state["left_ee"]["position"], (32, 1)))
        self.assertAlmostEqual(float(g_reply["actions"]["left_ee"]["gripper"][-1]), 1.2, places=5)

    def test_depth_query_3d_deprojection_and_colormap_render(self):
        jpg = make_dummy_jpeg(160, 120)
        frame = FakeDepthProvider(with_intrinsics=True).get_depth("front", jpg)
        stats = query_depth_points(frame, points_1000=[[500, 100], [500, 900]], box_1000=[200, 200, 800, 800])

        self.assertTrue(stats["is_metric_meters"])
        self.assertTrue(stats["has_intrinsics_3d"])
        p0, p1 = stats["points"]
        self.assertLess(p0["depth_m"], p1["depth_m"])
        self.assertIn("camera_xyz_m", p0)
        self.assertEqual(len(stats["deltas_from_P0"]), 1)
        self.assertGreater(stats["deltas_from_P0"][0]["dz_m"], 0.25)
        self.assertGreater(stats["deltas_from_P0"][0]["dist_3d_m"], 0.30)
        self.assertAlmostEqual(stats["box_stats_m"]["median"], 0.60, places=2)

        rendered = render_depth_colormap_jpeg(frame, points_1000=[[500, 100], [500, 900]], box_1000=[200, 200, 800, 800])
        out_img = Image.open(BytesIO(rendered))
        self.assertEqual(out_img.size, (160, 120 + 26))  # original + 26px legend bar

    def test_openai_visual_sliding_window_pruning_and_tool_schemas(self):
        jpg = make_dummy_jpeg(40, 30)
        defs = build_tool_definitions(allow_direct_motion=True, enable_depth=True, enable_hanoi=True)
        names = {d["name"] for d in defs}
        self.assertEqual(
            names,
            {"observe", "crop_zoom", "inspect_depth", "run_vla", "move_arm_delta", "set_gripper", "solve_hanoi", "update_memory", "finish_task"},
        )
        oai_tools = to_openai_tools(defs)
        self.assertNotIn("run_vla", {d["name"] for d in build_tool_definitions(allow_vla=False)})
        self.assertEqual(len(oai_tools), len(defs))

        def vis_msg(tag: str) -> dict:
            return {
                "role": "user",
                "content": [
                    {"type": "text", "text": tag},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
                ],
            }

        msgs = [
            {"role": "system", "content": "sys"},
            vis_msg("init"),
            {"role": "assistant", "content": "t1"},
            vis_msg("v1"),
            {"role": "assistant", "content": "t2"},
            vis_msg("v2"),
            {"role": "assistant", "content": "t3"},
            vis_msg("v3"),
            {"role": "assistant", "content": "t4"},
            vis_msg("v4"),
        ]
        pruned = prune_openai_visual_messages(msgs, keep_recent_visual_turns=2)
        # Index 1 (init), 7 (v3), 9 (v4) keep images; indices 3 (v1) and 5 (v2) are compacted to strings
        self.assertIsInstance(pruned[1]["content"], list)
        self.assertIsInstance(pruned[3]["content"], str)
        self.assertIsInstance(pruned[5]["content"], str)
        self.assertIsInstance(pruned[7]["content"], list)
        self.assertIsInstance(pruned[9]["content"], list)


class AMP1EndToEndRelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_agent_tool_calling_episode_with_vla_depth_and_direct_motion(self):
        jpg = make_dummy_jpeg(120, 90)
        received_upstream: list[dict] = []
        client_received_actions: list[dict] = []
        meta_frame = pack({"model": "wall-x", "model_version": "2610-dualhead-v2"})
        wallx_reply_frame = pack(make_wallx_reply(delta_x=0.02))

        async def mock_wallx(ws):
            await ws.send(meta_frame)
            async for frame in ws:
                received_upstream.append(unpack(frame))
                await ws.send(wallx_reply_frame)

        early_stop_calls: list[str] = []

        def fake_early_stop(images, proprio, condition, start_front):
            early_stop_calls.append(condition)
            return {"status": "completed", "reason": "bowl seated in tray"}

        script = [
            AgentStep(
                text="Inspect depth and record initial home pose",
                tool_calls=[
                    AgentToolCall("c1", "update_memory", {"patch": {"white_box_home": [0.35, -0.20, 0.40]}}),
                    AgentToolCall("c2", "inspect_depth", {"camera": "front", "points": [[500, 200], [500, 800]]}),
                    AgentToolCall("c3", "crop_zoom", {"camera": "front", "box": [200, 200, 700, 700]}),
                ],
            ),
            AgentStep(
                text="Call WALL-OSS VLA skill with early stop",
                tool_calls=[
                    AgentToolCall(
                        "c4",
                        "run_vla",
                        {
                            "instruction": "抓起深棕色圆碗放到木托盘里",
                            "max_chunks": 6,
                            "early_stop_condition": "深棕色圆碗已稳放于木托盘内",
                            "freeze_arm": "right",
                        },
                    )
                ],
            ),
            AgentStep(
                text="Direct wrist tilt + lift to clear last beads, then open gripper",
                tool_calls=[
                    AgentToolCall("c5", "move_arm_delta", {"arm": "right", "dz": 0.05, "droll": -0.4, "chunks": 1}),
                    AgentToolCall("c6", "set_gripper", {"arm": "right", "gripper": 1.4, "chunks": 1}),
                ],
            ),
            AgentStep(
                text="Verify Hanoi solver tool",
                tool_calls=[
                    AgentToolCall(
                        "c7",
                        "solve_hanoi",
                        {"pegs": {"left": [3, 2, 1], "middle": [], "right": []}, "target_peg": "right"},
                    )
                ],
            ),
            AgentStep(
                text="All verified, finish task",
                tool_calls=[AgentToolCall("c8", "finish_task", {"summary": "all subtasks complete"})],
            ),
        ]
        backend = MockAgentBackend(script)
        task = build_task_spec("D3", case_id=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            async with serve(mock_wallx, "127.0.0.1", 0) as upstream_srv:
                up_port = upstream_srv.sockets[0].getsockname()[1]

                async def handle_robot(downstream):
                    async with connect(f"ws://127.0.0.1:{up_port}") as upstream:
                        meta = await upstream.recv()
                        await downstream.send(meta)
                        bridge = RobotBridge(
                            downstream_ws=downstream,
                            upstream_ws=upstream,
                            logger=SessionLogger(Path(tmpdir)),
                            early_stop_fn=fake_early_stop,
                            early_stop_every=1,
                        )
                        runner = AMP1EpisodeRunner(
                            task=task,
                            bridge=bridge,
                            backend=backend,
                            logger=SessionLogger(Path(tmpdir)),
                            depth_provider=FakeDepthProvider(),
                        )
                        await runner.run()

                async with serve(handle_robot, "127.0.0.1", 0) as harness_srv:
                    port = harness_srv.sockets[0].getsockname()[1]
                    async with connect(f"ws://127.0.0.1:{port}") as robot_client:
                        self.assertEqual(await robot_client.recv(), meta_frame)
                        # Drive robot observations until the agent finishes and sends 1 hold chunk
                        for i in range(24):
                            req = make_observation(jpg, pos_x=0.35 + i * 0.02, use_rtc=(i >= 1))
                            await robot_client.send(pack(req))
                            reply = unpack(await robot_client.recv())
                            client_received_actions.append(reply)
                            # Allow early-stop background thread to settle between chunks
                            await asyncio.sleep(0.02)

        # Confirm WALL-OSS received the grounded VLA instruction and early-stopped before max_chunks=6
        self.assertGreaterEqual(len(received_upstream), 2)
        self.assertLess(len(received_upstream), 6)
        self.assertEqual(received_upstream[0]["instruction"], "抓起深棕色圆碗放到木托盘里")
        self.assertTrue(len(early_stop_calls) >= 1)

        # Confirm all tool calls executed and returned structured results
        by_tool = {name: (payload, n_imgs) for name, payload, n_imgs in backend.seen_results}
        self.assertEqual(by_tool["inspect_depth"][1], 1)
        self.assertGreater(by_tool["inspect_depth"][0]["depth"]["deltas_from_P0"][0]["dz_m"], 0.2)
        self.assertEqual(by_tool["run_vla"][0]["stop_reason"], "early_stop_completed")
        self.assertEqual(by_tool["run_vla"][1], 3)
        self.assertEqual(by_tool["move_arm_delta"][0]["stop_reason"], "completed")
        self.assertEqual(by_tool["set_gripper"][0]["chunks_executed"], 1)
        self.assertEqual(by_tool["solve_hanoi"][0]["next_move"], {"disc": 1, "from_peg": "left", "to_peg": "right"})
        self.assertEqual(by_tool["finish_task"][0]["status"], "task_completed")

    def test_d3_cases_and_web_console_snapshot(self):
        task1 = build_task_spec("D3", case_id=1)
        self.assertEqual([s.stage_id for s in task1.stages], ["POUR_COCOA", "RETURN_CONTAINER"])
        task2 = build_task_spec("D3", case_id=2)
        self.assertEqual([s.stage_id for s in task2.stages], ["IDENTIFY_AND_POUR_OATS", "RETURN_CONTAINER"])
        for cid in (3, 4, 5, 6):
            task_c = build_task_spec("D3", case_id=cid)
            _, carry = task_c.stage_by_id("CARRY_TRAY")
            self.assertIn("胶带框出餐区", carry.description)
            self.assertIn("胶带框出餐区", carry.post_condition)
        task5 = build_task_spec("D3", case_id=5)
        _, reinspect = task5.stage_by_id("REINSPECT_AND_SWEEP_DISTURBANCE")
        self.assertIn("新撒", reinspect.description)
        task6 = build_task_spec("D3", case_id=6)
        _, sweep6 = task6.stage_by_id("SWEEP_BROWN_ONLY")
        self.assertIn("蓝色木珠", sweep6.description)
        self.assertIn("浅木纹桌垫", sweep6.description)

        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir) / "20261127_amp1_D3_case1"
            (sdir / "frames").mkdir(parents=True)
            (sdir / "frames" / "t01_inspect_depth_front_depth.jpg").write_bytes(make_dummy_jpeg())
            (sdir / "frames" / "t02_run_vla_front.jpg").write_bytes(make_dummy_jpeg())
            (sdir / "events.jsonl").write_text(
                '{"ts":100.0,"event":"amp1_start","demo":"D3","case":1}\n'
                '{"ts":102.0,"event":"agent_turn","turn":1,"think_s":2.0,"text":"","tool_calls":[{"name":"inspect_depth","args":{}}]}\n'
                '{"ts":102.5,"event":"tool_result","turn":1,"tag":"t01_inspect_depth","tool":"inspect_depth","args":{},"result":{"status":"ok"}}\n'
                '{"ts":105.0,"event":"chunk","chunk":1,"tool":"run_vla","step":"1/10","instruction":"把托盘端到胶带框出餐区","ms":250}\n'
                '{"ts":106.0,"event":"task_completed","turn":2,"total_chunks":1}\n',
                encoding="utf-8",
            )
            snap = parse_session_snapshot(sdir)
            self.assertTrue(snap["meta"]["completed"])
            self.assertEqual(snap["latest_cams"]["front_depth"], "t01_inspect_depth_front_depth.jpg")
            self.assertEqual(snap["latest_cams"]["front"], "t02_run_vla_front.jpg")
            self.assertEqual(len(snap["turns"]), 1)
            self.assertEqual(snap["turns"][0]["results"][0]["frames"], ["t01_inspect_depth_front_depth.jpg"])


if __name__ == "__main__":
    unittest.main()
