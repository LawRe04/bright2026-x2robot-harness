"""Google Vertex AI System 2 Agent (AMP1 grounding + crop_zoom + Hi-VLA verifier/reflector)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any

from .state import Blackboard, TaskSpec
from .tools import crop_zoom_jpeg, overlay_region_grid, solve_hanoi_next_move

HANOI_DISC_NAME_ZH = {1: "最小圆盘", 2: "中等圆盘", 3: "最大圆盘"}
HANOI_DISC_NAME_EN = {1: "smallest disc", 2: "medium disc", 3: "largest disc"}
HANOI_PEG_NAME_ZH = {"left": "左侧立柱", "middle": "中间立柱", "right": "右侧立柱"}
HANOI_PEG_NAME_EN = {"left": "left pillar", "middle": "middle pillar", "right": "right pillar"}


@dataclass
class PlanDecision:
    vla_instruction: str
    post_condition: str | None = None
    next_stage_id: str | None = None
    active_arm: str | None = None  # "left" | "right" | "both"
    world_memory_patch: dict[str, Any] | None = None
    reflection: str | None = None
    task_completed: bool = False
    reason: str = ""
    raw: dict[str, Any] | None = None


@dataclass
class VerifyDecision:
    status: str  # "in_progress" | "completed" | "failed" | "disturbed"
    holding: str
    confidence: float
    reason: str
    world_memory_patch: dict[str, Any] | None = None
    need_deep_planner: bool = False


class BaseSystem2Agent:
    """Interface for System 2 planners (Vertex AI or offline Mock)."""

    def ground_and_plan(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        blackboard: Blackboard,
        mode: str = "init",
        failure_reason: str | None = None,
    ) -> PlanDecision:
        raise NotImplementedError

    def verify_option(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        blackboard: Blackboard,
        trigger_reason: str,
    ) -> VerifyDecision:
        raise NotImplementedError


def _normalize_single_line_instruction(text: str, lang: str = "zh") -> str:
    """Collapse any accidental multi-line instruction into a single VLA-friendly sentence."""
    parts = [line.strip().strip("，,；;") for line in text.splitlines() if line.strip()]
    if not parts:
        return ""
    sep = "，" if lang == "zh" else ", "
    return sep.join(parts)


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from model, got {type(obj).__name__}")
    return obj


def _build_hanoi_instruction(move: dict[str, Any], lang: str) -> tuple[str, str]:
    disc = move["disc"]
    src = move["from_peg"]
    dst = move["to_peg"]
    if lang == "zh":
        d_txt = HANOI_DISC_NAME_ZH.get(disc, f"{disc}号圆盘")
        s_txt = HANOI_PEG_NAME_ZH[src]
        t_txt = HANOI_PEG_NAME_ZH[dst]
        instr = f"抓起{s_txt}最上面的{d_txt}，对准{t_txt}中心孔完全套下去并松开"
        post = f"{d_txt}已完全套在{t_txt}上落稳，且夹爪松开抬起"
    else:
        d_txt = HANOI_DISC_NAME_EN.get(disc, f"disc {disc}")
        s_txt = HANOI_PEG_NAME_EN[src]
        t_txt = HANOI_PEG_NAME_EN[dst]
        instr = f"pick up the top {d_txt} from the {s_txt}, align and slide it onto the {t_txt}"
        post = f"the {d_txt} is fully seated on the {t_txt} and the gripper has released"
    return instr, post


class VertexSystem2Agent(BaseSystem2Agent):
    """Google Vertex AI System 2 Agent powered by the unified `google-genai` SDK."""

    def __init__(
        self,
        planner_model: str,
        verifier_model: str | None = None,
        project: str | None = None,
        location: str | None = None,
        planner_thinking_level: str | None = "MEDIUM",
        verifier_thinking_level: str | None = "LOW",
        use_grid_overlay: bool = True,
        allow_crop_zoom: bool = True,
    ):
        from google import genai  # imported lazily so offline tests don't require google-genai
        from google.genai import types

        proj = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        loc = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        if not proj:
            raise ValueError(
                "Vertex AI requires GOOGLE_CLOUD_PROJECT env var or --vertex-project argument."
            )

        self.client = genai.Client(
            vertexai=True,
            project=proj,
            location=loc,
            http_options=types.HttpOptions(timeout=18_000),
        )
        self.planner_model = planner_model
        self.verifier_model = verifier_model or planner_model
        self.planner_thinking_level = planner_thinking_level
        self.verifier_thinking_level = verifier_thinking_level
        self.use_grid_overlay = use_grid_overlay
        self.allow_crop_zoom = allow_crop_zoom

    def _call_vertex_json(
        self,
        model: str,
        system_prompt: str,
        parts: list[Any],
        thinking_level: str | None,
    ) -> dict[str, Any]:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "temperature": 0.1,
        }
        if thinking_level:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=thinking_level,
                include_thoughts=False,
            )

        resp = self.client.models.generate_content(
            model=model,
            contents=parts,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        if not resp.text:
            raise RuntimeError(f"Empty response from Vertex model {model}")
        return _parse_json_object(resp.text)

    def _image_parts(
        self,
        images: dict[str, bytes],
        extra_crop: tuple[str, bytes] | None = None,
        stage_start_front: bytes | None = None,
    ) -> list[Any]:
        from google.genai import types

        parts: list[Any] = []
        if stage_start_front is not None:
            ref_bytes = overlay_region_grid(stage_start_front) if self.use_grid_overlay else stage_start_front
            parts.extend([
                "Reference camera: stage_start_front (front view captured when this stage began; compare against current front):",
                types.Part.from_bytes(data=ref_bytes, mime_type="image/jpeg"),
            ])
        front_bytes = overlay_region_grid(images["front"]) if self.use_grid_overlay else images["front"]
        parts.extend([
            "Camera: current front (head view; yellow lines divide LEFT / CENTER / RIGHT):",
            types.Part.from_bytes(data=front_bytes, mime_type="image/jpeg"),
            "Camera: left_wrist:",
            types.Part.from_bytes(data=images["left_wrist"], mime_type="image/jpeg"),
            "Camera: right_wrist:",
            types.Part.from_bytes(data=images["right_wrist"], mime_type="image/jpeg"),
        ])
        if extra_crop is not None:
            label, crop_bytes = extra_crop
            parts.extend([
                f"Zoomed crop ({label}) for fine reading/counting:",
                types.Part.from_bytes(data=crop_bytes, mime_type="image/jpeg"),
            ])
        return parts

    def ground_and_plan(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        blackboard: Blackboard,
        mode: str = "init",
        failure_reason: str | None = None,
    ) -> PlanDecision:
        lang_rule = (
            "vla_instruction 必须是单行简短中文日常动作指令（严禁换行 \\n，严禁写“用双手/双手”），只使用以下 2 种句式之一：\n"
            "  ① 单臂任务（8~28字）：`用左手/右手 + 动作动词 + 桌面方位与颜色材质物体 + 目标落点与结果姿态`"
            "（如：`用左手抓起左后方的深棕色圆碗，直立放到中央木托盘里并松开`）。单臂时严禁提及另一只闲置手或无关物体。\n"
            "  ② 双臂任务（无论分工还是共持同一物体，一律分左右手写两遍，单行逗号隔开）："
            "`左手[动作+目标物体/部位+结果姿态]，右手[动作+目标物体/部位+结果姿态]`"
            "（如：`左手拿左侧米白色簸箕贴紧桌面，右手拿右侧小扫帚把散落木珠扫进簸箕`；"
            "端托盘也拆写：`左手抓住中央实木托盘左侧提手平稳端起移动并放下，右手抓住中央实木托盘右侧提手平稳端起移动并放下`）。\n"
            "硬禁令：① 只写常见日常动词（抓起/放到/倒入/倒扣/拧开/推合/擦拭/扫进/端起/松开收回）；"
            "② 严禁写“用双手/双手”，需要两手同时操作时必须分别写清楚左手和右手；"
            "③ 严禁写手臂瞬时移动方向（如“向左移动”“向前伸”），只锚定物体的桌面方位（如“左边的”“右前方的”）；"
            "④ 严禁写底层几何/运动学词（如“爪尖移到某沿正上方”“夹爪张开角度”）；"
            "⑤ 严禁写否定句或条件句（如“不要碰白盒”“如果倒不出就…”）。"
            if blackboard.lang == "zh"
            else (
                "vla_instruction MUST be a single-line everyday English manipulation command (NO newlines \\n, NEVER write 'both hands') "
                "using ONLY one of 2 templates:\n"
                "  1) Single-arm (6-20 words): `use the left/right hand to <verb> <table-position + color/material object> <target placement/end-state>` "
                "(NEVER mention the idle hand or distractors).\n"
                "  2) Bimanual (ALWAYS spell out left hand and right hand separately on one line separated by a comma, even for the same object): "
                "`use the left hand to <left action/part/end-state>, and the right hand to <right action/part/end-state>`.\n"
                "Hard bans: NEVER write 'both hands', transient arm travel directions ('move left/forward'), low-level kinematic phrasing "
                "('move fingertip above rim'), negations ('do not touch'), or conditionals ('if stuck')."
            )
        )
        hanoi_hint = ""
        if blackboard.current_stage.rule_hook == "hanoi_solver":
            hanoi_hint = (
                "\nIMPORTANT FOR D4 HANOI TOWER: You MUST inspect the 3 pillars (left, middle, right) and report "
                "`world_memory_patch.pegs` as {\"left\": [...], \"middle\": [...], \"right\": [...]} ordered BOTTOM->TOP "
                "using integers 1=small, 2=medium, 3=large, plus `world_memory_patch.target_peg` (\"left\"|\"middle\"|\"right\"). "
                "The local deterministic solver will compute the exact legal next move so no rule violation can occur."
            )

        system_prompt = (
            "You are System 2 (High-Level Grounder, Planner & Reflector) for a bimanual desktop robot "
            "(Quanta X1 Pro) whose System 1 is a frozen WALL-OSS 1.0 VLA.\n"
            "System 1 executes short, concrete physical commands well, but struggles with semantic labels, "
            "distractors, occluded memory, and long-horizon sequencing.\n"
            f"{lang_rule}\n"
            "Rules:\n"
            "1. Ground abstract goals (text labels, prescriptions, rules) into visible color/shape/position anchors.\n"
            "2. Explicitly identify distractors so System 1 does not pick the wrong object.\n"
            "3. If fine text (bottle labels, dial marks) or bead counts are too small to read reliably, "
            "set `request_crop` to {\"camera\": \"front|left_wrist|right_wrist\", \"box\": [ymin, xmin, ymax, xmax]} "
            "(0..1000 coordinates) and wait for the zoomed image.\n"
            "4. Never claim that an instruction stops the robot hardware.\n"
            f"{hanoi_hint}\n"
            "Return STRICT JSON with keys:\n"
            "{\n"
            '  "request_crop": null or {"camera": "front", "box": [ymin, xmin, ymax, xmax]},\n'
            '  "world_memory_patch": { ... },\n'
            '  "next_stage_id": "<stage_id from remaining/current stages or fallback>",\n'
            '  "active_arm": "left" | "right" | "both",\n'
            '  "vla_instruction": "<single-line grounded instruction for WALL-OSS 1.0>",\n'
            '  "post_condition": "<observable visual condition proving this single step succeeded>",\n'
            '  "reflection": "<one-sentence diagnosis if replanning, else empty string>",\n'
            '  "task_completed": false,\n'
            '  "reason": "<brief grounded explanation>"\n'
            "}"
        )

        context = {
            "mode": mode,
            "failure_reason": failure_reason,
            "blackboard": blackboard.to_prompt_summary(),
            "proprio": proprio,
        }
        start_ref = blackboard.stage_start_front if mode != "init" else None
        parts = [json.dumps(context, ensure_ascii=False), *self._image_parts(images, stage_start_front=start_ref)]
        out = self._call_vertex_json(
            self.planner_model, system_prompt, parts, self.planner_thinking_level
        )

        # Optional 1-shot AMP1-style local crop_zoom pass (0ms local crop)
        crop_req = out.get("request_crop")
        if self.allow_crop_zoom and isinstance(crop_req, dict) and "camera" in crop_req and "box" in crop_req:
            cam = crop_req["camera"]
            if cam in images:
                zoomed = crop_zoom_jpeg(images[cam], crop_req["box"])
                followup_ctx = {
                    **context,
                    "crop_fulfilled": crop_req,
                    "instruction": "Now finalize the plan using the zoomed image; set request_crop to null.",
                }
                parts2 = [
                    json.dumps(followup_ctx, ensure_ascii=False),
                    *self._image_parts(
                        images,
                        extra_crop=(f"{cam} {crop_req['box']}", zoomed),
                        stage_start_front=start_ref,
                    ),
                ]
                out = self._call_vertex_json(
                    self.planner_model, system_prompt, parts2, self.planner_thinking_level
                )

        mem_patch = out.get("world_memory_patch") if isinstance(out.get("world_memory_patch"), dict) else {}
        vla_instr = _normalize_single_line_instruction(str(out.get("vla_instruction") or ""), blackboard.lang)
        post_cond = str(out.get("post_condition") or "").strip() or None
        task_done = bool(out.get("task_completed", False))

        # Deterministic rule hook for D4 Tower of Hanoi: never trust raw LLM move ordering
        if blackboard.current_stage.rule_hook == "hanoi_solver":
            merged_pegs = mem_patch.get("pegs") or blackboard.world_memory.get("pegs")
            target_peg = mem_patch.get("target_peg") or blackboard.world_memory.get("target_peg", "right")
            if isinstance(merged_pegs, dict):
                move = solve_hanoi_next_move(merged_pegs, target_peg=target_peg)
                if move is None:
                    task_done = True
                    vla_instr = blackboard.task.idle_instruction(blackboard.lang)
                else:
                    mem_patch["planned_move"] = move
                    vla_instr, post_cond = _build_hanoi_instruction(move, blackboard.lang)

        if not vla_instr:
            vla_instr = blackboard.current_stage.default_instruction(blackboard.lang)

        raw_arm = str(out.get("active_arm") or "").strip().lower()
        active_arm = raw_arm if raw_arm in ("left", "right", "both") else None

        return PlanDecision(
            vla_instruction=vla_instr,
            post_condition=post_cond,
            next_stage_id=out.get("next_stage_id"),
            active_arm=active_arm,
            world_memory_patch=mem_patch or None,
            reflection=str(out.get("reflection") or "").strip() or None,
            task_completed=task_done,
            reason=str(out.get("reason") or "").strip(),
            raw=out,
        )

    def verify_option(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        blackboard: Blackboard,
        trigger_reason: str,
    ) -> VerifyDecision:
        system_prompt = (
            "You are a fast, strict visual option-termination verifier (beta gate) for a robot manipulation step.\n"
            "Compare the current 3 camera views and robot gripper state against `active_option.post_condition`.\n"
            "Be conservative: only output `completed` when the post-condition is clearly satisfied and the object is "
            "released/stable (if release is required). Output `disturbed` if a human moved objects out of place or "
            "knocked something over. Output `failed` if the robot grasped air, dropped the object, grabbed a distractor, "
            "or is stuck.\n"
            "Return STRICT JSON:\n"
            "{\n"
            '  "status": "in_progress" | "completed" | "failed" | "disturbed",\n'
            '  "holding": "left" | "right" | "both" | "none",\n'
            '  "confidence": 0.0,\n'
            '  "need_deep_planner": false,\n'
            '  "world_memory_patch": {},\n'
            '  "reason": "<very short visual evidence>"\n'
            "}"
        )
        context = {
            "trigger_reason": trigger_reason,
            "active_option": blackboard.to_prompt_summary()["active_option"],
            "stage_desc": blackboard.current_stage.description,
            "hard_rules": blackboard.task.hard_rules,
            "known_distractors": blackboard.task.distractors,
            "world_memory": blackboard.world_memory,
            "proprio": proprio,
        }
        parts = [
            json.dumps(context, ensure_ascii=False),
            *self._image_parts(images, stage_start_front=blackboard.stage_start_front),
        ]
        out = self._call_vertex_json(
            self.verifier_model, system_prompt, parts, self.verifier_thinking_level
        )
        status = str(out.get("status", "in_progress")).strip()
        if status not in ("in_progress", "completed", "failed", "disturbed"):
            status = "in_progress"
        mem_patch = out.get("world_memory_patch") if isinstance(out.get("world_memory_patch"), dict) else None
        return VerifyDecision(
            status=status,
            holding=str(out.get("holding", "none")),
            confidence=float(out.get("confidence", 0.5)),
            reason=str(out.get("reason", "")),
            world_memory_patch=mem_patch,
            need_deep_planner=bool(out.get("need_deep_planner", False)),
        )


class MockSystem2Agent(BaseSystem2Agent):
    """Deterministic offline System 2 agent for protocol & state-machine verification."""

    def __init__(self, complete_after_verifies: int = 2, delay_sec: float = 0.02):
        self.complete_after_verifies = complete_after_verifies
        self.delay_sec = delay_sec
        self.plan_calls: list[dict[str, Any]] = []
        self.verify_calls: list[dict[str, Any]] = []
        self._verify_counts: dict[int, int] = {}

    def ground_and_plan(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        blackboard: Blackboard,
        mode: str = "init",
        failure_reason: str | None = None,
    ) -> PlanDecision:
        import time

        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        self.plan_calls.append({"mode": mode, "stage": blackboard.current_stage.stage_id, "failure": failure_reason})
        if mode == "substep_done":
            next_idx = blackboard.stage_index + 1
            if next_idx >= len(blackboard.task.stages):
                return PlanDecision(
                    vla_instruction=blackboard.task.idle_instruction(blackboard.lang),
                    task_completed=True,
                    reason="mock completed all stages",
                )
            nxt = blackboard.task.stages[next_idx]
            return PlanDecision(
                vla_instruction=f"[grounded:{nxt.stage_id}] {nxt.default_instruction(blackboard.lang)}",
                post_condition=nxt.post_condition,
                next_stage_id=nxt.stage_id,
                active_arm=nxt.active_arm,
                world_memory_patch={"last_plan_mode": mode},
                reason=f"mock advance -> {nxt.stage_id}",
            )
        stage = blackboard.current_stage
        instr = stage.default_instruction(blackboard.lang)
        return PlanDecision(
            vla_instruction=f"[grounded:{stage.stage_id}] {instr}",
            post_condition=stage.post_condition,
            next_stage_id=stage.stage_id,
            active_arm=stage.active_arm,
            world_memory_patch={"last_plan_mode": mode},
            reflection=f"recovered from {failure_reason}" if failure_reason else None,
            reason=f"mock plan ({mode})",
        )

    def verify_option(
        self,
        images: dict[str, bytes],
        proprio: dict[str, Any],
        blackboard: Blackboard,
        trigger_reason: str,
    ) -> VerifyDecision:
        import time

        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        idx = blackboard.stage_index
        self._verify_counts[idx] = self._verify_counts.get(idx, 0) + 1
        self.verify_calls.append({"stage": blackboard.current_stage.stage_id, "trigger": trigger_reason})
        done = self._verify_counts[idx] >= self.complete_after_verifies
        return VerifyDecision(
            status="completed" if done else "in_progress",
            holding="none",
            confidence=0.95 if done else 0.7,
            reason=f"mock verify #{self._verify_counts[idx]}",
        )
