"""Dual-model OpenAI-compatible System 2 Agent: GPT-6.2 Astra (Planner/Summarizer) + DeepSeek-Flash (Fast Verifier)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI

from .state import Blackboard
from .tools import crop_zoom_jpeg, overlay_region_grid, solve_hanoi_next_move
from .vertex_agent import (
    BaseSystem2Agent,
    PlanDecision,
    VerifyDecision,
    _build_hanoi_instruction,
    _normalize_single_line_instruction,
    _parse_json_object,
)


def _jpeg_data_url(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _read_key_or_file(env_name: str, fallback_file: Path) -> str:
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    if fallback_file.exists():
        return fallback_file.read_text(encoding="utf-8").strip()
    raise ValueError(f"Missing {env_name} env var and fallback file {fallback_file}")


class DualOpenAISystem2Agent(BaseSystem2Agent):
    """Planner (GPT-6.2 Astra) + Fast Verifier (DeepSeek-Flash) + AMP1 Self-Summarizer."""

    def __init__(
        self,
        planner_api_key: str,
        verifier_api_key: str,
        planner_model: str = "gpt-6.2-astra",
        verifier_model: str = "deepseek-flash",
        planner_base_url: str = "https://api.openai.com/v1",
        verifier_base_url: str = "https://api.deepseek.com",
        planner_proxy: str | None = "http://127.0.0.1:7897",
        verifier_proxy: str | None = None,
        planner_timeout_s: float = 90.0,
        verifier_timeout_s: float = 18.0,
        planner_reasoning_effort: str | None = "xhigh",
        verifier_disable_thinking: bool = True,
        use_grid_overlay: bool = True,
        allow_crop_zoom: bool = True,
    ):
        self.planner_model = planner_model
        self.verifier_model = verifier_model
        self.planner_reasoning_effort = planner_reasoning_effort
        self.verifier_disable_thinking = verifier_disable_thinking
        self.use_grid_overlay = use_grid_overlay
        self.allow_crop_zoom = allow_crop_zoom

        self.planner_client = OpenAI(
            api_key=planner_api_key,
            base_url=planner_base_url,
            http_client=httpx.Client(
                proxy=planner_proxy,
                trust_env=(planner_proxy is None),
                timeout=planner_timeout_s,
            ),
        )
        # DeepSeek runs directly from China without proxy by default for minimum latency
        self.verifier_client = OpenAI(
            api_key=verifier_api_key,
            base_url=verifier_base_url,
            http_client=httpx.Client(
                proxy=verifier_proxy,
                trust_env=False,
                timeout=verifier_timeout_s,
            ),
        )

    def _call_json(
        self,
        client: OpenAI,
        model: str,
        system_prompt: str,
        user_content: list[dict[str, Any]],
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        if not text.strip():
            raise RuntimeError(f"Empty JSON response from {model}")
        return _parse_json_object(text)

    def _stage_start_blocks(self, stage_start_front: bytes | None) -> list[dict[str, Any]]:
        if stage_start_front is None:
            return []
        ref_bytes = overlay_region_grid(stage_start_front) if self.use_grid_overlay else stage_start_front
        return [
            {
                "type": "text",
                "text": "Reference camera: stage_start_front (front view captured when this stage began; compare against current front to verify actual state change):",
            },
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(ref_bytes)}},
        ]

    def _image_blocks(
        self,
        images: dict[str, bytes],
        extra_crop: tuple[str, bytes] | None = None,
    ) -> list[dict[str, Any]]:
        front_bytes = overlay_region_grid(images["front"]) if self.use_grid_overlay else images["front"]
        blocks: list[dict[str, Any]] = [
            {"type": "text", "text": "Camera: current front (head view; yellow lines divide LEFT / CENTER / RIGHT):"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(front_bytes)}},
            {"type": "text", "text": "Camera: left_wrist:"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(images["left_wrist"])}},
            {"type": "text", "text": "Camera: right_wrist:"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(images["right_wrist"])}},
        ]
        if extra_crop is not None:
            label, crop_bytes = extra_crop
            blocks.extend([
                {"type": "text", "text": f"Zoomed crop ({label}) for fine reading/counting:"},
                {"type": "image_url", "image_url": {"url": _jpeg_data_url(crop_bytes)}},
            ])
        return blocks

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
            "（如：`用左手抓起左后方的深棕色圆碗，直立放到中央木托盘里并松开`）。单臂时绝对不要在指令里提另一只闲置手或无关物体；`active_arm` 仅用于记录当前工作臂，底层不强行锁死另一只臂，以便 WALL-OSS 自然双臂协同与避让。\n"
            "  ② 双臂任务（无论分工还是共持同一物体，一律分左右手写两遍，单行逗号隔开）："
            "`左手[动作+目标物体/部位+结果姿态]，右手[动作+目标物体/部位+结果姿态]`"
            "（如：`左手拿左侧米白色簸箕贴紧桌面，右手拿右侧小扫帚把散落木珠扫进簸箕`；"
            "端托盘也拆写：`左手抓住中央实木托盘左侧提手平稳端起移动并放下，右手抓住中央实木托盘右侧提手平稳端起移动并放下`）。\n"
            "硬禁令：① 只用 WALL-OSS 听得懂的常见日常动作词（抓起/放到/倒入/倒扣/拧开/推合/擦拭/扫进/端起/松开收回）；"
            "② 严禁写“用双手/双手”，不存在双臂同一姿态的写法，需要两手操作时必须分别写清楚左手和右手；"
            "③ 严禁写手臂瞬时移动方向（如“向左移动”“向前伸”），只锚定物体的桌面方位（如“左边的”“右前方的”），防止复用多轮后方向过时带偏；"
            "④ 严禁写低层几何/运动学指令（如“将爪尖移到某沿正上方”、“夹爪张开角度”），WALL-OSS 听不懂这类词会原地卡死；"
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
                "('move fingertip above left rim'), negations ('do not touch'), or conditionals ('if stuck')."
            )
        )
        hanoi_hint = ""
        if blackboard.current_stage.rule_hook == "hanoi_solver":
            hanoi_hint = (
                "\nIMPORTANT FOR D4 HANOI TOWER: Report `world_memory_patch.pegs` as "
                "{\"left\": [...], \"middle\": [...], \"right\": [...]} ordered BOTTOM->TOP "
                "(1=small, 2=medium, 3=large) and `world_memory_patch.target_peg`."
            )

        system_prompt = (
            "You are System 2 (GPT-6.2 Astra: Grounder, Planner & Reflector) for a bimanual Quanta X1 Pro robot "
            "whose System 1 is a frozen WALL-OSS 1.0 VLA.\n"
            f"{lang_rule}\n"
            "Rules:\n"
            "1. Carefully apply `blackboard.learned_experience` (lessons, proven instructions, and avoid_pitfalls) from prior runs.\n"
            "2. Ground abstract goals into visible color/shape/position anchors.\n"
            "3. When `mode == 'substep_done'`, compare `stage_start_front` (if provided) with the live current 3 views carefully: if the ENTIRE current stage goal is finished, "
            "advance `next_stage_id` to the next needed stage (or set `task_completed: true` if all stages are done). "
            "If only a micro-substep finished (e.g., object lifted but not yet placed), keep `next_stage_id` on the current stage and issue the next natural sub-instruction.\n"
            "4. Set `active_arm` to \"left\", \"right\", or \"both\" for logging and arm-assignment clarity (WALL-OSS retains full natural bimanual control).\n"
            "5. If fine text or bead count is unclear, set `request_crop` to "
            "{\"camera\": \"front|left_wrist|right_wrist\", \"box\": [ymin, xmin, ymax, xmax]} (0..1000 coords).\n"
            "6. Anti-deadlock & time-budget rule: check `blackboard.active_option.retries_in_stage` and `blackboard.remaining_sec_budget`. "
            "If most beads/items are already poured into the target and only 1-3 remain stuck at a wrist joint limit, "
            "at `retries_in_stage == 3` try lifting higher before pouring once; if `retries_in_stage >= 4` with no change, "
            "advance `next_stage_id` to the next stage (e.g., RETURN_BOX) rather than burning the 8-minute competition budget.\n"
            "7. Never claim an instruction stops hardware.\n"
            f"{hanoi_hint}\n"
            "Return STRICT JSON:\n"
            "{\n"
            '  "request_crop": null or {"camera": "front", "box": [ymin, xmin, ymax, xmax]},\n'
            '  "world_memory_patch": { ... },\n'
            '  "next_stage_id": "<stage_id>",\n'
            '  "active_arm": "left" | "right" | "both",\n'
            '  "vla_instruction": "<short natural single-step instruction>",\n'
            '  "post_condition": "<observable visual condition proving this step succeeded>",\n'
            '  "reflection": "<one-sentence diagnosis if replanning, else empty string>",\n'
            '  "task_completed": false,\n'
            '  "reason": "<brief explanation>"\n'
            "}"
        )

        context = {
            "mode": mode,
            "failure_reason": failure_reason,
            "blackboard": blackboard.to_prompt_summary(),
            "proprio": proprio,
        }
        start_blocks = self._stage_start_blocks(blackboard.stage_start_front if mode != "init" else None)
        content = [*start_blocks, {"type": "text", "text": json.dumps(context, ensure_ascii=False)}, *self._image_blocks(images)]
        out = self._call_json(
            self.planner_client,
            self.planner_model,
            system_prompt,
            content,
            reasoning_effort=self.planner_reasoning_effort,
        )

        # Optional 1-shot AMP1 crop_zoom
        crop_req = out.get("request_crop")
        if self.allow_crop_zoom and isinstance(crop_req, dict) and "camera" in crop_req and "box" in crop_req:
            cam = crop_req["camera"]
            if cam in images:
                zoomed = crop_zoom_jpeg(images[cam], crop_req["box"])
                followup = {**context, "crop_fulfilled": crop_req, "note": "Finalize plan with zoomed crop; set request_crop=null."}
                content2 = [
                    *start_blocks,
                    {"type": "text", "text": json.dumps(followup, ensure_ascii=False)},
                    *self._image_blocks(images, extra_crop=(f"{cam} {crop_req['box']}", zoomed)),
                ]
                out = self._call_json(
                    self.planner_client,
                    self.planner_model,
                    system_prompt,
                    content2,
                    reasoning_effort=self.planner_reasoning_effort,
                )

        mem_patch = out.get("world_memory_patch") if isinstance(out.get("world_memory_patch"), dict) else {}
        vla_instr = _normalize_single_line_instruction(str(out.get("vla_instruction") or ""), blackboard.lang)
        post_cond = str(out.get("post_condition") or "").strip() or None
        task_done = bool(out.get("task_completed", False))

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
            "You are a fast, strict visual option-termination verifier (DeepSeek-Flash) for a robot manipulation step.\n"
            "Compare `stage_start_front` (if provided) against the current 3 camera views and robot proprio to judge `active_option.post_condition`.\n"
            "Rules:\n"
            "- Output `completed` ONLY when `post_condition` is clearly satisfied.\n"
            "- Output `in_progress` if the robot is still approaching, grasping, lifting, or pouring normally.\n"
            "- Output `failed` ONLY if the robot clearly grabbed a wrong object/distractor, dropped the object, "
            "or is stuck/stalled with no progress for multiple chunks.\n"
            "- Output `disturbed` if a human moved objects out of place.\n"
            "Return STRICT JSON:\n"
            "{\n"
            '  "status": "in_progress" | "completed" | "failed" | "disturbed",\n'
            '  "holding": "left" | "right" | "both" | "none",\n'
            '  "confidence": 0.0,\n'
            '  "need_deep_planner": false,\n'
            '  "world_memory_patch": {},\n'
            '  "reason": "<brief visual evidence>"\n'
            "}"
        )
        summary = blackboard.to_prompt_summary()
        context = {
            "trigger_reason": trigger_reason,
            "active_option": summary["active_option"],
            "stage_desc": blackboard.current_stage.description,
            "hard_rules": blackboard.task.hard_rules,
            "known_distractors": blackboard.task.distractors,
            "learned_pitfalls": summary.get("learned_experience", {}).get("avoid_pitfalls", []),
            "world_memory": blackboard.world_memory,
            "proprio": proprio,
        }
        # Put stage_start_front before per-chunk dynamic JSON so DeepSeek prefix cache hits across heartbeats
        content = [
            *self._stage_start_blocks(blackboard.stage_start_front),
            {"type": "text", "text": json.dumps(context, ensure_ascii=False)},
            *self._image_blocks(images),
        ]
        extra_body = {"thinking": {"type": "disabled"}} if self.verifier_disable_thinking else None
        out = self._call_json(
            self.verifier_client,
            self.verifier_model,
            system_prompt,
            content,
            temperature=0.1,
            extra_body=extra_body,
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

    def summarize_episode(
        self,
        existing_experience: dict[str, Any],
        run_digest: dict[str, Any],
        keyframes: list[tuple[str, bytes]],
    ) -> dict[str, Any]:
        """AMP1 / Embodied-Harness self-summarizer: distill concrete, reusable robot lessons."""
        system_prompt = (
            "You are the Reflector / Self-Summarizer for a bimanual robot Harness (System 1 = WALL-OSS 1.0 VLA, "
            "System 2 = GPT-6.2 Astra + DeepSeek-Flash).\n"
            "Analyze the completed run digest, keyframes, and existing experience memory. "
            "Merge and distill ONLY concrete, actionable, empirically verified lessons that improve future runs of this Demo:\n"
            "- What exact short WALL-OSS phrasing worked well (`proven_instructions` by stage_id)?\n"
            "- What phrasing or timing caused failure/side-effects (`avoid_pitfalls`)?\n"
            "- What physical/grasp/pour/recovery rules should Planner remember (`lessons`, max 10 concise items)?\n"
            "Deduplicate and keep everything concise (in Chinese). Return STRICT JSON with keys:\n"
            "{\n"
            '  "lessons": [{"stage_id": "...", "rule": "...", "evidence": "..."}],\n'
            '  "proven_instructions": {"STAGE_ID": ["..."]},\n'
            '  "avoid_pitfalls": ["..."]\n'
            "}"
        )
        payload = {
            "existing_experience": existing_experience,
            "new_run_digest": run_digest,
        }
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
        ]
        for name, data in keyframes:
            content.append({"type": "text", "text": f"Keyframe: {name}"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(data)}})

        out = self._call_json(self.planner_client, self.planner_model, system_prompt, content)
        return {
            "demo_id": existing_experience.get("demo_id", ""),
            "runs_summarized": existing_experience.get("runs_summarized", []),
            "lessons": out.get("lessons", existing_experience.get("lessons", [])),
            "proven_instructions": out.get("proven_instructions", existing_experience.get("proven_instructions", {})),
            "avoid_pitfalls": out.get("avoid_pitfalls", existing_experience.get("avoid_pitfalls", [])),
        }


def build_dual_openai_agent_from_env(
    planner_model: str = "gpt-6.2-astra",
    verifier_model: str = "deepseek-flash",
    planner_reasoning_effort: str | None = None,
    verifier_disable_thinking: bool = True,
    use_grid_overlay: bool = True,
    allow_crop_zoom: bool = True,
) -> DualOpenAISystem2Agent:
    repo_root = Path(__file__).resolve().parent.parent
    gpt_key = _read_key_or_file("OPENAI_API_KEY", repo_root / "gptapi.txt")
    ds_key = _read_key_or_file("DEEPSEEK_API_KEY", repo_root / "dsapi.txt")
    planner_proxy = os.environ.get("OPENAI_PROXY", os.environ.get("HTTPS_PROXY", "http://127.0.0.1:7897")).strip() or None
    effort = (
        planner_reasoning_effort
        if planner_reasoning_effort is not None
        else (os.environ.get("OPENAI_PLANNER_REASONING_EFFORT", "xhigh").strip() or None)
    )
    return DualOpenAISystem2Agent(
        planner_api_key=gpt_key,
        verifier_api_key=ds_key,
        planner_model=planner_model,
        verifier_model=verifier_model,
        planner_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        verifier_base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        planner_proxy=planner_proxy,
        verifier_proxy=None,
        planner_reasoning_effort=effort,
        verifier_disable_thinking=verifier_disable_thinking,
        use_grid_overlay=use_grid_overlay,
        allow_crop_zoom=allow_crop_zoom,
    )
