"""Hi-VLA structured memory blackboard, stage state machine, and JSONL blackbox logger."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    description: str
    default_instruction_zh: str
    default_instruction_en: str
    post_condition: str
    active_arm: str = "both"  # "left" | "right" | "both"
    fallback_stage: str | None = None
    max_chunks: int = 18
    rule_hook: str | None = None  # e.g. "hanoi_solver"

    def default_instruction(self, lang: str) -> str:
        return self.default_instruction_zh if lang == "zh" else self.default_instruction_en


@dataclass(frozen=True)
class TaskSpec:
    demo_id: str
    name: str
    k_value: float
    case_id: int
    goal_summary: str
    hard_rules: list[str]
    distractors: list[str]
    stages: list[StageSpec]
    idle_instruction_zh: str = "保持当前双臂静止不动"
    idle_instruction_en: str = "keep both arms still in place"

    def stage_by_id(self, stage_id: str) -> tuple[int, StageSpec]:
        for idx, stage in enumerate(self.stages):
            if stage.stage_id == stage_id:
                return idx, stage
        raise KeyError(f"Unknown stage_id: {stage_id}")

    def idle_instruction(self, lang: str) -> str:
        return self.idle_instruction_zh if lang == "zh" else self.idle_instruction_en


@dataclass
class Blackboard:
    """Structured Hi-VLA episode memory (no raw frame history bloat)."""

    task: TaskSpec
    lang: str = "zh"
    epoch: int = 0
    stage_index: int = 0
    current_instruction: str = ""
    current_post_condition: str = ""
    active_arm: str = "both"  # "left" | "right" | "both"
    world_memory: dict[str, Any] = field(default_factory=dict)
    learned_experience: dict[str, Any] = field(default_factory=dict)
    reflections: list[str] = field(default_factory=list)
    completed_stages: list[str] = field(default_factory=list)
    chunks_in_stage: int = 0
    total_chunks: int = 0
    retries_in_stage: int = 0
    confirm_streak: int = 0
    done: bool = False
    stage_start_front: bytes | None = field(default=None, repr=False)
    started_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.task.stages:
            first = self.task.stages[0]
            self.current_instruction = first.default_instruction(self.lang)
            self.current_post_condition = first.post_condition
            self.active_arm = first.active_arm

    @property
    def current_stage(self) -> StageSpec:
        return self.task.stages[self.stage_index]

    def _clean_instruction(self, text: str) -> str:
        parts = [line.strip().strip("，,；;") for line in text.splitlines() if line.strip()]
        sep = "，" if self.lang == "zh" else ", "
        return sep.join(parts)

    def set_subgoal(
        self,
        instruction: str,
        post_condition: str | None = None,
        active_arm: str | None = None,
    ) -> None:
        text = self._clean_instruction(instruction)
        if not text:
            raise ValueError("Subgoal instruction must not be empty")
        self.current_instruction = text
        if post_condition:
            self.current_post_condition = post_condition.strip()
        if active_arm in ("left", "right", "both"):
            self.active_arm = active_arm
        self.epoch += 1
        self.confirm_streak = 0

    def patch_memory(self, patch: dict[str, Any] | None) -> None:
        if patch:
            self.world_memory.update(patch)

    def add_reflection(self, text: str | None) -> None:
        if text and text.strip():
            self.reflections.append(text.strip())
            if len(self.reflections) > 4:
                self.reflections = self.reflections[-4:]

    def advance_stage(self, next_instruction: str | None = None, next_post_condition: str | None = None) -> bool:
        """Advance to the next stage. Returns True if the entire task is now complete."""
        self.completed_stages.append(self.current_stage.stage_id)
        if self.stage_index + 1 >= len(self.task.stages):
            self.done = True
            self.current_instruction = self.task.idle_instruction(self.lang)
            self.current_post_condition = "All task stages completed; hold safely until operator stops."
            self.epoch += 1
            self.chunks_in_stage = 0
            self.confirm_streak = 0
            return True

        self.stage_index += 1
        stage = self.current_stage
        self.chunks_in_stage = 0
        self.retries_in_stage = 0
        self.confirm_streak = 0
        self.current_instruction = self._clean_instruction(next_instruction or stage.default_instruction(self.lang))
        self.current_post_condition = (next_post_condition or stage.post_condition).strip()
        self.active_arm = stage.active_arm
        self.stage_start_front = None
        self.epoch += 1
        return False

    def jump_to_stage(
        self,
        stage_id: str,
        instruction: str | None = None,
        post_condition: str | None = None,
        active_arm: str | None = None,
        is_retry: bool = True,
    ) -> None:
        idx, stage = self.task.stage_by_id(stage_id)
        if idx > self.stage_index:
            for k in range(self.stage_index, idx):
                sid = self.task.stages[k].stage_id
                if sid not in self.completed_stages:
                    self.completed_stages.append(sid)
        self.stage_index = idx
        self.chunks_in_stage = 0
        self.confirm_streak = 0
        if is_retry:
            self.retries_in_stage += 1
        else:
            self.retries_in_stage = 0
        self.current_instruction = self._clean_instruction(instruction or stage.default_instruction(self.lang))
        self.current_post_condition = (post_condition or stage.post_condition).strip()
        self.active_arm = active_arm if active_arm in ("left", "right", "both") else stage.active_arm
        self.stage_start_front = None
        self.epoch += 1

    def to_prompt_summary(self) -> dict[str, Any]:
        """Compact structured state sent to System 2 (following Hi-VLA ablation findings)."""
        return {
            "demo_id": self.task.demo_id,
            "task_name": self.task.name,
            "case_id": self.task.case_id,
            "goal_summary": self.task.goal_summary,
            "hard_rules": self.task.hard_rules,
            "known_distractors": self.task.distractors,
            "elapsed_sec": round(time.monotonic() - self.started_at, 1),
            "remaining_sec_budget": round(max(0.0, 480.0 - (time.monotonic() - self.started_at)), 1),
            "stage_progress": {
                "current_stage_id": self.current_stage.stage_id,
                "current_stage_desc": self.current_stage.description,
                "stage_index": self.stage_index,
                "total_stages": len(self.task.stages),
                "completed_stages": self.completed_stages,
                "remaining_stages": [
                    {"stage_id": s.stage_id, "desc": s.description}
                    for s in self.task.stages[self.stage_index + 1 :]
                ],
            },
            "active_option": {
                "epoch": self.epoch,
                "active_arm": self.active_arm,
                "instruction": self.current_instruction,
                "post_condition": self.current_post_condition,
                "chunks_in_stage": self.chunks_in_stage,
                "max_chunks": self.current_stage.max_chunks,
                "retries_in_stage": self.retries_in_stage,
            },
            "world_memory": self.world_memory,
            "learned_experience": self.learned_experience,
            "recent_reflections": self.reflections,
        }


class SessionLogger:
    """Structured JSONL + keyframe JPEG blackbox logger for A-set offline reflection."""

    def __init__(self, log_dir: Path | None):
        self.log_dir = log_dir
        self._jsonl_path: Path | None = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "frames").mkdir(exist_ok=True)
            self._jsonl_path = log_dir / "events.jsonl"

    def log_event(self, event: str, payload: dict[str, Any]) -> None:
        record = {"ts": round(time.time(), 3), "event": event, **payload}
        if self._jsonl_path is not None:
            with self._jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def save_frames(self, tag: str, images: dict[str, bytes]) -> None:
        if self.log_dir is None:
            return
        frames_dir = self.log_dir / "frames"
        for cam, data in images.items():
            (frames_dir / f"{tag}_{cam}.jpg").write_bytes(data)
