from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import diagnose_and_coach, generate_drill, prompt_fingerprint


@dataclass(frozen=True)
class TutorRewardConfig:
    clean_first_try_reward: float = 1.00
    first_try_fail_penalty: float = -0.25
    tutor_fix_round1_reward: float = 0.75
    tutor_fix_round2_reward: float = 0.50
    tutor_fix_fail_penalty: float = -0.50
    drill_pass_reward: float = 0.05
    drill_fail_penalty: float = -0.10
    drill_bonus_cap: float = 0.35
    drill_count: int = 6
    max_remediation_rounds: int = 2

    def per_drill_pass(self, actual_drill_count: int | None = None) -> float:
        denom = max(1, actual_drill_count if actual_drill_count is not None else self.drill_count)
        return min(self.drill_pass_reward, self.drill_bonus_cap / denom)

    def per_drill_fail(self, actual_drill_count: int | None = None) -> float:
        return max(self.drill_fail_penalty, -2.0 * self.per_drill_pass(actual_drill_count))

    @property
    def tutor_episode_ceiling(self) -> float:
        return min(
            self.clean_first_try_reward - 0.05,
            self.first_try_fail_penalty + self.tutor_fix_round1_reward + self.drill_bonus_cap,
        )


@dataclass(frozen=True)
class DistillRecord:
    prompt: str
    response: str
    family: str
    tier: int
    source: str  # "clean_first_try" | "tutor_distilled_turn2" | "tutor_free_drill"


@dataclass
class TurnOutcome:
    status: str
    step_reward: float
    episode_reward: float
    error_kind: str = "None"
    first_error_step: int | None = None
    coach_hint: dict[str, Any] | None = None
    retry_prompt: str | None = None
    drill_questions: list[dict[str, Any]] = field(default_factory=list)


class MasteryExamSession:
    """
    Stateful "Remediation + Mastery Exam (Etut Sinavi)" episode controller for Bit4 RLVR.
    States:
      INITIAL -> PASSED_CLEAN | NEEDS_TUTOR
      NEEDS_TUTOR -> FAILED_TUTOR_RETRY | MASTERY_DRILL
      MASTERY_DRILL -> IN_PROGRESS -> PASSED_MASTERY | NEEDS_TUTOR (next round) | FAILED_MAX_ROUNDS
    """

    def __init__(
        self,
        item: dict[str, Any],
        pack_path: str | None = None,
        reward_cfg: TutorRewardConfig | None = None,
        seed: int = 2026,
    ) -> None:
        self.cfg = reward_cfg or TutorRewardConfig()
        self.pack_path = pack_path
        self.seed = seed
        self.family: str = str(item["family"])
        self.tier: int = int(item.get("difficulty_tier", 3))
        self.active_item: dict[str, Any] = item
        self.status: str = "INITIAL"
        self.round: int = 0
        self.raw_reward: float = 0.0
        self.clean_first_try: bool = False
        self.drill_questions: list[dict[str, Any]] = []
        self.drill_results: list[tuple[dict[str, Any], bool, dict[str, Any]]] = []
        self._answered_drill_indices: set[int] = set()
        self.seen_fps: set[int] = {prompt_fingerprint(str(item["prompt"]))}
        self.distill_records: list[DistillRecord] = []

    @property
    def episode_reward(self) -> float:
        if self.clean_first_try:
            return self.cfg.clean_first_try_reward
        return min(self.raw_reward, self.cfg.tutor_episode_ceiling)

    def _evaluate_with_prm(
        self,
        response: str,
        spec: dict[str, Any],
        steps: list[str] | None,
    ) -> tuple[bool, dict[str, Any]]:
        hint = diagnose_and_coach(response, spec, steps)
        return (not hint["needs_coaching"]), hint

    def _build_retry_prompt(self, prompt: str, coach_prompt: str) -> str:
        return (
            f"{prompt}\n\n"
            f"Tutor feedback: {coach_prompt}\n"
            "Fix your derivation and output the corrected final answer."
        )

    def _spawn_drill(self) -> list[dict[str, Any]]:
        drills = generate_drill(
            family=self.family,
            tier=self.tier,
            count=self.cfg.drill_count,
            seed=self.seed + self.round * 1009,
            shard_id=self.round,
            mode="rlvr",
            exclude_fps=sorted(self.seen_fps),
            pack_path=self.pack_path,
        )
        for d in drills:
            self.seen_fps.add(prompt_fingerprint(str(d["prompt"])))
        self.drill_questions = drills
        self.drill_results = []
        self._answered_drill_indices.clear()
        return drills

    def submit_initial(
        self, response: str, steps: list[str] | None = None
    ) -> TurnOutcome:
        if self.status != "INITIAL":
            raise RuntimeError(f"submit_initial invalid in state {self.status}")

        ok, hint = self._evaluate_with_prm(
            response, self.active_item["verifier_spec"], steps
        )
        if ok:
            self.clean_first_try = True
            self.raw_reward = self.cfg.clean_first_try_reward
            self.status = "PASSED_CLEAN"
            self.distill_records.append(
                DistillRecord(
                    prompt=str(self.active_item["prompt"]),
                    response=response,
                    family=self.family,
                    tier=self.tier,
                    source="clean_first_try",
                )
            )
            return TurnOutcome(
                status=self.status,
                step_reward=self.cfg.clean_first_try_reward,
                episode_reward=self.episode_reward,
            )

        self.round = 1
        self.raw_reward += self.cfg.first_try_fail_penalty
        self.status = "NEEDS_TUTOR"
        return TurnOutcome(
            status=self.status,
            step_reward=self.cfg.first_try_fail_penalty,
            episode_reward=self.episode_reward,
            error_kind=hint["error_kind"],
            first_error_step=hint["first_error_step"],
            coach_hint=hint,
            retry_prompt=self._build_retry_prompt(
                str(self.active_item["prompt"]), hint["coach_prompt"]
            ),
        )

    def submit_tutor_retry(
        self, response: str, steps: list[str] | None = None
    ) -> TurnOutcome:
        if self.status != "NEEDS_TUTOR":
            raise RuntimeError(f"submit_tutor_retry invalid in state {self.status}")

        ok, hint = self._evaluate_with_prm(
            response, self.active_item["verifier_spec"], steps
        )
        if not ok:
            self.raw_reward += self.cfg.tutor_fix_fail_penalty
            self.status = "FAILED_TUTOR_RETRY"
            return TurnOutcome(
                status=self.status,
                step_reward=self.cfg.tutor_fix_fail_penalty,
                episode_reward=self.episode_reward,
                error_kind=hint["error_kind"],
                first_error_step=hint["first_error_step"],
                coach_hint=hint,
            )

        fix_rew = (
            self.cfg.tutor_fix_round1_reward
            if self.round <= 1
            else self.cfg.tutor_fix_round2_reward
        )
        self.raw_reward += fix_rew

        # Context Distillation: keep (question, clean Turn-2 solution) and discard Turn-1 fail + hint
        self.distill_records.append(
            DistillRecord(
                prompt=str(self.active_item["prompt"]),
                response=response,
                family=self.family,
                tier=self.tier,
                source="tutor_distilled_turn2",
            )
        )

        drills = self._spawn_drill()
        if not drills:
            self.status = "PASSED_MASTERY"
            return TurnOutcome(
                status=self.status,
                step_reward=fix_rew,
                episode_reward=self.episode_reward,
                drill_questions=[],
            )

        self.status = "MASTERY_DRILL"
        return TurnOutcome(
            status=self.status,
            step_reward=fix_rew,
            episode_reward=self.episode_reward,
            drill_questions=drills,
        )

    def submit_drill_answer(
        self, drill_idx: int, response: str, steps: list[str] | None = None
    ) -> TurnOutcome:
        if self.status != "MASTERY_DRILL":
            raise RuntimeError(f"submit_drill_answer invalid in state {self.status}")
        if drill_idx < 0 or drill_idx >= len(self.drill_questions):
            raise IndexError(f"drill_idx {drill_idx} out of range")
        if drill_idx in self._answered_drill_indices:
            raise ValueError(f"drill_idx {drill_idx} already answered")
        self._answered_drill_indices.add(drill_idx)

        q = self.drill_questions[drill_idx]
        ok, hint = self._evaluate_with_prm(response, q["verifier_spec"], steps)
        actual_k = len(self.drill_questions)
        step_rew = (
            self.cfg.per_drill_pass(actual_k) if ok else self.cfg.per_drill_fail(actual_k)
        )
        self.raw_reward += step_rew
        self.drill_results.append((q, ok, hint))

        if ok:
            self.distill_records.append(
                DistillRecord(
                    prompt=str(q["prompt"]),
                    response=response,
                    family=self.family,
                    tier=self.tier,
                    source="tutor_free_drill",
                )
            )

        if len(self.drill_results) < actual_k:
            return TurnOutcome(
                status="MASTERY_DRILL",
                step_reward=step_rew,
                episode_reward=self.episode_reward,
                error_kind="None" if ok else hint["error_kind"],
                first_error_step=None if ok else hint["first_error_step"],
            )

        failed_pairs = [
            (item, item_hint)
            for item, passed, item_hint in self.drill_results
            if not passed
        ]
        if not failed_pairs:
            self.status = "PASSED_MASTERY"
            return TurnOutcome(
                status=self.status,
                step_reward=step_rew,
                episode_reward=self.episode_reward,
            )

        if self.round < self.cfg.max_remediation_rounds:
            self.round += 1
            first_failed_q, failed_hint = failed_pairs[0]
            self.active_item = first_failed_q
            self.status = "NEEDS_TUTOR"
            return TurnOutcome(
                status=self.status,
                step_reward=step_rew,
                episode_reward=self.episode_reward,
                error_kind=failed_hint["error_kind"],
                first_error_step=failed_hint["first_error_step"],
                coach_hint=failed_hint,
                retry_prompt=self._build_retry_prompt(
                    str(first_failed_q["prompt"]), failed_hint["coach_prompt"]
                ),
            )

        self.status = "FAILED_MAX_ROUNDS"
        return TurnOutcome(
            status=self.status,
            step_reward=step_rew,
            episode_reward=self.episode_reward,
        )


__all__ = [
    "DistillRecord",
    "MasteryExamSession",
    "TurnOutcome",
    "TutorRewardConfig",
]
