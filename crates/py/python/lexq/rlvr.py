from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from . import compute_grpo_reward, mine_hard_examples


@dataclass
class RolloutItem:
    family: str
    domain: str
    error_kind: str = "None"
    response: str = ""
    verifier_spec: dict[str, Any] | None = None
    steps: list[str] | None = None


class RLVRCurriculumLoop:
    def __init__(
        self,
        pack_path: str | None = None,
        seed: int = 9001,
        batch_size: int = 256,
        lang: str = "en",
    ) -> None:
        self.pack_path = pack_path
        self.seed = seed
        self.batch_size = batch_size
        self.lang = lang
        self.failed_rules: Counter[str] = Counter()
        self.failed_domains: Counter[str] = Counter()

    def record_outcomes(self, items: list[RolloutItem]) -> None:
        for item in items:
            if item.verifier_spec is not None:
                rew = compute_grpo_reward(
                    item.response, item.verifier_spec, item.steps, lang=self.lang
                )
                failed = not rew["outcome_ok"] or not rew["format_ok"]
            else:
                failed = item.error_kind != "None"

            if failed:
                self.failed_rules[item.family] += 1
                self.failed_domains[item.domain] += 1

        # Bounded window decay so stale early errors do not overwhelm recent curriculum shifts.
        if any(v > 512 for v in self.failed_rules.values()):
            self.failed_rules = Counter(
                {k: max(1, v // 2) for k, v in self.failed_rules.items() if v > 1}
            )
            self.failed_domains = Counter(
                {k: max(1, v // 2) for k, v in self.failed_domains.items() if v > 1}
            )

    def sample_hard_batch(self, shard_id: int = 0) -> list[dict[str, Any]]:
        return mine_hard_examples(
            failed_rules=dict(self.failed_rules),
            failed_domains=dict(self.failed_domains),
            count=self.batch_size,
            seed=self.seed,
            shard_id=shard_id,
            pack_path=self.pack_path,
            lang=self.lang,
        )
