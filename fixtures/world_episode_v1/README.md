# `WorldEpisode` v1 Fixture Pack

Compact, deterministic, audited reference pack for integrating learned semantic frontends (e.g., MAYA Compiler / Bit4) without imposing any downstream representation or opcode contract.

## Contents

- `all_families.jsonl` / `all_families.lxep` — 48 audited episodes across all 6 families (EN+TR surfaces, entity/event/role/coreference UTF-8 byte spans, frame axioms, bitemporal updates/corrections/retractions, nested observer beliefs, exact CSP IG/EIG + UNSAT core, polysemy pairs, source-backed claims).
- `masked_views/` — First 12 episodes exported under 4 supervision masks:
  - `surfaces_only.jsonl`
  - `surfaces_and_spans.jsonl`
  - `surfaces_and_outcomes.jsonl`
  - `hide_events.jsonl`
- `compound_ood/` — True MCD-style compositional OOD split:
  - `train.jsonl` / `train.lxep`
  - `eval_ood.jsonl` / `eval_ood.lxep`
  - `split_audit.json` (verifies `group_overlap == 0`, `compound_overlap == 0`, and `atomic_tags_covered_in_train == atomic_tags_in_eval`).
- `manifest.json` — Pack metadata and counts.

Regenerate with:

```bash
lexq-cli episode-fixture-pack --out-dir ./fixtures/world_episode_v1 --seed 2026
```

See [WORLD_EPISODE_INTEGRATION_SPEC.md](../../docs/WORLD_EPISODE_INTEGRATION_SPEC.md) for the complete contract.
