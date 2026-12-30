# `WorldEpisode` Stage 2D Fixture Pack (`world_episode_stage2d_v1`)

Clean, versioned, audited reference pack for Stage 2D integration with learned semantic frontends (e.g., MAYA Compiler / Bit4) while keeping the legacy frozen pack (`fixtures/world_episode_v1/`) 100% untouched for backward compatibility.

## Guarantees

- **Zero sibling signature leakage:** `group_overlap == 0`, `compound_overlap == 0`, and `all_episode_compound_overlap == 0` (verified across **every** episode — roots and siblings — in `compound_ood/{train,eval_ood}`), with `100%` atomic tag coverage (`32/32`).
- **Balanced `anti_recency_tail_swaps`:** Calibrated `(0: 50%, 1: 25%, 2: 25%)` non-carrier tail-swap schedule eliminates both positive recency (`pick_last`) and inverse recency (`elim_last`) shortcuts.
- **Orthogonal Stage 2D variance:** All 6 syntactic styles (`canonical`, `passive`, `inverted`, `object_fronted`, `pronoun_coref`, `pro_drop`), lexical verb diversity, epistemic overlays (`visibility.ids`), dynamic observer belief tracking across post-private global swaps, counterfactual twins, BoW-invariant `order_permutation` pairs, and 6-topology `equifinal` pairs.
- **Natural bilingual surfaces:** Parallel EN/TR realizations with `lexq_core::tr_morph` case suffixes and bilingual auxiliary queries.

## Contents

- `all_families.jsonl` / `all_families.lxep` — 48 audited episodes across all 6 families.
- `stage2d_curriculum.jsonl` / `stage2d_curriculum.lxep` — 120 audited Stage 2D curriculum episodes spanning all 6 topologies, all 6 syntactic styles, `order_perm`, `equifinal`, counterfactuals, `visibility.ids`, and calibrated `anti_recency_tail_swaps`.
- `masked_views/` — First 12 episodes from `all_families` under 4 supervision masks (`surfaces_only`, `surfaces_and_spans`, `surfaces_and_outcomes`, `hide_events`).
- `compound_ood/` — True MCD-style compositional OOD split (`train.{jsonl,lxep}`, `eval_ood.{jsonl,lxep}`, `split_audit.json`).
- `manifest.json` — Pack metadata, version, and counts.

Regenerate with:

```bash
lexq-cli episode-fixture-pack --stage2d --out-dir ./fixtures/world_episode_stage2d_v1 --seed 2027
```

See [WORLD_EPISODE_INTEGRATION_SPEC.md](../../docs/WORLD_EPISODE_INTEGRATION_SPEC.md) and [MAYA_INTEGRATION_HANDOFF.md](../../docs/MAYA_INTEGRATION_HANDOFF.md).
