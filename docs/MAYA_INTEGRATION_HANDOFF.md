# `lexq` → MAYA / Bit4 Integration Handoff (`WorldEpisode` v1 — Frozen)

**Contract Status:** **Frozen v1 (`schema_version = 1`, `.lxep format_version = 1`)**  
**Ownership Boundary:** `lexq` owns the semantic world, bitemporal/epistemic ground truth, multilingual (EN+TR) surfaces, byte-exact spans, controlled-depth DAG generators, and verifiers. MAYA / Bit4 owns its own learned frontend, primitive discovery, registers, `.mya` format, VM execution, compression codec, and training loop. Zero MAYA opcodes or VM assumptions exist inside `lexq`.

Full schema details live in [WORLD_EPISODE_INTEGRATION_SPEC.md](WORLD_EPISODE_INTEGRATION_SPEC.md).

---

## 1. Fixture Packs & SHA-256 Locks

> **Recommended for Stage 2D v2 / MAYA:** Use **`fixtures/world_episode_stage2d_v2/`** (fixes all 5 oracle-audit findings + all 7 red-team hardening items: `0` missing `SpanTarget::Event` spans across ALL families/siblings incl. `transfer` & `order_before`, 100% full-text sentence coverage by `Event`+`Fact` spans incl. non-event notes & `observer`/`compositional` `step=0` openings, canonical/inflected `SpanTarget::Entity` spans, `audit_world_episode` parity on `masked_view(SURFACES_AND_SPANS)` with zero spans stripped, orthogonal `entity_name_overlap_rate=0.15` axis, `opening_style_diversity`, `multiword_entity_rate=0.45` incl. `Dr. ...` & 1-/3-word objects, `query_paraphrase_diversity` with fixed TR `q_agent_belief` genitive, diversified visibility/evidential/bitemporal/external-report overlays, explicit `bitemporal_note_rate` / `external_report_rate` / `evidential_prefix_rate` saved in `manifest.json["curriculum_spec"]`, and `all_episode_compound_overlap = 0`). Both `fixtures/world_episode_stage2d_v1/` (14 hashes) and `fixtures/world_episode_v1/` (12 hashes) are kept **100% frozen and untouched** for regression compatibility.

### 1.0 Clean Stage 2D v2 Pack (`fixtures/world_episode_stage2d_v2/`)

Verified independently by `scripts/verify_world_episodes_independent.py` (`1,359/1,359` total episodes across all 3 packs + fresh audits re-simulated in pure Python, zero shared Rust logic):

| File | SHA-256 |
|---|---|
| `manifest.json` | `f4eb0b37ffcfa5b71a9fb2e6b4e8d5f8a8b82a1bab466f644138b15597d07d3d` |
| `all_families.jsonl` | `d429085dc91c894f87a58477b2dec395a540c3c8602532367cccdda970574aaa` |
| `all_families.lxep` | `b9e98eb586bee335dd216bd439fea8f03062cd9a5fe903179ec55f4e24a42935` |
| `stage2d_curriculum.jsonl` | `d04eb7467d10a1b17e8bb254fd05c367e64add185fbbe413218cad6f822e2db2` |
| `stage2d_curriculum.lxep` | `6a1f9827c534d42b22928b2c3d532778787fa1c7f2ecc94f35fd77bd02013573` |
| `masked_views/surfaces_only.jsonl` | `75e0c1aff9f16ca3e129695d79b1f9d84690beb5cddb705aa69b9f0dde847c33` |
| `masked_views/surfaces_and_spans.jsonl` | `6e79c15452b785ca5710226c0a03b15b0d9489c1462a4b8806872f234ba16ad4` |
| `masked_views/surfaces_and_outcomes.jsonl` | `446d68c674ddbae3c1ad07a0d50d38a0b4ba2e1747432ea70e8c62fa039171fa` |
| `masked_views/hide_events.jsonl` | `2b3d3ec982d0ffd1232389a3f5ee353b70f2472df1f73a0b2eb048aa5f1f5691` |
| `compound_ood/train.jsonl` | `ba80433eb25a280211051bd86971bab42746b5eefeef7b44a6de2524612e03b7` |
| `compound_ood/train.lxep` | `a292f4de45557f969cf355e423d237cbbff8b40ede63abfe7d730f7a3f92a21e` |
| `compound_ood/eval_ood.jsonl` | `3ec823a12a5d4a651aee78892df59f7f851317e1e74cede6c50c030f832a852b` |
| `compound_ood/eval_ood.lxep` | `510f2065a01067f50eac5a15e8b55aa3fe4a8703b0561e94309e6f7995c1cae4` |
| `compound_ood/split_audit.json` | `06b7bf5619b692f52e2859fb7d184678117f08423bc75847da0e0cf3f06b3a08` |

Stage 2D v2 Compound OOD guarantees: `train = 72 groups` (`133` episodes), `eval_ood = 14 groups` (`30` episodes), `group_overlap = 0`, `compound_overlap = 0`, **`all_episode_compound_overlap = 0`**, `36/36` root atomic tags (`42` total incl. sibling tags) covered in train. `manifest.json["curriculum_spec"]` records the exact `stage2d_curriculum` config (incl. `entity_name_overlap_rate: 0.15`, `bitemporal_note_rate: 0.25`, `external_report_rate: 0.25`, `evidential_prefix_rate: 0.30`).

### 1.1 Frozen Stage 2D v1 Pack (`fixtures/world_episode_stage2d_v1/`)

Kept frozen for regression comparison (14 SHA-256 checksums preserved verbatim):

| File | SHA-256 |
|---|---|
| `manifest.json` | `306332ed8a2e844693d555df28a8259e4edae249822528fc4c9f77907075c8af` |
| `all_families.jsonl` | `f75b9b5e04c1c9c693825900d1955a7477f208051b8f68567f88dcc5d26286fe` |
| `all_families.lxep` | `1cfe07277b72c677dc4813b43bc17104f70462ef47f7503370117e8ae855573b` |
| `stage2d_curriculum.jsonl` | `c329c834502be326bd4cfaebd796355c6cf66aa8fbef5b326868ea1b082f18b3` |
| `stage2d_curriculum.lxep` | `19c789864b5780b3da769c54781b0b94cf145d05429cff48c96328fbf223d70f` |
| `masked_views/surfaces_only.jsonl` | `f21f5598f687af684531dcdefeaf4a071e9a241ddcd5408d3a689e2a313b3a71` |
| `masked_views/surfaces_and_spans.jsonl` | `a09cb91c08106d8549a91ad67e83fa8cfec0ae6da5525d03817115a7c8c077f7` |
| `masked_views/surfaces_and_outcomes.jsonl` | `ecc43f08e47c7a80bcd2edd9626c89d6e01a719bbb40f46b033e706eded82081` |
| `masked_views/hide_events.jsonl` | `cfd601ac13c5d758ee394ffb8d40ea0c3d34e800472cd38427fcc02422a41c5b` |
| `compound_ood/train.jsonl` | `6bb8cae31790c2d9a0be20795739d6e09ca599af6088200c5e4e647dff121548` |
| `compound_ood/train.lxep` | `8cda56b68c93b6a9827e47e6593d653fef1714504c5d2599b7e614aa57222be8` |
| `compound_ood/eval_ood.jsonl` | `4ff9e4d269a8473d209488b2c90101a117217d5486fe3f54e9f46ee7812d62bf` |
| `compound_ood/eval_ood.lxep` | `09eff8437f52712483bc60e4c21a4ee699ff836a41ac450ec4ef18fbeaf7eba4` |
| `compound_ood/split_audit.json` | `ed72642ffb278cad8c383e336848ccffc88a0536060b7edcbda07cd0fd298e95` |

Stage 2D Compound OOD guarantees: `train = 60 groups` (`121` episodes), `eval_ood = 19 groups` (`30` episodes), `group_overlap = 0`, `compound_overlap = 0`, **`all_episode_compound_overlap = 0`**, `32/32` root atomic tags (`37` total incl. sibling tags) covered in train.

### 1.2 Frozen Legacy Fixture Pack (`fixtures/world_episode_v1/`) — Untouched SHA-256 Lock

Verified independently by `scripts/verify_world_episodes_independent.py` (all 12 SHA-256 checksums preserved verbatim):

| File | SHA-256 |
|---|---|
| `manifest.json` | `a4ad5be0f49dc72da7e842e16a807a398cf1e83ec6dbfb99d7dd7ebefee4ea44` |
| `all_families.jsonl` | `804c5958cae5f1ac8feb2f372bffdc19017db7412bf251780cf8a2ca2fba53da` |
| `all_families.lxep` | `118bd66fffbef2d6fe120d0de3e5a15ad7597fab79f6bd0661b6903f4f8a5d50` |
| `masked_views/surfaces_only.jsonl` | `947e2e3cdefbd61bfb176888e31c652f513c1f97a7d3e18de87e316fcd05b13a` |
| `masked_views/surfaces_and_spans.jsonl` | `b09b873ccdc88e8f1c2c718018591982e073a9ef12391ff1e8e8a52e53a22c0a` |
| `masked_views/surfaces_and_outcomes.jsonl` | `c2d8ea260c2ea6cb63653d4b2f2c7146d215117ebcc471a251775b6a9d7127af` |
| `masked_views/hide_events.jsonl` | `87ddf050beef6258c7f95aa3044deeb5f9c358bd0a4828d7f8430c7a905d4537` |
| `compound_ood/train.jsonl` | `90a71c1264a534d0a7ed9da79cea3d2f49997774cde0c1cbf41a64fd08de7d7e` |
| `compound_ood/train.lxep` | `d33a51878e4e32ad2853ebf543c7fd08e981ff94f89c4815aa150a4acac6a437` |
| `compound_ood/eval_ood.jsonl` | `9414c772a91c5bac8efb0cec0117d6f53cd8116a79951804ce6f5496be3fc35d` |
| `compound_ood/eval_ood.lxep` | `04bd5caaee38edc13f578776f09690e9c7d5eee29deffcf5640dda364` |
| `compound_ood/split_audit.json` | `6bc914b65b853fc9a673c1489df0c08e2b5b8ebba4ce26fdf0b9ff1f770c85c5` |

Compound OOD guarantees: `train = 61 groups`, `eval_ood = 13 groups`, `group_overlap = 0`, `compound_overlap = 0`, `22/22` atomic tags covered in train.

---

## 2. Quick-Start Python Integration

> **Critical Wire Contract Note (`visibility["ids"]`):** When parsing `event["visibility"]` for private observation events (`kind == "agents"`), the entity-ID list field is **`"ids"`** (`{"kind": "agents", "ids": [0, 1]}`), **not** `"agents"` or `"entity_ids"`.
>
> ```python
> vis = event["visibility"]
> viewer_ids = vis["ids"] if vis["kind"] == "agents" else ([] if vis["kind"] == "hidden" else None)
> ```

```python
import lexq

# 1. Zero-copy mmap read over .lxep v1 (clean Stage 2D v2 pack)
with lexq.open_episode_shard("fixtures/world_episode_stage2d_v2/stage2d_curriculum.lxep") as shard:
    for i in range(len(shard)):
        idx = shard.index_entry(i)
        with shard.raw_record_view(i) as mv:
            raw_len = len(mv)
        ep = shard[i]  # 1:1 with JSONL (u64 IDs & i128/u128 rationals as decimal strings)

# 2. Failure-driven curriculum generation with orthogonal Stage 2D variance controls
eps, report = lexq.generate_curriculum_episodes({
    "seed": 42,
    "count": 2000,
    "target_depth_min": 2,
    "target_depth_max": 16,
    "distractor_count": 2,
    "mix": {"targeted_ratio": 0.60, "exploration_ratio": 0.20, "replay_ratio": 0.20},
    "view_mask": "full",  # or surfaces_only | surfaces_and_spans | surfaces_and_outcomes | hide_events
    "variance": {
        "syntactic_styles": ["canonical", "passive", "inverted", "object_fronted", "pronoun_coref", "pro_drop"],
        "lexical_verb_diversity": True,
        "emit_paraphrase_sibling": True,
        "epistemic_rate": 0.5,
        "allow_asymmetric_visibility": True,
        "allow_reported_evidentiality": False,
        "counterfactual_rate": 1.0,
        "counterfactual_kinds": ["polarity_flip", "modality_flip", "role_swap"],
        "emit_order_permutation_sibling": True,
        "emit_equifinal_sibling": True,
        "anti_recency_tail_swaps": True,
        "opening_style_diversity": True,
        "multiword_entity_rate": 0.45,
        "entity_name_overlap_rate": 0.15,  # default 0.0 (zero collisions); >0.0 adds realistic head-noun/substring collisions
        "query_paraphrase_diversity": True,
        "bitemporal_note_rate": 0.25,
        "external_report_rate": 0.25,
        "evidential_prefix_rate": 0.30,
    },
    "failure_buckets": [
        {
            "bucket_id": "cond_d8",
            "target_depth": 8,
            "topology": "conditional_gate",
            "fail_rate": 0.60,
            "prev_fail_rate": 0.90,   # positive learning_progress = 0.30 -> targeted arm
            "sample_count": 40,
        },
        {
            "bucket_id": "cond_d4_regressed",
            "target_depth": 4,
            "topology": "conditional_gate",
            "fail_rate": 0.45,
            "prev_fail_rate": 0.10,   # forgetting = 0.35 -> automatic replay arm
            "sample_count": 40,
        },
    ],
})
# Monitor concentration via report["by_bucket_targeted"], report["by_bucket_replay"], report["max_single_bucket_share"]

# 3. Anchored alpha-equivalence & strict Twin Probe scoring
iso = lexq.verify_semantic_state(gold_entities, gold_facts, pred_entities, pred_facts)
twin = lexq.score_twin_probe(orig_ok=True, variants=variant_evals)
```

---

## 3. Recommended Architecture-Neutral Evaluation Ladder

`lexq` makes **no prior assumptions** about model architecture expressivity (Transformers, SSMs, negative-eigenvalue linear RNNs such as Grazzi et al. ICLR 2025, rank-`n_h` Householder models such as DeltaProduct, or MAYA). Run all five axes neutrally:

1. **Invariant / Counterfactual Twin Probe:** `lexq-cli episode-eval` on EN↔TR paraphrases and polarity/modality/precondition flips (`strict_twin_pass` requires every variant to match its *own* gold).
2. **Compound OOD Generalization:** train on `fixtures/world_episode_stage2d_v1/compound_ood/train.lxep`, evaluate zero-shot on `eval_ood.lxep` (100% seen atoms, 0% seen combinations, `all_episode_compound_overlap = 0`).
3. **Permutation / State-Tracking Depth Ladder (`2, 4, 8, 16, 32`):** `lexq-cli episode-depth-bench --topology linear_chain` / `cycle_return` / `fork_join` (non-shortcuttable item swaps where surface text never names the item).
4. **Precondition-Gated Universal-Minimal Depth Ladder (`2, 4, 6, 8, 16, 32`):** `ConditionalGate` (`critical_path_depth == D`, `100%` unique minimal subset under both single-init and universal-transform `2^n` checks on `D = 2, 4, 6`).
5. **Bitemporal & Nested Epistemic Reasoning:** `BitemporalAsOf` (`valid_at`, `recorded_at`), `AgentBelief` (stale & 2nd-order nested beliefs), and strict `SourceSupportedClaim` vs `SyntheticWorldTruth` separation.

---

## 4. Hardening Verification Summary

- `cargo clippy --workspace --all-targets -- -D warnings`: **0 warnings**.
- `cargo check -p lexq-wasm` & `wasm32-unknown-unknown` `wasm-release` build: **0 warnings** (`write_lxep_file` gated behind `#[cfg(not(target_arch = "wasm32"))]`).
- `cargo test --workspace`: **102/102 passed** (incl. adversarial verifier 1,600-case matrix **0.0000 FA / 0.0000 FR**, `masked_view(SURFACES_AND_SPANS)` audit parity with zero spans stripped, 0 missing `SpanTarget::Event` spans across all 6 families & `compound_ood`, 100% sentence & canonical/inflected `SpanTarget::Entity` coverage, `entity_name_overlap_rate` `0.0`/`0.5` bounds, TR `q_agent_belief` genitive checks, `opening_style_diversity` + `step=0` `SpanTarget::Fact` spans, `multiword_entity_rate`, `query_paraphrase_diversity`, explicit `0.0`/`1.0` non-event distractor rates, and calibrated `anti_recency_tail_swaps`).
- `crates/py/tests/test_lexq.py`: **9/9 passed (`ALL_PYTHON_TESTS_OK`)**.
- `scripts/verify_world_episodes_independent.py`: **1,359/1,359 episodes independently verified** + **296 counterfactual surface pairs** (pure Python `stdlib`, zero shared Rust logic; 0 missing Event spans, 100% full-text sentence coverage by `Event`+`Fact` spans on `stage2d_v2` `stage2d_curriculum`, canonical/inflected `Entity` spans present, diversified visibility/evidential/bitemporal/external-report overlays, `masked_view(SURFACES_AND_SPANS)` audit parity, `stage2d_v2_ood_all_ep_overlap = 0`, 12/12 `v1` + 14/14 `stage2d_v1` frozen SHA-256 preserved).
- **Thread-Count Invariance (`RAYON_NUM_THREADS=1` vs `8`, 200 episodes, seed `2026`):**
  - `.jsonl` SHA-256: `6f78d1ddf079125449868059d82642076f8bf9fcadcf9a9e7684e7dc99cdb968`
  - `.lxep` SHA-256: `60f265650ee7bc3a2cdb62da058eb20a89cb92e6b109359fbddf33fd29df9e24`
- **Release Throughput Snapshot:**
  - `CompositionalWorld` 1M: `84,817 eps/s`, `726,403` unique minimal dep graphs (`71.25%` marginal novelty at 1M).
  - `ConditionalGate` (`distractors=2`): `116K–149K eps/s` (`D=2..6`), `110K eps/s` (`D=8`), `82K eps/s` (`D=16`), `39K eps/s` (`D=32`).
  - `audit` / `iso_verify` latency: ~`2.5–10 µs` p50 across `D=2..16`.
