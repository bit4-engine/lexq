# `lexq` → MAYA / Bit4 Integration Handoff (`WorldEpisode` v1 — Frozen)

**Contract Status:** **Frozen v1 (`schema_version = 1`, `.lxep format_version = 1`)**  
**Ownership Boundary:** `lexq` owns the semantic world, bitemporal/epistemic ground truth, multilingual (EN+TR) surfaces, byte-exact spans, controlled-depth DAG generators, and verifiers. MAYA / Bit4 owns its own learned frontend, primitive discovery, registers, `.mya` format, VM execution, compression codec, and training loop. Zero MAYA opcodes or VM assumptions exist inside `lexq`.

Full schema details live in [WORLD_EPISODE_INTEGRATION_SPEC.md](WORLD_EPISODE_INTEGRATION_SPEC.md).

---

## 1. Fixture Packs & SHA-256 Locks

> **Recommended for Stage 2D / MAYA:** Use **`fixtures/world_episode_stage2d_v1/`** (`all_episode_compound_overlap = 0` across every root + sibling, calibrated `anti_recency_tail_swaps`, dynamic `obs_belief_holder` tracking across post-private swaps, all 6 syntactic styles, `order_perm` + `equifinal`). `fixtures/world_episode_v1/` is kept frozen and untouched for legacy v1 backward compatibility (its older `compound_ood` split predates sibling tag inheritance and retains 5 legacy sibling compound-signature overlaps).

### 1.1 Clean Stage 2D Pack (`fixtures/world_episode_stage2d_v1/`)

Verified independently by `scripts/verify_world_episodes_independent.py` (`988/988` total episodes across both packs + fresh audits re-simulated in pure Python, zero shared Rust logic):

| File | SHA-256 |
|---|---|
| `manifest.json` | `306332ed8a2e844693d555df28a8259e4edae249822528fc4c9f77907075c8af` |
| `all_families.jsonl` | `432fcd08872768b296122545de828cde32d2fa8453673e80fa665a4868e1b078` |
| `all_families.lxep` | `f9a3869085c3f9e76ef7f11b0fa1506288b7b7a68745567d5cc5c377b09aefe8` |
| `stage2d_curriculum.jsonl` | `83872df99ffbe080a812cb7a911650289400aa04249210c581b464557a59244f` |
| `stage2d_curriculum.lxep` | `23d7a663ff53bc788c555ad7a2397f1dc2177d4532e0015934b9951f635ce2a8` |
| `masked_views/surfaces_only.jsonl` | `3dba002b78a3fdf670e96cc25b973d2f8707a94117ddaa6e16c78b435030dcba` |
| `masked_views/surfaces_and_spans.jsonl` | `6ac81fe57882a1446d2336f044e7b57a5800b2de467d78c5e89be7be16a38736` |
| `masked_views/surfaces_and_outcomes.jsonl` | `726eb944eaa9d7a11d659001bb2230de14a0d31a37e6fb2efcf5b007334d5a8b` |
| `masked_views/hide_events.jsonl` | `46c8cace2674642eb5fd28d223b03f3458eb72432f53ae3e35e37c638ad63dae` |
| `compound_ood/train.jsonl` | `4adab1eedb4cc7b976dfadf3845d0295b769bde45a3f33a6c013e3d8c97716ab` |
| `compound_ood/train.lxep` | `5922fb7ee392badf300959b69c5e5bcde41822f01d3048ccd6cc94ba6525a3da` |
| `compound_ood/eval_ood.jsonl` | `f52677e6ea02569803a2ecb4bbfcb82efe4d0f68a8e9a172cc6a92637a608010` |
| `compound_ood/eval_ood.lxep` | `c2b73082bb1eb81d7069e9f6ff7c0993b30682d3e3a8f11980da0e74926ab462` |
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

# 1. Zero-copy mmap read over .lxep v1
with lexq.open_episode_shard("fixtures/world_episode_v1/all_families.lxep") as shard:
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
2. **Compound OOD Generalization:** train on `fixtures/world_episode_v1/compound_ood/train.lxep`, evaluate zero-shot on `eval_ood.lxep` (100% seen atoms, 0% seen combinations).
3. **Permutation / State-Tracking Depth Ladder (`2, 4, 8, 16, 32`):** `lexq-cli episode-depth-bench --topology linear_chain` / `cycle_return` / `fork_join` (non-shortcuttable item swaps where surface text never names the item).
4. **Precondition-Gated Universal-Minimal Depth Ladder (`2, 4, 6, 8, 16, 32`):** `ConditionalGate` (`critical_path_depth == D`, `100%` unique minimal subset under both single-init and universal-transform `2^n` checks on `D = 2, 4, 6`).
5. **Bitemporal & Nested Epistemic Reasoning:** `BitemporalAsOf` (`valid_at`, `recorded_at`), `AgentBelief` (stale & 2nd-order nested beliefs), and strict `SourceSupportedClaim` vs `SyntheticWorldTruth` separation.

---

## 4. Hardening Verification Summary

- `cargo clippy --workspace --all-targets -- -D warnings`: **0 warnings**.
- `cargo check -p lexq-wasm`: **0 warnings**.
- `cargo test --workspace`: **91/91 passed** (incl. adversarial verifier 1,600-case matrix **0.0000 FA / 0.0000 FR**, NaN/Inf/boundary/determinism hardening, and exact `ConditionalGate` universal minimality).
- `crates/py/tests/test_lexq.py`: **9/9 passed (`ALL_PYTHON_TESTS_OK`)**.
- `scripts/verify_world_episodes_independent.py`: **519/519 episodes independently verified** (pure Python `stdlib`, zero shared Rust logic).
- **Thread-Count Invariance (`RAYON_NUM_THREADS=1` vs `8`, 200 episodes, seed `2026`):**
  - `.jsonl` SHA-256: `0b4189c3898e737e36beb566b048ba55d6b7bf1b9635ba5d3db1f8d67220cf6d`
  - `.lxep` SHA-256: `c7137b7c05088b6c9b2119088747019150d10d720ffbf4b325d010e4e2049e43`
- **Release Throughput Snapshot:**
  - `CompositionalWorld` 1M: `84,817 eps/s`, `726,403` unique minimal dep graphs (`71.25%` marginal novelty at 1M).
  - `ConditionalGate` (`distractors=2`): `116K–149K eps/s` (`D=2..6`), `110K eps/s` (`D=8`), `82K eps/s` (`D=16`), `39K eps/s` (`D=32`).
  - `audit` / `iso_verify` latency: ~`2.5–10 µs` p50 across `D=2..16`.
