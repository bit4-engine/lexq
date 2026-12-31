# `WorldEpisode` v1 — Architecture-Agnostic Integration Spec

**Status:** Stable Contract (`schema_version = 1`)  
**Scope:** Independent semantic universe, grounding spans, state transitions, epistemic/bitemporal records, exact/bounded information-gain traces, and verification APIs for learned frontends (e.g., MAYA Compiler, Bit4 semantic parsers, or any other cognitive architecture).

> **Boundary Invariant:** `lexq` owns the *world*, its ground-truth transitions, its multilingual surface realizations, and its verifiers. Downstream consumers own their own internal representations, compression codecs, primitive operators, registers, VM execution, and training objectives. `lexq` imposes **zero** opcode, register, `.mya`, or VM schema requirements.

---

## 1. Envelope & Formats

### 1.1 JSONL Reference Format (Debug, Audit, Small Fixtures)
One UTF-8 JSON object per line. To prevent IEEE-754 precision loss across Python/JS/Rust:
- All `u64` identifiers (`episode_id`, `episode_group_id`, `target_episode_id`, `world_count_before/after`, `candidate_values`) are encoded as **decimal strings**.
- All `SemanticValue::Rational` values (`num: i128`, `den: u128`) are encoded as **decimal strings**.

### 1.2 `.lxep` Zero-Copy Binary Shard Format (Training & Large-Scale Reads)
Little-endian layout, validated by `xxh3_64` payload checksum:

| Offset | Size | Field |
|---:|---:|---|
| `0..64` | 64 B | Header: `magic="LXEP"`, `format_version=1`, `schema_version=1`, `flags=0`, `endian_bom=0x01020304`, `episode_count`, `index_offset=64`, `payload_offset`, `payload_len`, `payload_xxh3_64`, `reserved` |
| `64..payload_offset` | `N × 40` B | Fixed-size index entries: `episode_id (u64)`, `episode_group_id (u64)`, `compound_sig (u64)`, `record_offset (u64)`, `record_len (u32)`, `surface_count (u16)`, `entity_count (u16)` |
| `payload_offset..EOF` | variable | Concatenated little-endian binary `WorldEpisode` records |

### 1.3 Zero-Copy Python Consumer
```python
import lexq

with lexq.open_episode_shard("fixtures/world_episode_v1/all_families.lxep") as shard:
    for i in range(len(shard)):
        idx = shard.index_entry(i)          # zero-copy struct.unpack_from on mmap
        with shard.raw_record_view(i) as mv:
            assert len(mv) == idx["record_len"]
        ep = shard[i]                       # decoded dict matching JSONL 1:1
```

---

## 2. Semantic Signals Exposed (All Optional / Independently Maskable)

| Field | Purpose | Key Guarantees |
|---|---|---|
| `entities[]` | Entity pool with `AnchorMode` | `anchored` entities MUST preserve identity during verification; `anonymous` entities match up to bijection |
| `facts[]` | Grounded & claimed facts | Orthogonally factored `polarity`, `modality`, `tense`, `evidentiality`, `epistemic`, `source_reliability` |
| `events[]` | Ordered events & frame axioms | `commits_world_state == true` **iff** `Positive && Actual && SyntheticWorldTruth`; includes `unchanged_entity_ids` |
| `bitemporal` | Two independent time axes | Half-open `[valid_from, valid_until)` + `[recorded_from, recorded_until)` + `supersedes_fact_id` + `revision_kind` |
| `observations[]` / `beliefs[]` | Observer / DEL layer | Visibility (`Global`/`Agents`/`Hidden`), observation (`Direct`/`Communicated`/`Inferred`), and nested belief (`about_holder_entity_id`, `about_belief_id`) are independent |
| `info_trace[]` | World-space narrowing & EIG | Explicit `CountPrecision` (`exact` \| `lower_bound` \| `estimated`); world & target-variable entropy/IG; `optimal_next_queries` with `query_cost` and `eig_per_cost`; minimal `unsat_core_steps` on contradictions |
| `surfaces[]` | Parallel EN + TR realizations | Exact UTF-8 `is_char_boundary`-verified byte spans: `Entity`, `Event` boundaries, `Role { event_id, role }`, `Fact`, `SourceEvidence`, and `MentionKind::Pronoun` coreference |
| `queries[]` | Evaluation targets | `FinalState`, `BitemporalAsOf`, `AgentBelief`, `EpistemicStatus`, `MissingInfoBestQuery`, `Ordering`, `ExactFact` |
| `contrasts[]` | Sibling links | Links paraphrases, cross-lingual pairs, role swaps, polarity/modality flips, span mutations, and polysemy contrasts sharing `episode_group_id` |
| `descriptive_hints` | Non-binding metadata | Explicitly informational; never prescribes representation or execution |
| `domain_ext` | Producer extension slot | Opaque `JsonVal` for sibling producers (`qedx`, `codeq`, `toolq`, `sysq`) |

---

## 3. Orthogonal Epistemic Separation & `visibility` Wire Contract

### 3.1 `EventRec.visibility` Exact JSON Wire Contract
Every `events[]` record encodes `visibility` as one of three exact tagged objects:

```json
{"kind": "global"}
{"kind": "hidden"}
{"kind": "agents", "ids": [0, 1]}
```

> [!IMPORTANT]
> When `visibility.kind == "agents"`, the observer entity-ID array key is **`"ids"`** (array of `u32` IDs referencing `entities[].id`) — **never** `"agents"` or `"entity_ids"`.
>
> ```python
> vis = event.get("visibility", {"kind": "global"})
> if vis["kind"] == "agents":
>     viewer_ids = list(vis["ids"])  # exact contract key: "ids"
> elif vis["kind"] == "hidden":
>     viewer_ids = []
> else:
>     viewer_ids = None  # globally visible
> ```

### 3.2 Orthogonal Epistemic Separation

`EpistemicStatus` strictly separates:
- `synthetic_world_truth`: closed-world ground truth authored by a simulator/CSP engine.
- `source_supported_claim`: claim supported by a cited document/Wikipedia span (**never** conflated with absolute truth).
- `agent_belief`: an actor's subjective/observed belief (possibly stale or nested).
- `conflicting_claims`: incompatible claims across distinct sources.
- `unknown`: missing or undetermined status.

`Polarity` (`positive` / `negative`), `Modality` (`actual` / `hypothetical` / `planned` / `possible` / `obligatory` / `counterfactual`), `Tense`, `Evidentiality`, and `SourceReliability` are independent axes and never collapse into a single label.

---

## 4. Maskable Supervision Views (`EpisodeViewMask`)

| Preset | Surfaces | Spans | Entities | Facts | Events | Queries/Answers | Use Case |
|---|:-:|:-:|:-:|:-:|:-:|:-:|---|
| `surfaces_only` | ✓ | — | — | — | — | — | Self-supervised frontend discovery |
| `surfaces_and_spans` | ✓ | ✓ | ✓ | — | — | — | Mention / event-boundary / coref grounding |
| `surfaces_and_outcomes` | ✓ | — | — | — | — | ✓ | Outcome-only RLVR / latent induction |
| `hide_events` | ✓ | — | ✓ | ✓ | — | ✓ | State-transition discovery without explicit event labels |
| `full` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | Supervised upper-bound & diagnostic audits |

---

## 5. Leakage-Free Splits & True Compound OOD

1. **Group isolation (`episode_group_id`):** Every paraphrase, EN↔TR translation, counterfactual sibling, and bitemporal revision of a root episode shares one non-zero `episode_group_id`. Splits always route entire groups together.
2. **Compound OOD (`generate_compound_ood_split` / `fixtures/world_episode_v1/compound_ood/`):**
   - `group_overlap == 0`
   - `compound_overlap == 0` (no root `compound_signature` appears in both train and eval)
   - `atomic_tags_covered_in_train == atomic_tags_in_eval` (100% of atomic tags in `eval_ood` were seen in `train`, only their combinations are novel).

---

## 6. Verification & Twin Probe Contract

- **Integrity:** `lexq_verify::audit_world_episode` / `lexq-cli episode-audit` / `lexq.audit_episode`.
- **Semantic Equivalence:** `lexq_verify::verify_episode_state_isomorphic` (belief-aware anchored alpha-equivalence). Rejects anchored swaps (`Ahmet ↔ Mehmet`), role corruptions, bitemporal mismatches, belief holder/nesting swaps, polarity/modality flips, and epistemic conflation while accepting anonymous entity renumbering and ordering permutations.
- **Strict Twin Probe:** `lexq_verify::score_twin_probe` requires the original episode, every paraphrase/cross-lingual variant, **and** every counterfactual variant to match **its own** ground-truth gold. Merely changing away from the original answer never passes.

---

## 7. Reasoning Depth, Work, Parallelism & Minimality Terminology

To prevent conflating critical-path length with total event count, `lexq` separates four orthogonal metrics (`MinimalityAuditReport` & `PerQueryReasoningMetrics`):

| Metric | Meaning | Example (`ConditionalGate`, `D = 6`) |
|---|---|---:|
| `generation_depth` | Requested critical-path depth passed to the DAG-first generator | `6` |
| `critical_path_depth` | Longest directed causal hop chain in `minimal_slice_for_query(0)` (`max(d_a, d_b) + 1`) | `6` |
| `parallel_width` | Maximum number of minimal events sharing the same DAG depth layer | `2` |
| `total_work` | Total minimal event count in the backward-closure slice (`d_a + d_b + 1`) | `8` |
| `single_init_min_subset_size` | Minimum cardinality subset of the **episode's existing events** reproducing the concrete initial state's outcome | `8` |
| `universal_transform_min_subset_size` | Minimum cardinality subset of the **episode's existing events** reproducing the outcome across **all valid initial states** | `8` |

> **Scope Caveat:** Exhaustive `2^n` minimality (`single_init_*` and `universal_transform_*`, run whenever `event_steps <= 10`) searches strictly over **subsets of the episode's existing event sequence**, not over arbitrary external programs. On permutation-group topologies (`LinearChain`, `ForkJoin` with `S_n` swaps), shorter equivalent subsets can exist even when 1-step leave-one-out intervention necessity is 100%. On precondition-gated `ConditionalGate` topologies, both single-init and universal-transform exhaustive minimality are uniquely 100% (`1.00` subset).

`lexq` also exposes:
- `solution_strategy_hash`: coarse unordered solver-operator set signature.
- `ordered_strategy_hash`: RLE operator order + dependency edges (`state_chain` / `branch_join` / `epistemic_fork`) + in/out-degree histograms + parallel width + connected components + non-consecutive entity revisit indicator.
- `derivation_path_count`: memoized causal path multiplicity (capped at `64`).

---

## 8. DAG-First Topologies & Parametric Curriculum API

`lexq-gen::curriculum` provides six architecture-neutral DAG-first topologies under `domain_id = "lexq.world.dag_controlled"`:
- `linear_chain`, `fork_join`, `branching_tree`, `cycle_return`, `nested_epistemic`, and `conditional_gate`.

The Parametric Curriculum API (`lexq-cli episode-curriculum` / `lexq.generate_curriculum_episodes(spec)`) mixes three configurable arms (`targeted_ratio`, `exploration_ratio`, `replay_ratio`):
- **Separated signals (no `abs(prev - curr)` conflation):**
  - `learning_progress = max(0, prev_fail_rate - fail_rate)` drives the **targeted** arm.
  - `forgetting_rate = max(0, fail_rate - prev_fail_rate)` automatically feeds the **replay** arm (`replay_from_forgetting_episodes`).
  - Per-arm telemetry (`by_bucket_targeted`, `by_bucket_replay`, `max_single_bucket_share`) lets callers monitor bucket concentration directly.
- **Hard eval-set isolation:** ALWAYS enforces `PackSplit::Train` split routing across **every** episode in a group (root + counterfactual sibling) AND rejects explicit `excluded_eval_group_ids` / `excluded_eval_compound_sigs`.
- **Sanitization:** Non-finite (`NaN` / `±Inf`) or negative ratios/rates are safely sanitized without panicking.

### 8.1 Orthogonal Stage 2D `variance` Controls
Syntactic/lexical surface variance, epistemic/visibility complexity, and counterfactual twin generation are independently configurable via `spec.variance` (all optional; defaults preserve legacy behavior):

```json
{
  "variance": {
    "syntactic_styles": ["canonical", "passive", "inverted", "object_fronted", "pronoun_coref", "pro_drop"],
    "lexical_verb_diversity": true,
    "pronoun_coref_rate": 0.2,
    "emit_paraphrase_sibling": true,
    "epistemic_rate": 0.5,
    "allow_asymmetric_visibility": true,
    "allow_reported_evidentiality": true,
    "allow_bitemporal_overlay": false,
    "allow_source_claim_overlay": false,
    "counterfactual_rate": 1.0,
    "counterfactual_kinds": ["polarity_flip", "modality_flip", "role_swap"],
    "emit_order_permutation_sibling": true,
    "emit_equifinal_sibling": true,
    "anti_recency_tail_swaps": true,
    "opening_style_diversity": true,
    "multiword_entity_rate": 0.45,
    "entity_name_overlap_rate": 0.15,
    "query_paraphrase_diversity": true,
    "bitemporal_note_rate": 0.25,
    "external_report_rate": 0.25,
    "evidential_prefix_rate": 0.30
  }
}
```

- **Decoupled RNG streams:** Syntactic, epistemic, counterfactual, and minimal-pair axes draw from independent child RNGs, so changing one axis never perturbs the others for the same seed.
- **Counterfactual semantic & surface guarantee:** Every non-meaning-preserving counterfactual sibling (`preserves_meaning == false`) is guaranteed to change the simulated primary outcome AND have strictly distinct EN **and** TR surface text from its root (explicit negation for `polarity_flip`, planned/hypothetical phrasing for `modality_flip`, outcome-changing endpoint mutation with synchronized `visibility.ids` / `nested_for` for `role_swap`, and in-range order-swap or threshold bump — never magic `99` — for `conditional_gate`). `cond_join` events emit explicit `req_a`, `req_b`, and `target_level` roles for blind independent re-simulation.
- **Minimal-pair siblings (`.lxep` v1 compatible via `ContrastKind::SpanMutation`):**
  - `emit_order_permutation_sibling`: swaps two adjacent events (supported across all 6 topologies including `depth == 2`) with content-keyed verb lexemes so the EN and TR token multisets (BoW) are **100% identical** while the primary outcome strictly differs (`changed_axes: ["event_order", "bow_invariant"]`).
  - `emit_equifinal_sibling`: generates an alternate causal trajectory across all 6 topologies ending at the **exact same `q_primary` answer** while differing at an intermediate step; attaches `q_mid_state` (`QueryKind::BitemporalAsOf`) uniformly to **every** sibling in the group (`changed_axes: ["causal_trajectory", "equifinal_same_answer"]`) to prevent query-count leakage.
  - `anti_recency_tail_swaps`: appends a calibrated `(0: 50%, 1: 25%, 2: 25%)` count of non-interfering swaps between two active agents not holding the primary object in world truth, keeping `P(final carrier in last swap) ≈ 0.50` so neither positive recency (`pick_last`) nor inverse recency (`elim_last`) yields a shortcut. For `NestedEpistemic`, globally visible tail swaps also update `obs_belief_holder` via an `EpistemicStatus::AgentBelief` fact (never `SyntheticWorldTruth`).
  - **Stage 2D v2 surface, entity, query & distractor parity controls (all optional with backward-compatible defaults):**
    - `opening_style_diversity`: rotates `step=0` initial `owner` and `gate_level` sentences across 6 agent-fronted & object-fronted/passive EN+TR styles, each emitting an explicit verbatim **`SpanTarget::Fact(fid)`** byte span (eliminates `". "` splitting on `"Dr. Selin"`).
    - `multiword_entity_rate`: per-entity probability (decoupled RNG stream) of titled 2-word actors (`Dr. Selin`, `Captain Burak` / `Kaptan Burak`, etc.) plus 1-word and 3-word objects with clean `tr_morph` case endings.
    - `entity_name_overlap_rate`: independent per-secondary-object probability (default `0.0`) of intentionally reusing an earlier object's head noun/substring (e.g., `"wooden compass"` + `"carved wooden compass"`) for realistic disambiguation stress-testing; `0.0` guarantees zero substring or head-noun overlap within an episode.
    - Full-text span coverage: every opening sentence, dynamic event sentence, **and** non-event note (`bitemporal_note`, `external_report`) emits verbatim `SpanTarget::Fact` / `Event` / `SourceEvidence` spans **plus** canonical/inflected `SpanTarget::Entity` spans. `audit_world_episode` validates masked `SURFACES_AND_SPANS` views without stripping span supervision.
    - Diversified overlays: asymmetric visibility clauses, evidential prefixes, bitemporal corrections/retractions, and external reports each rotate across 3–4 EN/TR templates keyed by `lexical_verbs` & content/verb seed (preserving `order_perm` BoW identity).
    - `query_paraphrase_diversity`: rotates `final_state`, `agent_belief`, `bitemporal_as_of` (preserving exact numeric step tokens), and `epistemic_status` questions across 4–6 EN/TR paraphrases (`para_opts` keeps root `query_seed` so `surface_syntax` paraphrase siblings remain strictly orthogonal).
    - `bitemporal_note_rate`, `external_report_rate`, `evidential_prefix_rate`: explicit `Option<f64>` probabilities replacing implicit exploration/overlay rates whenever specified (passing `0.0` strictly suppresses all non-event notes/prefixes even under `exploration_ratio=1.0`).
- **Natural Turkish & bilingual completeness:** All Turkish case suffixes use `lexq_core::tr_morph` (vowel harmony, consonant assimilation/softening, loanword exceptions, and possessive buffer `-n-`), including authentic subject `pro_drop`, passive hypothetical verbs, and natural singular-comitative verbs. All pronoun/event/role spans are strictly sentence-scoped with Unicode alphabetic word boundaries. All generated families and auxiliary queries (`q_agent_belief`, `q_bitemporal`, `q_source_epistemic`, `q_mid_state`) populate both EN and TR surfaces/questions.
- **Telemetry:** `CurriculumBatchReport` exposes `by_syntactic_style`, `counterfactual_siblings`, `paraphrase_siblings`, `order_permutation_siblings`, `equifinal_siblings`, and `private_visibility_events`.

---

## 9. CLI & Verification Quick Reference

```bash
lexq-cli episode-gen --out-dir ./out --count 60 --format both --seed 2026
lexq-cli episode-audit ./out/episodes_shard_0000.lxep
lexq-cli episode-eval ./out/episodes_shard_0000.lxep ./preds.jsonl
lexq-cli episode-bench --count 100000 --shards 1 --out-dir /tmp/ep_b --adversarial --novelty-curve
lexq-cli episode-depth-bench --topology conditional_gate --depths 2,4,6,8,16,32 --per-depth 500 --distractors 2 --verify-minimality
lexq-cli episode-curriculum --count 2000 --spec-json '{"seed":42,"count":2000}' --out-dir /tmp/curr
lexq-cli episode-fixture-pack --out-dir ./fixtures/world_episode_v1 --seed 2026
lexq-cli episode-fixture-pack --stage2d --out-dir ./fixtures/world_episode_stage2d_v1 --seed 2027
lexq-cli episode-fixture-pack --stage2d-v2 --out-dir ./fixtures/world_episode_stage2d_v2 --seed 2028
python3 scripts/verify_world_episodes_independent.py
```
