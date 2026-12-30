# lexq

**Deterministic Zero-LLM Synthetic Reasoning Data Factory, Microsecond RLVR/PRM Verifier, and Diagnostic Tutor** compiled to native Rust, Python C-ABI, and Client-Side WebAssembly.

- **Interactive Technical Report & Live WASM Workbench:** https://bit4-engine.github.io/lexq/
- **Interactive WASM Studio (Mastery Exam Simulator · 18-Family Explorer · Adversarial Audit):** https://bit4-engine.github.io/lexq/studio/

---

## Why `lexq`?

Compact edge models (such as 1.58-bit, 0-KV DeltaNet **Bit4** architectures) fail under bloated multi-thousand-token `<think>` monologues and get corrupted by off-pillar PRM reward hacking. `lexq` replaces LLM-as-a-judge pipelines with:

1. **Backwards `O(1)` Synthetic Data Factory (`lexq-gen`):** Compiles Wikidata, English Wikipedia Leads, WordNet 3.1, Kaikki, and ConceptNet into a single zero-copy `xxh3_64`-checksummed CSR binary pack (`lexq-ingest`), generating snapshot-verified reasoning traces across **4 Pillars × 18 Families** and **18 distinct domain skins**, with full Markovian `0-KV` entity-state checkpoints, multi-schema JSON, multi-format RAG/KV outputs, progressive **P-Stage 0–4** synthetic pretraining (`stage0`..`stage4`) with companion `.verify.jsonl[.zst]` manifests, and deterministic `--split train|eval` holdout isolation.
2. **Default-Deny Anti-Reward-Hacking Verifier & 3-Axis PRM (`lexq-verify`):** Validates responses across **11 `VerifierSpec` variants** in microseconds, rejects `<think>`, JSON-escaped `\u003cthink\u003e`, `\boxed{}`, negation traps (`not Paris`), whole-passage copies, non-Latin scripts, and dense non-EN prose — capping wrong-outcome PRM credit at `<= 0.02` — while cleanly supporting **Latin-1 + Latin Extended-A** proper nouns (`München`, `François`, `København`, `Łódź`, `Dvořák`, `Erdoğan`) and **SI symbols** (`µ μ Ω Ω ° ± ² ³`).
3. **Diagnostic Tutor & Mastery Exam (`coach` / `lexq.tutor.MasteryExamSession`):** Diagnoses concrete constraint/schema/format failures (`<= 30` words, `answer_leaked == false`), checks transfer on `K=6` unseen tutor-free drills (`pass = min(0.05, 0.35/K)`, symmetric fail `-2 × pass`), and gates offline NLL distillation (`distill_records`, Turn-1 fails/hints stripped) strictly on `PASSED_MASTERY` (or clean 1st-try `PASSED_CLEAN`).

---

## Architecture (7-Crate Rust Workspace)

| Crate | Path | `unsafe` Policy | Responsibility |
| --- | --- | --- | --- |
| `lexq-core` | `crates/core` | `isolated (mmap only)` | Zero-copy CSR `KnowledgePack`, `from_bytes()` WASM loader, Hinnant BCE calendar, SI rational units, SplitMix64, EN + Latin-A + SI allowlist |
| `lexq-ingest` | `crates/ingest` | `forbid` | Streaming compiler for Wikidata, Wikipedia leads, WordNet 3.1, Kaikki, and ConceptNet |
| `lexq-verify` | `crates/verify` | `forbid` | Anti-reward-hacking `VerifierSpec` engine, default-deny 3-axis PRM, and `<= 30w` Zero-Token-Leak Coach |
| `lexq-gen` | `crates/gen` | `forbid` | `PackGenIndex`, 18-family RLVR/Pretrain generators across 18 skins, Rayon streaming, curriculum/tier/family filters, deduped drill generator |
| `lexq-wasm` | `crates/wasm` | `allow (FFI)` | `wasm-bindgen` browser runtime with embedded demo pack (`~210 KiB` gzipped) |
| `lexq-py` | `crates/py` | `allow (FFI)` | C-ABI + `ctypes` Python wrapper (`pip install -e crates/py`), `audit_dataset`, `split="train|eval"` cache, & `MasteryExamSession` |
| `lexq-cli` | `crates/cli` | `forbid` | Unified CLI: `ingest`, `gen`, `verify`, `prm`, `bench`, `eval-set`, `eval-score`, `filter`, `audit`, `coach`, `pack-info` |

---

## 4 Pillars × 18 Task Families

| Pillar | Families | External Sources |
| --- | --- | --- |
| **P1 · Logic & Constraint DRT** | `drt_transitive_order`, `drt_entity_state`, `drt_schedule_grid`, `drt_unsolvable_trap`, `constraint_numbered_list`, `constraint_strict_json`, `constraint_multi_rule` | Built-in (`0` external deps) |
| **P2 · Linguistics & Pragmatics** | `natlog_monotonicity`, `syntax_isomorphism`, `lex_sense_contrast`, `commonsense_conflict` | WordNet 3.1, Kaikki, ConceptNet |
| **P3 · World Facts & SI Units** | `world_clean_summary`, `world_temporal_math`, `world_two_hop_graph`, `world_quant_compare` | Wikidata, Wikipedia Leads |
| **P4 · Grounded RAG & NLI** | `rag_claim_verify`, `rag_extractive_qa`, `rag_two_doc_conflict` | Wikipedia Leads + Wikidata mutations |

---

## Measured Systems Benchmarks (Apple M2 Max · 12-core · `--release`)

Reproducible locally with `./target/release/lexq-cli bench` and `./target/release/lexq-cli ingest`:

| Component | Workload | Measured Result |
| --- | --- | --- |
| `lexq-verify` (1-thread Rust) | 10,000 RLVR checks (`lexq-cli bench`) | **`p50 = 6.13 µs` · `p99 = 22.75 µs`** |
| `lexq-py` C-ABI (1-thread Python) | 5,120 `ctypes` verify + JSON calls | **`p50 = 10.71 µs` · `p99 = 29.12 µs`** |
| `lexq-verify` (12-core Rayon) | 100,000 samples (7.30M tokens) | **`901,628 samples/s` · `65.84M tok/s`** |
| `lexq-gen` + zstd (12-core Rayon) | 30,038 samples (5.00M tokens) | **`126,968 samples/s` · `21.13M tok/s`** |
| `lexq-ingest` (5-source `.pack`) | 50K Wikidata, 50K leads, 20K Kaikki, 50K ConceptNet, WordNet (`--min-sitelinks 3`) | **`27.78 MiB (29.13 MB)` `.pack` · `0.656 s`** |

---

## Quickstart

### 1. Build Rust Workspace, C-ABI & CLI

```bash
cargo build --release -p lexq-py -p lexq-cli
```

### 2. Python RLVR, Curriculum Filtering & Mastery Exam

```bash
pip install -e crates/py
```

```python
import lexq
from lexq.tutor import MasteryExamSession

# Curriculum-filtered RLVR generation with deterministic train/eval split isolation
samples = lexq.generate_samples(
    count=8, domain="logic", curriculum="easy", tiers=[1, 2], mode="rlvr", split="train"
)
rw = lexq.compute_grpo_reward(samples[0]["response"], samples[0]["verifier_spec"], samples[0]["steps"])
assert rw["outcome_ok"] and rw["reward"] >= 0.95

# Pretraining stream (P-Stage 0..4) + companion verify manifest audit
man = lexq.generate_stream(
    out_dir="./data/pstage0", target_tokens=500_000, shard_tokens=500_000,
    domain="mixed", format="textbook", mode="pretrain", curriculum="stage0",
    split="train", pack_path="lexq_pack.bin",
)
audit = lexq.audit_dataset(f"./data/pstage0/{man['shards'][0]}", mode="pretrain")
assert audit["failed_records"] == 0

# Stateful Mastery Exam loop (K=6 -> +0.80, cap <= +0.85 < +1.00 clean 1st-try)
session = MasteryExamSession(samples[0], seed=2026)
t1 = session.submit_initial("WRONG_ANSWER")
assert t1.coach_hint["answer_leaked"] is False  # <= 30-word zero-token-leak rule hint

t2 = session.submit_tutor_retry(samples[0]["response"], samples[0]["steps"])
for idx, drill in enumerate(t2.drill_questions):
    session.submit_drill_answer(idx, model_solve(drill["prompt"]))

# Offline NLL distillation pairs (Turn-1 failures & tutor hints stripped)
distill_batch = session.distill_records
```

### 3. CLI Data Streaming & Held-Out Eval Benchmarking

```bash
# Compile a 5-source KnowledgePack (add --wiki-sections for multi-paragraph articles)
./target/release/lexq-cli ingest \
  --wikidata wikidata.jsonl.zst --wiki-leads wiki_leads.jsonl.zst --wiki-sections \
  --wordnet wordnet_dict --kaikki kaikki.jsonl.zst --conceptnet assertions.csv.gz \
  --out lexq_pack.bin

# Stream P-Stage 0 pretraining textbook shards + companion .verify.jsonl.zst and audit
./target/release/lexq-cli gen \
  --pack lexq_pack.bin --domain mixed --format textbook --mode pretrain \
  --curriculum stage0 --split train --target-tokens 50000000 --out-dir ./data/pstage0
./target/release/lexq-cli audit --input ./data/pstage0/shard_00000.txt.zst --mode pretrain

# Compile cross-topic 512-1024-token curriculum lessons + companion .verify.jsonl.zst
./target/release/lexq-cli lesson-gen \
  --pack lexq_pack.bin --split train --target-tokens 10000000 --out-dir ./data/lessons
./target/release/lexq-cli audit --input ./data/lessons/lesson_shard_00000.txt.zst --mode pretrain

# Multilingual EN+TR (all 18 native Turkish families + QID-aligned EN<->TR lesson bridge)
./target/release/lexq-cli ingest --lang tr --wikidata wikidata.jsonl.zst --wiki-leads trwiki.jsonl.zst --wiki-sections --out lexq_pack_tr.bin
./target/release/lexq-cli gen --lang tr --pack lexq_pack_tr.bin --domain mixed --mode rlvr --count 32
./target/release/lexq-cli lesson-gen --lang tr --pack lexq_pack_tr.bin --bridge-pack lexq_pack.bin --target-tokens 5000000 --out-dir ./data/lessons_tr_en
./target/release/lexq-cli audit --lang tr --input ./data/lessons_tr_en/lesson_shard_00000.txt.zst --mode pretrain

# Generate & score a disjoint held-out evaluation benchmark (reports Bootstrap 95% CI)
./target/release/lexq-cli eval-set \
  --pack lexq_pack.bin --domain mixed --per-family 25 --split eval \
  --exclude-fps ./data/pstage0/shard_00000.verify.jsonl.zst --out /tmp/eval_ood.jsonl
./target/release/lexq-cli eval-score --eval-set /tmp/eval_ood.jsonl --preds /tmp/model_preds.jsonl
```

---

## Design Scope & Guarantees

- **Snapshot Grounding:** Verification is 100% deterministic against exact CSP/SI-unit/calendar solvers and the compiled pack snapshot (no LLM judge), inheriting static Wikidata/WordNet/ConceptNet snapshot limits.
- **Lexical Token Scrubbing vs. Guessing:** `answer_leaked == false` scrubs canonical and diacritic-folded target answer tokens; `K=6` unseen tutor-free drills mitigate elimination guessing on binary/ternary tasks.
- **RL vs. Offline Distillation:** `distill_records` feed offline SFT/RFT (plain NLL, Turn-1 fail/hint stripped) and are kept strictly separate from on-policy GRPO gradients.
- **Unicode & Anti-Swamp Guard:** Proper nouns across Latin-1 & Latin Extended-A (`Łódź` ↔ `Lodz`, `Dvořák` ↔ `Dvorak`) and SI symbols (`µ`, `μ`, `Ω`, `²`, `³`, `°`, `±`) pass cleanly; short answers (`< 64` alphabetic chars) are exempt from the `>16%` non-ASCII prose density guard.

---

## WorldEpisode & `.lxep` (Architecture-Agnostic Semantic Universe)

`WorldEpisode` (`schema_version = 1`) exports grounded worlds, orthogonal semantic/epistemic axes (`Polarity`, `Modality`, `Tense`, `Evidentiality`, `EpistemicStatus`, `SourceReliability`), bitemporal intervals (`valid_from`/`valid_until` and `recorded_from`/`recorded_until`), observer visibility/observation/belief separation (with 2nd-order nesting), exact-or-bounded `InfoGainTrace` (world + target EIG, query cost, minimal UNSAT core), bilingual EN+TR surfaces with UTF-8 byte spans, and linked contrast siblings sharing a single `episode_group_id`. It imposes no downstream opcodes, registers, or VM format.

```bash
# Generate JSONL + zero-copy .lxep binary shards across all 6 families
lexq-cli episode-gen --out-dir ./data/episodes --count 60 --format both --seed 2026

# Audit both JSONL and .lxep shards
lexq-cli episode-audit ./data/episodes/episodes_shard_0000.jsonl
lexq-cli episode-audit ./data/episodes/episodes_shard_0000.lxep

# Evaluate predictions using anchored alpha-equivalence + strict Twin Probe
lexq-cli episode-eval ./data/episodes/episodes_shard_0000.lxep ./preds.jsonl
```

In Python, `lexq.open_episode_shard(path)` provides zero-copy `mmap` + `memoryview` index inspection (`index_entry`, `raw_record_view`, `group_indices`) alongside `generate_episodes`, `audit_episode`, `verify_semantic_state`, and `score_twin_probe`.

---

## License & Citation

Dual-licensed under **MIT OR Apache-2.0**.

```bibtex
@software{bit4_lexq_2026,
  title   = {lexq: Zero-LLM Synthetic Data Factory, Microsecond RLVR/PRM Verification, and Mastery Exam Diagnostic Tutor},
  author  = {{Bit4 Engine Contributors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/bit4-engine/lexq}
}
```
