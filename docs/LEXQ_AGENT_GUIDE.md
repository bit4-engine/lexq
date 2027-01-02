# `lexq` Agent Handbook & Operational Guide (`LEXQ_AGENT_GUIDE.md`)

**Version:** `0.1.0`  
**Target Repository:** `/Users/mapletechnologies/Desktop/big_projects/lexq` (standalone, decoupled from `qedx`)  
**Companion Blueprint:** `docs/LEXQ_SPEC.md`

> **Scope Note (Current Repo State):** This handbook covers the core 4-Pillar RLVR/SFT/Pretrain pipeline. The repository now spans **7 crates** (adding `lexq-wasm`), native bilingual **EN + TR** generation & verification (`lexq-core::tr_morph` + QID-aligned EN↔TR bridge), cross-topic lessons (`lesson-gen`), and the architecture-agnostic **`WorldEpisode` v1 / `.lxep` / Stage 2D** subsystem (`episode-*`, clean `fixtures/world_episode_stage2d_v2/` pack alongside frozen `world_episode_v1/` and `world_episode_stage2d_v1/`). See [WORLD_EPISODE_INTEGRATION_SPEC.md](WORLD_EPISODE_INTEGRATION_SPEC.md) and [MAYA_INTEGRATION_HANDOFF.md](MAYA_INTEGRATION_HANDOFF.md) for current integration contracts.

This handbook is the single operational playbook for two distinct agent roles working with `lexq`:

1. **Implementation Agents** building the 6-crate `lexq` Rust workspace across **strictly sequential Milestones 1 -> 2 -> 3** (with hard stop-and-verify gates that prevent cross-milestone sprawl).
2. **Bit4 Training & RLVR Orchestration Agents** running knowledge-pack ingestion (`lexq-cli ingest`), Layer-A 4-pillar verified synthesis (`lexq-cli gen`), Layer-B external corpus filtering (`lexq-cli filter`), and sub-millisecond Python C-ABI verification, 3-axis PRM scoring, GRPO reward computation, and closed-loop hard-example mining (`lexq-py`).

> **Core Design Contract (`qedx-gen v2` Parity, Zero `qedx` Coupling)**
> - **Standalone Fast Pod Build:** `lexq` is an independent Cargo workspace (`resolver = "3"`, `edition = "2024"`) with **zero** dependency on `qedx` or `qedx-units`. Exact rational units and BCE-aligned proleptic Gregorian civil dates live directly inside `lexq-core`.
> - **Plain `memmap2` CSR Pack (Explicitly NO `rkyv`):** External knowledge (Wikidata, EN Wikipedia Leads, WordNet 3.1, Kaikki Wiktionary EN, ConceptNet 5.7 EN) compiles into a single little-endian `lexq_pack.bin` backed by `#[repr(C)]` `bytemuck::Pod + Zeroable` CSR arrays, a raw UTF-8 string arena, and `xxh3_64` payload verification.
> - **Anti-Swamp Invariants:** `100% EN-only`, `0% <think>` tags, `0% \boxed{}` spam (`45/45/10` in `pretrain`/`sft`, `90/10/0` in `rlvr`), `0-KV`-friendly single-delta checkpoints (`<= 28 words`/line), and `verify_score == 1.0` before disk write.

---

## 1. Standalone Build, Pod Setup & Repository Layout

### 1.1 Standalone Workspace Topology

`lexq/` is never a member of `qedx/Cargo.toml` and never imports any `qedx-*` crate. Workspace lint `[workspace.lints.rust] unsafe_code = "deny"` is enforced across the 6 crates, with `#![forbid(unsafe_code)]` on all pure-safe logic crates and strictly scoped `#[allow(unsafe_code)]` solely on `memmap2::Mmap::map` and the C-ABI `extern "C"` boundary:

```text
lexq/
├── Cargo.toml                  # Standalone workspace (resolver = "3", edition = "2024", unsafe_code = "deny")
├── docs/
│   ├── LEXQ_SPEC.md            # System architecture & binary/API specification
│   └── LEXQ_AGENT_GUIDE.md     # This operational playbook
└── crates/
    ├── core/                   # lexq-core: enums, SplitMix64, units (i128/u128), datetime, EN text/word/sent, memmap2 pack reader
    ├── ingest/                 # lexq-ingest (#![forbid(unsafe_code)]): M2 Wiki/Wikidata + M3 WordNet/Kaikki/ConceptNet -> lexq_pack.bin
    ├── verify/                 # lexq-verify (#![forbid(unsafe_code)]): 11 VerifierSpec variants, zero-dep JSON, 3-axis PRM, GRPO, RLVR extractor
    ├── gen/                    # lexq-gen (#![forbid(unsafe_code)]): 4-pillar (18-family) factory, QuotaTracker (xxh3_64), .zst stream, filter, miner
    ├── cli/                    # lexq-cli (#![forbid(unsafe_code)]): gen, lesson-gen, verify, prm, filter, audit, coach, eval-set, eval-score, ingest, pack-info, bench, episode-*
    ├── wasm/                   # lexq-wasm: wasm-bindgen runtime (10 core exports + 3 additive *_lang exports)
    └── py/                     # lexq-py: cdylib + rlib C-ABI bridge (catch_unwind + pack cache) + Python ctypes wrapper
        └── python/lexq/
            ├── __init__.py     # Core ctypes bindings, _raise_if_cabi_error, EpisodeShard, & high-level API
            ├── tutor.py        # MasteryExamSession, TutorRewardConfig, TurnOutcome, DistillRecord
            └── rlvr.py         # RLVRCurriculumLoop & RolloutItem helpers
```

**Crate Dependency DAG:**

| Crate | Package | `unsafe_code` Policy | Direct Crate Dependencies |
| :--- | :--- | :--- | :--- |
| `crates/core` | `lexq-core` | Workspace `deny` + `#[allow(unsafe_code)]` only on `memmap2::Mmap::map` in `src/pack/mmap.rs` | `memmap2 = "0.9"`, `bytemuck = { version = "1.21", features = ["derive"] }`, `xxhash-rust = { version = "0.8", features = ["xxh3"] }` |
| `crates/ingest` | `lexq-ingest` | `#![forbid(unsafe_code)]` | `lexq-core`, `serde = { version = "1.0", features = ["derive"] }`, `serde_json = "1.0"`, `flate2 = "1.0"`, `bzip2 = "0.5"`, `zstd = "0.13"` |
| `crates/verify` | `lexq-verify` | `#![forbid(unsafe_code)]` | `lexq-core` (zero `serde_json`, zero heavy runtime dependencies) |
| `crates/gen` | `lexq-gen` | `#![forbid(unsafe_code)]` | `lexq-core`, `lexq-verify`, `rayon = "1.12"`, `zstd = "0.13"`, `xxhash-rust = { version = "0.8", features = ["xxh3"] }` |
| `crates/cli` | `lexq-cli` | `#![forbid(unsafe_code)]` | `lexq-core`, `lexq-verify`, `lexq-gen`, `lexq-ingest` |
| `crates/py` | `lexq-py` | `#[allow(unsafe_code)]` only on `extern "C"` FFI boundary in `src/lib.rs` | `lexq-core`, `lexq-verify`, `lexq-gen` |

### 1.2 Release Build & Shared Library Paths

From the `lexq/` repository root on a compute pod or local workstation:

```bash
# Build both the release CLI and the Python C-ABI shared library
cargo build --release -p lexq-cli -p lexq-py
```

Resulting artifacts:
- **CLI binary:** `./target/release/lexq-cli`
- **Shared library (`lexq-py`):**
  - Linux: `./target/release/liblexq_py.so`
  - macOS: `./target/release/liblexq_py.dylib`
  - Windows: `./target/release/lexq_py.dll`
- **Python package path:** `PYTHONPATH=./crates/py/python`
- **Optional explicit library override:** `export LEXQ_LIB_PATH=/abs/path/to/liblexq_py.so` (if unset, `lexq` searches `./target/release/liblexq_py.{so,dylib,dll}` and `./target/debug/liblexq_py.{so,dylib,dll}`)

### 1.3 Python Smoke Test (Valid Starting Milestone 1)

Run this smoke test immediately after building `lexq-cli` and `lexq-py` to confirm C-ABI loading, `verify_response`, `compute_grpo_reward`, and Pillar 1 `generate_samples`:

```bash
PYTHONPATH=./crates/py/python LEXQ_LIB_PATH=./target/release/liblexq_py.so \
python3 -c '
import json, lexq

# 1. Deterministic Verifier check (M1 ExactLabel)
spec = {"kind": "ExactLabel", "expected": "Lyon", "allowed_labels": ["Paris", "Lyon", "Nice"], "case_sensitive": False}
res = lexq.verify_response("not Paris, it is Lyon", spec)
assert res["outcome_ok"] and res["format_ok"] and res["error_kind"] == "None", res

# 2. GRPO composite reward check (format gate + >= 2 step PRM gate)
steps = [
    "Constraint: B is after A -> order [A, B].",
    "Constraint: C is after B -> order [A, B, C].",
    "State: unique linear order [A, B, C] confirmed.",
]
rew = lexq.compute_grpo_reward(
    "Final answer: A, B, C",
    {"kind": "OrderedList", "expected": ["A", "B", "C"], "allow_alias_per_slot": [[], [], []], "require_strict_order": True},
    steps,
)
assert rew["outcome_ok"] and rew["reward"] >= 0.99, rew

# 3. Pillar 1 in-memory batch synthesis (zero dump required in M1)
samples = lexq.generate_samples(count=8, seed=2026, shard_id=0, domain="logic", mode="rlvr")
assert len(samples) == 8 and all(s["verified"] for s in samples), samples[0]
print("SMOKE OK:", len(samples), "samples, reward=", rew["reward"])
'
```

*(On macOS replace `liblexq_py.so` with `liblexq_py.dylib`, or omit `LEXQ_LIB_PATH` when running from the repo root.)*

---

## 2. Strict Sequential Milestone Execution Protocol (Anti-Spread Rules for Implementation Agents)

Implementation agents **MUST** execute Milestones **1 -> 2 -> 3** in strict sequence. Parallelizing or pre-authoring Milestone 2 or Milestone 3 implementation code while Milestone 1 is incomplete causes broken abstractions, untested ingestion assumptions, and cross-crate churn.

### 2.1 Anti-Spread Hard Rules

1. **Before Milestone 1 Gate Passes (100%):**
   - **FORBIDDEN:** Creating or implementing any Milestone 2 code (`lexq-ingest` Wikidata/Wikipedia ETL parsers, full `memmap2` CSR loader beyond the M1 header/stub, Pillar 3 `world_*` generators, Pillar 4 `rag_*` generators, `filter_dataset`, `lexq-cli ingest`, `lexq-cli pack-info`, `lexq-cli filter`) or any Milestone 3 code (WordNet 3.1 / Kaikki EN / ConceptNet 5.7 EN ingestion, Pillar 2 `natlog_monotonicity` / `syntax_isomorphism` / `lex_sense_contrast` / `commonsense_conflict`, 4-pillar `25/15/30/30` weights).
   - **REQUIRED M1 STUB BEHAVIOR:**
     - `crates/ingest` is a schema-only stub crate in M1.
     - `lexq-cli gen --domain ling|world|rag` returns `UnsupportedInMilestone` with exit code `2`.
     - `lexq_filter_dataset_json` and `lexq_pack_info_json` in `lexq-py` cleanly return `{"error":"UnsupportedInMilestone","milestone_required":2}` without panicking.
2. **Before Milestone 2 Gate Passes (100%):**
   - **FORBIDDEN:** Creating or implementing any Milestone 3 code (WordNet/Kaikki/ConceptNet ingestion sections `8..=13`, Pillar 2 generators, full `25/15/30/30` 4-pillar mix).
   - **REQUIRED M2 BEHAVIOR:** `--domain mixed` normalizes across active pillars `P1 / P3 / P4` (`25 : 30 : 30` -> `29.4% / 35.3% / 35.3%`), while `--domain ling` returns `UnsupportedInMilestone` (exit code `2`).
3. **Hard Stop Condition:** If any unit test, property test, throughput benchmark, or Python `ctypes` check in the active milestone fails, **STOP immediately**, fix the underlying defect within the active milestone's crates, and re-run the entire milestone exit gate before writing a single line of the next milestone.

### 2.2 Milestone 1 Checklist & Hard Exit Gate

**Scope:**
- `lexq-core`: All shared enums/configs, `SplitMix64`, exact `i128`/`u128` rational `units`, BCE-aligned Hinnant `datetime`, EN validator (`is_valid_en_text`), deterministic `count_words_bytes` / `count_sentences_bytes`, `PackHeader` / `SectionEntry` / CSR record structs & `memmap2` reader stub.
- `lexq-ingest`: Stub crate only.
- `lexq-verify`: All 11 `VerifierSpec` variants, zero-dep recursive-descent JSON parser, `VerifyResult`, 3-axis PRM (`score_lexq_steps`), `compute_grpo_reward`, negation-safe `extract_rlvr_answer`, zero-allocation `verify_bytes` hot path.
- `lexq-gen`: Pillar 1 all 7 families (`drt_transitive_order`, `drt_entity_state`, `drt_schedule_grid`, `drt_unsolvable_trap`, `constraint_numbered_list`, `constraint_strict_json`, `constraint_multi_rule`), exact `solve_csp_count(clues, 2)` uniqueness prover, 12 orthogonal domain skins, `QuotaTracker` (`xxh3_64`, `4M` 2-gen window, `>= 500` consecutive-reject per-family auto-freeze, `5,000` global reject limit), Rayon `16,384`-sample `.zst` streaming writer, `manifest.json`.
- `lexq-cli`: `gen` (Pillar 1 active), `verify`, `prm`, `bench`.
- `lexq-py`: `cdylib` + Python `ctypes` wrapper (`verify_response`, `verify_batch`, `score_prm`, `compute_grpo_reward`, `generate_samples`, `generate_stream`, `mine_hard_examples` for P1 tags; `filter_dataset` & `pack_info` returning `UnsupportedInMilestone`).

**Mandatory M1 Verification Commands:**
```bash
cargo test --workspace
cargo build --release -p lexq-cli -p lexq-py
./target/release/lexq-cli bench --samples 100000 --target-tokens 50000000
# Plus the Python smoke & parity test (§1.3)
```

**Hard M1 Pass Criteria (100% required before M2):**
- [ ] `cargo test --workspace` passes 100%, explicitly covering:
  - CSP uniqueness (`num_solutions == 1` solvable, `0` contradiction, `>= 2` underdetermined).
  - Negation extraction (`"not Paris, it is Lyon"` -> `"Lyon"`, `"Therefore, it is Lyon, not Paris."` -> `"Lyon"`, `"Therefore, the answer is not Paris."` -> `Err(ExactMismatch)`).
  - `NliWithSpan` span cap (`<= 220` chars, `<= 0.45` passage ratio bypassed `< 160` chars, `>= 0.80` overlap, full-response `ParametricLeak`).
  - `ConstraintBundle` exact word/sentence rules (en/em-dashes split words, hyphens/apostrophes stay 1 word, closed abbreviation list, multi-period acronyms, initials, numbered-list item stripping).
  - Zero `<think>`, `\boxed{}`, or non-EN leaks across generated samples and `verify_score == 1.0`.
- [ ] `lexq-cli bench`: `lexq-verify` achieves **`>= 5M tok/s`** and verifies **`100,000` samples in `< 2.0s`**; Pillar 1 `.zst` streaming achieves **`>= 3M tok/s`**.
- [ ] Python `ctypes` smoke & parity test passes 100%, and M2 endpoints cleanly return `{"error":"UnsupportedInMilestone","milestone_required":2}`.

### 2.3 Milestone 2 Checklist & Hard Exit Gate

**Scope:**
- `lexq-ingest`: Streaming ETL for Wikidata + EN Wikipedia Leads compiling atomically (`lexq_pack.bin.tmp` -> flush/sync -> rename `lexq_pack.bin`) + `pack_stats.json`.
- `lexq-core::pack`: Full `memmap2` CSR loader with `xxh3_64` payload verification, checked arithmetic, non-overlapping sections, alignment checks, upfront UTF-8 & CSR range validation, and foreign-index bounds checks.
- `lexq-gen`: Pillar 3 (`world_clean_summary`, `world_temporal_math`, `world_two_hop_graph`, `world_quant_compare`), Pillar 4 (`rag_claim_verify`, `rag_extractive_qa`, `rag_two_doc_conflict`), 3-pillar `--domain mixed` normalization (`29.4% / 35.3% / 35.3%`), and `filter_dataset`.
- `lexq-cli`: `ingest`, `pack-info`, `filter`.
- `lexq-py`: `pack_info` and `filter_dataset` active, process-local `OnceLock<Mutex<HashMap<PathBuf, Arc<KnowledgePack>>>>` cache, `mine_hard_examples` routing P1 + P3 + P4 tags.

**Mandatory M2 Verification Commands:**
```bash
cargo test --workspace
cargo build --release -p lexq-cli -p lexq-py
./target/release/lexq-cli ingest --out /tmp/test_m2.bin --wikidata ./tests/fixtures/wikidata_mini.jsonl.zst --wiki-leads ./tests/fixtures/wiki_leads_mini.jsonl.zst
./target/release/lexq-cli pack-info /tmp/test_m2.bin
./target/release/lexq-cli gen --pack /tmp/test_m2.bin --domain mixed --format jsonl --mode rlvr --count 1000
```

**Hard M2 Pass Criteria (100% required before M3):**
- [ ] Synthetic mini-dump ingestion builds valid `lexq_pack.bin`, and `KnowledgePack::open` cleanly rejects truncated, corrupted (`xxh3_64` mismatch), overlapping, misaligned, out-of-bounds CSR, and wrong-endian packs without panicking.
- [ ] Zero `Not Mentioned` leaks across dates, `5%`-tolerant numbers/units, ~180 demonyms, and `PropertyMetaRec.trigger_keywords`; zero open-world negative hallucinations; 100% `a`/`an` agreement, unique word-bounded single-point mutations, age/duration cross-check, and BCE `days_from_civil` parity.
- [ ] `lexq-cli filter` and 3-pillar `.zst` streaming (`100%` verified before disk write) pass all tests.

### 2.4 Milestone 3 Checklist & Hard Exit Gate

**Scope:**
- `lexq-ingest`: Streaming ETL for WordNet 3.1 + Kaikki Wiktionary EN + ConceptNet 5.7 EN into `lexq_pack.bin` (sections `8..=13`).
- `lexq-gen`: Pillar 2 (`natlog_monotonicity`, `syntax_isomorphism`, `lex_sense_contrast`, `commonsense_conflict`), full `25% / 15% / 30% / 30%` 4-pillar `--domain mixed`, and closed-loop `mine_hard_examples` across all 18 families.

**Mandatory M3 Verification Commands:**
```bash
cargo test --workspace
cargo build --release -p lexq-cli -p lexq-py
./target/release/lexq-cli bench --samples 100000 --target-tokens 100000000 --pack /path/to/lexq_pack.bin
```

**Hard M3 Pass Criteria (Final Release Gate):**
- [ ] All 18 families across Pillars 1–4 pass 100% verifier, stem-leak exclusion (`>= 4` chars), monosemous/sense-dominant concrete noun (`lemma_sense_count == 1 || sense_freq_pct >= 75`), action-transitive verb allowlist (zero stative/phrasal passives), and disjoint WordNet supersense / explicit negative ConceptNet edge tests.
- [ ] `mine_hard_examples` accurately routes failure tags across all 18 families.
- [ ] Full-scale streaming soak (`>= 100M` token profile / `1B` target) keeps RSS **`< 512 MiB`** (excluding OS page cache), auto-freezes finite pools cleanly (`all_families_frozen` / `global_reject_limit`), and sustains **`>= 5M tok/s`** verifier throughput.

---

## 3. Knowledge Pack Ingestion (`lexq-cli ingest` & `pack-info`)

### 3.1 Raw Dump Expectations (M2 & M3)

| Source | Milestone | Expected Input Format | Hard Ingestion Filter Contract |
| :--- | :---: | :--- | :--- |
| **Wikidata** | M2 | `.json.bz2`, `.json.gz`, `.jsonl.zst`, or `.jsonl` entity dump | Valid EN label (`is_valid_en_text`), `type_mask != 0`, `pop_score >= 3` sitelinks (or linked EN Wiki lead); up to `16` deduplicated EN aliases (`2..=64` chars); curated `~45` factual/temporal/quant properties (`P569`, `P570`, `P571`, `P576`, `P19`, `P20`, `P27`, `P17`, `P36`, `P131`, `P1082`, `P2046`, `P2044`, `P2043`, `P2067`, `P50`, `P57`, `P175`, `P112`, `P159`, `P495`, `P361`, `P527`, `P106`, `P166`, etc.). |
| **EN Wikipedia Leads** | M2 | `.jsonl.zst` / `.jsonl` / `.xml.bz2` EN lead extract | Lead section only (before `== Section ==`); strip `{{...}}`, `<ref>...</ref>`, `[[File:...]]`, HTML entities/tags, IPA `/.../`. Keep `200..=1800` chars with `>= 2` clean EN sentences; exclude disambiguation pages, `"List of ..."`, and stubs. |
| **WordNet 3.1** | M3 | Princeton WordNet `dict/` directory (`index.*`, `data.*`, `lexnames`) | Strictly EN; record `pos`, `supersense` (`0..=44`), `is_concrete`, `is_monosemous_dominant`, `lemma_sense_count` (saturated at `255`), `sense_rank`, `sense_freq_pct`, `starts_vowel_sound`, hypernym/instance-hypernym CSR edges, and `antonym_synset_idx`. |
| **Kaikki Wiktionary EN** | M3 | Kaikki EN JSONL (`.jsonl` / `.jsonl.gz` / `.jsonl.zst`) | Strictly `lang_code == "en"`; set `morph_flags` (`action_transitive_verb`, `stative_verb`, `phrasal_verb`, `starts_vowel_sound`, `countable`, `uncountable`, `irregular_plural`) and optional `wn_synset_idx`. |
| **ConceptNet 5.7 EN** | M3 | ConceptNet 5.7 assertions CSV/JSONL (`.csv.gz` / `.jsonl.zst`) | Strictly `/c/en/` subject & object; `weight >= 1.0` (`weight_q100 >= 100`); clean ASCII 1–2 word phrases; keep 13 relations (`IsA`, `CapableOf`, `UsedFor`, `AtLocation`, `HasProperty`, `PartOf`, `Causes`, `MadeOf`, `Antonym`, `DistinctFrom`, `NotCapableOf`, `NotHasProperty`, `NotUsedFor`). |

### 3.2 Plain `memmap2` CSR Layout (`lexq_pack.bin`) & Open-World Guard

- **Zero `rkyv`:** `lexq_pack.bin` MUST NOT use `rkyv`. It is a versioned, little-endian binary file mapped read-only via `memmap2::Mmap::map`:
  - `PackHeader` (`128` bytes, `#[repr(C)]`, `Pod + Zeroable`): `magic = *b"LEXQ"`, `format_version = 1`, `endian_bom = 0x0102_0304`, `flags` (`bit 0 = WIKIDATA`, `bit 1 = WIKIPEDIA_LEADS`, `bit 2 = WORDNET`, `bit 3 = KAIKKI`, `bit 4 = CONCEPTNET`), `build_timestamp_unix`, `payload_xxh3_64` (`xxh3_64` over `mmap[128..]`), `section_count`, and section element counts.
  - `SectionEntry[0..section_count]` (`32` bytes each, `kind` `1..=13`: `StringArena` align `1`, plus 12 CSR tables align `8`: `WikidataEntities` [40B], `WikidataAliases` [16B], `WikidataClaims` [32B], `PropertyMeta` [32B], `WikiDocs` [32B], `WikiSentences` [16B], `WnSynsets` [24B], `WnLemmas` [16B], `WnHyperEdges` [8B], `KaikkiEntries` [24B], `KaikkiSenses` [16B], `CnEdges` [32B]).
  - `PackedStr(u64)`: bits `0..40` = byte offset into `StringArena`; bits `40..64` = byte length.
  - **Date Packing in `ClaimRec`:** `val_a` packs historical signed year (`-N = N BCE`, `> 0 = CE`, year `0` forbidden) widened to `i64` before shifting: `((year as i64) << 16) | ((month as i64) << 8) | (day as i64)`.
- **Atomic Write & Load Validation:** `lexq-ingest` writes `lexq_pack.bin.tmp`, flushes and syncs, then atomically renames to `lexq_pack.bin`. On `KnowledgePack::open`, `lexq-core` verifies `magic`, `format_version`, `endian_bom`, `payload_xxh3_64`, non-overlapping `8`-byte aligned sections, `bytemuck::try_cast_slice`, upfront UTF-8 validity of every `PackedStr`, `checked_add` CSR slice ranges, and all foreign-key indices.
- **Open-World Guard:**
  - Absent Wikidata claims are **NEVER** treated as false. Negative comparisons/assertions may ONLY be synthesized from distinct verified values on `is_functional == 1` properties or disjoint `type_mask` classes (`PERSON` vs `CHEMICAL` vs `ASTRONOMY` vs `PLACE`).
  - Missing ConceptNet edges are **NEVER** treated as implausible. Implausibility is synthesized strictly from disjoint WordNet supersenses or explicit negative ConceptNet edges (`NotCapableOf`, `NotHasProperty`, `NotUsedFor`, `Antonym`, `DistinctFrom`).

### 3.3 Exact `ingest` & `pack-info` Commands

```bash
# Milestone 2 pack (Wikidata + EN Wikipedia Leads -> Pillars 3 & 4)
./target/release/lexq-cli ingest \
  --out ./data/lexq_pack_m2.bin \
  --wikidata /mnt/dumps/wikidata-latest-all.json.bz2 \
  --wiki-leads /mnt/dumps/enwiki-leads.jsonl.zst

# Milestone 3 full pack (adds WordNet 3.1 + Kaikki EN + ConceptNet 5.7 EN -> Pillars 2, 3 & 4)
./target/release/lexq-cli ingest \
  --out ./data/lexq_pack.bin \
  --wikidata /mnt/dumps/wikidata-latest-all.json.bz2 \
  --wiki-leads /mnt/dumps/enwiki-leads.jsonl.zst \
  --wordnet /mnt/dumps/WordNet-3.1/dict \
  --kaikki /mnt/dumps/kaikki.org-dictionary-English.jsonl.zst \
  --conceptnet /mnt/dumps/conceptnet-assertions-5.7.0.csv.gz

# Inspect pack header, flags, payload xxh3_64 checksum, and section counts
./target/release/lexq-cli pack-info ./data/lexq_pack.bin
```

`pack-info` outputs `format_version`, active source `flags`, `payload_xxh3_64` hex digest, `string_arena_bytes`, and exact record counts (`entity_count`, `claim_count`, `wiki_doc_count`, `wn_synset_count`, `kaikki_entry_count`, `cn_edge_count`).

---

## 4. Layer A — Verified 4-Pillar Dataset Synthesis (`lexq-cli gen`)

### 4.1 Anti-Swamp Invariants (Mandatory on Every Sample)

1. **`100% EN-Only` (`is_valid_en_text`):** Allows ASCII printable `0x20..=0x7E`, `\n` (`0x0A`), and closed typographic/unit/Latin-1 allowlist (`–`, `—`, `‘`, `’`, `“`, `”`, `…`, `°`, `±`, `×`, `÷`, `≤`, `≥`, `≠`, `≈`, `µ`/`μ`, `€`, `£`, and Latin-1 `U+00C0..=U+00FF` excluding `×`/`÷` strictly inside ingested proper nouns). Rejects CJK, Cyrillic, Arabic, Hebrew, Devanagari, Hangul, Kana, emojis, control chars, `U+FFFD`, raw HTML/XML entities (`&amp;`, `&nbsp;`, `&#`), and Wiki markup (`[[`, `]]`, `{{`, `}}`, `<ref>`).
2. **`0% <think>` Tags:** Case-insensitive rejection of `<think>`, `</think>`, `<thinking>`, `</thinking>` anywhere in `prompt`, `response`, or `final_answer` (`format_ok = false`, `error_kind = ForbiddenTag`, `reward = 0.0`).
3. **`0% \boxed{}` Spam:** Unlike `qedx` (`41% Natural / 41% Labeled / 18% Boxed`), `lexq` strictly enforces **`0%` Boxed**. Any `\boxed{` substring sets `format_ok = false`, `error_kind = ForbiddenTag`, `reward = 0.0`.
4. **`0-KV`-Friendly Single-Delta Checkpoints:** Multi-step reasoning uses concise lines (`<= 28 words` per line) with explicit prefixes (`Step N:`, `State:`, `Constraint:`, `Rule:`, `Bridge:`, `Date delta:`, `Unit:`, `Span:`, `Check:`), advancing exactly one atomic obligation (`delta = 1`) so active entity bindings remain in the immediate local window of a 232 MB `0-KV` Bit4 model.
5. **Zero-Poisoning Gate (`verify_score == 1.0`):** Every generated `SyntheticSample` must pass `lexq_verify::verify_sample(&sample)` with `outcome_ok == true && format_ok == true && (steps.len() < 2 || prm_score >= 1.0 - 1e-9)` before being written to disk or returned. Failed candidates increment `verify_rejects_by_family` and re-roll salt (up to `12` retries per slot).

### 4.2 Four-Pillar Mix & All 18 Generator Families

When `--domain mixed` is active:
- **Milestone 1:** `100%` Pillar 1 (Pillars 2–4 inactive).
- **Milestone 2:** Normalized `25 : 30 : 30` across active pillars -> **`29.4%` P1 / `35.3%` P3 / `35.3%` P4**.
- **Milestone 3:** Full **`25%` P1 / `15%` P2 / `30%` P3 / `30%` P4**.
- Single-pillar selectors: `--domain logic` (P1), `--domain ling` (P2), `--domain world` (P3), `--domain rag` (P4). Calling an unbuilt pillar returns `UnsupportedInMilestone` (CLI exit code `2`).

| Pillar (Mix) | Family ID | Milestone | Core Mechanism & Quality Guard |
| :--- | :--- | :---: | :--- |
| **P1: Symbolic Logic & Constraints (25%)** | `drt_transitive_order` | M1 | 3–8 entity temporal/rank ordering across 12 domain skins; `solve_csp_count` proves `num_solutions == 1`. |
| P1 | `drt_entity_state` | M1 | Sequential transfers, room occupancy, inventory transitions; exact simulator proves unique final state. |
| P1 | `drt_schedule_grid` | M1 | Multi-attribute CSP grid (slots × rooms × people/tasks); bitmask CSP proves `num_solutions == 1`. |
| P1 | `drt_unsolvable_trap` | M1 | 50% Contradiction (`num_solutions == 0`, minimal conflict pair) / 50% Underdetermined (`num_solutions >= 2`, two distinct witnesses). |
| P1 | `constraint_numbered_list` | M1 | Exact item count, per-item word bounds, banned char/word, alphabetical/length order, optional acrostic. |
| P1 | `constraint_strict_json` | M1 | Strict JSON object matching schema, types, int bounds, enum values, sorted keys/arrays, zero extra keys. |
| P1 | `constraint_multi_rule` | M1 | Multi-sentence prose constrained by exact/bounded sentence count, word count range, mandatory keywords, banned substrings, ending char. |
| **P2: Linguistic & Commonsense (15%)** | `natlog_monotonicity` | M3 | Upward/downward monotonicity entailment with quantifiers (`all`, `every`, `some`, `no`, `at most N`) + negation/conditionals. |
| P2 | `syntax_isomorphism` | M3 | Active ↔ passive, cleft, dative, relative-clause transforms preserving `(Agent, Action, Patient, Location)` via ~250-verb `ACTION_TRANSITIVE_VERB` allowlist (no stative/phrasal passives). |
| P2 | `lex_sense_contrast` | M3 | WordNet/Kaikki synset sense disambiguation + antonym/hypernym contrast with strict stem-leak exclusion (`>= 4` char root prefix). |
| P2 | `commonsense_conflict` | M3 | Concrete monosemous/sense-dominant nouns (`lemma_sense_count == 1 \|\| sense_freq_pct >= 75`) + disjoint WordNet supersense swaps OR explicit ConceptNet negative edges (`NotCapableOf`/`Antonym`). |
| **P3: World Knowledge & Quant (30%)** | `world_clean_summary` | M2 | Grounded multi-attribute entity profile synthesis from Wikidata claims (`>= 2` verified facts, zero unverified padding). |
| P3 | `world_temporal_math` | M2 | Exact BCE-aligned Hinnant `days_from_civil` deltas, completed-year ages, century/decade spans, chronological ordering. |
| P3 | `world_two_hop_graph` | M2 | 2-hop Wikidata chain `A --(P1)--> B --(P2)--> C` with explicit intermediate `Bridge:` checkpoint `B`. |
| P3 | `world_quant_compare` | M2 | Exact `i128`/`u128` rational unit conversion & ratio/difference comparison (`ton` = 2000 lb vs `tonne` = 1000 kg vs `long_ton` = 2240 lb; `gal` vs `imp_gal`; `year` = 365.25 d). |
| **P4: Grounded RAG & Factuality (30%)** | `rag_claim_verify` | M2 | NLI (`Supported \| Refuted \| Not Mentioned`) over EN Wikipedia Lead + minimal verbatim span (`<= 220` chars & `<= 0.45` passage ratio, bypassed `< 160` chars). |
| P4 | `rag_extractive_qa` | M2 | Short-span extractive QA or leak-free `AbstentionCheck` (`Not Mentioned`) verified against dates, 5% numbers, ~180 demonyms, and trigger keywords. |
| P4 | `rag_two_doc_conflict` | M2 | Doc A (clean Wiki lead) vs Doc B (unique word-bounded single-point mutation with `a`/`an` agreement & age/duration exclusion) -> `(conflict_attr, claim_a, claim_b)`. |

**P1 18 Orthogonal Domain Skins:** `maritime_berth`, `hospital_triage`, `chem_reagent`, `rail_dispatch`, `satellite_pass`, `rare_book_vault`, `museum_wing`, `culinary_prep`, `ci_runner`, `greenhouse_bay`, `dig_strata`, `hangar_bay`, `observatory_dome`, `subsea_cable`, `symphony_hall`, `biotech_fermentor`, `polar_outpost`, `grid_substation` (with 20% OOD holdout when `--split train|eval`).

### 4.3 Difficulty Tiers, Curriculum Profiles, Formats & Modes

**Curriculum Profiles (`--curriculum`):**

| Profile | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 | Recommended Training Use |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `easy` | 55% | 40% | 5% | 0% | 0% | RLVR warmup ramp (40–65% pass zone) |
| `pretrain` | 30% | 35% | 20% | 10% | 5% | General pretraining |
| `balanced` | 20% | 30% | 30% | 20% | 0% | Mid-train / standard SFT mix |
| `hard` | 0% | 0% | 35% | 40% | 25% | Dedicated organ SFT & hard RLVR |
| `stage0` (`P-Stage 0`) | 95% | 5% | 0% | 0% | 0% | Pure Pretrain `ST-0..ST-4 = 50/40/5/5/0` |
| `stage1` (`P-Stage 1`) | 55% | 45% | 0% | 0% | 0% | Pure Pretrain `ST-0..ST-4 = 15/35/25/20/5` |
| `stage2` (`P-Stage 2`) | 15% | 45% | 40% | 0% | 0% | Pure Pretrain `ST-0..ST-4 = 5/20/35/25/15` |
| `stage3` (`P-Stage 3`) | 0% | 10% | 35% | 35% | 20% | Pure Pretrain `ST-0..ST-4 = 5/10/30/25/30` |
| `stage4` (`P-Stage 4`) | 15% | 20% | 25% | 25% | 15% | Pure Pretrain `ST-0..ST-4 = 5/5/30/25/35` |

**Output Formats (`--format`):**
- `textbook`: Emits clean encyclopedic exposition directly when `pretrain_prose` is tagged; otherwise rotates 6 headers (`Problem:/Solution:`, `Example./Derivation:`, `Exercise:/Steps:`, `Worked Example:/Reasoning:`, `Study Problem:/Proof:`, `Practice Task:/Work:`) separated by `\n\n`. When streaming in `--mode pretrain` (or with `--verify-manifest`), writes a sibling `shard_NNNNN.verify.jsonl[.zst]` sidecar for `lexq-cli audit --mode pretrain`.
- `chatml`: `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>`, separated by `\n\n`.
- `jsonl`: One JSON object per line (`SyntheticSample`).

**Answer Style Modes (`--mode`):**
- **`--mode pretrain | sft`:** `45%` `natural` (`0..45`), `45%` `labeled` (`45..90`), `10%` `strict_structured` (`90..100`, forced for `constraint_strict_json`). **`0%` `boxed`.**
- **`--mode rlvr`:** Overrides target answer style to **`100%` machine-extractable (`90%` `labeled` + `10%` `strict_structured`, `0%` `natural`, `0%` `boxed`)** and appends explicit output-channel instructions to prompts (e.g., `"End with a final line: Final answer: <value>"`, or `"Output valid JSON only"` for `StrictJsonSchema`).

### 4.4 Ready-to-Run `lexq-cli gen` Recipes

```bash
# 1. Faz 2 Base Pretrain Corpus (textbook .txt.zst, balanced curriculum, 5-15% mix slice)
./target/release/lexq-cli gen \
  --pack ./data/lexq_pack.bin \
  --domain mixed \
  --format textbook \
  --mode pretrain \
  --curriculum balanced \
  --out-dir ./data/lexq_pretrain_500m \
  --target-tokens 500000000 \
  --shard-tokens 50000000 \
  --compress zstd \
  --seed 2026 \
  --shard 0

# 2. Dedicated Linguistic / RAG / Constraint Organ SFT/RLVR Corpus (chatml .chatml.zst, hard curriculum)
./target/release/lexq-cli gen \
  --pack ./data/lexq_pack.bin \
  --domain mixed \
  --format chatml \
  --mode rlvr \
  --curriculum hard \
  --out-dir ./data/lexq_organ_rlvr_100m \
  --target-tokens 100000000 \
  --shard-tokens 25000000 \
  --compress zstd \
  --seed 777 \
  --shard 0

# 3. Structured JSONL Shards (with verifier_spec included for RLVR rollout pools or Layer-B audit)
./target/release/lexq-cli gen \
  --pack ./data/lexq_pack.bin \
  --domain mixed \
  --format jsonl \
  --mode rlvr \
  --curriculum hard \
  --out-dir ./data/lexq_rlvr_jsonl \
  --target-tokens 50000000 \
  --shard-tokens 25000000 \
  --compress zstd \
  --seed 42

# 4. Milestone 1 Zero-Dump Pillar 1 Interactive Spot-Check (20 samples to stdout)
./target/release/lexq-cli gen \
  --count 20 \
  --seed 2026 \
  --domain logic \
  --format textbook \
  --mode pretrain \
  --curriculum balanced

# 5. Pure Synthetic Pretraining (P-Stage 0..4, Train/Eval Split Isolation & Post-Stream Audit)
./target/release/lexq-cli gen \
  --pack ./data/lexq_pack.bin \
  --domain mixed \
  --format textbook \
  --mode pretrain \
  --curriculum stage0 \
  --split train \
  --lang en \
  --audit \
  --out-dir ./data/lexq_pretrain_s0 \
  --target-tokens 50000000 \
  --shard-tokens 25000000 \
  --compress zstd

./target/release/lexq-cli audit --input ./data/lexq_pretrain_s0/shard_00000.txt.zst --mode pretrain

# 6. Cross-Topic Curriculum Lessons (EN + TR with QID-aligned --bridge-pack)
./target/release/lexq-cli lesson-gen \
  --pack ./data/lexq_pack_tr.bin \
  --bridge-pack ./data/lexq_pack.bin \
  --lang tr \
  --split train \
  --out-dir ./data/lexq_lessons_tr_en \
  --target-tokens 5000000

# 7. Disjoint Held-Out OOD Eval Set & Quantitative Scoring (--lang en|tr)
./target/release/lexq-cli eval-set \
  --pack ./data/lexq_pack.bin \
  --domain mixed \
  --per-family 15 \
  --split eval \
  --lang en \
  --exclude-fps ./data/lexq_pretrain_s0/shard_00000.verify.jsonl.zst \
  --out ./data/lexq_eval_ood.jsonl
./target/release/lexq-cli audit --input ./data/lexq_eval_ood.jsonl --lang en
./target/release/lexq-cli eval-score --eval-set ./data/lexq_eval_ood.jsonl --preds ./data/preds.jsonl --lang en

# 8. Stage 2D v2 Curriculum Episodes (--depths validated in 1..=48)
./target/release/lexq-cli episode-curriculum \
  --count 200 --depths 2,4,6 --distractors 2 \
  --opening-diversity --multiword-rate 0.45 --entity-overlap-rate 0.15 --query-diversity \
  --bitemporal-rate 0.25 --external-report-rate 0.25 --evidential-rate 0.30 \
  --anti-recency --order-perm --equifinal --out-dir ./data/curr
```

### 4.5 JSONL & Extended `manifest.json` Schemas

**`--format jsonl` Record Schema (`SyntheticSample`):**
```json
{
  "id": 0,
  "pillar": "P4",
  "domain": "rag",
  "family": "rag_claim_verify",
  "difficulty_tier": 3,
  "style": "dense_step",
  "template_id": 2,
  "answer_style": "labeled",
  "approx_tokens": 148,
  "rule_tags": ["nli_with_span", "grounding", "wiki_lead"],
  "prompt": "Passage: ...\nClaim: ...\nDetermine whether the claim is Supported, Refuted, or Not Mentioned, and quote the minimal verbatim span.\nEnd with lines:\nVerdict: <Supported|Refuted|Not Mentioned>\nSpan: \"<verbatim span or NONE>\"",
  "response": "Check: ...\nSpan: \"...\"\nVerdict: Supported\nSpan: \"...\"",
  "steps": ["Check: ...", "Span: \"...\""],
  "final_answer": "Supported",
  "verifier_spec": {
    "kind": "NliWithSpan",
    "label": "Supported",
    "passage": "...",
    "gold_spans": ["..."],
    "max_span_chars": 220,
    "max_passage_ratio": 0.45,
    "forbidden_leak_terms": []
  },
  "verified": true
}
```

**Extended `manifest.json` Schema (Written Per Streaming Directory):**
```json
{
  "out_dir": "./data/lexq_pretrain_500m",
  "total_samples": 3421089,
  "total_approx_tokens": 500000412,
  "elapsed_secs": 112.4,
  "tokens_per_sec": 4448402.2,
  "dedup_hash": "xxh3_64",
  "dedup_rejects": 14822,
  "quota_rejects": 0,
  "verify_rejects": 94,
  "dedup_rejects_by_family": {"drt_unsolvable_trap": 412, "rag_two_doc_conflict": 1205},
  "verify_rejects_by_family": {"world_temporal_math": 19},
  "frozen_families": [],
  "stopped_early": false,
  "stop_reason": null,
  "pack_version": 1,
  "pack_payload_xxh3_64": "9f8c7a6b5e4d3c2b",
  "shards": ["shard_00000.txt.zst", "shard_00001.txt.zst"],
  "verify_shards": ["shard_00000.verify.jsonl.zst", "shard_00001.verify.jsonl.zst"],
  "by_pillar": {"P1": 855270, "P2": 513163, "P3": 1026328, "P4": 1026328},
  "by_family": {"drt_transitive_order": 122181},
  "by_tier": {"tier_1": 513163, "tier_2": 1026326, "tier_3": 1026326, "tier_4": 513163, "tier_5": 342111},
  "by_answer_style": {"natural": 1539490, "labeled": 1539490, "strict_structured": 342109},
  "by_style": {"dense_step": 3421089}
}
```

### 4.6 `QuotaTracker`, `xxh3_64` Deduplication & Auto-Freeze Semantics

- **`xxh3_64` Sliding Dedup Window:** `prompt_fingerprint(prompt)` trims outer ASCII whitespace, collapses internal ASCII whitespace runs to a single space (preserving case), and hashes via `xxh3_64` into two `IdentityHasher`-backed tables (`cur_hashes` + `prev_hashes`, `half_window = 2_000_000`, total `4,000,000` active hashes; collision probability `< 4.3e-7`).
- **Bucket Quota Cap:** Each `(family, difficulty_tier, template_id)` bucket is capped at `max_per_bucket = (est_samples / 45).max(1_000)`.
- **Rayon `16,384`-Sample Chunks & Auto-Freeze:** Before each chunk, an immutable `frozen_mask: u32` bitmask is passed to Rayon workers so frozen families are skipped with zero wasted work. Each worker returns `ChunkItem { accepted, verify_rejects: [u32; 18] }`. On acceptance, `consecutive_rejects_by_family[family]` resets to `0`. At **`>= 500`** consecutive rejects (dedup, quota, or verify) for a family, `QuotaTracker` appends that family to `frozen_families` and redistributes sampling weight across active unfrozen families.
- **Early-Stop Conditions:**
  - `stop_reason = "all_families_frozen"` when `frozen_families.len() == active_family_count` (never silently falls back to an unrelated family).
  - `stop_reason = "global_reject_limit"` when global `consecutive_rejects >= 5_000`.

---

## 5. Layer B — External Corpus Verification & Filtering (`lexq-cli filter`)

Use `lexq-cli filter` to deterministically verify and score external `.jsonl` or `.jsonl.zst` corpora with Rayon parallelism before mixing them into Bit4 training data.

### 5.1 Audit-First Workflow & Full Streaming Run

**Always audit the first 1,000 rows first** to inspect `reject_reasons` before launching a multi-million-row pass:

```bash
# Step 1: Audit first 1,000 rows
./target/release/lexq-cli filter \
  --input ./data/external_rag_nli.jsonl.zst \
  --out-pass /tmp/lexq_audit_pass.jsonl \
  --out-reject /tmp/lexq_audit_rej.jsonl \
  --min-prm 0.85 \
  --reject-first-error \
  --max-records 1000 \
  --pack ./data/lexq_pack.bin

# Step 2: Full streaming .jsonl.zst pass (zstd level 3, O(1) RAM)
./target/release/lexq-cli filter \
  --input ./data/external_rag_nli.jsonl.zst \
  --out-pass ./data/lexq_katman_b_pass.jsonl.zst \
  --out-reject ./data/lexq_katman_b_reject.jsonl.zst \
  --min-prm 0.85 \
  --reject-first-error \
  --pack ./data/lexq_pack.bin
```

### 5.2 Input Fields, Gate Rules, Output Fields & `FilterReport` Schema

**Accepted Input JSONL Fields:**
- `prompt` (optional string)
- `response` (required unless `final_answer` is provided)
- `final_answer` (optional string; fallback when full `response` is absent)
- `verifier_spec` (required `VerifierSpec` JSON object for the deterministic gate; missing triggers `MissingVerifierSpec`)
- `steps` (optional `list[str]`; when `len >= 2`, runs `score_lexq_steps`)
- `domain` (optional string)
- `family` (optional string)

**Gate Rules Applied Per Record:**
1. **Presence & Spec Check:** Missing `verifier_spec` -> reject `"MissingVerifierSpec"`. Missing both `response` and `final_answer` -> reject `"ParseFailure"`.
2. **Deterministic Verifier Gate (`verify_bytes`):** Runs `Anti-Swamp` format checks (`100% EN-only`, zero `<think>`, zero `\boxed{}`) and the `VerifierSpec` outcome check. Any failure rejects with the exact `LexqErrorKind` string (`"ForbiddenTag"`, `"NonEnglishText"`, `"ExactMismatch"`, `"SpanNotGrounded"`, `"SpanTooLong"`, `"ParametricLeak"`, `"ConstraintViolation"`, etc.).
3. **3-Axis PRM Gate (when `steps` has `>= 2` entries):**
   - With `--reject-first-error`: any `first_error_step` rejects immediately with its `LexqErrorKind` (`"StateViolation"`, `"UnitMismatch"`, `"SpanNotGrounded"`, `"ParametricLeak"`, `"NoProgress"`, `"ParseFailure"`, etc.).
   - If `prm_score < --min-prm` (default `0.85`): rejects with `"LowPrmScore"`.

**Appended Output Fields:**
- **Pass (`--out-pass`):** Preserves all original fields and appends `"lexq_prm_score": <0.0000..1.0000>` and `"lexq_verified": true`.
- **Reject (`--out-reject`, optional):** Preserves all original fields and appends `"reject_reason": "<LexqErrorKind | LowPrmScore | MissingVerifierSpec>"`.

**`FilterReport` JSON Schema (Printed to Stdout / Returned by `lexq.filter_dataset`):**
```json
{
  "total_records": 100000,
  "passed_records": 91420,
  "rejected_records": 8580,
  "elapsed_secs": 1.74,
  "reject_reasons": {
    "SpanNotGrounded": 3120,
    "ParametricLeak": 1840,
    "ExactMismatch": 2110,
    "LowPrmScore": 1290,
    "ForbiddenTag": 220
  }
}
```

---

## 6. RLVR, 3-Axis PRM & Online Hard-Example Mining (`lexq-py`)

### 6.1 Complete Python API, C-ABI `ctypes` & WASM Summary

All C-ABI functions in `crates/py/src/lib.rs` wrap execution in `std::panic::catch_unwind`, return UTF-8 JSON/JSONL strings freed via `lexq_free_str`, and share a process-local `OnceLock<Mutex<HashMap<PackCacheKey, (Arc<KnowledgePack>, Arc<PackGenIndex>)>>>` cache (recovering cleanly from poisoned mutexes via `.unwrap_or_else(|e| e.into_inner())`) so RLVR training loops never re-mmap or re-verify `lexq_pack.bin`.

Every high-level Python wrapper calls `_raise_if_cabi_error` (raising `ValueError` on invalid specs/args/corrupt payloads or `RuntimeError` on `UnsupportedInMilestone`, FFI panics, or I/O errors) rather than returning raw `{"error": ...}` dicts. All language-aware Python functions accept `lang: str = "en"`.

| Python API (`crates/py/python/lexq`) | Underlying C-ABI Symbol (`crates/py/src/lib.rs`) | NULL / Default Behavior & Return |
| :--- | :--- | :--- |
| `verify_response(response: str, spec: dict \| str, lang: str = "en") -> dict` | `lexq_verify_response_lang` (`lexq_verify_response`) | Returns `VerifyResult` JSON `{outcome_ok, prm_score, format_ok, error_kind, first_error_step}`. |
| `verify_batch(items: list[dict], lang: str = "en") -> list[dict]` | `lexq_verify_batch_jsonl_lang` (`lexq_verify_batch_jsonl`) | Each line `{"response":str,"verifier_spec":{...},"steps":[str]?,"lang":str?}`; Rayon parallel `verify_with_steps_lang`, returns `[VerifyResult, ...]`. |
| `score_prm(steps: list[str], spec: dict \| str \| None = None, lang: str = "en") -> dict` | `lexq_score_prm_lang_json` (`lexq_score_prm_json`) | Accepts JSON array or `" \|\| "` string (`steps == None` / `NULL` -> `""`); `spec == None` uses structural checks; returns `{first_error_step, overall_score, steps}`. |
| `compute_grpo_reward(response: str, spec: dict \| str, steps: list[str] \| None = None, lang: str = "en") -> dict` | `lexq_compute_grpo_reward_lang_json` (`lexq_compute_grpo_reward_json`) | `steps == None` treated as `""` (`steps = []`); returns `{reward, outcome_ok, format_ok, prm_score, first_error_step, error_kind}`. For direct-output `ConstraintBundle` / `StrictJsonSchema`, empty `steps` yields `prm_score = 1.0` when `outcome_ok && format_ok`. |
| `audit_dataset(input_path: str, mode: str \| None = None, verify_manifest: str \| None = None, max_records: int \| None = None, lang: str = "en") -> dict` | `lexq_audit_dataset_lang_json` (`lexq_audit_dataset_json`) | Audits `.jsonl[.zst]`, `.txt[.zst]`, or `.chatml[.zst]` shards (plus optional `.verify.jsonl[.zst]` manifest); returns `AuditReport`. |
| `filter_dataset(input_path, out_pass, out_reject=None, min_prm=0.85, reject_first_error=True, max_records=None, pack_path=None, lang="en") -> dict` | `lexq_filter_dataset_lang_json` (`lexq_filter_dataset_json`) | Active Layer-B verifier + PRM gate (validates `pack_path` via `KnowledgePack::open` if provided); NULL/0 defaults: `out_reject=None`, `max_records=0 -> None`, `pack_path=None`; returns `FilterReport`. |
| `pack_info(pack_path: str) -> dict` | `lexq_pack_info_json` | Active `PackHeader` + section stats JSON (`entity_count`, `claim_count`, `wiki_doc_count`, etc.). |
| `prompt_fingerprint(prompt: str) -> int` | `lexq_prompt_fingerprint` | Returns 64-bit `xxh3_64` normalized prompt fingerprint. |
| `diagnose_and_coach(response: str, spec: dict \| str, steps: list[str] \| None = None, lang: str = "en") -> dict` | `lexq_diagnose_and_coach_lang_json` (`lexq_diagnose_and_coach_json`) | Returns zero-token-leak `CoachHint` JSON (`needs_coaching`, `error_kind`, `first_error_step`, `coach_prompt`, `answer_leaked`). |
| `generate_drill(family, tier=3, count=6, seed=42, shard_id=0, mode="rlvr", exclude_fps=None, pack_path=None, lang="en") -> list[dict]` | `lexq_generate_drill_jsonl_lang` (`lexq_generate_drill_jsonl`) | Generates targeted unseen drill items excluding `exclude_fps`; returns `list[dict]`. |
| `mine_hard_examples(failed_rules=None, failed_domains=None, count=32, seed=42, shard_id=0, pack_path=None, lang="en") -> list[dict]` | `lexq_mine_hard_jsonl_lang` (`lexq_mine_hard_jsonl`) | Forces `rlvr` mode; returns `list[dict]`. |
| `generate_samples(count=32, seed=42, shard_id=0, domain="mixed", mode="pretrain", pack_path=None, curriculum="balanced", tiers=None, families=None, split="all", lang="en") -> list[dict]` | `lexq_generate_jsonl_v3` (`lexq_generate_jsonl[_ex\|_v2]`) | Returns parsed `list[dict]` (`SyntheticSample`). |
| `generate_stream(out_dir, target_tokens=10_000_000, shard_tokens=5_000_000, seed=42, start_shard_id=0, domain="mixed", format="textbook", mode="pretrain", curriculum="balanced", compress="zstd", pack_path=None, tiers=None, families=None, split="all", lang="en") -> dict` | `lexq_generate_stream_json_v3` (`lexq_generate_stream_json[_ex\|_v2]`) | Streams `O(1)` RAM shards + `manifest.json`; returns `StreamManifest` dict. |
| `generate_lessons(pack_path, count=8, seed=2026, shard_id=0, split="all", core_first=True, lang="en", bridge_pack_path=None) -> list[dict]` | `lexq_generate_lessons_jsonl_v2` (`lexq_generate_lessons_jsonl`) | Generates 512–1024-token cross-topic lessons (with optional EN↔TR `bridge_pack_path`); returns `list[dict]`. |
| `generate_lesson_stream(out_dir, pack_path, target_tokens=1_000_000, shard_tokens=1_000_000, seed=2026, start_shard_id=0, split="all", core_first=True, compress="zstd", lang="en", bridge_pack_path=None) -> dict` | `lexq_generate_lesson_stream_json_v2` (`lexq_generate_lesson_stream_json`) | Streams lesson shards + companion `.verify.jsonl[.zst]` manifests; returns `StreamManifest` dict. |
| `open_episode_shard(path)` -> `EpisodeShard` | `lexq_decode_episode_bin_json` | Zero-copy `mmap` + `memoryview` reader with strict `.lxep` v1 validation (`schema_version == 1`, `index_offset == 64`, `payload_offset == 64 + ep_count * 40`, `payload_offset + payload_len == len(view)`, record bounds checks, and exceptions on corrupt records in `__getitem__`). |
| `generate_episodes(...)` / `write_episode_shard(...)` | `lexq_generate_episodes_jsonl` / `lexq_write_episodes_lxep` | Generates `WorldEpisode` v1 JSONL batches or writes `.lxep` binary shards. |
| `generate_curriculum_episodes(spec: dict)` | `lexq_generate_curriculum_episodes_jsonl` | Runs Stage 2D `CurriculumSpec` generator; returns `(episodes, report)`. |
| `audit_episode(episode)` / `verify_semantic_state(...)` / `score_twin_probe(orig_ok, variants)` | `lexq_audit_episode_json` / `lexq_verify_semantic_iso_json` / `lexq_score_twin_probe_json` | Structural/span audit, anchored semantic-state isomorphism, and strict Twin Probe scoring. |
| *(Internal FFI cleanup)* | `lexq_free_str(ptr: *mut c_char)` | Frees C string allocated by `lexq-py`. |

`crates/py/python/lexq/tutor.py` provides `MasteryExamSession(..., lang="en")`, `TutorRewardConfig`, `TurnOutcome`, and `DistillRecord` (with direct-output `ConstraintBundle` / `StrictJsonSchema` exemption via `spec.get("kind")`, `FAILED_NO_DRILLS` guard, and `distill_records` staged until `PASSED_MASTERY` / `PASSED_CLEAN`). `crates/py/python/lexq/rlvr.py` provides `RolloutItem` and `RLVRCurriculumLoop(..., lang="en")` for tracking per-tag failure counts and invoking `mine_hard_examples` automatically every RLVR step/epoch.

In `crates/wasm/src/lib.rs`, `lexq-wasm` preserves all 10 core browser exports and exposes 3 additive multilingual exports: `wasm_generate_drill_lang`, `wasm_verify_response_lang`, and `wasm_diagnose_and_coach_lang`.

### 6.2 `VerifierSpec` Wire Variants (All 11) & `LexqErrorKind` (All 17)

Every `VerifierSpec` JSON object uses `{"kind": "<Variant>", ...}` parsed by `lexq-verify`'s zero-dependency parser:

1. `ExactLabel { expected, allowed_labels, case_sensitive }` — Normalized exact match; rejects multi-label hedging (`ExactMismatch`).
2. `ExactIntOrYear { expected, allow_year_suffix, min_val, max_val }` — Comma-stripped integer; `BC`/`BCE` -> historical `-N` (`0` -> `ParseFailure`); `AD`/`CE` stripped.
3. `ExactEntityAlias { canonical, aliases, case_sensitive }` — Matches `canonical` or `aliases`; rejects multi-entity hedging (`AliasMismatch`).
4. `OrderedList { expected, allow_alias_per_slot, require_strict_order }` — Numbered/comma/arrow list; exact length + slot alignment (`OrderMismatch`).
5. `KeyValueMap { expected, aliases, require_all_keys }` — JSON object or `k: v` lines; exact key set + values (`SchemaViolation` / `ExactMismatch`).
6. `NliWithSpan { label, passage, gold_spans, max_span_chars, max_passage_ratio, forbidden_leak_terms }` — Verbatim/overlap grounded NLI (`Supported | Refuted | NotMentioned`).
7. `AbstentionCheck { should_abstain, expected_answer, aliases, abstention_phrases, passage, forbidden_leak_terms }` — Leak-free abstention vs extractive QA.
8. `StrictJsonSchema { required_keys, allow_extra_keys, exact_values }` — Zero-dep RFC 8259 validator; rejects markdown/prose wrappers in `StrictStructured` (`SchemaViolation`).
9. `ConstraintBundle { min_words, max_words, exact_sentences, min_sentences, max_sentences, exact_items, must_include, must_exclude, require_acrostic, require_sorted, ending_punct }` — Full-text & numbered-list constraints (`ConstraintViolation`).
10. `ExactQty { expected_num, expected_den, unit, rel_tol_num, rel_tol_den, abs_tol_num, abs_tol_den, allow_equivalent_units }` — Exact `i128` rational & `DimVec` comparison (`UnitMismatch` / `ExactMismatch`).
11. `ConflictPairCheck { claim_a, claim_b, conflict_attr, doc_a, doc_b, allow_aliases_a, allow_aliases_b }` — Attributed two-doc conflict verification (`ConflictPairMismatch`).

**`LexqErrorKind` Values:** `None`, `ForbiddenTag`, `NonEnglishText`, `ParseFailure`, `FormatViolation`, `ExactMismatch`, `AliasMismatch`, `OrderMismatch`, `SchemaViolation`, `ConstraintViolation`, `UnitMismatch`, `SpanNotGrounded`, `SpanTooLong`, `ParametricLeak`, `ConflictPairMismatch`, `NoProgress`, `StateViolation`.

**CLI Spot-Verification (`lexq-cli verify` & `lexq-cli prm`):**
```bash
# Verify a single response against a VerifierSpec JSON (with optional --steps and --lang en|tr, or batch via --jsonl)
./target/release/lexq-cli verify \
  --spec-json '{"kind":"ExactLabel","expected":"Lyon","allowed_labels":["Paris","Lyon"],"case_sensitive":false}' \
  --response "not Paris, it is Lyon" \
  --lang en

# Score multi-step checkpoints via 3-axis PRM
./target/release/lexq-cli prm "Constraint: B is after A -> [A, B]. || Constraint: C is after B -> [A, B, C]." \
  --spec-json '{"kind":"OrderedList","expected":["A","B","C"],"allow_alias_per_slot":[[],[],[]],"require_strict_order":true}'
```

### 6.3 Negation-Safe Extraction, `NliWithSpan` Anti-Hack & `ConstraintBundle` Rules

#### Negation-Safe RLVR Extractor (`extract_rlvr_answer`)
- **Variant Exemptions:**
  - `NliWithSpan`: parsed as `(label, span)` via JSON `{"verdict","span"}` or `Verdict:`/`Final verdict:`/`Answer:` + `Span:`/`Evidence:` (outer quotes stripped).
  - `AbstentionCheck`: checks abstention phrases on final answer/short response + `forbidden_leak_terms` across the **entire `response`**.
  - `ConstraintBundle`: evaluates the **entire `response`** directly with zero tail stripping.
- **Priority 1 (Explicit Final Anchor — all remaining variants):** Scans bottom-up for `Final answer:`, `Answer:`, `Result:`, `Final verdict:`, `Verdict:` (case-insensitive) or `{...}` JSON for `StrictJsonSchema` / `KeyValueMap`.
- **Priority 2 (Negation-Safe Tail Clause Fallback):**
  1. Slices after the last discourse pivot (`"therefore,"`, `"thus,"`, `"hence,"`, `"so,"`, `"rather,"`, `"instead,"`, `"it is"`).
  2. Strips trailing negated clauses (`", not ..."`, `"; not ..."`, `" rather than ..."`, `" instead of ..."`) — e.g., `"Therefore, it is Lyon, not Paris."` -> **`"Lyon"`**.
  3. Discards any leading negated segment prior to a contrastive pivot (`", it is "`, `"; rather, "`, `", instead "`) — e.g., **`"not Paris, it is Lyon"` -> `"Lyon"`**.
  4. Rejects purely negated tails (`"Therefore, the answer is not Paris."` -> `Err(ExactMismatch)`) and multi-candidate ambiguous tails (`Err(ExactMismatch)`).

#### `NliWithSpan` Anti-Hack & `ParametricLeak` Rules
- **Span Caps:** Defaults `max_span_chars = 220`, `max_passage_ratio = 0.45`.
  - When `passage.len() >= 160`: `span` MUST satisfy BOTH `span.len() <= 220` AND `span.len() / passage.len() <= 0.45` (`SpanTooLong` otherwise).
  - When `passage.len() < 160`: **`max_passage_ratio` is bypassed**, and `span` must satisfy `span.len() <= passage.len().min(220)` AND contain **`<= 1` sentence** (`SpanTooLong` otherwise).
- **Grounding (`Supported | Refuted`):** Collapses ASCII whitespace and checks that `span` appears verbatim in `passage` AND either contains/matches a `gold_spans` substring OR achieves **`>= 0.80` normalized token overlap** (`|tokens(span) ∩ tokens(gold)| / max(|tokens(span)|, |tokens(gold)|) >= 0.80`) (`SpanNotGrounded` otherwise).
- **`NotMentioned` & `ParametricLeak`:** `NotMentioned` requires empty/`NONE` span; quoting any passage span OR emitting any `forbidden_leak_terms` anywhere in the **entire `response`** (case-insensitive ASCII word-bounded) immediately fails with **`ParametricLeak`**.

#### `ConstraintBundle` Deterministic Word & Sentence Rules
- **Word Counting (`count_words_bytes`):**
  - `–` (`U+2013`) and `—` (`U+2014`) act as space separators (`"Paris—Lyon"` = **`2 words`**).
  - Internal ASCII hyphens (`"well-known"`) and apostrophes (`"don't"`) stay **`1 word`**; spaced dashes (`"well - known"`) = `2 words`. Numbers/decimals (`"3.14"`, `"1,250"`) = **`1 word`**. Pure-punctuation tokens (`"--"`, `"..."`) are ignored.
- **Sentence Counting (`count_sentences_bytes`):**
  - Terminal `.`, `!`, `?` (collapsing `...`, `?!`, `!!` as 1 boundary), EXCLUDING: (1) decimals/versions (`3.14`, `v0.1`), (2) closed abbreviations (`mr`, `mrs`, `ms`, `dr`, `prof`, `sr`, `jr`, `st`, `vs`, `etc`, `fig`, `eq`, `no`, `inc`, `ltd`, `corp`, `jan`, `feb`, `mar`, `apr`, `aug`, `sep`, `sept`, `oct`, `nov`, `dec`), (3) multi-period acronyms `([A-Za-z]\.){2,}` (`U.S.`, `a.m.`, `B.C.`, `Ph.D.`, `e.g.`, `i.e.`), and (4) single uppercase initials (`J. K. Rowling`). Trailing text with `>= 1` word adds `+1`.
- **Numbered-List Items (`exact_items.is_some()`):** Splits non-empty lines, requires and strips leading `"N. "`, `"N) "`, or `"- "` markers before evaluating per-item word bounds, banned words/chars, `require_sorted`, and `require_acrostic` (first ASCII letter of each stripped item).

### 6.4 3-Axis PRM & GRPO Composite Reward Contract

**`score_lexq_steps(steps, spec)` Rules:**
- **Zero Free Credit (`< 2` steps):** If `steps.len() < 2`, `prm_score = 0.0` (never `1.0`).
- **Pre-Checks:** `<think>`/`\boxed{}` or non-EN -> `soundness = 0.0` (`ForbiddenTag` / `NonEnglishText`). Empty/unparseable checkpoint -> `soundness = 0.0` (`ParseFailure`). Identical normalized checkpoint to prior step -> `soundness = 1.0, progress = 0.0, bridgeability = 1.0, error_kind = NoProgress` (scores **`0.0`**).
- **Per-Pillar Transitions:** P1 (`State:` / `Constraint:`) checks binding/slot consistency & `delta_bindings`; P2 (`Rule:` / `State:`) checks polarity, `(Agent, Action, Patient)` role tuple, & supersense disjointness; P3 (`Bridge:` / `Date delta:` / `Unit:`) checks 2-hop bridge, `days_from_civil`, & exact rational unit algebra; P4 (`Span:` / `Check:`) checks verbatim passage grounding & zero `ParametricLeak`.
- **Score Aggregation:**
  - If `first_error_step = Some(idx)` (`soundness < 0.5`): `overall_score = idx / num_transitions` (strict sequential prefix credit).
  - Otherwise: `mean` over transitions where `NoProgress` = `0.0` and real transitions = `0.7 * soundness + 0.2 * progress + 0.1 * bridgeability`.

**GRPO Composite Reward Snippet (Copy-Paste Ready for Bit4 RLVR Trainers):**

```python
import lexq

def compute_lexq_bit4_reward(
    response: str,
    verifier_spec: dict,
    reasoning_steps: list[str] | None = None,
) -> dict:
    r"""
    GRPO-safe composite reward in [0.0, 1.0]:
      - 0.0 immediate hard gate on format violations (<think>, \boxed{}, non-EN)
      - 0.0 PRM credit when < 2 steps or only NoProgress/no-op steps exist
      - Correct outcome: 0.70 + 0.30 * effective_prm
      - Wrong outcome:   min(0.02, 0.02 * effective_prm)
    """
    v = lexq.verify_response(response, verifier_spec)
    if not v["format_ok"]:
        return {
            "reward": 0.0,
            "outcome_ok": False,
            "format_ok": False,
            "prm_score": 0.0,
            "first_error_step": v["first_error_step"],
            "error_kind": v["error_kind"],
        }

    effective_prm = 0.0
    first_err = v["first_error_step"]
    err_kind = v["error_kind"]

    if reasoning_steps and len(reasoning_steps) >= 2:
        prm = lexq.score_prm(reasoning_steps, verifier_spec)
        first_err = prm["first_error_step"]
        if first_err is not None and first_err < len(prm["steps"]):
            err_kind = prm["steps"][first_err]["error_kind"]
        has_real_progress = any(
            s["soundness"] >= 0.5 and s["progress"] > 0.2 and s["error_kind"] != "NoProgress"
            for s in prm["steps"]
        )
        if has_real_progress:
            effective_prm = float(prm["overall_score"])

    if v["outcome_ok"]:
        total_reward = 0.70 + 0.30 * effective_prm
    else:
        total_reward = min(0.02, 0.02 * effective_prm)

    return {
        "reward": total_reward,
        "outcome_ok": v["outcome_ok"],
        "format_ok": True,
        "prm_score": effective_prm,
        "first_error_step": first_err,
        "error_kind": err_kind,
    }
```

*(Note: `lexq.compute_grpo_reward(response, verifier_spec, reasoning_steps)` executes this exact formula in Rust via `lexq_compute_grpo_reward_json` with zero Python overhead.)*

### 6.5 Closed-Loop `RLVRCurriculumLoop` & `mine_hard_examples` Across All 18 Families

In RLVR training, record failed rollout `rule_tags` / `family` names and `domain` slices (`logic`, `ling`, `world`, `rag`), then invoke `mine_hard_examples` (or `RLVRCurriculumLoop`) to replenish the prompt replay buffer with `rlvr`-formatted hard tasks targeting Bit4's weakest skills:

```python
from lexq.rlvr import RLVRCurriculumLoop, RolloutItem

loop = RLVRCurriculumLoop(
    pack_path="./data/lexq_pack.bin",
    seed=9001,
    batch_size=256,
)

# Log rollout outcomes from any subset of the 18 families across Pillars 1-4
loop.record_outcomes([
    RolloutItem(family="drt_schedule_grid", domain="logic", error_kind="StateViolation"),
    RolloutItem(family="drt_unsolvable_trap", domain="logic", error_kind="ExactMismatch"),
    RolloutItem(family="constraint_strict_json", domain="logic", error_kind="SchemaViolation"),
    RolloutItem(family="natlog_monotonicity", domain="ling", error_kind="ExactMismatch"),
    RolloutItem(family="syntax_isomorphism", domain="ling", error_kind="AliasMismatch"),
    RolloutItem(family="lex_sense_contrast", domain="ling", error_kind="ExactMismatch"),
    RolloutItem(family="commonsense_conflict", domain="ling", error_kind="StateViolation"),
    RolloutItem(family="world_temporal_math", domain="world", error_kind="ExactMismatch"),
    RolloutItem(family="world_two_hop_graph", domain="world", error_kind="AliasMismatch"),
    RolloutItem(family="world_quant_compare", domain="world", error_kind="UnitMismatch"),
    RolloutItem(family="rag_claim_verify", domain="rag", error_kind="SpanTooLong"),
    RolloutItem(family="rag_extractive_qa", domain="rag", error_kind="ParametricLeak"),
    RolloutItem(family="rag_two_doc_conflict", domain="rag", error_kind="ConflictPairMismatch"),
])

# Generates 256 verified RLVR-formatted hard examples weighted by observed failures
hard_batch = loop.sample_hard_batch(shard_id=1)
```

Direct standalone call covering all 18 families via `failed_rules` / `failed_domains`:

```python
import lexq

hard_batch = lexq.mine_hard_examples(
    failed_rules={
        "drt_transitive_order": 2, "drt_entity_state": 3, "drt_schedule_grid": 5,
        "drt_unsolvable_trap": 4, "constraint_numbered_list": 2, "constraint_strict_json": 4,
        "constraint_multi_rule": 3, "natlog_monotonicity": 5, "syntax_isomorphism": 3,
        "lex_sense_contrast": 3, "commonsense_conflict": 4, "world_clean_summary": 2,
        "world_temporal_math": 5, "world_two_hop_graph": 4, "world_quant_compare": 4,
        "rag_claim_verify": 6, "rag_extractive_qa": 5, "rag_two_doc_conflict": 5,
    },
    failed_domains={"logic": 3, "ling": 4, "world": 4, "rag": 6},
    count=256,
    seed=9001,
    shard_id=1,
    pack_path="./data/lexq_pack.bin",
)
```

---

## 7. Bit4 Multi-Stage Training & Dilution Recipes

### 7.1 Recommended Dilution & Stage Recipe

Because `lexq` teaches crisp `0-KV` symbolic state tracking, linguistic monotonicity/disambiguation, exact world-fact temporal/unit reasoning, and leak-free grounded RAG without polluting base language fluency, mix it using these exact dilution bounds:

| Bit4 Stage | Source / Tool | Recommended Config | Dilution Share | Objective |
| :--- | :--- | :--- | :---: | :--- |
| **1. Faz 2 Base Pretraining** | `lexq-cli gen` (Layer A) | `--domain mixed --format textbook --mode pretrain --curriculum balanced` (`45/45/10` Natural/Labeled/Structured, `0%` Boxed) | **`5–15%`** of total tokens | Instill `0-KV` state checkpoints, grounded factuality, unit/date precision, and monotonicity without overpowering natural prose fluency. |
| **2. Layer-B Open Corpus Mix** | `lexq-cli filter` (Layer B) | `--min-prm 0.85 --reject-first-error` | Remainder of natural/RAG mix | Purge ungrounded claims, parametric leaks, and broken multi-step traces from external NLI/QA/instruction datasets. |
| **3. Dedicated Organ SFT** | `lexq-cli gen` (Layer A) | `--domain mixed --format chatml --mode rlvr --curriculum hard` | **`30–35%`** of organ batch | Specialize Bit4's linguistic/RAG/constraint organ on hard multi-constraint JSON/list adherence, two-doc conflict attribution, and exact abstention. |
| **4. Online RLVR + PRM Loop** | `lexq-py` C-ABI | `compute_grpo_reward`, `verify_batch`, `score_prm`, `mine_hard_examples` | **`30–35%`** of RLVR rollouts (targeted hard replay) | Sub-millisecond GRPO outcome + 3-axis PRM shaping (`0.70 + 0.30 * effective_prm`), zero-hack span/leak enforcement, and adaptive failure mining. |

### 7.2 Failure-Mode Diagnostic & Recovery Table

| Symptom / Error Observed | Root Cause | Immediate Fix / Operational Recovery |
| :--- | :--- | :--- |
| `reward == 0.0` with `error_kind = "ForbiddenTag"` | Model emitted `<think>`, `</think>`, `<thinking>`, `</thinking>`, or `\boxed{...}` | Keep `0.0` GRPO gate active; verify SFT dataset was generated by `lexq` (never `qedx` boxed traces) and confirm `--mode rlvr` prompt anchor instructions are included. |
| `error_kind = "ParametricLeak"` on `NotMentioned` / `AbstentionCheck` | Model cited a passage span on `NotMentioned` or leaked memorized entity facts from `forbidden_leak_terms` | Increase sampling weight for `rag_claim_verify` and `rag_extractive_qa` in `mine_hard_examples`; ensure full `response` (not just tail) is passed to `verify_response` / `compute_grpo_reward`. |
| `error_kind = "SpanTooLong"` on `NliWithSpan` | Model copied whole passage (`> 220` chars or `> 0.45` ratio, or `> 1` sentence on `< 160` char passages) | Do **not** raise `max_passage_ratio`; reinforce minimal verbatim clause spans in SFT (`--mode rlvr`) and mine `rag_claim_verify`. |
| `ExactMismatch` on `"not Paris, it is Lyon"` vs `"not Paris"` | Model output includes contrastive negation | Confirm `lexq-verify` is up to date: `"not Paris, it is Lyon"` and `"Lyon, not Paris"` extract `"Lyon"`; pure `"not Paris"` correctly fails as `ExactMismatch`. |
| Model drops reasoning steps to game GRPO | Trainer defaulted `prm_score = 1.0` when `len(steps) < 2` or counted `NoProgress` lines | Use `lexq.compute_grpo_reward` directly (`< 2` steps -> `prm_score = 0.0` except direct-output `ConstraintBundle`/`StrictJsonSchema`, `NoProgress` -> `0.0`, wrong-answer cap `min(0.02, 0.02 * effective_prm)`). |
| `manifest.json` reports `stopped_early: true` (`all_families_frozen` or `global_reject_limit`) | Small finite entity/wiki pool exhausted (`>= 500` consecutive rejects/family or `5,000` global) | Expected safe termination (never loops forever or duplicates prompts). Increase dump coverage in `lexq_pack.bin`, increase `--shard`, or lower `--target-tokens` for that finite slice. |
| `{"error":"UnsupportedInMilestone","milestone_required":2}` or CLI exit code `2` | Calling M2/M3 `filter_dataset`, `pack_info`, or `--domain ling/world/rag` on a Milestone 1 build | Verify current milestone gate first; build M2/M3 only after passing all preceding milestone exit gates (§2). |
| `PackError::ChecksumMismatch` / `AlignmentMismatch` / `OverlappingSections` | Corrupted, truncated, non-atomic, or incompatible `lexq_pack.bin` | Rebuild pack via `lexq-cli ingest` (writes `lexq_pack.bin.tmp` and atomically renames); inspect with `lexq-cli pack-info`. |
| High `ParseFailure` / `MissingVerifierSpec` during `lexq-cli filter` | Input JSONL lacks `verifier_spec` or uses mismatched field names | Run the `--max-records 1000` audit pass first, inspect `--out-reject`, and normalize input rows to `response`/`final_answer` + `verifier_spec` before the full `.jsonl.zst` pass. |
