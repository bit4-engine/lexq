# `lexq` Engineering Specification & System Architecture (`LEXQ_SPEC.md`)

**Version:** `0.1.0` (Implementation-Ready Architecture & Contracts)  
**Target Repository:** `/Users/mapletechnologies/Desktop/big_projects/lexq`  
**Sister Parity Reference:** `qedx` / `qedx-gen v2` (read-only operational & ABI parity; zero compile-time coupling)  
**Target Consumer:** `Bit4` (232 MB / `0-KV` context models, Pretrain Layer A/B, SFT, and GRPO/RLVR loops)

> **Scope Note (Current Repo State):** This document specifies the core 4-Pillar RLVR/SFT/Pretrain architecture. The workspace has since grown to **7 crates** (adding `lexq-wasm`), native bilingual **EN + TR** support (`lexq-core::tr_morph` with spoken foreign `-e`/`-x` phonology), cross-topic lessons (`lesson-gen`), and the architecture-agnostic **`WorldEpisode` v1 / `.lxep` / Stage 2D** semantic universe (`episode-*`). For those contracts, see [WORLD_EPISODE_INTEGRATION_SPEC.md](WORLD_EPISODE_INTEGRATION_SPEC.md) and [MAYA_INTEGRATION_HANDOFF.md](MAYA_INTEGRATION_HANDOFF.md).

---

## 1. Overview, Standalone Repository & Dependency DAG

`lexq` is a pure-Rust, zero-LLM-teacher dataset synthesis, corpus filtering, deterministic verification, and Process Reward Model (PRM) / GRPO reward engine for **English Symbolic Logic, Constraints, Linguistic Reasoning, Grounded World Knowledge, and Extractive RAG**. It complements `qedx` (STEM) for `Bit4` training without sharing a Cargo workspace or runtime dependency.

### 1.1 Standalone Repository Contract (`lexq/` Decoupled from `qedx/`)

- **Independent Workspace:** `lexq` resides in its own standalone repository at `/Users/mapletechnologies/Desktop/big_projects/lexq/Cargo.toml` (`resolver = "3"`, `edition = "2024"`, `version = "0.1.0"`, `license = "MIT OR Apache-2.0"`).
- **Zero `qedx` / `qedx-units` Coupling:** `lexq` MUST NEVER be listed as a member of `qedx/Cargo.toml` and MUST NEVER depend on `qedx-units`, `qedx-core`, or any `qedx-*` crate. This guarantees fast, self-contained compilation on remote CPU/GPU compute pods (`cargo build --release -p lexq-cli -p lexq-py`) and preserves independent versioning.
- **Self-Contained Domain Engines:** Exact civil-date arithmetic (`lexq-core::datetime`) and exact rational SI/world dimensional unit arithmetic (`lexq-core::units`) are implemented directly inside `lexq-core` using `i128`/`u128` rationals and Hinnant civil-day integers with zero IEEE-754 `f64` conversion drift.
- **`qedx-gen v2` Operational Parity:** Preserves the `qedx-gen v2` streaming & RLVR architecture:
  - `O(1)` RAM `.zst` streaming at `16,384` samples/chunk via Rayon, `256 KiB` `BufWriter`, and `zstd` level 3.
  - Shard naming (`shard_NNNNN.{txt,chatml,jsonl}[.zst]`) + extended `manifest.json`.
  - 2-generation `4,000,000`-entry sliding deduplication window (`QuotaTracker`) with bucket caps and finite-pool auto-freeze.
  - Layer-B `filter` corpus gate, `ctypes` `cdylib` Python bridge (`LEXQ_LIB_PATH`), and closed-loop `mine_hard_examples`.

### 1.2 Workspace Lint Policy (`unsafe_code = "deny"`) & Crate Topology

In `lexq/Cargo.toml`:

```toml
[workspace]
resolver = "3"
members = [
  "crates/core",
  "crates/ingest",
  "crates/verify",
  "crates/gen",
  "crates/cli",
  "crates/py",
  "crates/wasm",
]

[workspace.package]
edition = "2024"
version = "0.1.0"
license = "MIT OR Apache-2.0"

[workspace.lints.rust]
unsafe_code = "deny"
```

Using `unsafe_code = "deny"` at the workspace level allows pure-safe crates to enforce `#![forbid(unsafe_code)]` at crate root while permitting strictly scoped `#[allow(unsafe_code)]` only on `memmap2::Mmap::map` (`lexq-core/src/pack/mmap.rs`) and the `extern "C"` FFI boundary (`lexq-py/src/lib.rs`).

| Directory | Package | `unsafe_code` Policy | Core Responsibilities |
| :--- | :--- | :--- | :--- |
| `crates/core` | `lexq-core` | Workspace `deny`; `#[allow(unsafe_code)]` scoped strictly to `memmap2::Mmap::map` in `src/pack/mmap.rs` (zero other `unsafe`) | Shared enums/configs, `SplitMix64` RNG, `xxh3_64` streaming prompt fingerprinting, `memmap2` CSR `KnowledgePack` reader & upfront validator, `units` exact rational SI/world normalizer, `datetime` BCE-aligned proleptic Gregorian calendar, `text` EN allowlist + deterministic word/sentence counter |
| `crates/ingest` | `lexq-ingest` | `#![forbid(unsafe_code)]` | Streaming ETL builders compiling raw Wikidata, EN Wikipedia Leads, WordNet 3.1, Kaikki Wiktionary EN, and ConceptNet 5.7 EN dumps into atomic `lexq_pack.bin` + `pack_stats.json` (M1 schema-only stub; M2 Wiki/Wikidata; M3 WordNet/Kaikki/ConceptNet) |
| `crates/verify` | `lexq-verify` | `#![forbid(unsafe_code)]` | Zero-allocation hot-path verifier (`verify_sample`, `verify_response`, `verify_bytes`), all 11 `VerifierSpec` variants + zero-dep recursive-descent JSON wire parser, `VerifyResult`, 3-axis PRM (`score_lexq_steps`), GRPO composite reward (`compute_grpo_reward`), negation-safe RLVR extractor (`extract_rlvr_answer`) |
| `crates/gen` | `lexq-gen` | `#![forbid(unsafe_code)]` | 4-pillar synthetic data factory (18 families across Pillars 1–4), exact CSP solver, `QuotaTracker` (`xxh3_64` 4M sliding window + `>= 500` consecutive-reject auto-freeze), `O(1)` RAM `.zst` streaming writer, `filter_dataset` Layer-B gate, `mine_hard_examples` |
| `crates/cli` | `lexq-cli` | `#![forbid(unsafe_code)]` | CLI entrypoint (`gen`, `lesson-gen`, `verify`, `prm`, `filter`, `audit`, `coach`, `eval-set`, `eval-score`, `ingest`, `pack-info`, `bench`, `episode-{gen,audit,eval,bench,depth-bench,curriculum,fixture-pack}`) |
| `crates/py` | `lexq-py` | `#[allow(unsafe_code)]` on `extern "C"` FFI boundary in `src/lib.rs` | `crate-type = ["cdylib", "rlib"]` C-ABI with `std::panic::catch_unwind`, process-local `KnowledgePack` cache, and Python `ctypes` wrapper at `crates/py/python/lexq/{__init__.py, tutor.py, rlvr.py}` |
| `crates/wasm` | `lexq-wasm` | `allow (FFI)` | `wasm-bindgen` browser runtime (`10` core exports + `3` additive `*_lang` exports: `wasm_generate_drill_lang`, `wasm_verify_response_lang`, `wasm_diagnose_and_coach_lang`) |

### 1.3 Acyclic Dependency DAG

```
                     +-------------+
                     |  lexq-core  |  (memmap2 0.9, bytemuck 1.21, xxhash-rust 0.8 [xxh3])
                     +------+------+
                            |
          +-----------------+-----------------+
          |                                   |
          v                                   v
   +------+------+                     +------+------+
   | lexq-verify |  (zero extra deps)  | lexq-ingest |  (serde, serde_json, flate2, bzip2, zstd)
   +------+------+                     +------+------+
          |                                   |
          +----------------+   +--------------+
                           |   |
                           v   |
                    +------+---+--+
                    |  lexq-gen   |  (rayon 1.12, zstd 0.13, xxhash-rust 0.8 [xxh3])
                    +------+------+
                           |
             +-------------+-------------+
             |                           |
             v                           v
      +------+------+             +------+------+
      |  lexq-cli   |             |   lexq-py   |  (cdylib + rlib, ctypes wrapper)
      +-------------+             +-------------+
```

Pinned third-party dependencies in `lexq/Cargo.toml`:
- `memmap2 = "0.9"` (`lexq-core`)
- `bytemuck = { version = "1.21", features = ["derive"] }` (`lexq-core`)
- `xxhash-rust = { version = "0.8", features = ["xxh3"] }` (`lexq-core`, `lexq-gen`)
- `rayon = "1.12"` (`lexq-gen`, `lexq-verify` optional batch helper or `lexq-py` parallel batch dispatch)
- `zstd = "0.13"` (`lexq-gen`, `lexq-ingest`)
- `serde = { version = "1.0", features = ["derive"] }`, `serde_json = "1.0"`, `flate2 = "1.0"`, `bzip2 = "0.5"` (`lexq-ingest` only; **strictly excluded from `lexq-verify` and `lexq-core`** so the verification hot path remains zero-dependency).

---

## 2. Core Runtime (`lexq-core`) & Anti-Swamp Invariants

### 2.1 Shared Configuration & Domain Enums

All shared wire enums serialize as lowercase `snake_case` strings, with three explicit wire-format exceptions: `Pillar` serializes as uppercase `"P1" | "P2" | "P3" | "P4"` (matching `jsonl` `"pillar"` and `manifest.json` `"by_pillar"`), while `LexqErrorKind` and `VerifierSpec` variants serialize in `PascalCase` (matching `qedx-verify` parity):

- **`Pillar`:** `Logic` (`"P1"`), `Ling` (`"P2"`), `World` (`"P3"`), `Rag` (`"P4"`).
- **`Domain`:** `Mixed` (`"mixed"`), `Logic` (`"logic"`), `Ling` (`"ling"`), `World` (`"world"`), `Rag` (`"rag"`).
- **`FamilyId` (18 variants):**
  - P1: `DrtTransitiveOrder`, `DrtEntityState`, `DrtScheduleGrid`, `DrtUnsolvableTrap`, `ConstraintNumberedList`, `ConstraintStrictJson`, `ConstraintMultiRule`
  - P2: `NatlogMonotonicity`, `SyntaxIsomorphism`, `LexSenseContrast`, `CommonsenseConflict`
  - P3: `WorldCleanSummary`, `WorldTemporalMath`, `WorldTwoHopGraph`, `WorldQuantCompare`
  - P4: `RagClaimVerify`, `RagExtractiveQa`, `RagTwoDocConflict`
- **`DifficultyTier`:** `Tier1 = 1`, `Tier2 = 2`, `Tier3 = 3`, `Tier4 = 4`, `Tier5 = 5`.
- **`CurriculumProfile`:** `Easy`, `Pretrain`, `Balanced`, `Hard`, `Stage0`, `Stage1`, `Stage2`, `Stage3`, `Stage4`.
- **`PackSplit`:** `All`, `Train`, `Eval` (`--split` deterministic holdout isolation for P1 skins/acrostics and pack entities/docs).
- **`OutputFormat`:** `Textbook`, `ChatMl`, `Jsonl`.
- **`AnswerStyle`:** `Natural`, `Labeled`, `StrictStructured` (**zero `Boxed` variant**).
- **`TraceStyle`:** `DenseStep`, `VerifyAndCite`, `ContradictionSearch`, `BridgeTrace`.
- **`GenMode`:** `Pretrain`, `Sft`, `Rlvr`.
- **`Compression`:** `Zstd`, `None`.
- **`PackError`:** `Io`, `TooSmall`, `BadMagic`, `UnsupportedVersion`, `UnsupportedEndianness`, `ChecksumMismatch`, `Overflow`, `OutOfBounds`, `DuplicateSection`, `MissingSection`, `OverlappingSections`, `AlignmentMismatch`, `InvalidUtf8`, `InvalidCsrRange`, `InvalidForeignIndex`, `UnsupportedInMilestone`.
- **`DateError`:** `ZeroYearForbidden`, `OutOfRangeYear`, `InvalidMonth`, `InvalidDay`, `InsufficientPrecision`.
- **`UnitError`:** `UnknownUnit`, `DimensionMismatch`, `InvalidNumber`, `DivisionByZero`, `Overflow`, `AffineScaleUnsupported`.

### 2.2 Deterministic PRNG (`SplitMix64`)

All generation, salt retry, template rotation, and distractor sampling use a pure-Rust `SplitMix64` state machine:

```
state = state.wrapping_add(0x9E37_79B9_7F4A_7C15)
z = state
z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB)
out = z ^ (z >> 31)
```

- **Stream Derivation:** Each `(seed, shard_id, sample_slot, retry_salt)` tuple initializes an independent stream via `SplitMix64::from_coords(seed, shard_id, sample_slot, retry_salt)` by folding coordinates through consecutive `SplitMix64` mixing rounds (domain-separated constants `0xD6E8_FEB8_6659_FD93` and `0xA076_1D64_78BD_642F`).
- **Unbiased Bounded Sampling:** `gen_range_u64(bound)` uses Lemire's division-free nearly-unbiased rejection method (`(x as u128 * bound as u128)`), guaranteeing bit-for-bit reproducibility across x86_64 and Apple Silicon ARM64.

### 2.3 Deduplication Hash Decision: `xxh3_64` (Rejected: `FNV-1a`)

**Locked Decision:** Prompt deduplication (`QuotaTracker`), `AliasRec.norm_xxh3_64`, and `lexq_pack.bin` payload checksums (`PackHeader.payload_xxh3_64`) use **`xxh3_64`** (`xxhash-rust = { version = "0.8", features = ["xxh3"] }`). **`FNV-1a` is explicitly rejected.**

| Evaluation Axis | `xxh3_64` (Locked) | `FNV-1a` (Rejected) | Engineering Impact in `lexq` |
| :--- | :--- | :--- | :--- |
| **Templated Prompt Avalanche** | Full 64-bit SMHasher avalanche across arbitrary prefix/middle/suffix edits | Byte-serial `(h ^ b) * 0x100000001b3`; weak low-bit diffusion when differing bytes sit inside 80–150 B framing | `lexq` prompts share identical instruction wrappers around 10–40 B entity/constraint deltas; `xxh3_64` eliminates bucket clustering |
| **Throughput** | `20–30 GB/s` (AVX2 / NEON / SSE2 wide-lane SIMD) | `~1.2 GB/s` (serial loop dependency per byte) | `15–25x` faster on 200–1,500 B RAG/DRT prompts; dedup stays `< 1%` of generation time |
| **4M Window Collision Bound** | $(4 \times 10^6)^2 / 2^{65} \approx 4.34 \times 10^{-7}$ (`< 1` false collision per `2.3M` full windows), uniform | Theoretical bound same, but structural template bias degrades effective entropy | Zero measurable false dedup drops on 1B–2B token runs |
| **Zero-Alloc Streaming** | `Xxh3::new()` fed `[u8; 256]` stack chunks after whitespace collapse | Byte loop, no SIMD | `prompt_fingerprint(&str) -> u64` performs **zero heap allocations** |

**Exact `prompt_fingerprint(prompt: &str) -> u64` Specification:**
1. Trim leading and trailing ASCII whitespace (`b' ' | b'\t' | b'\n' | b'\r'`).
2. Iterate bytes in a single pass, collapsing any contiguous run of ASCII whitespace (`b' '`, `b'\t'`, `b'\n'`, `b'\r'`) into a single `b' '` byte while preserving ASCII letter case and punctuation verbatim.
3. Buffer normalized bytes into a fixed `[u8; 256]` stack array and flush into `Xxh3::update(&buf[..n])`, finishing with `hasher.digest()`.
4. `cur_hashes` and `prev_hashes` in `QuotaTracker` use `HashSet<u64, BuildHasherDefault<IdentityHasher>>` (`IdentityHasher` writes the `u64` directly as its hash without re-hashing).

### 2.4 Anti-Swamp Invariants (Enforced by Generators and `lexq-verify`)

Every generated sample and verified RLVR rollout must satisfy five non-negotiable Anti-Swamp invariants:

1. **`100% EN-Only` (`is_valid_en_text`):**
   - **Allowed Codepoints:**
     - ASCII printable `U+0020..=U+007E` and newline `U+000A` (`\n`).
     - Closed typographic/math/currency allowlist: `–` (`U+2013`), `—` (`U+2014`), `‘` (`U+2018`), `’` (`U+2019`), `“` (`U+201C`), `”` (`U+201D`), `…` (`U+2026`), `°` (`U+00B0`), `±` (`U+00B1`), `×` (`U+00D7`), `÷` (`U+00F7`), `≤` (`U+2264`), `≥` (`U+2265`), `≠` (`U+2260`), `≈` (`U+2248`), `µ`/`μ` (`U+00B5`/`U+03BC`), `€` (`U+20AC`), `£` (`U+00A3`).
     - Latin-1 accented letters `U+00C0..=U+00FF` (excluding `U+00D7` `×` and `U+00F7` `÷` already covered above) permitted strictly inside ingested proper nouns, titles, and entity aliases (e.g., `José`, `Zürich`, `Champs-Élysées`).
   - **Strictly Forbidden:** CJK, Cyrillic, Arabic, Hebrew, Devanagari, Hangul, Kana, emojis, control characters (`< 0x20` other than `\n`, including `\r` and `\t` in finalized text), `U+FFFD` replacement chars, raw HTML/XML entities (`&amp;`, `&nbsp;`, `&quot;`, `&#`), and Wiki markup (`[[`, `]]`, `{{`, `}}`, `<ref>`).
   - Violation yields `format_ok = false`, `error_kind = LexqErrorKind::NonEnglishText`.

2. **Zero `<think>` Tags:**
   - Case-insensitive substring rejection of `<think>`, `</think>`, `<thinking>`, and `</thinking>` anywhere in `prompt`, `response`, or `final_answer`.
   - In `lexq-verify`: forces `format_ok = false`, `error_kind = LexqErrorKind::ForbiddenTag`, `prm_score = 0.0`, and `compute_grpo_reward = 0.0`.

3. **Zero `\boxed{}` Spam (`0%` vs `qedx` `18%`):**
   - Unlike `qedx` (which uses `41% Natural / 41% Labeled / 18% Boxed` for LaTeX STEM compatibility), `lexq` enforces **`0%` Boxed**:
     - `--mode pretrain | sft`: `45% Natural / 45% Labeled / 10% Strict Structured`.
     - `--mode rlvr`: `90% Labeled / 10% Strict Structured / 0% Natural`.
   - Any `\boxed{` substring (or `\boxed `) anywhere in `prompt`, `response`, or `final_answer` sets `format_ok = false`, `error_kind = LexqErrorKind::ForbiddenTag`, `prm_score = 0.0`, and `compute_grpo_reward = 0.0`.

4. **`0-KV`-Friendly Single-Delta Atomic Checkpoints:**
   - Designed for `Bit4` (232 MB / `0-KV` sliding-context models). Every multi-step trace (`steps.len() >= 2`) uses `Dense-Step` checkpoints:
     - **Line length cap:** `<= 28 words` per reasoning line (checked via `count_words_bytes`).
     - **Explicit structured prefixes:** `Step N:`, `State:`, `Constraint:`, `Rule:`, `Bridge:`, `Date delta:`, `Unit:`, `Span:`, `Check:`.
     - **Single-delta progression:** Each transition resolves `delta = 1` atomic obligation (or `<= 2` bindings in tier-4/5 CSP compaction) and keeps active bindings/unresolved constraints visible locally so a `0-KV` model never needs long-range implicit state recall.

5. **Zero-Poisoning Gate:**
   - No `SyntheticSample` may be marked `verified = true` or emitted to `.zst` shards, stdout, JSONL, or Python callers unless:
     `res.outcome_ok && res.format_ok && (steps.len() < 2 || res.prm_score >= 1.0 - 1e-9)`.
   - Failed candidates increment `verify_rejects_by_family[family]` and re-roll `retry_salt` up to `12` retries per slot before counting as a reject against `QuotaTracker`.

### 2.5 Self-Contained Calendar Math (`lexq-core::datetime`)

`lexq-core::datetime` implements BCE-aligned proleptic Gregorian civil-day arithmetic with zero external crate dependencies:

- **Historical Year Convention:** All public inputs, `ClaimRec` fields, and `ExactIntOrYear` values use **historical years**:
  - `year > 0` represents `year CE` (`+1` = `1 CE`, `+2026` = `2026 CE`).
  - `year < 0` represents `|year| BCE` (`-1` = `1 BCE`, `-44` = `44 BCE`).
  - `year == 0` is **strictly forbidden** (`DateError::ZeroYearForbidden`, or `LexqErrorKind::ParseFailure` in verifier).
- **Astronomical Shift & Hinnant Formula:**
  - Before applying Howard Hinnant's proleptic Gregorian `days_from_civil`, convert `hist_year` to `astro_year`:
    ```
    astro_year = if hist_year < 0 { hist_year + 1 } else { hist_year }
    ```
    Thus `1 BCE` (`-1`) maps to astronomical `0` (a leap year in proleptic Gregorian), `2 BCE` (`-2`) maps to `-1`, etc.
  - Leap-year rule on `astro_year`: `(astro_year % 4 == 0 && astro_year % 100 != 0) || (astro_year % 400 == 0)`.
  - Month days validated (`1..=12`, February `29` iff leap `astro_year`).
  - Hinnant shift (`y = astro_year - (m <= 2) as i64`, `era = y.div_euclid(400)`, `yoe = y.rem_euclid(400)`, `doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1`, `doe = yoe * 365 + yoe / 4 - yoe / 100 + doy`, `days = era * 146097 + doe - 719468`).
  - **Key Invariant Check:** `days_from_civil(1, 1, 1) - days_from_civil(-1, 1, 1) == 366` days (exact `1 BCE` leap year span), and `completed_years((-1, 1, 1), (1, 1, 1)) == 1` historical year (no phantom year `0`).
- **Completed Years & Precision Rules:**
  - `completed_years((y1, m1, d1), (y2, m2, d2))`:
    `age = astro_y2 - astro_y1 - i32::from((m2, d2) < (m1, d1))`.
  - When either claim has only year precision (`date_has_month == 0`), year-difference questions emit exact `astro_y2 - astro_y1` (explicitly phrased as calendar-year difference) and **suppress** completed-age comparisons on boundary pairs (`astro_y2 - astro_y1` where exact month/day could shift the result by 1).

### 2.6 Self-Contained Rational Units (`lexq-core::units`)

`lexq-core::units` implements exact `i128`/`u128` dimensional quantity normalization without `qedx-units` or `f64`:

- **Dimensional Vector:** `DimVec([i8; 7])` representing exponents of `[Mass (kg), Length (m), Time (s), Current (A), Temperature (K), Amount (mol), LuminousIntensity (cd)]`.
- **Exact Quantity Representation:** `RationalQty { num: i128, den: u128, dim: DimVec, affine_offset_num: i128, affine_offset_den: u128 }` (reduced by `gcd(|num|, den)`, `den > 0`).
- **Affine Temperature Semantics:**
  - `K`: scale `1/1`, offset `0/1`
  - `°C` / `C` / `degC` / `celsius`: scale `1/1`, offset `27315/100` (`+273.15 K`)
  - `°F` / `F` / `degF` / `fahrenheit`: scale `5/9`, offset `45967/180` (`T_K = (T_F + 459.67) * 5/9`, so `32 °F == 0 °C == 273.15 K` exact)
  - Affine units (`°C`, `°F`) are rejected in compound multiplication/division (`UnitError::AffineScaleUnsupported` / `UnitMismatch`).
- **Pinned Exact Unit Constants (All Non-SI Constants Rational & Unambiguous):**

| Symbol(s) | Meaning | `DimVec` `[M,L,T,I,Θ,N,J]` | Exact SI Factor (Num / Den) |
| :--- | :--- | :--- | :--- |
| `kg`, `g`, `mg`, `ug` | Kilogram, gram, mg, µg | `[1,0,0,0,0,0,0]` | `1`, `1/1000`, `1/10^6`, `1/10^9` kg |
| `lb`, `oz` | Avoirdupois pound, ounce | `[1,0,0,0,0,0,0]` | `45_359_237 / 100_000_000` kg, `1/16 lb` |
| `ton`, `short_ton` | **US short ton (2,000 lb)** | `[1,0,0,0,0,0,0]` | `90_718_474 / 100_000` kg (`907.18474 kg`) |
| `tonne`, `t`, `metric_ton` | Metric tonne | `[1,0,0,0,0,0,0]` | `1_000 / 1` kg |
| `long_ton`, `imp_ton` | Imperial long ton (2,240 lb) | `[1,0,0,0,0,0,0]` | `10_160_469_088 / 10_000_000` kg (`1016.0469088 kg`) |
| `m`, `km`, `cm`, `mm`, `um` | SI length | `[0,1,0,0,0,0,0]` | `1`, `1000`, `1/100`, `1/1000`, `1/10^6` m |
| `in`, `ft`, `yd`, `mi`, `nmi` | Inch, foot, yard, statute mile, nautical mile | `[0,1,0,0,0,0,0]` | `254/10000`, `3048/10000`, `9144/10000`, `1_609_344/1000`, `1852/1` m |
| `AU`, `ly`, `pc` | Astronomical unit, light-year, parsec | `[0,1,0,0,0,0,0]` | `149_597_870_700`, `9_460_730_472_580_800`, `96_939_420_213_600_000 / 3141592653589793 * ...` -> pinned `pc = 30_856_775_814_913_673 / 1` m (IAU 2012 exact `648000/π AU` rationalized to 1 m integer precision for `16`-digit exactness, or `AU`-ratio `648_000 / pi` avoided; pinned integer `30_856_775_814_913_673 m`) |
| `m^2`, `km^2`, `ha`, `acre` | Area (`m²`, `km²`, hectare, acre) | `[0,2,0,0,0,0,0]` | `1`, `1_000_000`, `10_000`, `40_468_564_224 / 10_000_000` m² |
| `m^3`, `L`, `mL` | Cubic meter, liter, milliliter | `[0,3,0,0,0,0,0]` | `1`, `1/1000`, `1/1_000_000` m³ |
| `gal`, `us_gal` | **US liquid gallon (231 in³)** | `[0,3,0,0,0,0,0]` | `3_785_411_784 / 1_000_000_000_000` m³ (`3.785411784 L`) |
| `imp_gal`, `uk_gal` | Imperial gallon | `[0,3,0,0,0,0,0]` | `454_609 / 100_000_000` m³ (`4.54609 L`) |
| `s`, `ms`, `min`, `hour`, `h`, `day`, `d` | Second, ms, minute, hour, day | `[0,0,1,0,0,0,0]` | `1`, `1/1000`, `60`, `3600`, `86_400` s |
| `year`, `yr` | **Julian year (rates/physics)** | `[0,0,1,0,0,0,0]` | `31_557_600 / 1` s (`365.25 days`, strictly separate from calendar `civil_year` deltas) |
| `m/s`, `km/h`, `mph`, `knots`, `kn` | Speed | `[0,1,-1,0,0,0,0]` | `1`, `10/36`, `1_609_344 / 3_600_000`, `1852 / 3600` m/s |
| `Pa`, `kPa`, `bar`, `atm`, `psi` | Pressure | `[1,-1,-2,0,0,0,0]` | `1`, `1000`, `100_000`, `101_325`, `689_475_729_316_836 / 100_000_000_000` Pa (`lb*g_n/in^2` exact `g_n=9.80665`) |
| `J`, `kJ`, `MJ`, `kWh`, `cal`, `kcal` | Energy | `[1,2,-2,0,0,0,0]` | `1`, `1000`, `1_000_000`, `3_600_000`, `4184/1000`, `4184` J |
| `W`, `kW`, `MW`, `hp` | Power (mech. hp = `550 ft*lbf/s`) | `[1,2,-3,0,0,0,0]` | `1`, `1000`, `1_000_000`, `745_699_871_582_270_22 / 100_000_000_000_000` W |

- **Unit Table Registry ID (`unit_id: u16` in `ClaimRec`):** `0 = Dimensionless`, `1..=67` map deterministically to canonical table slots above (`1 = kg`, `2 = g`, `3 = tonne`, `4 = ton`, `5 = long_ton`, `6 = lb`, `7 = oz`, `8 = mg`, `9 = ug`, `10 = m`, `11 = km`, `12 = cm`, `13 = mm`, `14 = mi`, `15 = ft`, `16 = yd`, `17 = in`, `18 = nmi`, `19 = AU`, `20 = ly`, `21 = pc`, `22 = um`, `25 = m^2`, `26 = km^2`, `27 = ha`, `28 = acre`, `30 = m^3`, `31 = L`, `32 = mL`, `33 = gal`, `34 = imp_gal`, `39 = ms`, `40 = s`, `41 = min`, `42 = hour`, `43 = day`, `44 = year`, `45 = m/s`, `46 = km/h`, `47 = mph`, `48 = knots`, `50 = Pa`, `51 = kPa`, `52 = bar`, `53 = atm`, `54 = psi`, `55 = J`, `56 = kJ`, `57 = kWh`, `58 = cal`, `59 = kcal`, `60 = W`, `61 = kW`, `62 = MW`, `63 = K`, `64 = degC`, `65 = degF`, `66 = MJ`, `67 = hp`).

### 2.7 Text, Word/Sentence Rules & `a`/`an` Agreement (`lexq-core::text`)

- `is_valid_en_text(bytes: &[u8]) -> bool` enforces the §2.4 allowlist in a single UTF-8 byte scan with zero heap allocations.
- `count_words_bytes` and `count_sentences_bytes` (specified in §5.4) live in `lexq-core::text` so both `lexq-gen` (`0-KV` `<= 28 words/line` checks and `ConstraintBundle` target construction) and `lexq-verify` evaluate the **exact same algorithm**.
- `indefinite_article(word: &str, starts_vowel_hint: Option<bool>) -> &'static str`:
  - Uses `starts_vowel_hint` (from `WnLemmaRec` / `KaikkiEntryRec`) when present.
  - Otherwise checks an explicit English phonetic exception prefix table:
    - `"an"` despite consonant letter: `hour`, `honest`, `honor`, `honour`, `heir`, `herb` (US), plus single-letter spelled initials `f`, `h`, `l`, `m`, `n`, `r`, `s`, `x` when uppercase acronyms (e.g., `an FBI`, `an MIT`, `an SQL`).
    - `"a"` despite vowel letter: `uni` (`university`, `uniform`, `union`, `unit`, `unique`, `unicorn`), `use` (`user`, `useful`, `usual`), `eu` (`European`, `euro`), `one` (`one-`), `once`, `u-` (`U-turn`), `ukulele`.
  - Default fallback: `"an"` iff first ASCII alphabetic character is in `{a, e, i, o, u}`.

---

## 3. Plain `memmap2` CSR Knowledge Pack (`lexq_pack.bin`) & Ingestion (`lexq-ingest`)

**Explicit Rejection of `rkyv`:** `lexq_pack.bin` MUST NOT use `rkyv`, `bincode`, or pointer-swizzled deserialization. It is a plain, versioned, little-endian `memmap2` file backed by `#[repr(C)]` `bytemuck::Pod + Zeroable` Compressed Sparse Row (CSR) record arrays and a flat UTF-8 string arena.

### 3.1 Binary File Layout

```
Offset
0x0000  +--------------------------------------------------------------------+
        | PackHeader (128 bytes, #[repr(C)], 8-byte aligned)                 |
0x0080  +--------------------------------------------------------------------+
        | SectionEntry[0 .. section_count - 1] (32 bytes each, align 8)      |
        +--------------------------------------------------------------------+
        | Zero-byte padding to next 8-byte boundary                          |
        +--------------------------------------------------------------------+
        | Section 1: StringArena (align 1, raw UTF-8 bytes)                  |
        +--------------------------------------------------------------------+
        | Zero-byte padding to 8-byte boundary                               |
        +--------------------------------------------------------------------+
        | Section 2..N: CSR Record Tables (align 8, Pod + Zeroable structs)  |
        |   - WikidataEntities (EntityRec, 40 B)                             |
        |   - WikidataAliases (AliasRec, 16 B)                               |
        |   - WikidataClaims (ClaimRec, 32 B)                                |
        |   - PropertyMeta (PropertyMetaRec, 32 B)                           |
        |   - WikiDocs (WikiDocRec, 32 B)                                    |
        |   - WikiSentences (WikiSentRec, 16 B)                              |
        |   - WnSynsets (WnSynsetRec, 24 B)                                  |
        |   - WnLemmas (WnLemmaRec, 16 B)                                    |
        |   - WnHyperEdges (WnHyperEdge, 8 B)                                |
        |   - KaikkiEntries (KaikkiEntryRec, 24 B)                           |
        |   - KaikkiSenses (KaikkiSenseRec, 16 B)                            |
        |   - ConceptNetEdges (CnEdgeRec, 32 B)                              |
EOF     +--------------------------------------------------------------------+
```

### 3.2 `PackHeader`, `SectionEntry` & `PackedStr`

#### `PackHeader` (128 bytes, `#[repr(C)]`, `Pod + Zeroable`)

| Offset | Field | Type | Value / Semantics |
| :--- | :--- | :--- | :--- |
| `0x00` | `magic` | `[u8; 4]` | `*b"LEXQ"` (`0x5158454C` LE) |
| `0x04` | `format_version` | `u32` | `1` |
| `0x08` | `endian_bom` | `u32` | `0x0102_0304` (rejects with `PackError::UnsupportedEndianness` on mismatch) |
| `0x0C` | `flags` | `u32` | Bitmask: `bit 0 = WIKIDATA`, `bit 1 = WIKIPEDIA_LEADS`, `bit 2 = WORDNET`, `bit 3 = KAIKKI`, `bit 4 = CONCEPTNET` |
| `0x10` | `build_timestamp_unix` | `u64` | Unix epoch seconds of pack creation |
| `0x18` | `payload_xxh3_64` | `u64` | `xxh3_64(&mmap[128..file_len])`, verified unconditionally on `KnowledgePack::open` |
| `0x20` | `section_count` | `u32` | Number of `SectionEntry` records at `0x0080` (`1..=13`) |
| `0x24` | `reserved_u32` | `u32` | `0` |
| `0x28` | `entity_count` | `u64` | Count of `EntityRec` rows |
| `0x30` | `claim_count` | `u64` | Count of `ClaimRec` rows |
| `0x38` | `wiki_doc_count` | `u64` | Count of `WikiDocRec` rows |
| `0x40` | `wn_synset_count` | `u64` | Count of `WnSynsetRec` rows |
| `0x48` | `kaikki_entry_count` | `u64` | Count of `KaikkiEntryRec` rows |
| `0x50` | `cn_edge_count` | `u64` | Count of `CnEdgeRec` rows |
| `0x58` | `string_arena_bytes` | `u64` | Exact byte length of `StringArena` |
| `0x60..0x80` | `reserved_tail` | `[u64; 4]` | Zeroed (`[0; 4]`) |

#### `SectionEntry` (32 bytes, `#[repr(C)]`, `Pod + Zeroable`)

| Offset | Field | Type | Semantics |
| :--- | :--- | :--- | :--- |
| `0x00` | `kind` | `u32` | `1=StringArena`, `2=WikidataEntities`, `3=WikidataAliases`, `4=WikidataClaims`, `5=PropertyMeta`, `6=WikiDocs`, `7=WikiSentences`, `8=WnSynsets`, `9=WnLemmas`, `10=WnHyperEdges`, `11=KaikkiEntries`, `12=KaikkiSenses`, `13=ConceptNetEdges` |
| `0x04` | `align` | `u32` | `1` for `StringArena` (`kind == 1`), `8` for all CSR record tables (`kind == 2..=13`) |
| `0x08` | `offset` | `u64` | Byte offset from file start (`offset >= dir_end`, `offset % align == 0`) |
| `0x10` | `byte_len` | `u64` | Exact byte length of section payload |
| `0x18` | `elem_count` | `u64` | Element count (`byte_len` for `StringArena`, `byte_len / size_of::<Rec>()` for tables) |

#### `PackedStr(u64)` Bit-Field Encoding
- **Bits `0..40` (`raw & 0x0000_00FF_FFFF_FFFF`):** Byte offset into `StringArena` (up to `1 TiB`).
- **Bits `40..64` (`raw >> 40`):** Byte length (up to `16 MiB - 1`).
- Sentinel empty string: `PackedStr(0)` (`offset = 0, len = 0`).

### 3.3 All 12 `#[repr(C)]` `Pod + Zeroable` CSR Record Schemas

Every CSR record struct is `#[repr(C)]`, derives `bytemuck::Pod + bytemuck::Zeroable`, has size a multiple of `8` bytes, and contains zero implicit compiler padding.

1. **`EntityRec` (40 bytes)** — Wikidata item (`WikidataEntities`, `kind = 2`):
   - `qid_num: u64` (numeric Q-ID, e.g. `Q90 -> 90`)
   - `label: PackedStr` (8 B, EN canonical label)
   - `alias_start: u32`, `alias_len: u32` (CSR range into `WikidataAliases`)
   - `claim_start: u32`, `claim_len: u32` (CSR range into `WikidataClaims`)
   - `type_mask: u32` (`PERSON=1<<0`, `PLACE=1<<1`, `ORG=1<<2`, `WORK=1<<3`, `EVENT=1<<4`, `TAXON=1<<5`, `CHEMICAL=1<<6`, `ASTRONOMY=1<<7`, `LANGUAGE=1<<8`, `AWARD=1<<9`, `SPORT_TEAM=1<<10`, `PRODUCT=1<<11`)
   - `pop_score: u32` (sitelink count)
2. **`AliasRec` (16 bytes)** — Wikidata EN alias (`WikidataAliases`, `kind = 3`):
   - `alias: PackedStr` (8 B)
   - `norm_xxh3_64: u64` (lowercased, ASCII-whitespace-collapsed `xxh3_64` of alias)
3. **`ClaimRec` (32 bytes)** — Wikidata statement (`WikidataClaims`, `kind = 4`):
   - `prop_pid: u32` (numeric P-ID, e.g. `P569 -> 569`)
   - `val_kind: u8` (`0=EntityIdx`, `1=Int`, `2=ScaledDecimal`, `3=DateIso`, `4=Qty`, `5=Str`)
   - `val_flags: u8` (`bit 0 = date_has_month`, `bit 1 = date_has_day`, `bit 2 = historical_bce`)
   - `unit_id: u16` (`0 = dimensionless`, else `lexq-core::units` registry ID)
   - `val_a: i64`:
     - `EntityIdx`: `EntityRec` index (`0..entities.len()`)
     - `Int`: exact `i64`
     - `ScaledDecimal`: signed mantissa (`value = val_a * 10^(-val_b)`)
     - `DateIso`: packed historical date **`((year as i64) << 16) | ((month as i64) << 8) | (day as i64)`** where `year: i32` MUST be widened to `i64` **before** left-shifting so negative BCE years do not shift-overflow or sign-corrupt. Unpacked via `year = (val_a >> 16) as i32`, `month = ((val_a >> 8) & 0xFF) as u8`, `day = (val_a & 0xFF) as u8`. `year == 0` forbidden (`-N` = `N BCE`).
     - `Qty`: numerator (scaled if `val_b` is denominator)
     - `Str`: raw `PackedStr.0` bits (validated as `PackedStr` during pack check if `val_kind == 5`)
   - `val_b: i64` (decimal scale exponent, quantity denominator `>= 1`, or `0`)
   - `qual_str: PackedStr` (8 B, optional qualifier string or `0`)
4. **`PropertyMetaRec` (32 bytes)** — Curated Wikidata property metadata (`PropertyMeta`, `kind = 5`):
   - `pid: u32`
   - `domain_mask: u32` (applicable `EntityRec.type_mask` bits)
   - `label: PackedStr` (8 B)
   - `trigger_keywords: PackedStr` (8 B, pipe-delimited e.g. `"born|birthplace|native of|born in"`)
   - `range_kind: u8` (`0..=5` matching `ClaimRec.val_kind`)
   - `is_functional: u8` (`1` = single-valued functional property safe for distinct-value negation, `0` = set-valued)
   - `is_temporal: u8` (`1` = date/temporal property, `0` otherwise)
   - `_pad: [u8; 5]` (zeroed)
5. **`WikiDocRec` (32 bytes)** — EN Wikipedia Lead document (`WikiDocs`, `kind = 6`):
   - `page_id: u64`
   - `title: PackedStr` (8 B)
   - `entity_idx: u32` (`EntityRec` index, or `u32::MAX` if unlinked)
   - `sent_start: u32`, `sent_len: u32` (CSR range into `WikiSentences`)
   - `cat_mask: u32` (broad topic bitmask aligned with `EntityRec.type_mask`)
6. **`WikiSentRec` (16 bytes)** — EN Wikipedia Lead sentence (`WikiSentences`, `kind = 7`):
   - `text: PackedStr` (8 B)
   - `doc_idx: u32` (back-reference to `WikiDocRec`)
   - `sent_ord: u16` (0-based sentence index within lead)
   - `flags: u16` (`bit 0 = has_year_or_date`, `bit 1 = has_number_or_qty`, `bit 2 = has_proper_noun`)
7. **`WnSynsetRec` (24 bytes)** — WordNet 3.1 synset (`WnSynsets`, `kind = 8`):
   - `synset_offset: u32`
   - `pos: u8` (`0=n, 1=v, 2=a, 3=r, 4=s`)
   - `supersense: u8` (WordNet 45 lexicographer file IDs `0..=44`)
   - `flags: u8` (`bit 0 = is_concrete`, `bit 1 = is_monosemous_dominant`)
   - `hyper_len: u8` (number of hypernym edges starting at `hyper_start`)
   - `lemma_start: u32`, `lemma_len: u32` (CSR range into `WnLemmas`)
   - `hyper_start: u32` (CSR start into `WnHyperEdges`)
   - `antonym_synset_idx: u32` (`u32::MAX` if none)
8. **`WnLemmaRec` (16 bytes)** — WordNet lemma entry (`WnLemmas`, `kind = 9`):
   - `lemma: PackedStr` (8 B)
   - `synset_idx: u32`
   - `sense_rank: u8` (`1`-based rank within WordNet for this lemma)
   - `sense_freq_pct: u8` (`0..=100` corpus tag-frequency share of this sense for the lemma)
   - `starts_vowel_sound: u8` (`0 | 1`)
   - `lemma_sense_count: u8` (total WordNet senses for this lemma string, saturated at `255`)
9. **`WnHyperEdge` (8 bytes)** — WordNet hypernym edge (`WnHyperEdges`, `kind = 10`):
   - `parent_synset_idx: u32`
   - `rel_kind: u32` (`0 = hypernym`, `1 = instance_hypernym`)
10. **`KaikkiEntryRec` (24 bytes)** — Kaikki Wiktionary EN entry (`KaikkiEntries`, `kind = 11`):
    - `word: PackedStr` (8 B)
    - `sense_start: u32`, `sense_len: u32` (CSR range into `KaikkiSenses`)
    - `morph_flags: u32` (`bit 0 = action_transitive_verb`, `bit 1 = stative_verb`, `bit 2 = phrasal_verb`, `bit 3 = starts_vowel_sound`, `bit 4 = countable`, `bit 5 = uncountable`, `bit 6 = irregular_plural`)
    - `pos: u8` (`0=noun, 1=verb, 2=adj, 3=adv`)
    - `is_en_only: u8` (`1` required)
    - `_pad: [u8; 2]` (zeroed)
11. **`KaikkiSenseRec` (16 bytes)** — Kaikki sense (`KaikkiSenses`, `kind = 12`):
    - `gloss: PackedStr` (8 B)
    - `tags_mask: u32` (grammatical/semantic tag bitmask)
    - `wn_synset_idx: u32` (`u32::MAX` if unmapped)
12. **`CnEdgeRec` (32 bytes)** — ConceptNet 5.7 EN edge (`ConceptNetEdges`, `kind = 13`):
    - `subj: PackedStr` (8 B)
    - `obj: PackedStr` (8 B)
    - `subj_wn_synset: u32` (`u32::MAX` if unmapped)
    - `obj_wn_synset: u32` (`u32::MAX` if unmapped)
    - `rel: u8` (`0=IsA, 1=CapableOf, 2=UsedFor, 3=AtLocation, 4=HasProperty, 5=PartOf, 6=Causes, 7=MadeOf, 8=Antonym, 9=DistinctFrom, 10=NotCapableOf, 11=NotHasProperty, 12=NotUsedFor`)
    - `flags: u8` (`bit 0 = disjoint_supersense_verified`)
    - `weight_q100: u16` (scaled weight `>= 100`, i.e., `weight >= 1.0`)
    - `edge_id_hash: u32` (`xxh3_64` lower 32 bits for deterministic sort/dedup)

### 3.4 `KnowledgePack::open` Safety, Overflow & CSR Validation Invariants

1. **Atomic Write-Then-Rename Precondition:** `lexq-ingest` writes `lexq_pack.bin.tmp`, calls `sync_all()`, and atomically renames to `lexq_pack.bin`. `lexq-core::pack::mmap` opens the finalized immutable file read-only via `Mmap::map(&file)` (with `#[allow(unsafe_code)]` scoped solely to that call).
2. **Header & Integrity Check:**
   - Reject `file_len < 128` (`PackError::TooSmall`).
   - Verify `magic == *b"LEXQ"` (`BadMagic`), `format_version == 1` (`UnsupportedVersion`), `endian_bom == 0x0102_0304` (`UnsupportedEndianness`).
   - Compute `xxh3_64(&mmap[128..])` and require equality with `header.payload_xxh3_64` (`ChecksumMismatch`).
3. **Checked Arithmetic & Section Directory Validation:**
   - `dir_bytes = (header.section_count as u64).checked_mul(32)` and `dir_end = 128u64.checked_add(dir_bytes)` (`Overflow` / `OutOfBounds` if `dir_end > file_len`).
   - Reject unknown `SectionEntry.kind` or duplicate `kind` (`DuplicateSection`).
   - Require `SectionKind::StringArena` (`kind == 1`) to be present (`MissingSection`).
   - For every section: check `offset >= dir_end`, `offset % (align as u64) == 0`, `offset.checked_add(byte_len) <= Some(file_len)`, `elem_count.checked_mul(size_of::<Rec>() as u64) == Some(byte_len)`.
   - Sort section byte intervals `[offset, offset + byte_len)` and reject any overlap (`prev.end > curr.start` -> `OverlappingSections`).
   - Cast record slices with `bytemuck::try_cast_slice` (`AlignmentMismatch` if slice alignment fails).
4. **Upfront `PackedStr` UTF-8 & CSR Foreign-Index Validation:**
   - Every `PackedStr` field in all present record tables (and `ClaimRec.val_a` when `val_kind == 5`) MUST satisfy `offset.checked_add(len) <= Some(arena.len())` (`OutOfBounds`) and `std::str::from_utf8(&arena[offset..offset + len]).is_ok()` (`InvalidUtf8`). Runtime string accessors can then slice `&arena[offset..offset + len]` cleanly with zero `unsafe`.
   - Every CSR range (`start.checked_add(len) <= Some(target.len())`) and foreign index MUST pass upfront checks (`InvalidCsrRange` / `InvalidForeignIndex`):
     - `EntityRec`: `alias_start + alias_len <= aliases.len()`, `claim_start + claim_len <= claims.len()`.
     - `ClaimRec`: if `val_kind == 0`, `(val_a as u64) < entities.len() as u64`.
     - `WikiDocRec`: `entity_idx == u32::MAX || (entity_idx as usize) < entities.len()`, `sent_start + sent_len <= wiki_sents.len()`.
     - `WikiSentRec`: `(doc_idx as usize) < wiki_docs.len()`.
     - `WnSynsetRec`: `lemma_start + lemma_len <= wn_lemmas.len()`, `hyper_start + hyper_len <= wn_hypers.len()`, `antonym_synset_idx == u32::MAX || (antonym_synset_idx as usize) < wn_synsets.len()`.
     - `WnLemmaRec`: `(synset_idx as usize) < wn_synsets.len()`.
     - `WnHyperEdge`: `(parent_synset_idx as usize) < wn_synsets.len()`.
     - `KaikkiEntryRec`: `sense_start + sense_len <= kaikki_senses.len()`.
     - `KaikkiSenseRec`: `wn_synset_idx == u32::MAX || (wn_synset_idx as usize) < wn_synsets.len()`.
     - `CnEdgeRec`: `subj_wn_synset == u32::MAX || (subj_wn_synset as usize) < wn_synsets.len()`, `obj_wn_synset == u32::MAX || (obj_wn_synset as usize) < wn_synsets.len()`.

### 3.5 Ingestion Schemas, Filters & Open-World Guard (`lexq-ingest`)

- **Wikidata (M2):**
  - Streams `.json.bz2` / `.json.gz` / `.jsonl.zst` dumps via `bzip2`/`flate2`/`zstd` without loading the full dump into RAM.
  - Keeps items with valid EN label (`is_valid_en_text`), non-zero `type_mask` mapped from `P31`/`P279`, and `pop_score >= 3` sitelinks (or linked EN Wiki lead).
  - Deduplicates up to `16` EN aliases (`2..=64` chars, valid EN text).
  - **Curated Property Allowlist (~45 high-signal properties):**
    - *Temporal/Life:* `P569` (date of birth), `P570` (date of death), `P571` (inception), `P576` (dissolved), `P580` (start time), `P582` (end time), `P585` (point in time), `P577` (publication date).
    - *Geo/Admin/Origin:* `P19` (place of birth), `P20` (place of death), `P27` (country of citizenship), `P17` (country), `P36` (capital), `P131` (located in admin entity), `P30` (continent), `P495` (country of origin), `P159` (headquarters location), `P740` (location of formation).
    - *Quantitative/Physical:* `P1082` (population), `P2046` (area), `P2044` (elevation above sea level), `P2043` (length), `P2048` (height), `P2049` (width), `P2067` (mass), `P2050` (wingspan), `P2120` (radius), `P2218` (net worth), `P2146` (orbital period), `P2147` (orbital eccentricity — omitted if non-metric), `P2233` (semi-major axis), `P1096` (orbital inclination), `P1101` (floors above ground).
    - *Creative/Org/Relational:* `P50` (author), `P57` (director), `P175` (performer), `P112` (founded by), `P169` (CEO), `P127` (owned by), `P178` (developer), `P123` (publisher), `P361` (part of), `P527` (has part), `P106` (occupation), `P166` (award received), `P37` (official language), `P407` (language of work), `P170` (creator), `P61` (discoverer/inventor).
  - **Open-World Guard:** Absent Wikidata claims are **NEVER** treated as false. Negative comparisons/assertions may ONLY be synthesized from:
    1. Distinct verified values on `PropertyMetaRec.is_functional == 1` properties (e.g., `P569` birth date, `P19` birthplace, `P36` capital, `P159` HQ when single-dated), OR
    2. Disjoint `EntityRec.type_mask` classes (e.g., `PERSON` vs `CHEMICAL` vs `ASTRONOMY` vs `PLACE`).
- **EN Wikipedia Leads (M2):**
  - Extracts only lead section before the first `== Section ==` heading.
  - Strips `{{...}}` templates (nested balanced brace stripper), `<ref>...</ref>` tags, `[[File:...]]`/`[[Image:...]]`, HTML entities/tags, and IPA `/.../` blocks. Unwraps `[[target|display]] -> display`.
  - Excludes disambiguation pages, `"List of ..."`, `"Index of ..."`, and stubs (`< 200` chars or `< 2` clean sentences). Keeps `200..=1800` chars passing `is_valid_en_text`.
- **WordNet 3.1 / Kaikki Wiktionary EN / ConceptNet 5.7 EN (M3):**
  - WordNet: Parses `data.{noun,verb,adj,adv}` + `index.sense` (`cntlist`) to populate `WnSynsetRec.supersense`, `is_concrete`, `is_monosemous_dominant`, `WnLemmaRec.sense_freq_pct`, `lemma_sense_count`, and `WnHyperEdge`.
  - Kaikki EN: Filters `lang_code == "en"` entries; sets `morph_flags` (`action_transitive_verb`, `stative_verb`, `phrasal_verb`, `starts_vowel_sound`, countable/uncountable/irregular plural).
  - ConceptNet 5.7 EN: Filters `/c/en/` subject & object nodes with `weight >= 1.0` (`weight_q100 >= 100`), clean ASCII 1–2 word phrases, explicit negative edges (`NotCapableOf`, `NotHasProperty`, `NotUsedFor`, `Antonym`, `DistinctFrom`) flagged; missing edges are **NEVER** treated as implausible.

---

## 4. Four-Pillar Generator Engine (`lexq-gen`)

### 4.1 Complete 18-Family Matrix & Pillar Normalization (`--domain mixed`)

| Pillar | Target Mix | Family ID | Milestone | VerifierSpec | Core Mechanism & Guarantees |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **P1: Symbolic Logic & Constraints** | **25%** | `drt_transitive_order` | M1 | `OrderedList` | 3–8 entity temporal/rank ordering; exact backtracking solver proves `num_solutions == 1` |
| P1 | | `drt_entity_state` | M1 | `KeyValueMap` | Sequential state transitions (transfers, occupancy, inventory); exact simulator verifies unique final state |
| P1 | | `drt_schedule_grid` | M1 | `KeyValueMap` / `StrictJsonSchema` | Multi-attribute CSP grid (slots × rooms × entities); bitmask CSP proves `num_solutions == 1` |
| P1 | | `drt_unsolvable_trap` | M1 | `ExactLabel` | 50% Contradiction (`num_solutions == 0`, minimal conflict pair) / 50% Underdetermined (`num_solutions >= 2`, two distinct witness assignments) |
| P1 | | `constraint_numbered_list` | M1 | `ConstraintBundle` | Exact item count, per-item word bounds, banned char/word, alphabetical/length order, optional acrostic |
| P1 | | `constraint_strict_json` | M1 | `StrictJsonSchema` | Strict JSON matching schema, types, int bounds, enums, sorted keys/arrays, zero extra keys |
| P1 | | `constraint_multi_rule` | M1 | `ConstraintBundle` | Multi-sentence prose constrained by exact/ranged sentence count, word range, mandatory keywords, banned substrings, ending char |
| **P2: Linguistic & Commonsense** | **15%** | `natlog_monotonicity` | M3 | `ExactLabel` | Upward/downward monotonicity entailment with quantifiers (`all`, `every`, `some`, `no`, `at most N`) + negation/conditionals |
| P2 | | `syntax_isomorphism` | M3 | `ExactEntityAlias` / `KeyValueMap` | Active ↔ passive, cleft, dative, relative-clause transforms preserving `(Agent, Action, Patient, Location)` via action-transitive allowlist |
| P2 | | `lex_sense_contrast` | M3 | `ExactLabel` | WordNet/Kaikki synset sense disambiguation + antonym/hypernym contrast with strict stem-leak exclusion |
| P2 | | `commonsense_conflict` | M3 | `ExactLabel` | Disjoint WordNet supersense selection-restriction swaps OR explicit ConceptNet negative edges (`NotCapableOf`/`Antonym`) |
| **P3: World Knowledge & Quant** | **30%** | `world_clean_summary` | M2 | `KeyValueMap` | Grounded multi-attribute entity profile synthesis from Wikidata claims (`>= 2` verified facts, zero unverified padding) |
| P3 | | `world_temporal_math` | M2 | `ExactIntOrYear` | Exact Gregorian civil-date deltas (BCE-aligned `days_from_civil`), completed-year ages, century/decade spans, chronological ordering |
| P3 | | `world_two_hop_graph` | M2 | `ExactEntityAlias` | 2-hop Wikidata chain `A --(P1)--> B --(P2)--> C` with explicit intermediate bridge checkpoint `Bridge: B` |
| P3 | | `world_quant_compare` | M2 | `ExactQty` / `ExactLabel` | Exact rational `i128/u128` unit conversion & ratio/difference comparison across two Wikidata quantities |
| **P4: Grounded RAG & Factuality** | **30%** | `rag_claim_verify` | M2 | `NliWithSpan` | NLI (`Supported | Refuted | Not Mentioned`) over EN Wikipedia Lead + minimal verbatim span (`<= 220` chars & `<= 0.45` passage) |
| P4 | | `rag_extractive_qa` | M2 | `AbstentionCheck` | Short-span extractive QA or leak-free `Not Mentioned` verified against dates/numbers/demonyms/property keywords |
| P4 | | `rag_two_doc_conflict` | M2 | `ConflictPairCheck` | Doc A (clean Wikipedia lead) vs Doc B (unique word-bounded single-point mutation) -> `(conflict_attr, claim_a, claim_b)` |

**`--domain` Mix Normalization:**
- `--domain mixed` normalizes weights over milestones built so far:
  - **M1:** `100%` P1 (7 families uniform `1/7` each).
  - **M2:** P1 `25/85` (`29.41%`), P3 `30/85` (`35.29%`), P4 `30/85` (`35.29%`).
  - **M3:** Full `25%` P1 / `15%` P2 / `30%` P3 / `30%` P4.
- Single-pillar selectors: `--domain logic` (P1), `--domain ling` (P2), `--domain world` (P3), `--domain rag` (P4). Requesting an unbuilt pillar returns `UnsupportedInMilestone` (CLI exit code `2`).

### 4.2 Difficulty Tiers & Curriculum Profiles

| Tier | P1 Scope | P2 Scope | P3 Scope | P4 Scope |
| :---: | :--- | :--- | :--- | :--- |
| **1** | 3–4 items, direct clues, 3–4 constraint rules | 1 quantifier / simple active-passive | 2 direct claims, simple year delta | 2–3 sentence lead, single direct fact |
| **2** | 4–5 items, 1 indirect/negative clue | 2 quantifiers / dative shift | Single unit conversion, 1-hop + age | 3–4 sentences, 1 distractor entity |
| **3** | 5–6 items, compound rules + acrostic | Nested relative clause / 2-sense contrast | 2-hop chain, mixed US/metric units | 4–6 sentences, `Not Mentioned` / conflict |
| **4** | 6–7 items, multi-attribute CSP / trap | Downward monotone + negation / supersense | Multi-unit ratio + BCE/CE boundary | Multi-paragraph lead, subtle numeric mutation |
| **5** | 7–8 items, tight 2-witness / minimal conflict | Compound passive+cleft / multi-hop ConceptNet | Cross-calendar BCE + derived speed/area/energy | Near-miss entity/demonym trap + strict span cap |

**Curriculum Profiles (`--curriculum`):**

| Profile | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `easy` | `55%` | `40%` | `5%` | `0%` | `0%` | RLVR warmup ramp |
| `pretrain` | `30%` | `35%` | `20%` | `10%` | `5%` | General pretraining |
| `balanced` | `20%` | `30%` | `30%` | `20%` | `0%` | Mid-train / standard eval |
| `hard` | `0%` | `0%` | `35%` | `40%` | `25%` | Frontier difficulty |
| `stage0` (`P-Stage 0`) | `95%` | `5%` | `0%` | `0%` | `0%` | `ST-0..ST-4` = `50/40/5/5/0` (orthography, SI, Wiki prose) |
| `stage1` (`P-Stage 1`) | `55%` | `45%` | `0%` | `0%` | `0%` | `ST-0..ST-4` = `15/35/25/20/5` (atomic facts, short Markov) |
| `stage2` (`P-Stage 2`) | `15%` | `45%` | `40%` | `0%` | `0%` | `ST-0..ST-4` = `5/20/35/25/15` (compositional reasoning) |
| `stage3` (`P-Stage 3`) | `0%` | `10%` | `35%` | `35%` | `20%` | `ST-0..ST-4` = `5/10/30/25/30` (long-horizon 0-KV & epistemic) |
| `stage4` (`P-Stage 4`) | `15%` | `20%` | `25%` | `25%` | `15%` | `ST-0..ST-4` = `5/5/30/25/35` (SFT format annealing) |

### 4.3 Pillar-Specific Generation & Review-Feedback Rules

#### Pillar 1: Exact CSP Uniqueness & 18 Domain Skins
- **Exact Uniqueness Solver:** Every `drt_*` generator invokes `solve_csp_count(clues, max_count = 2)`:
  - `drt_transitive_order`, `drt_entity_state`, `drt_schedule_grid`: **MUST** satisfy `num_solutions == 1` before prompt formatting.
  - `drt_unsolvable_trap`: 50% Contradiction (`num_solutions == 0`, minimal conflicting clue pair identified in trace) and 50% Underdetermined (`num_solutions >= 2`, two concrete distinct witness assignments emitted in trace).
- **18 Orthogonal Domain Skins (`pick_skin_for_split`, with 20% OOD holdout when `--split train|eval`):**
  1. `maritime_berth` (vessels, berths, tidal windows, cargo classes)
  2. `hospital_triage` (patients, bays, urgency levels, attending roles)
  3. `chem_reagent` (vials, racks, temperatures, storage locks)
  4. `rail_dispatch` (trains, platforms, headways, corridors)
  5. `satellite_pass` (orbiters, ground stations, elevation bands, telemetry windows)
  6. `rare_book_vault` (codices, shelves, humidity vaults, curators)
  7. `museum_wing` (artifacts, galleries, lighting zones, loan batches)
  8. `culinary_prep` (stations, timers, courses, allergen lanes)
  9. `ci_runner` (jobs, worker pools, dependencies, artifact caches)
  10. `greenhouse_bay` (cultivars, bays, irrigation valves, lux zones)
  11. `dig_strata` (trenches, strata depths, artifact tags, dating labs)
  12. `hangar_bay` (airframes, inspection bays, torque checks, flight crews)

#### Pillar 2: Lexical, Syntactic & Ontological Hygiene
1. **Monosemous / Sense-Dominant Concrete Nouns:** `WnSynsetRec` + `WnLemmaRec` candidates MUST satisfy `is_concrete == 1` AND (`lemma_sense_count == 1 || sense_freq_pct >= 75`) within the 7 concrete WordNet supersenses (`noun.animal`, `noun.artifact`, `noun.food`, `noun.plant`, `noun.person`, `noun.location`, `noun.substance`).
2. **Action-Transitive Verb Allowlist:** Verbs in `syntax_isomorphism` MUST come from `KaikkiEntryRec` entries with `morph_flags & ACTION_TRANSITIVE_VERB != 0` (~250 curated physical/social transitives: `inspect`, `repair`, `deliver`, `measure`, `assemble`, `load`, `transport`, `seal`, `prune`, `photograph`, `calibrate`, `catalog`, `escort`, `weld`, `archive`, etc.). Stative verbs (`know`, `resemble`, `contain`, `owe`, `weigh`, `seem`, `belong`) and phrasal/ergative passives (`break down`, `look up`, `run into`) are strictly excluded.
3. **Stem-Leak Exclusion:** `shares_stem(candidate, prompt_tokens)` rejects any distractor/choice sharing a normalized lowercase root prefix `>= 4` chars (after stripping `-s`, `-es`, `-ed`, `-ing`, `-er`, `-ly`, `-tion`, `-ment`) or a Kaikki morphological derivation edge with prompt content words.
4. **Disjoint Supersense Swaps & Explicit ConceptNet Negatives:** `commonsense_conflict` constructs implausible pairs **exclusively** via (a) disjoint WordNet supersense selection-restriction violations (`verb.consumption` + `noun.artifact`, `verb.cognition` + `noun.substance`, `verb.motion` + `noun.feeling`), OR (b) explicit ConceptNet negative edges (`NotCapableOf`, `NotHasProperty`, `NotUsedFor`, `Antonym`, `DistinctFrom`). Absence of a ConceptNet edge is **NEVER** used as evidence of implausibility.

#### Pillar 3: Exact Date/Unit Semantics & Open-World Guard
- Uses `lexq-core::datetime::days_from_civil` (BCE-aligned proleptic Gregorian) and `lexq-core::units` (`i128`/`u128` rational SI/world arithmetic).
- Strictly adheres to the Open-World Guard (§3.5): negative statements only from distinct values on `is_functional == 1` properties or disjoint `EntityRec.type_mask` categories.

#### Pillar 4: Leak-Free `Not Mentioned` & Single-Point Mutations
- **`Not Mentioned` Leak-Check:** Before emitting a `NotMentioned` / `should_abstain = true` sample, every sentence in `passage` is scanned and the candidate is **rejected** if ANY sentence contains:
  1. Normalized year or date tokens matching the target claim/answer.
  2. Normalized numeric or unit-converted quantities within `5%` of the target value.
  3. Any equivalence from a curated **~180 country-demonym table** (`France ↔ French`, `United Kingdom ↔ British`, `Netherlands ↔ Dutch`, `Switzerland ↔ Swiss`, etc.).
  4. Any pipe-delimited keyword in `PropertyMetaRec.trigger_keywords` for the queried property (also populated into `VerifierSpec.forbidden_leak_terms`).
- **Single-Point Mutations (`rag_two_doc_conflict` & `Refuted`):**
  1. Span `S` to mutate MUST occur **exactly once** in `doc` with ASCII non-alphanumeric boundaries (`is_word_bounded_unique(doc, S)`).
  2. Replacement `S' != S` is drawn from the same semantic/numeric/date/entity category.
  3. **`a`/`an` Agreement:** Immediately preceding `"a "` / `"an "` (case-matched) is updated via `lexq-core::text::indefinite_article(S')`.
  4. **Age/Duration Cross-Check:** Any passage containing age or duration cues (`"aged "`, `"age "`, `"years old"`, `"year-old"`, `"for "` + number + `" years"`, `"anniversary"`) is **rejected** for year mutation so secondary numeric contradictions inside the same document cannot occur.

### 4.4 Formats (`--format`), Answer Styles (`--mode`) & Natural vs RLVR Separation

#### Output Formats (`--format`)
- **`textbook`:** Rotates 4 headers by `id % 4`: `Problem:/Solution:`, `Example./Derivation:`, `Exercise:/Steps:`, `Task:/Work:`, separated by `\n\n`. Zero ChatML tags.
- **`chatml`:** `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>`, separated by `\n\n`.
- **`jsonl`:** Single-line UTF-8 JSON object with exact fields:
  `id`, `pillar` (`"P1" | "P2" | "P3" | "P4"`), `domain` (`"logic" | "ling" | "world" | "rag"`), `family`, `difficulty_tier`, `style`, `template_id`, `answer_style`, `approx_tokens`, `rule_tags`, `prompt`, `response`, `final_answer`, `verifier_spec`, `verified`.

#### Answer Style Split (`--mode`) & Zero Boxed Invariant
- **`--mode pretrain | sft`:** `45%` `natural` (`slot % 100 < 45`), `45%` `labeled` (`45..90`), `10%` `strict_structured` (`90..100`, forced to `strict_structured` for `constraint_strict_json`). **`0%` `boxed`.**
- **`--mode rlvr`:** Overrides style selection to **`90%` `labeled` + `10%` `strict_structured` (`0%` `natural`, `0%` `boxed`)** and appends explicit machine-extractable output instructions to the prompt (e.g., `"End with a final line: Final answer: <value>"`, `"End with Verdict: <Supported|Refuted|Not Mentioned> and Span: <exact quote or NONE>"`, or `"Output valid JSON only"` for `StrictJsonSchema`).

#### Separation of Natural Phrasing vs Deterministic RLVR Extraction (`extract_rlvr_answer`)
To preserve natural English prose diversity during pretraining (`45% Natural`) without brittle tail-matching false positives during RLVR grading:
- **Exempted Specs (Dedicated Parsers):**
  - `NliWithSpan`: Uses dedicated `(verdict, span)` parser (§5.3.6).
  - `AbstentionCheck`: Checks abstention phrases on final answer/short response + full-response `forbidden_leak_terms` scan (§5.3.7).
  - `ConstraintBundle`: Evaluates the full `response` text directly without tail stripping (§5.3.9).
- **Remaining 8 Variants (`extract_rlvr_answer(response, spec)`):**
  1. **Priority 1 (Explicit Final Anchor):** Scans lines bottom-up for `Final answer:`, `Answer:`, `Result:`, `Final verdict:`, `Verdict:` (case-insensitive) or outermost `{...}` JSON object for `StrictJsonSchema`/`KeyValueMap`.
  2. **Priority 2 (Negation-Safe Tail Clause Fallback):**
     - Isolates text after the last discourse pivot (`"therefore,"`, `"thus,"`, `"hence,"`, `"so,"`, `"rather,"`, `"instead,"`, `"it is"`).
     - Strips trailing negated clauses (`", not ..."`, `"; not ..."`, `" rather than ..."`, `" instead of ..."`): e.g., `"Therefore, it is Lyon, not Paris."` -> **`"Lyon"`**.
     - Discards any leading negated segment prior to a contrastive pivot (`", it is "`, `"; rather, "`, `", instead "`): e.g., `"not Paris, it is Lyon"` -> **`"Lyon"`**.
     - **Rejects** purely negated outputs lacking an affirmative candidate (`"Therefore, the answer is not Paris."` -> `Err(ExactMismatch)`) and rejects ambiguous multi-candidate disjunctions (`"Paris or Lyon"` -> `Err(ExactMismatch)`).

### 4.5 `O(1)` RAM `.zst` Streaming, `QuotaTracker` & `manifest.json`

- **Chunked Parallel Pipeline:**
  - Processes chunks of **`16,384` samples** via Rayon (`par_iter` over chunk indices).
  - Streams accepted samples sequentially into `BufWriter` (`256 KiB` buffer) wrapped in `zstd::stream::write::Encoder` at compression **level 3** (or plain `BufWriter` for `--compress none`).
  - Rotates shard files (`shard_00000.{txt,chatml,jsonl}[.zst]`) whenever `shard_approx_tokens >= shard_tokens` (atomic write or clean close before `manifest.json` write).
  - Memory remains `O(1)` in corpus length (`< 512 MiB` RSS excluding OS page cache across 1B+ token runs).
- **`QuotaTracker` & Rayon Finite-Pool Auto-Freeze:**
  - `half_window = 2_000_000` (`4,000,000` total `xxh3_64` prompt fingerprints across `cur_hashes` and `prev_hashes` using `BuildHasherDefault<IdentityHasher>`). When `cur_hashes.len() >= 2_000_000`, `prev_hashes = std::mem::take(&mut cur_hashes)`.
  - Bucket quota: `(family, difficulty_tier, template_id)` capped at `max_per_bucket = (est_samples / 45).max(1_000)`.
  - **Rayon Snapshot & Reject Propagation:**
    - Before dispatching each `16,384`-sample Rayon chunk, the coordinator passes an immutable **`frozen_mask: u32`** bitmask of `frozen_families` to workers so frozen families are skipped immediately with zero wasted generation retries.
    - Each worker returns `ChunkItem { accepted: Option<SyntheticSample>, verify_rejects: [u32; 18] }`, propagating worker-side verification rejections deterministically into `QuotaTracker` / `StreamManifest`.
    - When all active families are frozen, workers do **NOT** fall back to an unrelated fixed family.
  - **Auto-Freeze & Halt Thresholds:**
    - On dedup, bucket-quota, or verify rejection for `family`: `consecutive_rejects_by_family[family] += 1`; on acceptance: reset to `0`.
    - When `consecutive_rejects_by_family[family] >= 500`: mark `family` frozen (`frozen_mask |= 1 << family_idx`), record in `frozen_families`, and redistribute sampling probability proportionally across remaining unfrozen families.
    - Distinct `stop_reason` values:
      - `"all_families_frozen"` when `frozen_families.len() == active_family_count`.
      - `"global_reject_limit"` when global `consecutive_rejects >= 5_000`.
- **Extended `manifest.json` Schema:**
  `out_dir`, `total_samples`, `total_approx_tokens`, `elapsed_secs`, `tokens_per_sec`, `dedup_hash` (`"xxh3_64"`), `dedup_rejects`, `quota_rejects`, `verify_rejects`, `dedup_rejects_by_family`, `verify_rejects_by_family`, `frozen_families`, `stopped_early`, `stop_reason` (`string | null`), `pack_version` (`u32 | null`), `pack_payload_xxh3_64` (`string | null` hex), `shards` (`[string]`), `by_pillar` (keys `"P1".."P4"`), `by_family`, `by_tier`, `by_answer_style`, `by_style`.

### 4.6 Layer-B Filtering, Online Hard-Example Mining & Bit4 Dilution Rules

- **Layer-B Corpus Gate (`filter_dataset`):**
  - Streams `.jsonl` or `.jsonl.zst` in Rayon batches, running `verify_bytes` + optional `score_lexq_steps` (`--min-prm 0.85`, `--reject-first-error`).
  - **Accepted Input Fields:** `prompt` (optional), `response` (required unless `final_answer` given), `final_answer` (optional), `verifier_spec` (required for deterministic gate), `steps` (optional `list[str]`), `domain` (optional), `family` (optional).
  - **Output Appends:** Accepted lines append `"lexq_prm_score": <0.0000..1.0000>, "lexq_verified": true`. Rejected lines (when `--out-reject` given) append `"reject_reason": "<LexqErrorKind | LowPrmScore | MissingVerifierSpec>"`.
  - **Report JSON:** `{"total_records": u64, "passed_records": u64, "rejected_records": u64, "elapsed_secs": f64, "reject_reasons": {str: u64}}`.
- **Online Hard-Example Mining (`mine_hard_examples`):**
  - Accepts both explicit `FamilyId` names (all 18 families) and fine-grained `rule_tags` (e.g., `"csp_grid"`, `"unsolvable_trap"`, `"strict_json"`, `"monotonicity"`, `"temporal_bce"`, `"two_hop"`, `"unit_convert"`, `"nli_span"`, `"abstention"`, `"two_doc_conflict"`) via `failed_rules`, plus `failed_domains` (`"logic"`, `"ling"`, `"world"`, `"rag"`), converting failure counts into weighted sampling boosts across all 18 families while forcing `--mode rlvr` and `--curriculum hard`.
- **Bit4 Training Dilution Rules:**
  - **Faz 2 Base Pretraining:** Mix `lexq` at **`5–15%`** of total tokens (`--format textbook --curriculum balanced --mode pretrain`).
  - **Dedicated Linguistic / RAG / Constraint Organ (SFT / RLVR):** Mix `lexq` at **`30–35%`** (`--format chatml --curriculum hard --mode rlvr` + online `mine_hard_examples`).

---

## 5. Deterministic Verifier, PRM & GRPO Contract (`lexq-verify`)

`lexq-verify` is `#![forbid(unsafe_code)]`, has zero external runtime dependencies beyond `lexq-core` (no `serde_json`, no regex engine), and guarantees deterministic sub-microsecond verification.

### 5.1 Core Types (`LexqErrorKind`, `VerifyResult`, `StepScore`, `PrmResult`)

- **`LexqErrorKind` (17 Variants):**
  `None`, `ForbiddenTag`, `NonEnglishText`, `ParseFailure`, `FormatViolation`, `ExactMismatch`, `AliasMismatch`, `OrderMismatch`, `SchemaViolation`, `ConstraintViolation`, `UnitMismatch`, `SpanNotGrounded`, `SpanTooLong`, `ParametricLeak`, `ConflictPairMismatch`, `NoProgress`, `StateViolation`.
- **`VerifyResult`:**
  `{ outcome_ok: bool, prm_score: f64, format_ok: bool, error_kind: LexqErrorKind, first_error_step: Option<usize> }`.
- **`StepScore`:**
  `{ step_index: usize, soundness: f64, progress: f64, bridgeability: f64, error_kind: LexqErrorKind }`.
- **`PrmResult`:**
  `{ first_error_step: Option<usize>, overall_score: f64, steps: Vec<StepScore> }`.

### 5.2 Tagged JSON Wire Format & Zero-Dep Recursive-Descent Parser

Every `VerifierSpec` serializes as a tagged JSON object `{"kind":"<Variant>", ...}` parsed directly from `&[u8]` by a custom slice-based RFC 8259 recursive-descent parser in `lexq-verify::json` (supporting UTF-8 escape decoding into stack/scratch buffers without `serde_json`).

Helper wire schemas:
- **`NliLabel`:** `"Supported" | "Refuted" | "NotMentioned"`
- **`JsonFieldSpec`:** `{"name": str, "ty": "Str"|"Int"|"Bool"|"ArrayStr"|"ArrayInt", "min": i64|null, "max": i64|null, "enum_vals": [str]|null}`
- **`JsonExpectedVal`:** `{"ty": "Str"|"Int"|"Bool"|"ArrayStr"|"ArrayInt", "val": <json>}`

### 5.3 All 11 `VerifierSpec` Variants & Exact Semantics

1. **`ExactLabel { expected: String, allowed_labels: Vec<String>, case_sensitive: bool }`**
   - Extracts answer via `extract_rlvr_answer`. Strips surrounding quotes/punctuation, normalizes ASCII whitespace, and verifies exact match against `expected` (or any entry in `allowed_labels` when `allowed_labels` is non-empty). Rejects multi-label hedging (`"True or False"`) with `ExactMismatch`.
2. **`ExactIntOrYear { expected: i64, allow_year_suffix: bool, min_val: Option<i64>, max_val: Option<i64> }`**
   - Strips thousands commas (`"1,453" -> "1453"`). When `allow_year_suffix == true`: `"44 BC"` / `"44 BCE"` maps to `-44`; `"1066 AD"` / `"1066 CE"` strips suffix to `1066`; `"0 BC"` / `"0 BCE"` / `"0"` (when `min_val` / year mode forbids 0) returns `ParseFailure`. Verifies bounds and exact `i64` equality (`ExactMismatch`).
3. **`ExactEntityAlias { canonical: String, aliases: Vec<String>, case_sensitive: bool }`**
   - Matches normalized answer against `canonical` or `aliases`. Rejects ambiguous multi-entity answers (`AliasMismatch`).
4. **`OrderedList { expected: Vec<String>, allow_alias_per_slot: Vec<Vec<String>>, require_strict_order: bool }`**
   - Parses numbered lines (`1. A`, `2. B`), arrow chains (`A -> B -> C`), or comma-separated lists (`A, B, C`). Checks exact cardinality (`expected.len()`) and slot-by-slot match against `expected[i]` or `allow_alias_per_slot[i]` (`OrderMismatch`).
5. **`KeyValueMap { expected: BTreeMap<String, String>, aliases: BTreeMap<String, Vec<String>>, require_all_keys: bool }`**
   - Parses either a JSON object `{"k":"v"}` or `k: v` lines. Checks no unexpected keys, all required keys present (`SchemaViolation`), and normalized value/alias equality (`ExactMismatch`).
6. **`NliWithSpan { label: NliLabel, passage: String, gold_spans: Vec<String>, max_span_chars: usize, max_passage_ratio: f64, forbidden_leak_terms: Vec<String> }`**
   - **Defaults:** `max_span_chars = 220`, `max_passage_ratio = 0.45`.
   - **Extraction:** Accepts JSON `{"verdict":"...","span":"..."}` OR labeled lines `Verdict:` / `Final verdict:` / `Answer:` + `Span:` / `Evidence:` (or `"<Label> | Span: \"...\""`). Outer ASCII/typographic quotes around `span` are stripped before verbatim grounding.
   - **Full-Response Leak Scan:** Scans the **entire `response`** (case-insensitive ASCII word-bounded) for any `forbidden_leak_terms`. Any hit yields `ParametricLeak` regardless of label.
   - **Anti-Hack Span Cap Rules:**
     - If `passage.len() < 160`: **`max_passage_ratio` is bypassed**, and `span` MUST satisfy `span.len() <= passage.len().min(max_span_chars)` AND `count_sentences_bytes(span) <= 1` (`SpanTooLong` otherwise).
     - If `passage.len() >= 160`: `span` MUST satisfy **BOTH** `span.len() <= max_span_chars` **AND** `(span.len() as f64) / (passage.len() as f64) <= max_passage_ratio` (`SpanTooLong` otherwise).
   - **`Supported | Refuted`:** Extracted label must match `label`; `span` must appear verbatim in `passage` (after collapsing ASCII whitespace) AND either contain/match a full `gold_span` entry OR achieve normalized token overlap `|tokens(span) ∩ tokens(gold)| / max(|tokens(span)|, |tokens(gold)|) >= 0.80` for at least one `gold_spans` entry (`SpanNotGrounded` otherwise).
   - **`NotMentioned`:** Extracted label must be `NotMentioned`; `span` MUST be empty or `"NONE"`/`"N/A"`. Citing a non-empty passage span or emitting any `forbidden_leak_terms` anywhere in `response` triggers `ParametricLeak`.
7. **`AbstentionCheck { should_abstain: bool, expected_answer: Option<String>, aliases: Vec<String>, abstention_phrases: Vec<String>, passage: String, forbidden_leak_terms: Vec<String> }`**
   - Scans entire `response` for `forbidden_leak_terms` when `should_abstain == true` (`ParametricLeak`). Requires match against `abstention_phrases` (e.g., `"not mentioned"`, `"cannot be determined"`, `"insufficient information"`) when `should_abstain == true`, else exact match against `expected_answer`/`aliases` (`ExactMismatch`).
8. **`StrictJsonSchema { required_keys: Vec<JsonFieldSpec>, allow_extra_keys: bool, exact_values: Option<BTreeMap<String, JsonExpectedVal>> }`**
   - Zero-dep RFC 8259 validator on `&[u8]`. When `StrictStructured`, rejects any leading/trailing prose or ```` ```json ```` markdown fences (`FormatViolation`). Validates required keys, `allow_extra_keys`, types (`Str`, `Int`, `Bool`, `ArrayStr`, `ArrayInt`), inclusive `[min, max]` integer bounds, `enum_vals`, and `exact_values` (`SchemaViolation`).
9. **`ConstraintBundle { min_words: Option<usize>, max_words: Option<usize>, exact_sentences: Option<usize>, min_sentences: Option<usize>, max_sentences: Option<usize>, exact_items: Option<usize>, must_include: Vec<String>, must_exclude: Vec<String>, require_acrostic: Option<String>, require_sorted: bool, ending_punct: Option<char> }`**
   - Evaluates the full `response` directly (no tail stripping) using deterministic word/sentence rules (§5.4) (`ConstraintViolation`).
   - **Numbered-List Item Rules (`exact_items.is_some()`):**
     1. Splits `response` into non-empty trimmed lines; checks line count `== exact_items`.
     2. Requires and strips leading list marker (`"N. "`, `"N) "`, or `"- "` matching `1..=N` when numbered).
     3. Evaluates per-item `min_words`/`max_words` (via `count_words_bytes`), `must_include`/`must_exclude`, `require_sorted` (case-insensitive lexicographic order on stripped items), and `require_acrostic` (concatenated first ASCII alphabetic character of each stripped item matching target uppercase string) on the **stripped item text**.
10. **`ExactQty { expected_num: i128, expected_den: u128, unit: String, rel_tol_num: u64, rel_tol_den: u64, abs_tol_num: u64, abs_tol_den: u64, allow_equivalent_units: bool }`**
    - Parses number + unit from extracted answer into `lexq-core::units::RationalQty`. Checks `DimVec` equality (`UnitMismatch` if incompatible; also `UnitMismatch` if `!allow_equivalent_units` and unit symbols differ). Verifies exact rational interval `|val - expected| <= max(abs_tol, rel_tol * |expected|)` (`ExactMismatch` otherwise).
11. **`ConflictPairCheck { claim_a: String, claim_b: String, conflict_attr: String, doc_a: String, doc_b: String, allow_aliases_a: Vec<String>, allow_aliases_b: Vec<String> }`**
    - Parses `(conflict_attr, claim_a, claim_b)` from JSON or labeled lines (`Attribute:`, `Doc A:`, `Doc B:`), verifying `conflict_attr` match, `claim_a` (or `allow_aliases_a`) grounded in `doc_a`, and `claim_b` (or `allow_aliases_b`) grounded in `doc_b` (`ConflictPairMismatch` otherwise).

### 5.4 Deterministic Word & Sentence Counting Rules (`ConstraintBundle` & `NliWithSpan`)

- **`count_words_bytes(bytes: &[u8]) -> usize`:**
  1. Treat UTF-8 `–` (`E2 80 93`, `U+2013`) and `—` (`E2 80 94`, `U+2014`) as word-separating whitespace (`"Paris—Lyon"` = **`2 words`**).
  2. Split tokens on ASCII whitespace (`0x20, 0x09, 0x0A, 0x0D`).
  3. Strip leading and trailing ASCII punctuation `.,!?;:'"()[]{}“”‘’`.
  4. Ignore empty tokens and pure-punctuation tokens (`--`, `...`, `-`).
  5. Internal ASCII hyphens (`well-known`, `state-of-the-art`) and apostrophes (`don't`, `city's`) remain **`1 word`**; spaced hyphens (`well - known`) count as **`2 words`**. Numbers/decimals/comma-numbers (`3.14`, `1,250`) count as **`1 word`**.
- **`count_sentences_bytes(bytes: &[u8]) -> usize`:**
  1. Scan left-to-right for terminal punctuation `.`, `!`, `?` (collapsing contiguous terminal runs like `...`, `?!`, `!!` into a single boundary check).
  2. **Suppress boundary** on `.` if ANY of the following hold:
     - Preceded by an ASCII digit and immediately followed by an ASCII digit (`3.14`, `v0.1`).
     - Preceding alphabetic token matches the closed case-insensitive abbreviation list:
       `mr`, `mrs`, `ms`, `dr`, `prof`, `sr`, `jr`, `st`, `vs`, `etc`, `fig`, `eq`, `no`, `inc`, `ltd`, `corp`, `jan`, `feb`, `mar`, `apr`, `aug`, `sep`, `sept`, `oct`, `nov`, `dec`.
     - Matches a multi-period acronym `([A-Za-z]\.){2,}` (case-insensitive, e.g., `U.S.`, `U.K.`, `U.N.`, `E.U.`, `a.m.`, `p.m.`, `B.C.`, `A.D.`, `Ph.D.`, `e.g.`, `i.e.`).
     - Single uppercase ASCII letter `[A-Z]` followed by `.` + space + uppercase ASCII letter `[A-Z]` (e.g., `J. K. Rowling`).
  3. Trailing text after the final boundary containing `>= 1` word (per `count_words_bytes`) adds `+1` sentence. Empty/punctuation-only input returns `0`.

### 5.5 3-Axis PRM (`score_lexq_steps`) & GRPO Reward Formula (`compute_grpo_reward`)

- **`score_lexq_steps(steps: &[&str], spec: &VerifierSpec) -> PrmResult`:**
  - If `steps.len() < 2`: returns `overall_score = 0.0`, `first_error_step = None`, `steps = []` (never `1.0`).
  - **Per-Step Pre-Check:**
    - Forbidden tags (`<think>`, `\boxed{`) -> `soundness = 0.0, error_kind = ForbiddenTag`.
    - Non-EN text (`!is_valid_en_text`) -> `soundness = 0.0, error_kind = NonEnglishText`.
    - Empty/unparseable checkpoint or `count_words_bytes(step) > 28` -> `soundness = 0.0, error_kind = ParseFailure` (or `FormatViolation` if `> 28` words on `DenseStep`).
    - Identical normalized checkpoint to `steps[i]` -> `soundness = 1.0, progress = 0.0, bridgeability = 1.0, error_kind = NoProgress`.
  - **Per-Pillar Transition `i` (`steps[i] -> steps[i+1]`):**
    - **P1 (`State:` / `Constraint:`):** Parses active entity/slot bindings or ordering assertions. `soundness = 1.0` if consistent with prior step and clues (`StateViolation` otherwise); `progress = 1.0` if resolved bindings/eliminated options strictly increase (`0.5` if equal, `0.2` if expanded); `bridgeability = 1.0` for `1 <= delta_bindings <= 2` (`0.7` for `3..=4`, `0.4` for `> 4`).
    - **P2 (`Rule:` / `State:`):** Parses quantifier polarity, `(Agent, Action, Patient)` tuple, or synset/supersense check. `soundness = 1.0` if polarity/roles/disjointness preserved (`StateViolation` otherwise); `progress = 1.0` per stage advance; `bridgeability = 1.0` for 1-stage (`0.7` for 2, `0.4` for `>= 3`).
    - **P3 (`Bridge:` / `Date delta:` / `Unit:`):** Parses intermediate bridge entity, `days_from_civil` delta, or exact rational unit step. `soundness = 1.0` if exact (`UnitMismatch` / `ExactMismatch` / `StateViolation` otherwise); `progress = 1.0` per resolved hop/delta/conversion; `bridgeability = 1.0` for 1-hop/1-conversion (`0.7` for 2-hop, `0.4` for unstated jump).
    - **P4 (`Span:` / `Check:`):** Verifies every quoted span is verbatim in `passage` (`SpanNotGrounded` otherwise) and zero `forbidden_leak_terms` appear (`ParametricLeak` otherwise); `progress = 1.0` per grounded span/attribute check; `bridgeability = 1.0` for 1–2 sentences (`0.7` for 3, `0.4` for `>= 4`).
  - **`overall_score` Aggregation:**
    - If `first_error_step = Some(idx)` (first transition with `soundness < 0.5`): `overall_score = idx as f64 / num_transitions as f64` (prefix credit).
    - Else: mean over all transitions where `NoProgress` scores `0.0` and real transitions score `0.7 * soundness + 0.2 * progress + 0.1 * bridgeability`.
    - For all generated single-delta `0-KV` samples, `soundness == 1.0, progress == 1.0, bridgeability == 1.0`, yielding `overall_score == 1.0`.
- **`compute_grpo_reward(verify: &VerifyResult, steps: &[&str], step_scores: &[StepScore]) -> f64`:**
  1. If `!verify.format_ok`: return **`0.0`**.
  2. `has_real_progress = steps.len() >= 2 && step_scores.iter().any(|s| s.soundness >= 0.5 && s.progress > 0.2 && s.error_kind != LexqErrorKind::NoProgress)`.
  3. `effective_prm = if has_real_progress { verify.prm_score } else { 0.0 }`.
  4. If `verify.outcome_ok`: return **`0.70 + 0.30 * effective_prm`** (range `[0.70, 1.00]`).
     Else: return **`(0.02 * effective_prm).min(0.02)`** (range `[0.00, 0.02]`, strictly preventing wrong-answer PRM reward hacking).

### 5.6 Zero-Allocation Hot-Path Architecture (`>= 5M tok/s`, `100k < 2.0s`)

- `verify_bytes(response: &[u8], spec: &VerifierSpec, scratch: &mut VerifyScratch) -> VerifyResult`:
  - Single-pass UTF-8 / `is_valid_en_text` / `<think>` / `\boxed{` byte scanner with early exit.
  - Stack `[u8; 512]` buffers for normalized answer extraction and ASCII lowercase folding.
  - Two-pointer whitespace-collapsed slice matcher for verbatim `NliWithSpan` / `ConflictPairCheck` grounding and `forbidden_leak_terms` word-bounded search.
  - Reusable `VerifyScratch` (`Vec` buffers cleared via `.clear()` without freeing capacity across batch calls).

---

## 6. CLI (`lexq-cli`), Python C-ABI (`lexq-py`) & WASM (`lexq-wasm`)

### 6.1 `lexq-cli` Subcommands & Exit Codes

- **Exit Codes:** `0` = success / verified pass / audit clean / report-only evaluators (`eval-score`, `episode-eval`, `prm`, `bench`); `1` = verification failure (`verify` fail, `audit` failure, `episode-audit` fail, `coach` `needs_coaching == true`, `gen --audit` failure); `2` = CLI usage error (unknown flag, invalid `--lang`, `--depths`, `--spec-json`, etc.) or `UnsupportedInMilestone`; `3` = file I/O / write / flush failure or pack corruption (`PackError`).
- **Subcommands:**
  - `lexq-cli gen|generate [--count <N>] [--seed <u64>] [--shard <u32>] [--domain mixed|logic|ling|world|rag] [--format textbook|chatml|jsonl] [--mode pretrain|sft|rlvr] [--curriculum easy|pretrain|balanced|hard|stage0..stage4] [--tiers 1,2,3,4,5] [--families f1,f2] [--split all|train|eval] [--verify-manifest] [--audit] [--lang en|tr] [--pack <lexq_pack.bin>] [--out-dir <dir> --target-tokens <T> --shard-tokens <S> --compress zstd|none]`
  - `lexq-cli lesson-gen --pack <lexq_pack.bin> [--bridge-pack <lexq_pack_en.bin>] [--count <N> | --out-dir <dir>] [--target-tokens <T>] [--shard-tokens <S>] [--split all|train|eval] [--compress zstd|none] [--lang en|tr] [--seed <u64>] [--shard <u32>] [--no-core-first]`
  - `lexq-cli verify --spec-json <json> --response <str> [--steps 's1 || s2'] [--lang en|tr]` (or `--jsonl <path> [--lang en|tr]`)
  - `lexq-cli prm "<step1> || <step2> || ..."` `[--spec-json <json>] [--lang en|tr]`
  - `lexq-cli filter --input <in.jsonl[.zst]> --out-pass <pass.jsonl[.zst]> [--out-reject <rej.jsonl[.zst]>] [--min-prm 0.85] [--reject-first-error] [--max-records <N>] [--pack <lexq_pack.bin>] [--lang en|tr]`
  - `lexq-cli audit --input <file.jsonl[.zst]|file.txt[.zst]|file.chatml[.zst]> [--mode pretrain|sft|rlvr] [--verify-manifest <path>] [--max-records <N>] [--lang en|tr]`
  - `lexq-cli coach --response <text> --spec <json> [--steps 's1 || s2'] [--lang en|tr]`
  - `lexq-cli eval-set --out <eval.jsonl> [--domain logic|ling|world|rag|mixed] [--per-family <N>] [--tiers 1,2,3,4,5] [--families f1,f2] [--split all|train|eval] [--pack <lexq_pack.bin>] [--exclude-fps <train.jsonl>] [--lang en|tr] [--seed <N>]`
  - `lexq-cli eval-score --eval-set <eval.jsonl> --preds <preds.jsonl> [--lang en|tr]`
  - `lexq-cli ingest [--out <lexq_pack.bin>] [--wikidata <path>] [--wiki-leads <path>] [--wiki-sections] [--max-wiki-bytes <N>] [--wordnet <dir>] [--kaikki <path>] [--conceptnet <path>] [--min-sitelinks <N>] [--max-entities <N>] [--lang en|tr]`
  - `lexq-cli pack-info <lexq_pack.bin>`
  - `lexq-cli bench [--samples 100000] [--target-tokens 50000000] [--pack <lexq_pack.bin>]`
  - `lexq-cli episode-gen [--count <N>] [--out-dir <dir>] [--format jsonl|lxep|both] [--compress zstd|none] [--families f1,f2] [--min-steps <N>] [--max-steps <N>] [--split all|train|eval] [--split-mode group|compound_ood] [--view full|surfaces_only|surfaces_outcomes|surfaces_spans|hide_events] [--no-contrasts] [--pack <lexq_pack.bin>] [--seed <N>] [--shard <N>]`
  - `lexq-cli episode-audit <PATH>`
  - `lexq-cli episode-eval <GOLD_PATH> <PRED_JSONL>`
  - `lexq-cli episode-bench [--count <N>] [--shards <S>] [--out-dir <dir>] [--families f1,f2] [--min-steps <N>] [--max-steps <N>] [--pack <lexq_pack.bin>] [--novelty-curve] [--adversarial] [--seed <N>] [--no-contrasts]`
  - `lexq-cli episode-depth-bench [--depths 2,4,8,16,32] [--per-depth <N>] [--topology NAME] [--distractors <K>] [--verify-minimality] [--seed <N>] [--out-dir <dir>]` (strict `--depths` CSV validation in `1..=48`, exit `2` on invalid/`0`)
  - `lexq-cli episode-curriculum [--spec-json JSON] [--count <N>] [--out-dir <dir>] [--depths 2,4,8,16] [--distractors <K>] [--targeted-ratio <F>] [--explore-ratio <F>] [--replay-ratio <F>] [--split-mode group|compound_ood] [--syntactic-styles canonical,passive,inverted,object_fronted,pronoun_coref,pro_drop] [--lexical-verbs] [--opening-diversity] [--multiword-rate <F>] [--entity-overlap-rate <F>] [--query-diversity] [--bitemporal-rate <F>] [--external-report-rate <F>] [--evidential-rate <F>] [--epistemic-rate <F>] [--counterfactual-rate <F>] [--paraphrase] [--order-perm] [--equifinal] [--anti-recency] [--seed <N>]`
  - `lexq-cli episode-fixture-pack --out-dir <dir> [--seed <N>] [--stage2d | --stage2d-v2]`

### 6.2 `lexq-py` Typed C-ABI Signatures, Pack Cache & Python API

`crates/py/src/lib.rs` compiles as `crate-type = ["cdylib", "rlib"]`. Every `extern "C"` entrypoint wraps body execution in `std::panic::catch_unwind`, converts invalid UTF-8 or panic payloads into `{"error":"..."}` JSON, returns heap-allocated `*mut c_char` freed via `lexq_free_str`, and looks up packs in a process-local `OnceLock<Mutex<HashMap<PackCacheKey, (Arc<KnowledgePack>, Arc<PackGenIndex>)>>>` cache (recovering cleanly from poisoned mutexes via `.unwrap_or_else(|e| e.into_inner())`) so RLVR loops never re-mmap or re-verify `lexq_pack.bin` on repeated calls.

Every high-level Python wrapper calls `_raise_if_cabi_error` (raising `ValueError` on invalid arguments/specs/corrupt payloads or `RuntimeError` on `UnsupportedInMilestone`, FFI panics, or I/O errors) rather than returning raw `{"error": ...}` dicts. All language-aware Python functions accept `lang: str = "en"`.

| Python API (`crates/py/python/lexq`) | Underlying C-ABI Symbol (`crates/py/src/lib.rs`) | Behavior & Return Schema |
| :--- | :--- | :--- |
| `verify_response(response, spec, lang="en")` | `lexq_verify_response_lang` (`lexq_verify_response`) | `VerifyResult` JSON (`{outcome_ok, prm_score, format_ok, error_kind, first_error_step}`). |
| `verify_batch(items, lang="en")` | `lexq_verify_batch_jsonl_lang` (`lexq_verify_batch_jsonl`) | Input lines `{"response":str,"verifier_spec":{...},"steps":[str]?,"lang":str?}`; Rayon parallel `verify_with_steps_lang`, returns `[VerifyResult, ...]`. |
| `score_prm(steps, spec=None, lang="en")` | `lexq_score_prm_lang_json` (`lexq_score_prm_json`) | Accepts JSON array or `" \|\| "` string (`steps == None` / `NULL` -> `""`); `spec == None` runs structural-only mode; returns `{first_error_step, overall_score, steps}`. |
| `compute_grpo_reward(response, spec, steps=None, lang="en")` | `lexq_compute_grpo_reward_lang_json` (`lexq_compute_grpo_reward_json`) | Returns `{reward, outcome_ok, format_ok, prm_score, first_error_step, error_kind}`. For direct-output `ConstraintBundle` / `StrictJsonSchema`, empty `steps` yields `prm_score = 1.0` when `outcome_ok && format_ok`. |
| `audit_dataset(input_path, mode=None, verify_manifest=None, max_records=None, lang="en")` | `lexq_audit_dataset_lang_json` (`lexq_audit_dataset_json`) | Audits `.jsonl[.zst]`, `.txt[.zst]`, or `.chatml[.zst]` shards (and optional `.verify.jsonl[.zst]` manifest); returns `AuditReport`. |
| `filter_dataset(input_path, out_pass, out_reject=None, min_prm=0.85, reject_first_error=True, max_records=None, pack_path=None, lang="en")` | `lexq_filter_dataset_lang_json` (`lexq_filter_dataset_json`) | Layer-B verifier + PRM corpus gate (validates `pack_path` via `KnowledgePack::open` if given); returns `FilterReport`. |
| `pack_info(pack_path)` | `lexq_pack_info_json` | Returns `PackHeader` + section stats JSON. |
| `prompt_fingerprint(prompt)` | `lexq_prompt_fingerprint` | Returns 64-bit `xxh3_64` normalized prompt fingerprint (`int`). |
| `diagnose_and_coach(response, spec, steps=None, lang="en")` | `lexq_diagnose_and_coach_lang_json` (`lexq_diagnose_and_coach_json`) | Returns zero-token-leak `CoachHint` JSON (`needs_coaching`, `error_kind`, `first_error_step`, `coach_prompt`, `answer_leaked`, etc.). |
| `generate_drill(family, tier=3, count=6, seed=42, shard_id=0, mode="rlvr", exclude_fps=None, pack_path=None, lang="en")` | `lexq_generate_drill_jsonl_lang` (`lexq_generate_drill_jsonl`) | Generates targeted unseen drill items excluding `exclude_fps`; returns `list[dict]`. |
| `mine_hard_examples(failed_rules=None, failed_domains=None, count=32, seed=42, shard_id=0, pack_path=None, lang="en")` | `lexq_mine_hard_jsonl_lang` (`lexq_mine_hard_jsonl`) | Forces `rlvr` mode; returns `list[dict]` weighted by failure counts. |
| `generate_samples(count=32, seed=42, shard_id=0, domain="mixed", mode="pretrain", pack_path=None, curriculum="balanced", tiers=None, families=None, split="all", lang="en")` | `lexq_generate_jsonl_v3` (`lexq_generate_jsonl[_ex|_v2]`) | Generates verified `SyntheticSample` `list[dict]` with optional pack, tier mask, family filter, split, and language. |
| `generate_stream(out_dir, target_tokens=10_000_000, shard_tokens=5_000_000, seed=42, start_shard_id=0, domain="mixed", format="textbook", mode="pretrain", curriculum="balanced", compress="zstd", pack_path=None, tiers=None, families=None, split="all", lang="en")` | `lexq_generate_stream_json_v3` (`lexq_generate_stream_json[_ex|_v2]`) | Streams `O(1)` RAM `.zst` or plain shards + `manifest.json`; returns `StreamManifest` dict. |
| `generate_lessons(pack_path, count=8, seed=2026, shard_id=0, split="all", core_first=True, lang="en", bridge_pack_path=None)` | `lexq_generate_lessons_jsonl_v2` (`lexq_generate_lessons_jsonl`) | Compiles cross-topic 512–1024-token curriculum lessons (with optional EN↔TR `--bridge-pack`); returns `list[dict]`. |
| `generate_lesson_stream(out_dir, pack_path, target_tokens=1_000_000, shard_tokens=1_000_000, seed=2026, start_shard_id=0, split="all", core_first=True, compress="zstd", lang="en", bridge_pack_path=None)` | `lexq_generate_lesson_stream_json_v2` (`lexq_generate_lesson_stream_json`) | Streams lesson shards + companion `.verify.jsonl[.zst]` manifests; returns lesson `StreamManifest` dict. |
| `open_episode_shard(path)` -> `EpisodeShard` | `lexq_decode_episode_bin_json` | Zero-copy `mmap` + `memoryview` reader validating `.lxep` v1 header (`magic == b"LXEP"`, `format_version == 1`, `schema_version == 1`, `endian_bom == 0x01020304`, `index_offset == 64`, `payload_offset == 64 + ep_count * 40`, `payload_offset + payload_len == file_len`) and record bounds (`index_entry`, `raw_record_view`, `group_indices`, `__getitem__`). |
| `generate_episodes(count=24, seed=2026, shard_id=0, families=None, split="all", split_mode="group", view="full", include_contrasts=True, pack_path=None)` / `write_episode_shard(...)` | `lexq_generate_episodes_jsonl` / `lexq_write_episodes_lxep` | Generates `WorldEpisode` v1 batches in JSONL or writes `.lxep` binary shards. |
| `generate_curriculum_episodes(spec)` | `lexq_generate_curriculum_episodes_jsonl` | Runs Stage 2D `CurriculumSpec` generator; returns `(episodes, report)`. |
| `audit_episode(episode)` / `verify_semantic_state(...)` / `score_twin_probe(orig_ok, variants)` | `lexq_audit_episode_json` / `lexq_verify_semantic_iso_json` / `lexq_score_twin_probe_json` | Structural/span audit, anchored semantic-state isomorphism, and strict Twin Probe scoring. |
| *(Internal FFI cleanup)* | `lexq_free_str(ptr: *mut c_char)` | Frees heap string allocated by `lexq-py`. |

**Python Package Modules (`crates/py/python/lexq/`):**
- `__init__.py`: `ctypes` bindings, `_raise_if_cabi_error`, `EpisodeShard`, and all high-level functions listed above.
- `tutor.py`: `MasteryExamSession(..., lang="en")` (direct-output exemption via `spec.get("kind") in ("ConstraintBundle", "StrictJsonSchema")`, `PASSED_CLEAN`, `NEEDS_TUTOR`, `MASTERY_DRILL`, `PASSED_MASTERY`, `FAILED_NO_DRILLS`, `FAILED_TUTOR_RETRY`, `FAILED_MAX_ROUNDS`, staged `distill_records` committed only on `PASSED_CLEAN` / `PASSED_MASTERY`), `TutorRewardConfig`, `TurnOutcome`, `DistillRecord`.
- `rlvr.py`: `RLVRCurriculumLoop(..., lang="en")` and `RolloutItem` for online GRPO rollout tracking and failure-weighted `mine_hard_examples` replay.

### 6.3 `lexq-wasm` Browser Exports

`crates/wasm/src/lib.rs` exports 13 `wasm_bindgen` entrypoints:
- **Core (10):** `wasm_version`, `wasm_prompt_fingerprint`, `wasm_pack_info`, `wasm_load_pack_bytes`, `wasm_reset_demo_pack`, `wasm_generate_drill`, `wasm_verify_response`, `wasm_diagnose_and_coach`, `wasm_bench_verify`, `wasm_tutor_reward_summary`.
- **Additive Multilingual (`*_lang`, 3):** `wasm_generate_drill_lang`, `wasm_verify_response_lang`, `wasm_diagnose_and_coach_lang` (accepting `"en"` or `"tr"`).

---

## 7. Strict Sequential Milestones 1 -> 2 -> 3 & Hard Exit Gates

Implementation agents MUST execute milestones strictly sequentially. **No Milestone 2 code may be written until all Milestone 1 exit gates pass 100%; no Milestone 3 code may be written until all Milestone 2 exit gates pass 100%.**

| Milestone | Deliverable Scope | Hard Exit Gate (100% Pass Required Before Advancing) |
| :--- | :--- | :--- |
| **Milestone 1** | `lexq-core` (enums, `SplitMix64`, `xxh3_64` fingerprint, `units`, `datetime`, `text` EN/word/sentence, `memmap2` header/CSR reader stub), `lexq-ingest` (schema stub), `lexq-verify` (all 11 `VerifierSpec` variants + zero-dep JSON parser, 3-axis PRM, GRPO, zero-alloc hot path), `lexq-gen` (Pillar 1 all 7 families + exact CSP solver + 12 skins + `QuotaTracker` 4M `xxh3_64` + 500-reject freeze + `.zst` streaming), `lexq-cli` (`gen`, `verify`, `prm`, `bench`), `lexq-py` (`cdylib` + Python `ctypes`, M2 entrypoints returning `UnsupportedInMilestone`) | 1. `cargo test --workspace` 100% pass: CSP uniqueness (`1` / `0` / `>= 2`), negation extraction (`"not Paris, it is Lyon"` & `"Lyon, not Paris"` -> `"Lyon"`; `"not Paris"` -> reject), `NliWithSpan` short-passage ratio bypass + `>= 0.80` overlap + full-response `ParametricLeak`, `ConstraintBundle` abbrev/hyphen/dash/list-item rules, zero `<think>`/`\boxed{}`/non-EN leaks.<br>2. `lexq-cli bench`: `lexq-verify >= 5M tok/s` (`100k` samples `< 2.0s`); Pillar 1 `.zst` stream `>= 3M tok/s`.<br>3. Python `ctypes` smoke & parity tests pass 100%. |
| **Milestone 2** | `lexq-ingest` (Wikidata + EN Wikipedia Leads -> atomic `.tmp` rename `lexq_pack.bin`), `lexq-core::pack` full `memmap2` CSR loader + overflow/overlap/foreign-index/`xxh3_64` validation, `lexq-gen` Pillar 3 (`world_*` 4 families) + Pillar 4 (`rag_*` 3 families) + `filter_dataset`, `lexq-cli` (`ingest`, `pack-info`, `filter`), `lexq-py` (`pack_info` + `filter_dataset` active + `OnceLock` pack cache) | 1. Synthetic mini-dump ingestion builds valid `lexq_pack.bin` and cleanly rejects truncated/corrupted/overlapping/misaligned/wrong-endian/bad-CSR packs without panic.<br>2. Zero `Not Mentioned` leaks (dates/numbers/demonyms/property keywords), zero open-world negative hallucinations, 100% `a`/`an` agreement + unique word-bounded mutations + age/duration cross-check + BCE `days_from_civil` + `units` rational parity.<br>3. `lexq-cli filter` & 3-pillar `.zst` streaming (`100%` verified before disk write) pass. |
| **Milestone 3** | `lexq-ingest` (WordNet 3.1 + Kaikki EN + ConceptNet 5.7 EN into `lexq_pack.bin`), `lexq-gen` Pillar 2 (`natlog_monotonicity`, `syntax_isomorphism`, `lex_sense_contrast`, `commonsense_conflict`) + full `25/15/30/30` 4-pillar mix + closed-loop `mine_hard_examples` across all 18 families | 1. All 18 families pass 100% verifier, stem-leak, monosemous/sense-dominant concrete noun (`lemma_sense_count` / `sense_freq_pct`), action-transitive verb, and disjoint supersense / explicit ConceptNet negative tests.<br>2. `mine_hard_examples` routes failure tags across all 18 families.<br>3. Full-scale streaming soak (`>= 100M` token profile / `1B` target) keeps RSS `< 512 MiB` (excluding OS page cache), auto-freezes finite pools cleanly (`all_families_frozen` / `global_reject_limit`), and sustains `>= 5M tok/s` verifier throughput. |

---

## 8. Point-by-Point Architectural Review & Acceptance Audit Matrix

| # | Architectural Decision / Review Feedback Point | Exact Resolution in `LEXQ_SPEC.md` |
| :---: | :--- | :--- |
| **1** | **Standalone `lexq/` repository (fast pod build, zero `qedx` coupling)** | §1.1–1.3: Standalone `lexq/Cargo.toml` (`resolver = "3"`, `edition = "2024"`), zero `qedx`/`qedx-units` dependencies, self-contained `lexq-core::datetime` and `lexq-core::units`, workspace `unsafe_code = "deny"` + `#![forbid(unsafe_code)]` on pure-safe crates. |
| **2** | **Plain `memmap2` CSR `lexq_pack.bin` (explicitly NO `rkyv`)** | §3.1–3.4: 128 B `PackHeader`, 32 B `SectionEntry`, `PackedStr(u64)`, 12 `#[repr(C)]` `Pod + Zeroable` CSR tables (`EntityRec` 40 B, widened `ClaimRec` `i64` date packing, `WnLemmaRec.lemma_sense_count`), atomic `.tmp` rename + checked arithmetic + overlap/UTF-8/CSR validation. |
| **3** | **Deduplication hash decision (`xxh3_64` vs `FNV-1a`)** | §2.3: Locked to `xxh3_64` (`20–30 GB/s` SIMD, SMHasher avalanche on templated prompts, `4.34e-7` 4M-window collision bound, zero-alloc `[u8; 256]` streaming normalization, `IdentityHasher`). |
| **4** | **Anti-Swamp invariants & `0%` `\boxed{}`** | §2.4: `100% EN-only` closed codepoint allowlist, `0% <think>`, `0% \boxed{}` (`45/45/10` in `pretrain`/`sft`, `90/10/0` in `rlvr`), `0-KV` single-delta `<= 28 words/line` checkpoints, zero-poisoning gate (`outcome_ok && format_ok && prm_score >= 1.0 - 1e-9`). |
| **5** | **Natural phrasing vs RLVR extraction split** | §4.4: Explicit `--mode rlvr` (`90/10/0` + prompt anchor) + `extract_rlvr_answer` Priority 1 bottom-up anchors & Priority 2 negation-safe tail extractor (`"not Paris, it is Lyon"` & `"Lyon, not Paris"` -> `"Lyon"`; pure `"not Paris"` -> reject; exemptions for `NliWithSpan`/`AbstentionCheck`/`ConstraintBundle`). |
| **6** | **Pillar 1 CSP uniqueness & domain skins** | §4.3: `solve_csp_count(clues, max_count = 2)` proving `1`, `0`, or `>= 2` solutions across 12 orthogonal domain skins. |
| **7** | **Pillar 2 lexical/ontological hygiene** | §4.3: Monosemous/sense-dominant concrete nouns (`is_concrete == 1 && (lemma_sense_count == 1 || sense_freq_pct >= 75)`), ~250-verb `ACTION_TRANSITIVE_VERB` allowlist (no stative/phrasal passives), `shares_stem` exclusion, disjoint supersense swaps & explicit ConceptNet negatives (missing edge never implausible). |
| **8** | **Pillar 3 exact date/unit semantics & open-world guard** | §2.5, §2.6, §3.5: BCE-aligned Hinnant `days_from_civil` (`-1 -> 0` astronomical, `366` days `1 BCE -> 1 CE`), pinned `i128/u128` rationals (`ton`, `tonne`, `long_ton`, `gal`, `imp_gal`, Julian `year`), open-world guard restricting negatives to `is_functional == 1` conflicts or disjoint `type_mask`. |
| **9** | **Pillar 4 leak-free `Not Mentioned` & safe mutations** | §4.3: Date/number(`5%`)/~180-demonym/`trigger_keywords` leak check; unique word-bounded single-point mutations with `a`/`an` agreement + age/duration cross-check. |
| **10** | **`NliWithSpan` anti-hack rules & `ParametricLeak`** | §5.3.6: `max_span_chars = 220`, `max_passage_ratio = 0.45` (bypassed when `passage.len() < 160` with `<= 1` sentence), full `gold_span` or `>= 0.80` token overlap, full-response `forbidden_leak_terms` scan. |
| **11** | **`ConstraintBundle` word/sentence/list-item determinism** | §5.3.9, §5.4: Exact em/en-dash word split, hyphen/apostrophe single-word retention, decimal/abbreviation/multi-period acronym/initial sentence exclusions, stripped list-item bounds/sort/acrostic rules. |
| **12** | **3-axis PRM, GRPO guard & zero-alloc `>= 5M tok/s`** | §5.5, §5.6: `steps.len() < 2 -> 0.0`, `NoProgress -> 0.0`, `0.70 + 0.30 * effective_prm` vs `min(0.02, 0.02 * effective_prm)`, `verify_bytes` + `VerifyScratch` (`100k < 2.0s`). |
| **13** | **Rayon `QuotaTracker`, `lexq-py` C-ABI & sequential M1->M2->M3** | §4.5, §6.2, §7: `frozen_mask: u32`, `ChunkItem` reject propagation, `>= 500` auto-freeze / `5,000` global halt, typed `lexq-py` signatures + `OnceLock` pack cache + M1 `UnsupportedInMilestone`, non-overlapping M1 -> M2 -> M3 gates. |
