//! Architecture-agnostic `WorldEpisode` semantic contract (schema v1) and JSONL reference codec.
//!
//! `WorldEpisode` represents grounded worlds, bitemporal facts, orthogonal epistemic/semantic axes,
//! observer visibility/observation/belief separation, exact or bounded information-gain traces,
//! multi-lingual surface realizations with byte spans, and contrast links. It deliberately avoids
//! mandating any downstream architecture's opcodes, registers, VM, or learned representation.

use core::cmp::Ordering;
use core::fmt::Write as _;

use xxhash_rust::xxh3::xxh3_64;

use crate::json::{JsonVal, parse_json_bytes, write_json_str, write_json_val};
use crate::types::{Lang, PackSplit};

pub const WORLD_EPISODE_SCHEMA_VERSION: u16 = 1;

// -----------------------------------------------------------------------------
// 1. Entities & Anchoring
// -----------------------------------------------------------------------------

/// Controls how an entity participates in anchored alpha-equivalence checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnchorMode {
    /// Named, QID-bound, or externally referenced entity; identity MUST NOT swap.
    Anchored,
    /// Internal, existential, or unnamed entity; equivalent up to bijection.
    Anonymous,
}

impl AnchorMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            AnchorMode::Anchored => "anchored",
            AnchorMode::Anonymous => "anonymous",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "anchored" => Ok(AnchorMode::Anchored),
            "anonymous" => Ok(AnchorMode::Anonymous),
            other => Err(format!("unknown AnchorMode: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityNode {
    pub id: u32,
    pub kind: String,
    pub anchor: AnchorMode,
    pub canonical: String,
    pub aliases: Vec<String>,
    pub external_ref: Option<String>,
}

// -----------------------------------------------------------------------------
// 2. Orthogonal Semantic & Epistemic Axes
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Polarity {
    Positive,
    Negative,
}

impl Polarity {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Polarity::Positive => "positive",
            Polarity::Negative => "negative",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "positive" => Ok(Polarity::Positive),
            "negative" => Ok(Polarity::Negative),
            other => Err(format!("unknown Polarity: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    Actual,
    Hypothetical,
    Planned,
    Possible,
    Obligatory,
    Counterfactual,
}

impl Modality {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Modality::Actual => "actual",
            Modality::Hypothetical => "hypothetical",
            Modality::Planned => "planned",
            Modality::Possible => "possible",
            Modality::Obligatory => "obligatory",
            Modality::Counterfactual => "counterfactual",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "actual" => Ok(Modality::Actual),
            "hypothetical" => Ok(Modality::Hypothetical),
            "planned" => Ok(Modality::Planned),
            "possible" => Ok(Modality::Possible),
            "obligatory" => Ok(Modality::Obligatory),
            "counterfactual" => Ok(Modality::Counterfactual),
            other => Err(format!("unknown Modality: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tense {
    Past,
    Present,
    Future,
    Timeless,
}

impl Tense {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Tense::Past => "past",
            Tense::Present => "present",
            Tense::Future => "future",
            Tense::Timeless => "timeless",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "past" => Ok(Tense::Past),
            "present" => Ok(Tense::Present),
            "future" => Ok(Tense::Future),
            "timeless" => Ok(Tense::Timeless),
            other => Err(format!("unknown Tense: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Evidentiality {
    Direct,
    Reported,
    Inferred,
    Unspecified,
}

impl Evidentiality {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Evidentiality::Direct => "direct",
            Evidentiality::Reported => "reported",
            Evidentiality::Inferred => "inferred",
            Evidentiality::Unspecified => "unspecified",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "direct" => Ok(Evidentiality::Direct),
            "reported" => Ok(Evidentiality::Reported),
            "inferred" => Ok(Evidentiality::Inferred),
            "unspecified" => Ok(Evidentiality::Unspecified),
            other => Err(format!("unknown Evidentiality: {other}")),
        }
    }
}

/// Distinguishes closed synthetic world ground truth from source-backed claims and beliefs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EpistemicStatus {
    SyntheticWorldTruth,
    SourceSupportedClaim,
    AgentBelief,
    ConflictingClaims,
    Unknown,
}

impl EpistemicStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            EpistemicStatus::SyntheticWorldTruth => "synthetic_world_truth",
            EpistemicStatus::SourceSupportedClaim => "source_supported_claim",
            EpistemicStatus::AgentBelief => "agent_belief",
            EpistemicStatus::ConflictingClaims => "conflicting_claims",
            EpistemicStatus::Unknown => "unknown",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "synthetic_world_truth" => Ok(EpistemicStatus::SyntheticWorldTruth),
            "source_supported_claim" => Ok(EpistemicStatus::SourceSupportedClaim),
            "agent_belief" => Ok(EpistemicStatus::AgentBelief),
            "conflicting_claims" => Ok(EpistemicStatus::ConflictingClaims),
            "unknown" => Ok(EpistemicStatus::Unknown),
            other => Err(format!("unknown EpistemicStatus: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceReliability {
    SyntheticOracle,
    VerifiedReference,
    UnverifiedReport,
    Conflicting,
    Adversarial,
    Unknown,
}

impl SourceReliability {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            SourceReliability::SyntheticOracle => "synthetic_oracle",
            SourceReliability::VerifiedReference => "verified_reference",
            SourceReliability::UnverifiedReport => "unverified_report",
            SourceReliability::Conflicting => "conflicting",
            SourceReliability::Adversarial => "adversarial",
            SourceReliability::Unknown => "unknown",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "synthetic_oracle" => Ok(SourceReliability::SyntheticOracle),
            "verified_reference" => Ok(SourceReliability::VerifiedReference),
            "unverified_report" => Ok(SourceReliability::UnverifiedReport),
            "conflicting" => Ok(SourceReliability::Conflicting),
            "adversarial" => Ok(SourceReliability::Adversarial),
            "unknown" => Ok(SourceReliability::Unknown),
            other => Err(format!("unknown SourceReliability: {other}")),
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Bitemporal Intervals (Valid Time + Recorded Time)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TimePoint {
    Step(i64),
    IsoDate(String),
}

/// Parses signed `YYYY[-MM[-DD]]` strings (including negative BCE years like `"-0440"`).
fn parse_iso_ymd(s: &str) -> Option<(i64, u8, u8)> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    let mut parts = rest.split('-');
    let year_str = parts.next()?;
    if year_str.is_empty() || !year_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let abs_year: i64 = year_str.parse().ok()?;
    let year = if neg { abs_year.checked_neg()? } else { abs_year };

    let month = match parts.next() {
        None => 0u8,
        Some(m) if !m.is_empty() && m.bytes().all(|b| b.is_ascii_digit()) => {
            let v: u8 = m.parse().ok()?;
            if !(1..=12).contains(&v) {
                return None;
            }
            v
        }
        Some(_) => return None,
    };
    let day = match parts.next() {
        None => 0u8,
        Some(d) if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) => {
            let v: u8 = d.parse().ok()?;
            if !(1..=31).contains(&v) {
                return None;
            }
            v
        }
        Some(_) => return None,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((year, month, day))
}

impl TimePoint {
    /// Compares two `TimePoint` values of the same variant; returns `None` for mismatched
    /// variants or unparseable ISO dates.
    pub fn cmp_same_kind(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (TimePoint::Step(a), TimePoint::Step(b)) => Some(a.cmp(b)),
            (TimePoint::IsoDate(a), TimePoint::IsoDate(b)) => {
                let pa = parse_iso_ymd(a)?;
                let pb = parse_iso_ymd(b)?;
                Some(pa.cmp(&pb))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RevisionKind {
    Initial,
    WorldUpdate,
    Correction,
    Retraction,
}

impl RevisionKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            RevisionKind::Initial => "initial",
            RevisionKind::WorldUpdate => "world_update",
            RevisionKind::Correction => "correction",
            RevisionKind::Retraction => "retraction",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "initial" => Ok(RevisionKind::Initial),
            "world_update" => Ok(RevisionKind::WorldUpdate),
            "correction" => Ok(RevisionKind::Correction),
            "retraction" => Ok(RevisionKind::Retraction),
            other => Err(format!("unknown RevisionKind: {other}")),
        }
    }
}

/// Half-open `[from, until)` bitemporal interval separating real-world validity time
/// from knowledge-recording time.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BitemporalSpan {
    pub valid_from: Option<TimePoint>,
    pub valid_until: Option<TimePoint>,
    pub recorded_from: Option<TimePoint>,
    pub recorded_until: Option<TimePoint>,
    pub supersedes_fact_id: Option<u32>,
    pub revision_kind: RevisionKind,
}

impl BitemporalSpan {
    pub fn unbounded(revision_kind: RevisionKind) -> Self {
        Self {
            valid_from: None,
            valid_until: None,
            recorded_from: None,
            recorded_until: None,
            supersedes_fact_id: None,
            revision_kind,
        }
    }

    fn contains_half_open(
        from: Option<&TimePoint>,
        until: Option<&TimePoint>,
        t: &TimePoint,
    ) -> bool {
        if let Some(f) = from {
            match f.cmp_same_kind(t) {
                Some(Ordering::Less | Ordering::Equal) => {}
                _ => return false,
            }
        }
        if let Some(u) = until {
            match t.cmp_same_kind(u) {
                Some(Ordering::Less) => {}
                _ => return false,
            }
        }
        true
    }

    /// Returns `true` iff `valid_from <= t < valid_until` (treating `None` as unbounded).
    pub fn is_valid_at(&self, t: &TimePoint) -> bool {
        Self::contains_half_open(self.valid_from.as_ref(), self.valid_until.as_ref(), t)
    }

    /// Returns `true` iff `recorded_from <= t < recorded_until` (treating `None` as unbounded).
    pub fn is_recorded_at(&self, t: &TimePoint) -> bool {
        Self::contains_half_open(self.recorded_from.as_ref(), self.recorded_until.as_ref(), t)
    }

    /// Returns `true` iff valid at `valid_at` AND active in the knowledge record at `recorded_at`.
    pub fn is_active_as_of(&self, valid_at: &TimePoint, recorded_at: &TimePoint) -> bool {
        self.is_valid_at(valid_at) && self.is_recorded_at(recorded_at)
    }

    /// Ensures `valid_from <= valid_until` and `recorded_from <= recorded_until` when both bounds
    /// are present and comparable.
    pub fn bounds_well_formed(&self) -> bool {
        let valid_ok = match (self.valid_from.as_ref(), self.valid_until.as_ref()) {
            (Some(a), Some(b)) => matches!(a.cmp_same_kind(b), Some(Ordering::Less | Ordering::Equal)),
            _ => true,
        };
        let rec_ok = match (self.recorded_from.as_ref(), self.recorded_until.as_ref()) {
            (Some(a), Some(b)) => matches!(a.cmp_same_kind(b), Some(Ordering::Less | Ordering::Equal)),
            _ => true,
        };
        valid_ok && rec_ok
    }
}

// -----------------------------------------------------------------------------
// 4. Observer Layer: Visibility, Observation & Belief (Extensible Nesting)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VisibilitySpec {
    Global,
    Agents(Vec<u32>),
    Hidden,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObservationMode {
    Direct,
    Communicated,
    Inferred,
    Unobserved,
}

impl ObservationMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            ObservationMode::Direct => "direct",
            ObservationMode::Communicated => "communicated",
            ObservationMode::Inferred => "inferred",
            ObservationMode::Unobserved => "unobserved",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "direct" => Ok(ObservationMode::Direct),
            "communicated" => Ok(ObservationMode::Communicated),
            "inferred" => Ok(ObservationMode::Inferred),
            "unobserved" => Ok(ObservationMode::Unobserved),
            other => Err(format!("unknown ObservationMode: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationRec {
    pub id: u32,
    pub step: i64,
    pub observer_entity_id: u32,
    pub target_event_id: Option<u32>,
    pub target_fact_id: Option<u32>,
    pub observed_at: TimePoint,
    pub mode: ObservationMode,
}

/// Supports arbitrary-order epistemic nesting via `about_holder_entity_id` and `about_belief_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeliefRec {
    pub id: u32,
    pub holder_entity_id: u32,
    pub about_holder_entity_id: Option<u32>,
    pub about_belief_id: Option<u32>,
    pub fact_id: u32,
    pub epistemic: EpistemicStatus,
    pub source_reliability: SourceReliability,
    pub bitemporal: BitemporalSpan,
}

// -----------------------------------------------------------------------------
// 5. Values, Facts & Events
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SemanticValue {
    Entity(u32),
    Str(String),
    Int(i64),
    Rational {
        num: i128,
        den: u128,
        unit: Option<String>,
    },
    Bool(bool),
    Time(TimePoint),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactRec {
    pub id: u32,
    pub predicate: String,
    pub subject: u32,
    pub args: Vec<(String, SemanticValue)>,
    pub polarity: Polarity,
    pub modality: Modality,
    pub tense: Tense,
    pub evidentiality: Evidentiality,
    pub epistemic: EpistemicStatus,
    pub source_reliability: SourceReliability,
    pub source_id: Option<String>,
    pub bitemporal: BitemporalSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventRec {
    pub id: u32,
    pub step: i64,
    pub relation: String,
    pub roles: Vec<(String, SemanticValue)>,
    pub polarity: Polarity,
    pub modality: Modality,
    pub tense: Tense,
    pub evidentiality: Evidentiality,
    pub epistemic: EpistemicStatus,
    pub source_reliability: SourceReliability,
    pub visibility: VisibilitySpec,
    pub commits_world_state: bool,
    pub added_fact_ids: Vec<u32>,
    pub closed_fact_ids: Vec<u32>,
    pub unchanged_entity_ids: Vec<u32>,
}

// -----------------------------------------------------------------------------
// 6. Information Gain, Target EIG & Query Cost Contract
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CountPrecision {
    Exact,
    LowerBound,
    Estimated,
}

impl CountPrecision {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            CountPrecision::Exact => "exact",
            CountPrecision::LowerBound => "lower_bound",
            CountPrecision::Estimated => "estimated",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "exact" => Ok(CountPrecision::Exact),
            "lower_bound" => Ok(CountPrecision::LowerBound),
            "estimated" => Ok(CountPrecision::Estimated),
            other => Err(format!("unknown CountPrecision: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InfoStepRole {
    Initial,
    Informative,
    Redundant,
    Contradiction,
}

impl InfoStepRole {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            InfoStepRole::Initial => "initial",
            InfoStepRole::Informative => "informative",
            InfoStepRole::Redundant => "redundant",
            InfoStepRole::Contradiction => "contradiction",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "initial" => Ok(InfoStepRole::Initial),
            "informative" => Ok(InfoStepRole::Informative),
            "redundant" => Ok(InfoStepRole::Redundant),
            "contradiction" => Ok(InfoStepRole::Contradiction),
            other => Err(format!("unknown InfoStepRole: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VarEntropy {
    pub variable: String,
    pub candidate_values: u64,
    pub entropy_bits: f64,
    pub precision: CountPrecision,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateQuery {
    pub query_id: String,
    pub prompt_hint: String,
    pub target_variable: Option<String>,
    pub world_eig_bits: f64,
    pub target_eig_bits: Option<f64>,
    pub query_cost: f64,
    pub eig_per_cost: f64,
    pub precision: CountPrecision,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InfoStepRec {
    pub step: i64,
    pub event_id: Option<u32>,
    pub world_count_before: u64,
    pub world_count_after: u64,
    pub precision: CountPrecision,
    pub world_entropy_before_bits: Option<f64>,
    pub world_entropy_after_bits: Option<f64>,
    pub world_ig_bits: Option<f64>,
    pub target_variable: Option<String>,
    pub target_entropy_before_bits: Option<f64>,
    pub target_entropy_after_bits: Option<f64>,
    pub target_ig_bits: Option<f64>,
    pub observation_cost: f64,
    pub role: InfoStepRole,
    pub unsat_core_steps: Vec<i64>,
    pub unresolved_vars: Vec<VarEntropy>,
    pub optimal_next_queries: Vec<CandidateQuery>,
}

/// Uniform-world Shannon entropy in bits: `log2(count)`, or `None` when `count == 0`.
pub fn entropy_bits_from_uniform_count(count: u64) -> Option<f64> {
    if count == 0 {
        None
    } else {
        Some((count as f64).log2())
    }
}

/// Discrete Shannon entropy in bits: `-sum_i p_i log2(p_i)`, or `None` when total count is `0`.
pub fn entropy_bits_from_counts(counts: &[u64]) -> Option<f64> {
    let total: u128 = counts.iter().map(|&c| c as u128).sum();
    if total == 0 {
        return None;
    }
    let total_f = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) / total_f;
            h -= p * p.log2();
        }
    }
    Some(if h.abs() < 1e-15 { 0.0 } else { h })
}

/// Realized information gain in bits between uniform world sets: `log2(before) - log2(after)`.
pub fn info_gain_bits_from_counts(before: u64, after: u64) -> Option<f64> {
    if before == 0 || after == 0 {
        None
    } else {
        Some((before as f64).log2() - (after as f64).log2())
    }
}

/// Exact expected world-level information gain for a deterministic query partitioning consistent
/// worlds into outcome buckets `outcome_partition_counts`.
pub fn expected_info_gain_world(outcome_partition_counts: &[u64]) -> f64 {
    let total: u128 = outcome_partition_counts.iter().map(|&c| c as u128).sum();
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let h_before = total_f.log2();
    let mut expected_after = 0.0f64;
    for &n_k in outcome_partition_counts {
        if n_k > 0 {
            let n_kf = n_k as f64;
            expected_after += (n_kf / total_f) * n_kf.log2();
        }
    }
    let eig = h_before - expected_after;
    if eig < 0.0 { 0.0 } else { eig }
}

/// Exact mutual information `I(Target; Outcome)` in bits from a joint contingency table
/// `joint_outcome_target_counts[outcome_idx][target_val_idx]`.
pub fn expected_info_gain_target(joint_outcome_target_counts: &[Vec<u64>]) -> f64 {
    let mut max_cols = 0usize;
    let mut total: u128 = 0;
    for row in joint_outcome_target_counts {
        if row.len() > max_cols {
            max_cols = row.len();
        }
        for &c in row {
            total += c as u128;
        }
    }
    if total == 0 || max_cols == 0 {
        return 0.0;
    }
    let mut target_marginals = vec![0u64; max_cols];
    for row in joint_outcome_target_counts {
        for (j, &c) in row.iter().enumerate() {
            target_marginals[j] = target_marginals[j].saturating_add(c);
        }
    }
    let h_target = entropy_bits_from_counts(&target_marginals).unwrap_or(0.0);
    let total_f = total as f64;
    let mut cond_h = 0.0f64;
    for row in joint_outcome_target_counts {
        let row_sum: u128 = row.iter().map(|&c| c as u128).sum();
        if row_sum > 0 {
            let p_k = (row_sum as f64) / total_f;
            let h_given_k = entropy_bits_from_counts(row).unwrap_or(0.0);
            cond_h += p_k * h_given_k;
        }
    }
    let mi = h_target - cond_h;
    if mi < 0.0 { 0.0 } else { mi }
}

/// Returns `eig_bits / query_cost` when `query_cost > 0.0` (and finite), else `0.0`.
#[inline]
pub fn compute_eig_per_cost(eig_bits: f64, query_cost: f64) -> f64 {
    if query_cost > 0.0 && query_cost.is_finite() && eig_bits.is_finite() {
        eig_bits / query_cost
    } else {
        0.0
    }
}

// -----------------------------------------------------------------------------
// 7. Surfaces, Spans, Queries, Contrasts, Non-Binding Hints
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SpanTarget {
    Entity(u32),
    Event(u32),
    Fact(u32),
    Role { event_id: u32, role: String },
    SourceEvidence(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MentionKind {
    Canonical,
    Alias,
    Inflected,
    Pronoun,
    Descriptive,
    Verbatim,
}

impl MentionKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            MentionKind::Canonical => "canonical",
            MentionKind::Alias => "alias",
            MentionKind::Inflected => "inflected",
            MentionKind::Pronoun => "pronoun",
            MentionKind::Descriptive => "descriptive",
            MentionKind::Verbatim => "verbatim",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "canonical" => Ok(MentionKind::Canonical),
            "alias" => Ok(MentionKind::Alias),
            "inflected" => Ok(MentionKind::Inflected),
            "pronoun" => Ok(MentionKind::Pronoun),
            "descriptive" => Ok(MentionKind::Descriptive),
            "verbatim" => Ok(MentionKind::Verbatim),
            other => Err(format!("unknown MentionKind: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextSpan {
    pub byte_start: usize,
    pub byte_end: usize,
    pub target: SpanTarget,
    pub mention_kind: MentionKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceRealization {
    pub surface_id: String,
    pub lang: Lang,
    pub text: String,
    pub style_tags: Vec<String>,
    pub spans: Vec<TextSpan>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryKind {
    FinalState,
    BitemporalAsOf {
        valid_at: TimePoint,
        recorded_at: TimePoint,
    },
    AgentBelief {
        holder_entity_id: u32,
        valid_at: TimePoint,
        recorded_at: TimePoint,
    },
    EpistemicStatus,
    MissingInfoBestQuery,
    Ordering,
    ExactFact,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeQuery {
    pub query_id: String,
    pub kind: QueryKind,
    pub question_en: String,
    pub question_tr: Option<String>,
    pub expected_facts: Vec<FactRec>,
    pub expected_answer: Option<String>,
    pub expected_best_query_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContrastKind {
    Paraphrase,
    CrossLingual,
    RoleSwap,
    PolarityFlip,
    ModalityFlip,
    TenseShift,
    BitemporalRevision,
    SpanMutation,
    PolysemyHomonym,
}

impl ContrastKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            ContrastKind::Paraphrase => "paraphrase",
            ContrastKind::CrossLingual => "cross_lingual",
            ContrastKind::RoleSwap => "role_swap",
            ContrastKind::PolarityFlip => "polarity_flip",
            ContrastKind::ModalityFlip => "modality_flip",
            ContrastKind::TenseShift => "tense_shift",
            ContrastKind::BitemporalRevision => "bitemporal_revision",
            ContrastKind::SpanMutation => "span_mutation",
            ContrastKind::PolysemyHomonym => "polysemy_homonym",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "paraphrase" => Ok(ContrastKind::Paraphrase),
            "cross_lingual" => Ok(ContrastKind::CrossLingual),
            "role_swap" => Ok(ContrastKind::RoleSwap),
            "polarity_flip" => Ok(ContrastKind::PolarityFlip),
            "modality_flip" => Ok(ContrastKind::ModalityFlip),
            "tense_shift" => Ok(ContrastKind::TenseShift),
            "bitemporal_revision" => Ok(ContrastKind::BitemporalRevision),
            "span_mutation" => Ok(ContrastKind::SpanMutation),
            "polysemy_homonym" => Ok(ContrastKind::PolysemyHomonym),
            other => Err(format!("unknown ContrastKind: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContrastLink {
    pub target_episode_id: u64,
    pub kind: ContrastKind,
    pub changed_axes: Vec<String>,
    pub preserves_meaning: bool,
}

/// Non-binding analytical metadata. Never prescribes opcodes or internal representations.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DescriptiveHints {
    pub structure_hint: Option<String>,
    pub ambiguity_tags: Vec<String>,
    pub notes: Vec<String>,
}

// -----------------------------------------------------------------------------
// 8. WorldEpisode Envelope, Views & Compositional Split Routing
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct WorldEpisode {
    pub schema_version: u16,
    pub episode_id: u64,
    pub episode_group_id: u64,
    pub producer: String,
    pub domain_id: String,
    pub compound_tags: Vec<String>,
    pub entities: Vec<EntityNode>,
    pub facts: Vec<FactRec>,
    pub events: Vec<EventRec>,
    pub observations: Vec<ObservationRec>,
    pub beliefs: Vec<BeliefRec>,
    pub info_trace: Vec<InfoStepRec>,
    pub surfaces: Vec<SurfaceRealization>,
    pub queries: Vec<EpisodeQuery>,
    pub contrasts: Vec<ContrastLink>,
    /// Explicitly non-binding descriptive metadata for audit and analysis only.
    pub descriptive_hints: DescriptiveHints,
    /// Extensible opaque structured payload for sibling producers (e.g. `qedx`, `codeq`).
    pub domain_ext: Option<JsonVal>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpisodeViewMask {
    pub include_entities: bool,
    pub include_facts: bool,
    pub include_events: bool,
    pub include_observations: bool,
    pub include_beliefs: bool,
    pub include_info_trace: bool,
    pub include_spans: bool,
    pub include_queries: bool,
    pub include_query_answers: bool,
    pub include_contrasts: bool,
    pub include_hints: bool,
}

impl EpisodeViewMask {
    pub const FULL: Self = Self {
        include_entities: true,
        include_facts: true,
        include_events: true,
        include_observations: true,
        include_beliefs: true,
        include_info_trace: true,
        include_spans: true,
        include_queries: true,
        include_query_answers: true,
        include_contrasts: true,
        include_hints: true,
    };

    pub const SURFACES_ONLY: Self = Self {
        include_entities: false,
        include_facts: false,
        include_events: false,
        include_observations: false,
        include_beliefs: false,
        include_info_trace: false,
        include_spans: false,
        include_queries: false,
        include_query_answers: false,
        include_contrasts: false,
        include_hints: false,
    };

    pub const SURFACES_AND_OUTCOMES: Self = Self {
        include_entities: false,
        include_facts: false,
        include_events: false,
        include_observations: false,
        include_beliefs: false,
        include_info_trace: false,
        include_spans: false,
        include_queries: true,
        include_query_answers: true,
        include_contrasts: false,
        include_hints: false,
    };

    pub const SURFACES_AND_SPANS: Self = Self {
        include_entities: true,
        include_facts: false,
        include_events: false,
        include_observations: false,
        include_beliefs: false,
        include_info_trace: false,
        include_spans: true,
        include_queries: false,
        include_query_answers: false,
        include_contrasts: false,
        include_hints: false,
    };

    pub const SURFACES_AND_STATES_HIDE_EVENTS: Self = Self {
        include_entities: true,
        include_facts: true,
        include_events: false,
        include_observations: false,
        include_beliefs: false,
        include_info_trace: false,
        include_spans: false,
        include_queries: true,
        include_query_answers: true,
        include_contrasts: false,
        include_hints: false,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EpisodeSplitMode {
    GroupRandom,
    CompoundOod,
}

/// Deterministic 90/10 split router matching `PackSplit` (`Train` / `Eval`) bucket boundaries.
/// Both modes route strictly by either `episode_group_id` or `compound_sig` so all variants of
/// an episode group always land in the same split with zero cross-split leakage.
pub fn allows_episode_split(
    split: PackSplit,
    episode_group_id: u64,
    compound_sig: u64,
    mode: EpisodeSplitMode,
) -> bool {
    if matches!(split, PackSplit::All) {
        return true;
    }
    let key = match mode {
        EpisodeSplitMode::GroupRandom => episode_group_id,
        EpisodeSplitMode::CompoundOod => compound_sig,
    };
    let h = xxh3_64(&key.to_le_bytes());
    let bucket = h % 100;
    match split {
        PackSplit::All => true,
        PackSplit::Eval => bucket < 10,
        PackSplit::Train => bucket >= 10,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StructuralFingerprints {
    pub event_graph_hash: u64,
    pub state_transition_hash: u64,
    pub causal_chain_hash: u64,
    pub epistemic_config_hash: u64,
    pub full_structural_hash: u64,
}

#[inline]
fn polarity_tag(p: Polarity) -> u8 {
    match p {
        Polarity::Positive => 0,
        Polarity::Negative => 1,
    }
}

#[inline]
fn modality_tag(m: Modality) -> u8 {
    match m {
        Modality::Actual => 0,
        Modality::Hypothetical => 1,
        Modality::Planned => 2,
        Modality::Possible => 3,
        Modality::Obligatory => 4,
        Modality::Counterfactual => 5,
    }
}

#[inline]
fn tense_tag(t: Tense) -> u8 {
    match t {
        Tense::Past => 0,
        Tense::Present => 1,
        Tense::Future => 2,
        Tense::Timeless => 3,
    }
}

#[inline]
fn evid_tag(e: Evidentiality) -> u8 {
    match e {
        Evidentiality::Direct => 0,
        Evidentiality::Reported => 1,
        Evidentiality::Inferred => 2,
        Evidentiality::Unspecified => 3,
    }
}

#[inline]
fn epi_tag(e: EpistemicStatus) -> u8 {
    match e {
        EpistemicStatus::SyntheticWorldTruth => 0,
        EpistemicStatus::SourceSupportedClaim => 1,
        EpistemicStatus::AgentBelief => 2,
        EpistemicStatus::ConflictingClaims => 3,
        EpistemicStatus::Unknown => 4,
    }
}

#[inline]
fn rel_tag(r: SourceReliability) -> u8 {
    match r {
        SourceReliability::SyntheticOracle => 0,
        SourceReliability::VerifiedReference => 1,
        SourceReliability::UnverifiedReport => 2,
        SourceReliability::Conflicting => 3,
        SourceReliability::Adversarial => 4,
        SourceReliability::Unknown => 5,
    }
}

#[inline]
fn rev_tag(r: RevisionKind) -> u8 {
    match r {
        RevisionKind::Initial => 0,
        RevisionKind::WorldUpdate => 1,
        RevisionKind::Correction => 2,
        RevisionKind::Retraction => 3,
    }
}

#[inline]
fn push_str_len(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_norm_value(
    buf: &mut Vec<u8>,
    v: &SemanticValue,
    ent_slot: &std::collections::BTreeMap<u32, u32>,
) {
    match v {
        SemanticValue::Entity(id) => {
            buf.push(0);
            let slot = ent_slot.get(id).copied().unwrap_or(u32::MAX);
            buf.extend_from_slice(&slot.to_le_bytes());
        }
        SemanticValue::Str(_) => buf.push(1),
        SemanticValue::Int(_) => buf.push(2),
        SemanticValue::Rational { unit, .. } => {
            buf.push(3);
            buf.push(u8::from(unit.is_some()));
        }
        SemanticValue::Bool(b) => {
            buf.push(4);
            buf.push(u8::from(*b));
        }
        SemanticValue::Time(TimePoint::Step(_)) => buf.push(5),
        SemanticValue::Time(TimePoint::IsoDate(_)) => buf.push(6),
        SemanticValue::Unknown => buf.push(7),
    }
}

impl WorldEpisode {
    /// Computes a deterministic hash over sorted, deduplicated `compound_tags`.
    pub fn compound_signature(&self) -> u64 {
        let mut tags: Vec<&str> = self.compound_tags.iter().map(|s| s.as_str()).collect();
        tags.sort_unstable();
        tags.dedup();
        let mut buf = Vec::with_capacity(tags.iter().map(|t| t.len() + 1).sum());
        for t in tags {
            buf.extend_from_slice(t.as_bytes());
            buf.push(0x1F);
        }
        xxh3_64(&buf)
    }

    /// Computes entity-name-, surface-, and numeric-ID-normalized structural fingerprints for
    /// measuring true semantic novelty and diversity across large synthetic corpora.
    pub fn structural_fingerprints(&self) -> StructuralFingerprints {
        use std::collections::BTreeMap;

        let ent_kind: BTreeMap<u32, &str> =
            self.entities.iter().map(|e| (e.id, e.kind.as_str())).collect();
        let ent_anchor: BTreeMap<u32, u8> = self
            .entities
            .iter()
            .map(|e| {
                (
                    e.id,
                    match e.anchor {
                        AnchorMode::Anchored => 0,
                        AnchorMode::Anonymous => 1,
                    },
                )
            })
            .collect();

        // Assign canonical slot indices 0, 1, 2, ... strictly by first structural appearance
        let mut ent_slot: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next_slot = 0u32;
        let mut touch = |id: u32| {
            ent_slot.entry(id).or_insert_with(|| {
                let s = next_slot;
                next_slot += 1;
                s
            });
        };
        for ev in &self.events {
            let mut roles: Vec<(&str, &SemanticValue)> =
                ev.roles.iter().map(|(k, v)| (k.as_str(), v)).collect();
            roles.sort_unstable_by_key(|(k, _)| *k);
            for (_, v) in roles {
                if let SemanticValue::Entity(id) = v {
                    touch(*id);
                }
            }
        }
        for f in &self.facts {
            touch(f.subject);
            let mut args: Vec<(&str, &SemanticValue)> =
                f.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
            args.sort_unstable_by_key(|(k, _)| *k);
            for (_, v) in args {
                if let SemanticValue::Entity(id) = v {
                    touch(*id);
                }
            }
        }
        for b in &self.beliefs {
            touch(b.holder_entity_id);
            if let Some(ah) = b.about_holder_entity_id {
                touch(ah);
            }
        }
        for o in &self.observations {
            touch(o.observer_entity_id);
        }

        // 1. Event graph hash
        let mut eg_buf = Vec::with_capacity(128);
        eg_buf.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        for (idx, ev) in self.events.iter().enumerate() {
            eg_buf.extend_from_slice(&(idx as u32).to_le_bytes());
            push_str_len(&mut eg_buf, &ev.relation);
            let mut roles: Vec<(&str, &SemanticValue)> =
                ev.roles.iter().map(|(k, v)| (k.as_str(), v)).collect();
            roles.sort_unstable_by_key(|(k, _)| *k);
            eg_buf.extend_from_slice(&(roles.len() as u32).to_le_bytes());
            for (rk, rv) in roles {
                push_str_len(&mut eg_buf, rk);
                push_norm_value(&mut eg_buf, rv, &ent_slot);
                if let SemanticValue::Entity(id) = rv {
                    push_str_len(&mut eg_buf, ent_kind.get(id).copied().unwrap_or(""));
                    eg_buf.push(ent_anchor.get(id).copied().unwrap_or(2));
                }
            }
            eg_buf.push(polarity_tag(ev.polarity));
            eg_buf.push(modality_tag(ev.modality));
            eg_buf.push(tense_tag(ev.tense));
            eg_buf.push(evid_tag(ev.evidentiality));
            eg_buf.push(epi_tag(ev.epistemic));
            match &ev.visibility {
                VisibilitySpec::Global => eg_buf.extend_from_slice(&[0, 0]),
                VisibilitySpec::Hidden => eg_buf.extend_from_slice(&[2, 0]),
                VisibilitySpec::Agents(ids) => {
                    eg_buf.push(1);
                    eg_buf.push(ids.len().min(u8::MAX as usize) as u8);
                }
            }
            eg_buf.push(u8::from(ev.commits_world_state));
        }
        let event_graph_hash = xxh3_64(&eg_buf);

        // 2. State transition hash (fact signatures + per-event delta structure)
        let mut fact_sig_map: BTreeMap<u32, u64> = BTreeMap::new();
        let mut fact_sigs_sorted: Vec<u64> = Vec::with_capacity(self.facts.len());
        let mut f_buf = Vec::with_capacity(64);
        for f in &self.facts {
            f_buf.clear();
            push_str_len(&mut f_buf, &f.predicate);
            let s_slot = ent_slot.get(&f.subject).copied().unwrap_or(u32::MAX);
            f_buf.extend_from_slice(&s_slot.to_le_bytes());
            let mut args: Vec<(&str, &SemanticValue)> =
                f.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
            args.sort_unstable_by_key(|(k, _)| *k);
            f_buf.extend_from_slice(&(args.len() as u32).to_le_bytes());
            for (ak, av) in args {
                push_str_len(&mut f_buf, ak);
                push_norm_value(&mut f_buf, av, &ent_slot);
            }
            f_buf.push(polarity_tag(f.polarity));
            f_buf.push(modality_tag(f.modality));
            f_buf.push(tense_tag(f.tense));
            f_buf.push(epi_tag(f.epistemic));
            f_buf.push(rev_tag(f.bitemporal.revision_kind));
            f_buf.push(u8::from(f.bitemporal.valid_from.is_some()));
            f_buf.push(u8::from(f.bitemporal.valid_until.is_some()));
            f_buf.push(u8::from(f.bitemporal.recorded_from.is_some()));
            f_buf.push(u8::from(f.bitemporal.recorded_until.is_some()));
            let fh = xxh3_64(&f_buf);
            fact_sig_map.insert(f.id, fh);
            fact_sigs_sorted.push(fh);
        }
        fact_sigs_sorted.sort_unstable();

        let mut st_buf = Vec::with_capacity(128);
        st_buf.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        for ev in &self.events {
            let mut add_h: Vec<u64> = ev
                .added_fact_ids
                .iter()
                .filter_map(|id| fact_sig_map.get(id).copied())
                .collect();
            add_h.sort_unstable();
            st_buf.extend_from_slice(&(add_h.len() as u32).to_le_bytes());
            for h in add_h {
                st_buf.extend_from_slice(&h.to_le_bytes());
            }
            let mut cls_h: Vec<u64> = ev
                .closed_fact_ids
                .iter()
                .filter_map(|id| fact_sig_map.get(id).copied())
                .collect();
            cls_h.sort_unstable();
            st_buf.extend_from_slice(&(cls_h.len() as u32).to_le_bytes());
            for h in cls_h {
                st_buf.extend_from_slice(&h.to_le_bytes());
            }
            st_buf.extend_from_slice(&(ev.unchanged_entity_ids.len() as u32).to_le_bytes());
        }
        st_buf.extend_from_slice(&(fact_sigs_sorted.len() as u32).to_le_bytes());
        for h in fact_sigs_sorted {
            st_buf.extend_from_slice(&h.to_le_bytes());
        }
        let state_transition_hash = xxh3_64(&st_buf);

        // 3. Causal chain hash (supersedes edges + event-to-event entity flow + info_trace shape)
        let fact_pred_map: BTreeMap<u32, &str> =
            self.facts.iter().map(|f| (f.id, f.predicate.as_str())).collect();
        let mut sup_edges: Vec<(&str, &str, u8)> = Vec::new();
        for f in &self.facts {
            if let Some(sup_id) = f.bitemporal.supersedes_fact_id {
                let prev_pred = fact_pred_map.get(&sup_id).copied().unwrap_or("");
                sup_edges.push((prev_pred, f.predicate.as_str(), rev_tag(f.bitemporal.revision_kind)));
            }
        }
        sup_edges.sort_unstable();
        let mut cc_buf = Vec::with_capacity(128);
        cc_buf.extend_from_slice(&(sup_edges.len() as u32).to_le_bytes());
        for (a, b, rk) in sup_edges {
            push_str_len(&mut cc_buf, a);
            push_str_len(&mut cc_buf, b);
            cc_buf.push(rk);
        }
        // Consecutive event entity-sharing flow edges
        let mut flow_edges = 0u32;
        for i in 0..self.events.len() {
            for j in (i + 1)..self.events.len() {
                let shared = self.events[i].roles.iter().any(|(_, v1)| {
                    matches!(v1, SemanticValue::Entity(id1) if self.events[j].roles.iter().any(|(_, v2)| v2 == &SemanticValue::Entity(*id1)))
                });
                if shared {
                    flow_edges += 1;
                    push_str_len(&mut cc_buf, &self.events[i].relation);
                    push_str_len(&mut cc_buf, &self.events[j].relation);
                }
            }
        }
        cc_buf.extend_from_slice(&flow_edges.to_le_bytes());
        cc_buf.extend_from_slice(&(self.info_trace.len() as u32).to_le_bytes());
        for info in &self.info_trace {
            cc_buf.push(match info.role {
                InfoStepRole::Initial => 0,
                InfoStepRole::Informative => 1,
                InfoStepRole::Redundant => 2,
                InfoStepRole::Contradiction => 3,
            });
            cc_buf.push(u8::from(info.target_variable.is_some()));
            cc_buf.push(u8::from(!info.optimal_next_queries.is_empty()));
            cc_buf.push(info.unsat_core_steps.len().min(u8::MAX as usize) as u8);
        }
        let causal_chain_hash = xxh3_64(&cc_buf);

        // 4. Epistemic config hash (sorted axis multisets + visibility + obs modes + belief depth)
        let mut axis_tuples: Vec<[u8; 6]> = Vec::with_capacity(self.facts.len() + self.events.len());
        for f in &self.facts {
            axis_tuples.push([
                epi_tag(f.epistemic),
                polarity_tag(f.polarity),
                modality_tag(f.modality),
                tense_tag(f.tense),
                evid_tag(f.evidentiality),
                rel_tag(f.source_reliability),
            ]);
        }
        for ev in &self.events {
            axis_tuples.push([
                epi_tag(ev.epistemic),
                polarity_tag(ev.polarity),
                modality_tag(ev.modality),
                tense_tag(ev.tense),
                evid_tag(ev.evidentiality),
                rel_tag(ev.source_reliability),
            ]);
        }
        axis_tuples.sort_unstable();

        let mut obs_modes: Vec<u8> = self
            .observations
            .iter()
            .map(|o| match o.mode {
                ObservationMode::Direct => 0,
                ObservationMode::Communicated => 1,
                ObservationMode::Inferred => 2,
                ObservationMode::Unobserved => 3,
            })
            .collect();
        obs_modes.sort_unstable();

        let belief_map: BTreeMap<u32, &BeliefRec> = self.beliefs.iter().map(|b| (b.id, b)).collect();
        let mut belief_depths: Vec<(u8, u8, u8)> = self
            .beliefs
            .iter()
            .map(|b| {
                let mut depth = 0u8;
                let mut cur = b.about_belief_id;
                while let Some(nid) = cur {
                    if depth >= 16 {
                        break;
                    }
                    depth += 1;
                    cur = belief_map.get(&nid).and_then(|nb| nb.about_belief_id);
                }
                (depth, epi_tag(b.epistemic), rel_tag(b.source_reliability))
            })
            .collect();
        belief_depths.sort_unstable();

        let mut ep_buf = Vec::with_capacity(64);
        ep_buf.extend_from_slice(&(axis_tuples.len() as u32).to_le_bytes());
        for t in axis_tuples {
            ep_buf.extend_from_slice(&t);
        }
        ep_buf.extend_from_slice(&(obs_modes.len() as u32).to_le_bytes());
        ep_buf.extend_from_slice(&obs_modes);
        ep_buf.extend_from_slice(&(belief_depths.len() as u32).to_le_bytes());
        for (d, e, r) in belief_depths {
            ep_buf.extend_from_slice(&[d, e, r]);
        }
        let epistemic_config_hash = xxh3_64(&ep_buf);

        let mut full = [0u8; 32];
        full[0..8].copy_from_slice(&event_graph_hash.to_le_bytes());
        full[8..16].copy_from_slice(&state_transition_hash.to_le_bytes());
        full[16..24].copy_from_slice(&causal_chain_hash.to_le_bytes());
        full[24..32].copy_from_slice(&epistemic_config_hash.to_le_bytes());
        let full_structural_hash = xxh3_64(&full);

        StructuralFingerprints {
            event_graph_hash,
            state_transition_hash,
            causal_chain_hash,
            epistemic_config_hash,
            full_structural_hash,
        }
    }

    /// Returns all facts valid at `valid_at` AND recorded/active in the knowledge log at
    /// `recorded_at`.
    pub fn facts_as_of(&self, valid_at: &TimePoint, recorded_at: &TimePoint) -> Vec<&FactRec> {
        self.facts
            .iter()
            .filter(|f| f.bitemporal.is_active_as_of(valid_at, recorded_at))
            .collect()
    }

    /// Returns all beliefs held by `holder_entity_id` that are valid at `valid_at` AND recorded
    /// at `recorded_at`.
    pub fn beliefs_as_of(
        &self,
        holder_entity_id: u32,
        valid_at: &TimePoint,
        recorded_at: &TimePoint,
    ) -> Vec<&BeliefRec> {
        self.beliefs
            .iter()
            .filter(|b| {
                b.holder_entity_id == holder_entity_id
                    && b.bitemporal.is_active_as_of(valid_at, recorded_at)
            })
            .collect()
    }

    /// Returns a cloned copy of this episode with fields redacted according to `mask`.
    pub fn masked_view(&self, mask: EpisodeViewMask) -> Self {
        let mut out = self.clone();
        if !mask.include_entities {
            out.entities.clear();
        }
        if !mask.include_facts {
            out.facts.clear();
        }
        if !mask.include_events {
            out.events.clear();
        }
        if !mask.include_observations {
            out.observations.clear();
        }
        if !mask.include_beliefs {
            out.beliefs.clear();
        }
        if !mask.include_info_trace {
            out.info_trace.clear();
        }
        if !mask.include_spans {
            for s in &mut out.surfaces {
                s.spans.clear();
            }
        }
        if !mask.include_queries {
            out.queries.clear();
        } else if !mask.include_query_answers {
            for q in &mut out.queries {
                q.expected_facts.clear();
                q.expected_answer = None;
                q.expected_best_query_id = None;
            }
        }
        if !mask.include_contrasts {
            out.contrasts.clear();
        }
        if !mask.include_hints {
            out.descriptive_hints = DescriptiveHints::default();
        }
        out
    }

    pub fn to_jsonl_line(&self) -> String {
        let mut out = String::with_capacity(512);
        self.write_jsonl(&mut out);
        out
    }

    pub fn write_jsonl(&self, out: &mut String) {
        let _ = write!(out, "{{\"schema_version\":{},\"episode_id\":", self.schema_version);
        write_u64_str(out, self.episode_id);
        out.push_str(",\"episode_group_id\":");
        write_u64_str(out, self.episode_group_id);
        out.push_str(",\"producer\":");
        write_json_str(out, &self.producer);
        out.push_str(",\"domain_id\":");
        write_json_str(out, &self.domain_id);
        out.push_str(",\"compound_tags\":");
        write_str_slice(out, &self.compound_tags);

        out.push_str(",\"entities\":[");
        for (i, e) in self.entities.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_entity(out, e);
        }
        out.push(']');

        out.push_str(",\"facts\":[");
        for (i, f) in self.facts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_fact(out, f);
        }
        out.push(']');

        out.push_str(",\"events\":[");
        for (i, ev) in self.events.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_event(out, ev);
        }
        out.push(']');

        out.push_str(",\"observations\":[");
        for (i, o) in self.observations.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_observation(out, o);
        }
        out.push(']');

        out.push_str(",\"beliefs\":[");
        for (i, b) in self.beliefs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_belief(out, b);
        }
        out.push(']');

        out.push_str(",\"info_trace\":[");
        for (i, step) in self.info_trace.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_info_step(out, step);
        }
        out.push(']');

        out.push_str(",\"surfaces\":[");
        for (i, s) in self.surfaces.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_surface(out, s);
        }
        out.push(']');

        out.push_str(",\"queries\":[");
        for (i, q) in self.queries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_query(out, q);
        }
        out.push(']');

        out.push_str(",\"contrasts\":[");
        for (i, c) in self.contrasts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_contrast(out, c);
        }
        out.push(']');

        out.push_str(",\"descriptive_hints\":");
        write_hints(out, &self.descriptive_hints);

        out.push_str(",\"domain_ext\":");
        match &self.domain_ext {
            Some(v) => write_json_val(out, v),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    pub fn from_jsonl_line(line: &str) -> Result<Self, String> {
        let root = parse_json_bytes(line.trim().as_bytes())
            .map_err(|e| format!("invalid WorldEpisode JSON: {e}"))?;
        let schema_version = req_u64(&root, "schema_version")?
            .try_into()
            .map_err(|_| "schema_version out of range".to_owned())?;
        let episode_id = req_u64(&root, "episode_id")?;
        let episode_group_id = req_u64(&root, "episode_group_id")?;
        let producer = req_str(&root, "producer")?;
        let domain_id = req_str(&root, "domain_id")?;
        let compound_tags = req_str_vec(&root, "compound_tags")?;

        let entities = req_array(&root, "entities")?
            .iter()
            .map(parse_entity)
            .collect::<Result<Vec<_>, _>>()?;
        let facts = req_array(&root, "facts")?
            .iter()
            .map(parse_fact)
            .collect::<Result<Vec<_>, _>>()?;
        let events = req_array(&root, "events")?
            .iter()
            .map(parse_event)
            .collect::<Result<Vec<_>, _>>()?;
        let observations = req_array(&root, "observations")?
            .iter()
            .map(parse_observation)
            .collect::<Result<Vec<_>, _>>()?;
        let beliefs = req_array(&root, "beliefs")?
            .iter()
            .map(parse_belief)
            .collect::<Result<Vec<_>, _>>()?;
        let info_trace = req_array(&root, "info_trace")?
            .iter()
            .map(parse_info_step)
            .collect::<Result<Vec<_>, _>>()?;
        let surfaces = req_array(&root, "surfaces")?
            .iter()
            .map(parse_surface)
            .collect::<Result<Vec<_>, _>>()?;
        let queries = req_array(&root, "queries")?
            .iter()
            .map(parse_query)
            .collect::<Result<Vec<_>, _>>()?;
        let contrasts = req_array(&root, "contrasts")?
            .iter()
            .map(parse_contrast)
            .collect::<Result<Vec<_>, _>>()?;
        let descriptive_hints = match root.get("descriptive_hints") {
            Some(JsonVal::Null) | None => DescriptiveHints::default(),
            Some(v) => parse_hints(v)?,
        };
        let domain_ext = match root.get("domain_ext") {
            Some(JsonVal::Null) | None => None,
            Some(v) => Some(v.clone()),
        };

        Ok(Self {
            schema_version,
            episode_id,
            episode_group_id,
            producer,
            domain_id,
            compound_tags,
            entities,
            facts,
            events,
            observations,
            beliefs,
            info_trace,
            surfaces,
            queries,
            contrasts,
            descriptive_hints,
            domain_ext,
        })
    }
}

// -----------------------------------------------------------------------------
// 9. Deterministic JSON Writers
// -----------------------------------------------------------------------------

#[inline]
fn write_u64_str(out: &mut String, v: u64) {
    let _ = write!(out, "\"{v}\"");
}

#[inline]
fn write_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

#[inline]
fn write_opt_str(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => write_json_str(out, s),
        None => out.push_str("null"),
    }
}

#[inline]
fn write_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(f) if f.is_finite() => {
            let _ = write!(out, "{f}");
        }
        _ => out.push_str("null"),
    }
}

#[inline]
fn write_f64(out: &mut String, f: f64) {
    if f.is_finite() {
        let _ = write!(out, "{f}");
    } else {
        out.push_str("null");
    }
}

fn write_str_slice(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(out, s);
    }
    out.push(']');
}

fn write_u32_slice(out: &mut String, items: &[u32]) {
    out.push('[');
    for (i, &n) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
}

fn write_i64_slice(out: &mut String, items: &[i64]) {
    out.push('[');
    for (i, &n) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
}

fn write_time_point(out: &mut String, t: &TimePoint) {
    match t {
        TimePoint::Step(s) => {
            let _ = write!(out, "{{\"step\":{s}}}");
        }
        TimePoint::IsoDate(d) => {
            out.push_str("{\"iso\":");
            write_json_str(out, d);
            out.push('}');
        }
    }
}

fn write_opt_time_point(out: &mut String, t: Option<&TimePoint>) {
    match t {
        Some(tp) => write_time_point(out, tp),
        None => out.push_str("null"),
    }
}

fn write_bitemporal(out: &mut String, b: &BitemporalSpan) {
    out.push_str("{\"valid_from\":");
    write_opt_time_point(out, b.valid_from.as_ref());
    out.push_str(",\"valid_until\":");
    write_opt_time_point(out, b.valid_until.as_ref());
    out.push_str(",\"recorded_from\":");
    write_opt_time_point(out, b.recorded_from.as_ref());
    out.push_str(",\"recorded_until\":");
    write_opt_time_point(out, b.recorded_until.as_ref());
    out.push_str(",\"supersedes_fact_id\":");
    write_opt_u32(out, b.supersedes_fact_id);
    out.push_str(",\"revision_kind\":");
    write_json_str(out, b.revision_kind.as_str());
    out.push('}');
}

fn write_semantic_value(out: &mut String, v: &SemanticValue) {
    match v {
        SemanticValue::Entity(id) => {
            let _ = write!(out, "{{\"type\":\"entity\",\"value\":{id}}}");
        }
        SemanticValue::Str(s) => {
            out.push_str("{\"type\":\"str\",\"value\":");
            write_json_str(out, s);
            out.push('}');
        }
        SemanticValue::Int(n) => {
            let _ = write!(out, "{{\"type\":\"int\",\"value\":{n}}}");
        }
        SemanticValue::Rational { num, den, unit } => {
            let _ = write!(
                out,
                "{{\"type\":\"rational\",\"num\":\"{num}\",\"den\":\"{den}\",\"unit\":"
            );
            write_opt_str(out, unit.as_deref());
            out.push('}');
        }
        SemanticValue::Bool(b) => {
            out.push_str("{\"type\":\"bool\",\"value\":");
            out.push_str(if *b { "true" } else { "false" });
            out.push('}');
        }
        SemanticValue::Time(tp) => {
            out.push_str("{\"type\":\"time\",\"value\":");
            write_time_point(out, tp);
            out.push('}');
        }
        SemanticValue::Unknown => out.push_str("{\"type\":\"unknown\"}"),
    }
}

fn write_named_values(out: &mut String, items: &[(String, SemanticValue)]) {
    out.push('[');
    for (i, (k, v)) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        write_json_str(out, k);
        out.push_str(",\"value\":");
        write_semantic_value(out, v);
        out.push('}');
    }
    out.push(']');
}

fn write_entity(out: &mut String, e: &EntityNode) {
    let _ = write!(out, "{{\"id\":{},\"kind\":", e.id);
    write_json_str(out, &e.kind);
    out.push_str(",\"anchor\":");
    write_json_str(out, e.anchor.as_str());
    out.push_str(",\"canonical\":");
    write_json_str(out, &e.canonical);
    out.push_str(",\"aliases\":");
    write_str_slice(out, &e.aliases);
    out.push_str(",\"external_ref\":");
    write_opt_str(out, e.external_ref.as_deref());
    out.push('}');
}

fn write_fact(out: &mut String, f: &FactRec) {
    let _ = write!(out, "{{\"id\":{},\"predicate\":", f.id);
    write_json_str(out, &f.predicate);
    let _ = write!(out, ",\"subject\":{},\"args\":", f.subject);
    write_named_values(out, &f.args);
    out.push_str(",\"polarity\":");
    write_json_str(out, f.polarity.as_str());
    out.push_str(",\"modality\":");
    write_json_str(out, f.modality.as_str());
    out.push_str(",\"tense\":");
    write_json_str(out, f.tense.as_str());
    out.push_str(",\"evidentiality\":");
    write_json_str(out, f.evidentiality.as_str());
    out.push_str(",\"epistemic\":");
    write_json_str(out, f.epistemic.as_str());
    out.push_str(",\"source_reliability\":");
    write_json_str(out, f.source_reliability.as_str());
    out.push_str(",\"source_id\":");
    write_opt_str(out, f.source_id.as_deref());
    out.push_str(",\"bitemporal\":");
    write_bitemporal(out, &f.bitemporal);
    out.push('}');
}

fn write_visibility(out: &mut String, v: &VisibilitySpec) {
    match v {
        VisibilitySpec::Global => out.push_str("{\"kind\":\"global\"}"),
        VisibilitySpec::Hidden => out.push_str("{\"kind\":\"hidden\"}"),
        VisibilitySpec::Agents(ids) => {
            out.push_str("{\"kind\":\"agents\",\"ids\":");
            write_u32_slice(out, ids);
            out.push('}');
        }
    }
}

fn write_event(out: &mut String, ev: &EventRec) {
    let _ = write!(out, "{{\"id\":{},\"step\":{},\"relation\":", ev.id, ev.step);
    write_json_str(out, &ev.relation);
    out.push_str(",\"roles\":");
    write_named_values(out, &ev.roles);
    out.push_str(",\"polarity\":");
    write_json_str(out, ev.polarity.as_str());
    out.push_str(",\"modality\":");
    write_json_str(out, ev.modality.as_str());
    out.push_str(",\"tense\":");
    write_json_str(out, ev.tense.as_str());
    out.push_str(",\"evidentiality\":");
    write_json_str(out, ev.evidentiality.as_str());
    out.push_str(",\"epistemic\":");
    write_json_str(out, ev.epistemic.as_str());
    out.push_str(",\"source_reliability\":");
    write_json_str(out, ev.source_reliability.as_str());
    out.push_str(",\"visibility\":");
    write_visibility(out, &ev.visibility);
    let _ = write!(
        out,
        ",\"commits_world_state\":{},\"added_fact_ids\":",
        if ev.commits_world_state {
            "true"
        } else {
            "false"
        }
    );
    write_u32_slice(out, &ev.added_fact_ids);
    out.push_str(",\"closed_fact_ids\":");
    write_u32_slice(out, &ev.closed_fact_ids);
    out.push_str(",\"unchanged_entity_ids\":");
    write_u32_slice(out, &ev.unchanged_entity_ids);
    out.push('}');
}

fn write_observation(out: &mut String, o: &ObservationRec) {
    let _ = write!(
        out,
        "{{\"id\":{},\"step\":{},\"observer_entity_id\":{},\"target_event_id\":",
        o.id, o.step, o.observer_entity_id
    );
    write_opt_u32(out, o.target_event_id);
    out.push_str(",\"target_fact_id\":");
    write_opt_u32(out, o.target_fact_id);
    out.push_str(",\"observed_at\":");
    write_time_point(out, &o.observed_at);
    out.push_str(",\"mode\":");
    write_json_str(out, o.mode.as_str());
    out.push('}');
}

fn write_belief(out: &mut String, b: &BeliefRec) {
    let _ = write!(
        out,
        "{{\"id\":{},\"holder_entity_id\":{},\"about_holder_entity_id\":",
        b.id, b.holder_entity_id
    );
    write_opt_u32(out, b.about_holder_entity_id);
    out.push_str(",\"about_belief_id\":");
    write_opt_u32(out, b.about_belief_id);
    let _ = write!(out, ",\"fact_id\":{},\"epistemic\":", b.fact_id);
    write_json_str(out, b.epistemic.as_str());
    out.push_str(",\"source_reliability\":");
    write_json_str(out, b.source_reliability.as_str());
    out.push_str(",\"bitemporal\":");
    write_bitemporal(out, &b.bitemporal);
    out.push('}');
}

fn write_info_step(out: &mut String, s: &InfoStepRec) {
    let _ = write!(out, "{{\"step\":{},\"event_id\":", s.step);
    write_opt_u32(out, s.event_id);
    out.push_str(",\"world_count_before\":");
    write_u64_str(out, s.world_count_before);
    out.push_str(",\"world_count_after\":");
    write_u64_str(out, s.world_count_after);
    out.push_str(",\"precision\":");
    write_json_str(out, s.precision.as_str());
    out.push_str(",\"world_entropy_before_bits\":");
    write_opt_f64(out, s.world_entropy_before_bits);
    out.push_str(",\"world_entropy_after_bits\":");
    write_opt_f64(out, s.world_entropy_after_bits);
    out.push_str(",\"world_ig_bits\":");
    write_opt_f64(out, s.world_ig_bits);
    out.push_str(",\"target_variable\":");
    write_opt_str(out, s.target_variable.as_deref());
    out.push_str(",\"target_entropy_before_bits\":");
    write_opt_f64(out, s.target_entropy_before_bits);
    out.push_str(",\"target_entropy_after_bits\":");
    write_opt_f64(out, s.target_entropy_after_bits);
    out.push_str(",\"target_ig_bits\":");
    write_opt_f64(out, s.target_ig_bits);
    out.push_str(",\"observation_cost\":");
    write_f64(out, s.observation_cost);
    out.push_str(",\"role\":");
    write_json_str(out, s.role.as_str());
    out.push_str(",\"unsat_core_steps\":");
    write_i64_slice(out, &s.unsat_core_steps);
    out.push_str(",\"unresolved_vars\":[");
    for (i, v) in s.unresolved_vars.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"variable\":");
        write_json_str(out, &v.variable);
        out.push_str(",\"candidate_values\":");
        write_u64_str(out, v.candidate_values);
        out.push_str(",\"entropy_bits\":");
        write_f64(out, v.entropy_bits);
        out.push_str(",\"precision\":");
        write_json_str(out, v.precision.as_str());
        out.push('}');
    }
    out.push_str("],\"optimal_next_queries\":[");
    for (i, q) in s.optimal_next_queries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"query_id\":");
        write_json_str(out, &q.query_id);
        out.push_str(",\"prompt_hint\":");
        write_json_str(out, &q.prompt_hint);
        out.push_str(",\"target_variable\":");
        write_opt_str(out, q.target_variable.as_deref());
        out.push_str(",\"world_eig_bits\":");
        write_f64(out, q.world_eig_bits);
        out.push_str(",\"target_eig_bits\":");
        write_opt_f64(out, q.target_eig_bits);
        out.push_str(",\"query_cost\":");
        write_f64(out, q.query_cost);
        out.push_str(",\"eig_per_cost\":");
        write_f64(out, q.eig_per_cost);
        out.push_str(",\"precision\":");
        write_json_str(out, q.precision.as_str());
        out.push('}');
    }
    out.push_str("]}");
}

fn write_span_target(out: &mut String, t: &SpanTarget) {
    match t {
        SpanTarget::Entity(id) => {
            let _ = write!(out, "{{\"kind\":\"entity\",\"id\":{id}}}");
        }
        SpanTarget::Event(id) => {
            let _ = write!(out, "{{\"kind\":\"event\",\"id\":{id}}}");
        }
        SpanTarget::Fact(id) => {
            let _ = write!(out, "{{\"kind\":\"fact\",\"id\":{id}}}");
        }
        SpanTarget::Role { event_id, role } => {
            let _ = write!(out, "{{\"kind\":\"role\",\"event_id\":{event_id},\"role\":");
            write_json_str(out, role);
            out.push('}');
        }
        SpanTarget::SourceEvidence(id) => {
            let _ = write!(out, "{{\"kind\":\"source_evidence\",\"id\":{id}}}");
        }
    }
}

fn write_surface(out: &mut String, s: &SurfaceRealization) {
    out.push_str("{\"surface_id\":");
    write_json_str(out, &s.surface_id);
    out.push_str(",\"lang\":");
    write_json_str(out, s.lang.as_str());
    out.push_str(",\"text\":");
    write_json_str(out, &s.text);
    out.push_str(",\"style_tags\":");
    write_str_slice(out, &s.style_tags);
    out.push_str(",\"spans\":[");
    for (i, sp) in s.spans.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"byte_start\":{},\"byte_end\":{},\"target\":",
            sp.byte_start, sp.byte_end
        );
        write_span_target(out, &sp.target);
        out.push_str(",\"mention_kind\":");
        write_json_str(out, sp.mention_kind.as_str());
        out.push('}');
    }
    out.push_str("]}");
}

fn write_query_kind(out: &mut String, k: &QueryKind) {
    match k {
        QueryKind::FinalState => out.push_str("{\"kind\":\"final_state\"}"),
        QueryKind::BitemporalAsOf {
            valid_at,
            recorded_at,
        } => {
            out.push_str("{\"kind\":\"bitemporal_as_of\",\"valid_at\":");
            write_time_point(out, valid_at);
            out.push_str(",\"recorded_at\":");
            write_time_point(out, recorded_at);
            out.push('}');
        }
        QueryKind::AgentBelief {
            holder_entity_id,
            valid_at,
            recorded_at,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"agent_belief\",\"holder_entity_id\":{holder_entity_id},\"valid_at\":"
            );
            write_time_point(out, valid_at);
            out.push_str(",\"recorded_at\":");
            write_time_point(out, recorded_at);
            out.push('}');
        }
        QueryKind::EpistemicStatus => out.push_str("{\"kind\":\"epistemic_status\"}"),
        QueryKind::MissingInfoBestQuery => out.push_str("{\"kind\":\"missing_info_best_query\"}"),
        QueryKind::Ordering => out.push_str("{\"kind\":\"ordering\"}"),
        QueryKind::ExactFact => out.push_str("{\"kind\":\"exact_fact\"}"),
    }
}

fn write_query(out: &mut String, q: &EpisodeQuery) {
    out.push_str("{\"query_id\":");
    write_json_str(out, &q.query_id);
    out.push_str(",\"kind\":");
    write_query_kind(out, &q.kind);
    out.push_str(",\"question_en\":");
    write_json_str(out, &q.question_en);
    out.push_str(",\"question_tr\":");
    write_opt_str(out, q.question_tr.as_deref());
    out.push_str(",\"expected_facts\":[");
    for (i, f) in q.expected_facts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_fact(out, f);
    }
    out.push_str("],\"expected_answer\":");
    write_opt_str(out, q.expected_answer.as_deref());
    out.push_str(",\"expected_best_query_id\":");
    write_opt_str(out, q.expected_best_query_id.as_deref());
    out.push('}');
}

fn write_contrast(out: &mut String, c: &ContrastLink) {
    out.push_str("{\"target_episode_id\":");
    write_u64_str(out, c.target_episode_id);
    out.push_str(",\"kind\":");
    write_json_str(out, c.kind.as_str());
    out.push_str(",\"changed_axes\":");
    write_str_slice(out, &c.changed_axes);
    let _ = write!(
        out,
        ",\"preserves_meaning\":{}}}",
        if c.preserves_meaning { "true" } else { "false" }
    );
}

fn write_hints(out: &mut String, h: &DescriptiveHints) {
    out.push_str("{\"structure_hint\":");
    write_opt_str(out, h.structure_hint.as_deref());
    out.push_str(",\"ambiguity_tags\":");
    write_str_slice(out, &h.ambiguity_tags);
    out.push_str(",\"notes\":");
    write_str_slice(out, &h.notes);
    out.push('}');
}

// -----------------------------------------------------------------------------
// 10. Strict JSON Parsers
// -----------------------------------------------------------------------------

fn req_field<'a>(obj: &'a JsonVal, key: &str) -> Result<&'a JsonVal, String> {
    obj.get(key)
        .ok_or_else(|| format!("missing required field '{key}'"))
}

fn req_str(obj: &JsonVal, key: &str) -> Result<String, String> {
    req_field(obj, key)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("field '{key}' must be a string"))
}

fn opt_str(obj: &JsonVal, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Str(s)) => Ok(Some(s.clone())),
        _ => Err(format!("field '{key}' must be a string or null")),
    }
}

fn req_i64(obj: &JsonVal, key: &str) -> Result<i64, String> {
    req_field(obj, key)?
        .as_i64()
        .ok_or_else(|| format!("field '{key}' must be an integer"))
}

fn req_u64_val(v: &JsonVal, key: &str) -> Result<u64, String> {
    match v {
        JsonVal::Str(s) => s
            .parse::<u64>()
            .map_err(|_| format!("field '{key}' must be a valid u64 decimal string")),
        JsonVal::Int(n) if *n >= 0 => Ok(*n as u64),
        _ => Err(format!(
            "field '{key}' must be a non-negative integer or u64 decimal string"
        )),
    }
}

fn req_u64(obj: &JsonVal, key: &str) -> Result<u64, String> {
    req_u64_val(req_field(obj, key)?, key)
}

fn req_u32(obj: &JsonVal, key: &str) -> Result<u32, String> {
    req_u64(obj, key)?
        .try_into()
        .map_err(|_| format!("field '{key}' out of u32 range"))
}

fn opt_u32(obj: &JsonVal, key: &str) -> Result<Option<u32>, String> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(v) => {
            let n = req_u64_val(v, key)?;
            Ok(Some(
                n.try_into()
                    .map_err(|_| format!("field '{key}' out of u32 range"))?,
            ))
        }
    }
}

fn req_usize(obj: &JsonVal, key: &str) -> Result<usize, String> {
    req_u64(obj, key)?
        .try_into()
        .map_err(|_| format!("field '{key}' out of usize range"))
}

fn req_bool(obj: &JsonVal, key: &str) -> Result<bool, String> {
    req_field(obj, key)?
        .as_bool()
        .ok_or_else(|| format!("field '{key}' must be a bool"))
}

fn req_f64(obj: &JsonVal, key: &str) -> Result<f64, String> {
    req_field(obj, key)?
        .as_f64()
        .filter(|f| f.is_finite())
        .ok_or_else(|| format!("field '{key}' must be a finite number"))
}

fn opt_f64(obj: &JsonVal, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite())
            .map(Some)
            .ok_or_else(|| format!("field '{key}' must be a finite number or null")),
    }
}

fn req_array<'a>(obj: &'a JsonVal, key: &str) -> Result<&'a [JsonVal], String> {
    req_field(obj, key)?
        .as_array()
        .ok_or_else(|| format!("field '{key}' must be an array"))
}

fn req_str_vec(obj: &JsonVal, key: &str) -> Result<Vec<String>, String> {
    req_array(obj, key)?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("array '{key}' elements must be strings"))
        })
        .collect()
}

fn req_u32_vec(obj: &JsonVal, key: &str) -> Result<Vec<u32>, String> {
    req_array(obj, key)?
        .iter()
        .map(|v| {
            req_u64_val(v, key)?
                .try_into()
                .map_err(|_| format!("array '{key}' element out of u32 range"))
        })
        .collect()
}

fn req_i64_vec(obj: &JsonVal, key: &str) -> Result<Vec<i64>, String> {
    req_array(obj, key)?
        .iter()
        .map(|v| {
            v.as_i64()
                .ok_or_else(|| format!("array '{key}' elements must be integers"))
        })
        .collect()
}

fn parse_time_point(v: &JsonVal) -> Result<TimePoint, String> {
    if let Some(s) = v.get("step") {
        let step = s
            .as_i64()
            .ok_or_else(|| "TimePoint.step must be an integer".to_owned())?;
        return Ok(TimePoint::Step(step));
    }
    if let Some(d) = v.get("iso") {
        let iso = d
            .as_str()
            .ok_or_else(|| "TimePoint.iso must be a string".to_owned())?;
        return Ok(TimePoint::IsoDate(iso.to_owned()));
    }
    Err("invalid TimePoint object".to_owned())
}

fn opt_time_point(obj: &JsonVal, key: &str) -> Result<Option<TimePoint>, String> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(v) => parse_time_point(v).map(Some),
    }
}

fn parse_bitemporal(v: &JsonVal) -> Result<BitemporalSpan, String> {
    Ok(BitemporalSpan {
        valid_from: opt_time_point(v, "valid_from")?,
        valid_until: opt_time_point(v, "valid_until")?,
        recorded_from: opt_time_point(v, "recorded_from")?,
        recorded_until: opt_time_point(v, "recorded_until")?,
        supersedes_fact_id: opt_u32(v, "supersedes_fact_id")?,
        revision_kind: RevisionKind::parse(&req_str(v, "revision_kind")?)?,
    })
}

fn parse_semantic_value(v: &JsonVal) -> Result<SemanticValue, String> {
    match req_str(v, "type")?.as_str() {
        "entity" => Ok(SemanticValue::Entity(req_u32(v, "value")?)),
        "str" => Ok(SemanticValue::Str(req_str(v, "value")?)),
        "int" => Ok(SemanticValue::Int(req_i64(v, "value")?)),
        "rational" => {
            let num_s = req_str(v, "num")?;
            let den_s = req_str(v, "den")?;
            let num: i128 = num_s
                .parse()
                .map_err(|_| "rational.num must be a valid i128 decimal string".to_owned())?;
            let den: u128 = den_s
                .parse()
                .map_err(|_| "rational.den must be a valid u128 decimal string".to_owned())?;
            let unit = opt_str(v, "unit")?;
            Ok(SemanticValue::Rational { num, den, unit })
        }
        "bool" => Ok(SemanticValue::Bool(req_bool(v, "value")?)),
        "time" => Ok(SemanticValue::Time(parse_time_point(req_field(v, "value")?)?)),
        "unknown" => Ok(SemanticValue::Unknown),
        other => Err(format!("unknown SemanticValue type: {other}")),
    }
}

fn parse_named_values(obj: &JsonVal, key: &str) -> Result<Vec<(String, SemanticValue)>, String> {
    req_array(obj, key)?
        .iter()
        .map(|entry| {
            let name = req_str(entry, "name")?;
            let val = parse_semantic_value(req_field(entry, "value")?)?;
            Ok((name, val))
        })
        .collect()
}

fn parse_entity(v: &JsonVal) -> Result<EntityNode, String> {
    Ok(EntityNode {
        id: req_u32(v, "id")?,
        kind: req_str(v, "kind")?,
        anchor: AnchorMode::parse(&req_str(v, "anchor")?)?,
        canonical: req_str(v, "canonical")?,
        aliases: req_str_vec(v, "aliases")?,
        external_ref: opt_str(v, "external_ref")?,
    })
}

fn parse_fact(v: &JsonVal) -> Result<FactRec, String> {
    Ok(FactRec {
        id: req_u32(v, "id")?,
        predicate: req_str(v, "predicate")?,
        subject: req_u32(v, "subject")?,
        args: parse_named_values(v, "args")?,
        polarity: Polarity::parse(&req_str(v, "polarity")?)?,
        modality: Modality::parse(&req_str(v, "modality")?)?,
        tense: Tense::parse(&req_str(v, "tense")?)?,
        evidentiality: Evidentiality::parse(&req_str(v, "evidentiality")?)?,
        epistemic: EpistemicStatus::parse(&req_str(v, "epistemic")?)?,
        source_reliability: SourceReliability::parse(&req_str(v, "source_reliability")?)?,
        source_id: opt_str(v, "source_id")?,
        bitemporal: parse_bitemporal(req_field(v, "bitemporal")?)?,
    })
}

fn parse_visibility(v: &JsonVal) -> Result<VisibilitySpec, String> {
    match req_str(v, "kind")?.as_str() {
        "global" => Ok(VisibilitySpec::Global),
        "hidden" => Ok(VisibilitySpec::Hidden),
        "agents" => Ok(VisibilitySpec::Agents(req_u32_vec(v, "ids")?)),
        other => Err(format!("unknown VisibilitySpec kind: {other}")),
    }
}

fn parse_event(v: &JsonVal) -> Result<EventRec, String> {
    Ok(EventRec {
        id: req_u32(v, "id")?,
        step: req_i64(v, "step")?,
        relation: req_str(v, "relation")?,
        roles: parse_named_values(v, "roles")?,
        polarity: Polarity::parse(&req_str(v, "polarity")?)?,
        modality: Modality::parse(&req_str(v, "modality")?)?,
        tense: Tense::parse(&req_str(v, "tense")?)?,
        evidentiality: Evidentiality::parse(&req_str(v, "evidentiality")?)?,
        epistemic: EpistemicStatus::parse(&req_str(v, "epistemic")?)?,
        source_reliability: SourceReliability::parse(&req_str(v, "source_reliability")?)?,
        visibility: parse_visibility(req_field(v, "visibility")?)?,
        commits_world_state: req_bool(v, "commits_world_state")?,
        added_fact_ids: req_u32_vec(v, "added_fact_ids")?,
        closed_fact_ids: req_u32_vec(v, "closed_fact_ids")?,
        unchanged_entity_ids: req_u32_vec(v, "unchanged_entity_ids")?,
    })
}

fn parse_observation(v: &JsonVal) -> Result<ObservationRec, String> {
    Ok(ObservationRec {
        id: req_u32(v, "id")?,
        step: req_i64(v, "step")?,
        observer_entity_id: req_u32(v, "observer_entity_id")?,
        target_event_id: opt_u32(v, "target_event_id")?,
        target_fact_id: opt_u32(v, "target_fact_id")?,
        observed_at: parse_time_point(req_field(v, "observed_at")?)?,
        mode: ObservationMode::parse(&req_str(v, "mode")?)?,
    })
}

fn parse_belief(v: &JsonVal) -> Result<BeliefRec, String> {
    Ok(BeliefRec {
        id: req_u32(v, "id")?,
        holder_entity_id: req_u32(v, "holder_entity_id")?,
        about_holder_entity_id: opt_u32(v, "about_holder_entity_id")?,
        about_belief_id: opt_u32(v, "about_belief_id")?,
        fact_id: req_u32(v, "fact_id")?,
        epistemic: EpistemicStatus::parse(&req_str(v, "epistemic")?)?,
        source_reliability: SourceReliability::parse(&req_str(v, "source_reliability")?)?,
        bitemporal: parse_bitemporal(req_field(v, "bitemporal")?)?,
    })
}

fn parse_info_step(v: &JsonVal) -> Result<InfoStepRec, String> {
    let unresolved_vars = req_array(v, "unresolved_vars")?
        .iter()
        .map(|u| {
            Ok(VarEntropy {
                variable: req_str(u, "variable")?,
                candidate_values: req_u64(u, "candidate_values")?,
                entropy_bits: req_f64(u, "entropy_bits")?,
                precision: CountPrecision::parse(&req_str(u, "precision")?)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let optimal_next_queries = req_array(v, "optimal_next_queries")?
        .iter()
        .map(|q| {
            Ok(CandidateQuery {
                query_id: req_str(q, "query_id")?,
                prompt_hint: req_str(q, "prompt_hint")?,
                target_variable: opt_str(q, "target_variable")?,
                world_eig_bits: req_f64(q, "world_eig_bits")?,
                target_eig_bits: opt_f64(q, "target_eig_bits")?,
                query_cost: req_f64(q, "query_cost")?,
                eig_per_cost: req_f64(q, "eig_per_cost")?,
                precision: CountPrecision::parse(&req_str(q, "precision")?)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    Ok(InfoStepRec {
        step: req_i64(v, "step")?,
        event_id: opt_u32(v, "event_id")?,
        world_count_before: req_u64(v, "world_count_before")?,
        world_count_after: req_u64(v, "world_count_after")?,
        precision: CountPrecision::parse(&req_str(v, "precision")?)?,
        world_entropy_before_bits: opt_f64(v, "world_entropy_before_bits")?,
        world_entropy_after_bits: opt_f64(v, "world_entropy_after_bits")?,
        world_ig_bits: opt_f64(v, "world_ig_bits")?,
        target_variable: opt_str(v, "target_variable")?,
        target_entropy_before_bits: opt_f64(v, "target_entropy_before_bits")?,
        target_entropy_after_bits: opt_f64(v, "target_entropy_after_bits")?,
        target_ig_bits: opt_f64(v, "target_ig_bits")?,
        observation_cost: req_f64(v, "observation_cost")?,
        role: InfoStepRole::parse(&req_str(v, "role")?)?,
        unsat_core_steps: req_i64_vec(v, "unsat_core_steps")?,
        unresolved_vars,
        optimal_next_queries,
    })
}

fn parse_span_target(v: &JsonVal) -> Result<SpanTarget, String> {
    match req_str(v, "kind")?.as_str() {
        "entity" => Ok(SpanTarget::Entity(req_u32(v, "id")?)),
        "event" => Ok(SpanTarget::Event(req_u32(v, "id")?)),
        "fact" => Ok(SpanTarget::Fact(req_u32(v, "id")?)),
        "role" => Ok(SpanTarget::Role {
            event_id: req_u32(v, "event_id")?,
            role: req_str(v, "role")?,
        }),
        "source_evidence" => Ok(SpanTarget::SourceEvidence(req_u32(v, "id")?)),
        other => Err(format!("unknown SpanTarget kind: {other}")),
    }
}

fn parse_surface(v: &JsonVal) -> Result<SurfaceRealization, String> {
    let lang_str = req_str(v, "lang")?;
    let lang = Lang::parse(&lang_str).ok_or_else(|| format!("unknown Lang: {lang_str}"))?;
    let spans = req_array(v, "spans")?
        .iter()
        .map(|sp| {
            Ok(TextSpan {
                byte_start: req_usize(sp, "byte_start")?,
                byte_end: req_usize(sp, "byte_end")?,
                target: parse_span_target(req_field(sp, "target")?)?,
                mention_kind: MentionKind::parse(&req_str(sp, "mention_kind")?)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(SurfaceRealization {
        surface_id: req_str(v, "surface_id")?,
        lang,
        text: req_str(v, "text")?,
        style_tags: req_str_vec(v, "style_tags")?,
        spans,
    })
}

fn parse_query_kind(v: &JsonVal) -> Result<QueryKind, String> {
    match req_str(v, "kind")?.as_str() {
        "final_state" => Ok(QueryKind::FinalState),
        "bitemporal_as_of" => Ok(QueryKind::BitemporalAsOf {
            valid_at: parse_time_point(req_field(v, "valid_at")?)?,
            recorded_at: parse_time_point(req_field(v, "recorded_at")?)?,
        }),
        "agent_belief" => Ok(QueryKind::AgentBelief {
            holder_entity_id: req_u32(v, "holder_entity_id")?,
            valid_at: parse_time_point(req_field(v, "valid_at")?)?,
            recorded_at: parse_time_point(req_field(v, "recorded_at")?)?,
        }),
        "epistemic_status" => Ok(QueryKind::EpistemicStatus),
        "missing_info_best_query" => Ok(QueryKind::MissingInfoBestQuery),
        "ordering" => Ok(QueryKind::Ordering),
        "exact_fact" => Ok(QueryKind::ExactFact),
        other => Err(format!("unknown QueryKind: {other}")),
    }
}

fn parse_query(v: &JsonVal) -> Result<EpisodeQuery, String> {
    Ok(EpisodeQuery {
        query_id: req_str(v, "query_id")?,
        kind: parse_query_kind(req_field(v, "kind")?)?,
        question_en: req_str(v, "question_en")?,
        question_tr: opt_str(v, "question_tr")?,
        expected_facts: req_array(v, "expected_facts")?
            .iter()
            .map(parse_fact)
            .collect::<Result<Vec<_>, _>>()?,
        expected_answer: opt_str(v, "expected_answer")?,
        expected_best_query_id: opt_str(v, "expected_best_query_id")?,
    })
}

fn parse_contrast(v: &JsonVal) -> Result<ContrastLink, String> {
    Ok(ContrastLink {
        target_episode_id: req_u64(v, "target_episode_id")?,
        kind: ContrastKind::parse(&req_str(v, "kind")?)?,
        changed_axes: req_str_vec(v, "changed_axes")?,
        preserves_meaning: req_bool(v, "preserves_meaning")?,
    })
}

fn parse_hints(v: &JsonVal) -> Result<DescriptiveHints, String> {
    Ok(DescriptiveHints {
        structure_hint: opt_str(v, "structure_hint")?,
        ambiguity_tags: req_str_vec(v, "ambiguity_tags")?,
        notes: req_str_vec(v, "notes")?,
    })
}
