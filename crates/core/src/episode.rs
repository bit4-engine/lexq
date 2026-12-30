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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MinimalReasoningFingerprints {
    pub minimal_dep_graph_hash: u64,
    pub minimal_supporting_facts_hash: u64,
    pub solution_strategy_hash: u64,
    pub ordered_strategy_hash: u64,
    pub total_events: u32,
    pub minimal_events: u32,
    pub irrelevant_events: u32,
    pub total_facts: u32,
    pub minimal_facts: u32,
    pub minimal_supporting_facts: u32,
    pub causal_depth: u32,
    pub parallel_width: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerQueryReasoningMetrics {
    pub query_index: usize,
    pub query_id_hash: u64,
    pub minimal_dep_graph_hash: u64,
    pub minimal_supporting_facts_hash: u64,
    pub solution_strategy_hash: u64,
    pub ordered_strategy_hash: u64,
    pub total_events: u32,
    pub query_minimal_events: u32,
    pub query_irrelevant_events: u32,
    pub necessary_evidence_facts: u32,
    pub query_causal_depth: u32,
    pub parallel_width: u32,
    pub derivation_path_count: u32,
}

#[inline]
fn count_bucket(n: usize) -> u8 {
    match n {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        9..=16 => 5,
        _ => 6,
    }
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

    /// Computes reasoning-core fingerprints after backward-slicing the episode strictly from
    /// all `self.queries` to remove irrelevant/distractor events, facts, and unreferenced entities.
    pub fn minimal_reasoning_fingerprints(&self) -> MinimalReasoningFingerprints {
        let all_idx: Vec<usize> = (0..self.queries.len()).collect();
        self.slice_queries(&all_idx).0
    }

    /// Computes the minimal reasoning slice for a single query index, returning
    /// `(fingerprints, sorted_needed_event_ids, derivation_path_count)`.
    pub fn minimal_slice_for_query(
        &self,
        query_idx: usize,
    ) -> Option<(MinimalReasoningFingerprints, Vec<u32>, u32)> {
        if query_idx >= self.queries.len() {
            return None;
        }
        Some(self.slice_queries(&[query_idx]))
    }

    /// Computes independent per-query minimal dependency, necessary evidence, depth, and
    /// alternative derivation-path counts for every query in `self.queries`.
    pub fn per_query_reasoning_metrics(&self) -> Vec<PerQueryReasoningMetrics> {
        let mut out = Vec::with_capacity(self.queries.len());
        for (idx, q) in self.queries.iter().enumerate() {
            let (fp, _ev_ids, path_cnt) = self.slice_queries(&[idx]);
            out.push(PerQueryReasoningMetrics {
                query_index: idx,
                query_id_hash: xxh3_64(q.query_id.as_bytes()),
                minimal_dep_graph_hash: fp.minimal_dep_graph_hash,
                minimal_supporting_facts_hash: fp.minimal_supporting_facts_hash,
                solution_strategy_hash: fp.solution_strategy_hash,
                ordered_strategy_hash: fp.ordered_strategy_hash,
                total_events: fp.total_events,
                query_minimal_events: fp.minimal_events,
                query_irrelevant_events: fp.irrelevant_events,
                necessary_evidence_facts: fp.minimal_facts,
                query_causal_depth: fp.causal_depth,
                parallel_width: fp.parallel_width,
                derivation_path_count: path_cnt,
            });
        }
        out
    }

    fn slice_queries(
        &self,
        query_indices: &[usize],
    ) -> (MinimalReasoningFingerprints, Vec<u32>, u32) {
        use std::collections::{BTreeMap, BTreeSet};

        let fact_by_id: BTreeMap<u32, &FactRec> =
            self.facts.iter().map(|f| (f.id, f)).collect();
        let belief_by_id: BTreeMap<u32, &BeliefRec> =
            self.beliefs.iter().map(|b| (b.id, b)).collect();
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

        let mut support_fact_ids: BTreeSet<u32> = BTreeSet::new();
        let mut needed_fact_ids: BTreeSet<u32> = BTreeSet::new();
        let mut needed_event_ids: BTreeSet<u32> = BTreeSet::new();
        let mut needed_obs_ids: BTreeSet<u32> = BTreeSet::new();
        let mut needed_belief_ids: BTreeSet<u32> = BTreeSet::new();
        let mut needed_info_steps: BTreeSet<i64> = BTreeSet::new();
        let mut query_kind_tags: Vec<u8> = Vec::with_capacity(query_indices.len());
        let mut per_q_ev_buckets: Vec<(u8, u8)> = Vec::with_capacity(query_indices.len());

        // 1. Seed from selected queries
        for &qi in query_indices {
            let q = &self.queries[qi];
            let mut q_fids: BTreeSet<u32> = BTreeSet::new();
            for ef in &q.expected_facts {
                if fact_by_id.contains_key(&ef.id) {
                    support_fact_ids.insert(ef.id);
                    needed_fact_ids.insert(ef.id);
                    q_fids.insert(ef.id);
                }
            }
            let q_tag = match &q.kind {
                QueryKind::FinalState => {
                    if let Some(cs) = self
                        .info_trace
                        .iter()
                        .find(|s| s.role == InfoStepRole::Contradiction)
                    {
                        needed_info_steps.insert(cs.step);
                        for &u in &cs.unsat_core_steps {
                            needed_info_steps.insert(u);
                        }
                    }
                    0u8
                }
                QueryKind::BitemporalAsOf {
                    valid_at,
                    recorded_at,
                } => {
                    for f in &self.facts {
                        if f.bitemporal.is_valid_at(valid_at)
                            && f.bitemporal.recorded_until.as_ref().is_some_and(|ru| {
                                matches!(
                                    ru.cmp_same_kind(recorded_at),
                                    Some(Ordering::Less | Ordering::Equal)
                                )
                            })
                        {
                            needed_fact_ids.insert(f.id);
                        }
                    }
                    1u8
                }
                QueryKind::AgentBelief {
                    holder_entity_id, ..
                } => {
                    let matched_beliefs: Vec<&BeliefRec> = self
                        .beliefs
                        .iter()
                        .filter(|b| {
                            b.holder_entity_id == *holder_entity_id
                                && (q_fids.is_empty() || q_fids.contains(&b.fact_id))
                        })
                        .collect();
                    let mut held_fids: BTreeSet<u32> = BTreeSet::new();
                    for b in matched_beliefs {
                        held_fids.insert(b.fact_id);
                        let mut cur = Some(b);
                        let mut depth = 0u8;
                        while let Some(cb) = cur {
                            if !needed_belief_ids.insert(cb.id) || depth >= 16 {
                                break;
                            }
                            if fact_by_id.contains_key(&cb.fact_id) {
                                support_fact_ids.insert(cb.fact_id);
                                needed_fact_ids.insert(cb.fact_id);
                            }
                            depth += 1;
                            cur = cb.about_belief_id.and_then(|nid| belief_by_id.get(&nid).copied());
                        }
                    }
                    for obs in &self.observations {
                        if obs.observer_entity_id == *holder_entity_id
                            && obs
                                .target_fact_id
                                .is_some_and(|fid| needed_fact_ids.contains(&fid))
                        {
                            needed_obs_ids.insert(obs.id);
                        }
                    }
                    // Include unseen committing moves that closed a fact held by this agent
                    for ev in &self.events {
                        if !ev.commits_world_state {
                            continue;
                        }
                        let closes_held = ev.closed_fact_ids.iter().any(|fid| held_fids.contains(fid));
                        let hidden_from_holder = match &ev.visibility {
                            VisibilitySpec::Global => false,
                            VisibilitySpec::Hidden => true,
                            VisibilitySpec::Agents(ids) => !ids.contains(holder_entity_id),
                        };
                        if closes_held && hidden_from_holder {
                            needed_event_ids.insert(ev.id);
                            for &cid in &ev.closed_fact_ids {
                                if fact_by_id.contains_key(&cid) {
                                    needed_fact_ids.insert(cid);
                                }
                            }
                        }
                    }
                    2u8
                }
                QueryKind::EpistemicStatus => {
                    if let Some(cs) = self
                        .info_trace
                        .iter()
                        .find(|s| s.role == InfoStepRole::Contradiction)
                    {
                        needed_info_steps.insert(cs.step);
                        for &u in &cs.unsat_core_steps {
                            needed_info_steps.insert(u);
                        }
                    }
                    3u8
                }
                QueryKind::MissingInfoBestQuery | QueryKind::Ordering => {
                    if !self.info_trace.is_empty() {
                        let has_contra = self
                            .info_trace
                            .iter()
                            .any(|s| s.role == InfoStepRole::Contradiction);
                        if has_contra {
                            for s in &self.info_trace {
                                if s.role == InfoStepRole::Contradiction {
                                    needed_info_steps.insert(s.step);
                                    for &u in &s.unsat_core_steps {
                                        needed_info_steps.insert(u);
                                    }
                                }
                            }
                        } else {
                            for s in &self.info_trace {
                                if s.role == InfoStepRole::Informative
                                    || !s.optimal_next_queries.is_empty()
                                {
                                    needed_info_steps.insert(s.step);
                                }
                            }
                        }
                    }
                    if matches!(q.kind, QueryKind::MissingInfoBestQuery) {
                        4u8
                    } else {
                        5u8
                    }
                }
                QueryKind::ExactFact => {
                    if let Some(cs) = self
                        .info_trace
                        .iter()
                        .find(|s| s.role == InfoStepRole::Contradiction)
                    {
                        needed_info_steps.insert(cs.step);
                        for &u in &cs.unsat_core_steps {
                            needed_info_steps.insert(u);
                        }
                    }
                    6u8
                }
            };
            query_kind_tags.push(q_tag);
            per_q_ev_buckets.push((q_tag, count_bucket(q_fids.len())));
        }
        query_kind_tags.sort_unstable();
        per_q_ev_buckets.sort_unstable();

        // 2. Fixed-point backward causal closure over supersedes and committing events.
        // Multi-object `swap` events only propagate closed facts for the exact subjects whose
        // added facts are needed (preventing unrelated co-swapped branches from leaking in).
        loop {
            let mut changed = false;
            let cur_fids: Vec<u32> = needed_fact_ids.iter().copied().collect();
            for fid in cur_fids {
                if let Some(f) = fact_by_id.get(&fid)
                    && let Some(prev) = f.bitemporal.supersedes_fact_id
                    && fact_by_id.contains_key(&prev)
                    && needed_fact_ids.insert(prev)
                {
                    changed = true;
                }
            }
            for ev in &self.events {
                if !ev.commits_world_state {
                    continue;
                }
                let hit_added: Vec<u32> = ev
                    .added_fact_ids
                    .iter()
                    .copied()
                    .filter(|id| needed_fact_ids.contains(id))
                    .collect();
                let is_swap = ev.relation == "swap";
                let hit_closed = !is_swap
                    && ev
                        .closed_fact_ids
                        .iter()
                        .any(|id| needed_fact_ids.contains(id));
                if !hit_added.is_empty() || hit_closed {
                    if needed_event_ids.insert(ev.id) {
                        changed = true;
                    }
                    if is_swap && !hit_added.is_empty() {
                        let hit_subjs: BTreeSet<u32> = hit_added
                            .iter()
                            .filter_map(|aid| fact_by_id.get(aid).map(|f| f.subject))
                            .collect();
                        for &cid in &ev.closed_fact_ids {
                            if let Some(cf) = fact_by_id.get(&cid)
                                && hit_subjs.contains(&cf.subject)
                                && needed_fact_ids.insert(cid)
                            {
                                changed = true;
                            }
                        }
                    } else {
                        for &cid in &ev.closed_fact_ids {
                            if fact_by_id.contains_key(&cid) && needed_fact_ids.insert(cid) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Include non-committing guard events referencing queried support subjects
        // (they force polarity/modality filtering on the queried target without committing state,
        // while non-committing events on unqueried distractor entities stay pruned).
        let sup_subjects: BTreeSet<u32> = support_fact_ids
            .iter()
            .filter_map(|fid| fact_by_id.get(fid).map(|f| f.subject))
            .collect();
        for ev in &self.events {
            if ev.commits_world_state {
                continue;
            }
            let hits_support_subj = ev.roles.iter().any(|(_, v)| {
                matches!(v, SemanticValue::Entity(id) if sup_subjects.contains(id))
            });
            if hits_support_subj {
                needed_event_ids.insert(ev.id);
            }
        }

        // Pull in observations directly linked to surviving events or needed beliefs
        let belief_holders: BTreeSet<u32> = needed_belief_ids
            .iter()
            .filter_map(|bid| belief_by_id.get(bid).map(|b| b.holder_entity_id))
            .collect();
        for obs in &self.observations {
            let hit_ev = obs
                .target_event_id
                .is_some_and(|eid| needed_event_ids.contains(&eid));
            let hit_fact_belief = belief_holders.contains(&obs.observer_entity_id)
                && obs
                    .target_fact_id
                    .is_some_and(|fid| support_fact_ids.contains(&fid));
            if hit_ev || hit_fact_belief {
                needed_obs_ids.insert(obs.id);
            }
        }

        // 3. Causal DAG depth over needed_fact_ids (memoized, cycle-safe)
        let mut preds: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &fid in &needed_fact_ids {
            if let Some(f) = fact_by_id.get(&fid)
                && let Some(prev) = f.bitemporal.supersedes_fact_id
                && needed_fact_ids.contains(&prev)
            {
                preds.entry(fid).or_default().push(prev);
            }
        }
        for ev in &self.events {
            if !needed_event_ids.contains(&ev.id) {
                continue;
            }
            let is_swap = ev.relation == "swap";
            for &aid in &ev.added_fact_ids {
                if !needed_fact_ids.contains(&aid) {
                    continue;
                }
                let aid_subj = fact_by_id.get(&aid).map(|f| f.subject);
                let entry = preds.entry(aid).or_default();
                for &cid in &ev.closed_fact_ids {
                    if !needed_fact_ids.contains(&cid) {
                        continue;
                    }
                    if is_swap
                        && let (Some(asub), Some(cf)) = (aid_subj, fact_by_id.get(&cid))
                        && cf.subject != asub
                    {
                        continue;
                    }
                    if !entry.contains(&cid) {
                        entry.push(cid);
                    }
                }
            }
        }
        fn dag_depth(
            fid: u32,
            preds: &BTreeMap<u32, Vec<u32>>,
            memo: &mut BTreeMap<u32, u32>,
            visiting: &mut BTreeSet<u32>,
        ) -> u32 {
            if let Some(&d) = memo.get(&fid) {
                return d;
            }
            if !visiting.insert(fid) {
                return 0;
            }
            let mut best = 0u32;
            if let Some(ps) = preds.get(&fid) {
                for &p in ps {
                    let pd = dag_depth(p, preds, memo, visiting) + 1;
                    if pd > best {
                        best = pd;
                    }
                }
            }
            visiting.remove(&fid);
            memo.insert(fid, best);
            best
        }
        fn dag_paths(
            fid: u32,
            preds: &BTreeMap<u32, Vec<u32>>,
            memo: &mut BTreeMap<u32, u32>,
            visiting: &mut BTreeSet<u32>,
        ) -> u32 {
            if let Some(&c) = memo.get(&fid) {
                return c;
            }
            if !visiting.insert(fid) {
                return 0;
            }
            let mut total = 0u32;
            if let Some(ps) = preds.get(&fid) {
                for &p in ps {
                    total = total.saturating_add(dag_paths(p, preds, memo, visiting)).min(64);
                }
            }
            let res = total.clamp(1, 64);
            visiting.remove(&fid);
            memo.insert(fid, res);
            res
        }
        let mut memo: BTreeMap<u32, u32> = BTreeMap::new();
        let mut visiting: BTreeSet<u32> = BTreeSet::new();
        let mut causal_depth = 0u32;
        for &fid in &needed_fact_ids {
            let d = dag_depth(fid, &preds, &mut memo, &mut visiting);
            if d > causal_depth {
                causal_depth = d;
            }
        }
        if causal_depth == 0 && !needed_info_steps.is_empty() {
            causal_depth = needed_info_steps.len() as u32;
        }
        let mut p_memo: BTreeMap<u32, u32> = BTreeMap::new();
        let mut p_vis: BTreeSet<u32> = BTreeSet::new();
        let mut derivation_path_count = 0u32;
        if !support_fact_ids.is_empty() {
            let mut max_p = 1u32;
            for &sfid in &support_fact_ids {
                let pc = dag_paths(sfid, &preds, &mut p_memo, &mut p_vis);
                if pc > max_p {
                    max_p = pc;
                }
            }
            derivation_path_count = max_p;
        } else if !needed_info_steps.is_empty() {
            derivation_path_count = 1;
        }
        let redundant_csp = self
            .info_trace
            .iter()
            .filter(|s| s.role == InfoStepRole::Redundant)
            .count() as u32;
        if !needed_info_steps.is_empty() && redundant_csp > 0 {
            derivation_path_count = derivation_path_count
                .max(1)
                .saturating_mul(1 + redundant_csp)
                .min(64);
        }

        // 4. Entity canonicalization strictly on surviving subgraph
        let min_events: Vec<&EventRec> = self
            .events
            .iter()
            .filter(|ev| needed_event_ids.contains(&ev.id))
            .collect();
        let mut min_ent_slot: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next_slot = 0u32;
        let mut touch_min = |id: u32| {
            min_ent_slot.entry(id).or_insert_with(|| {
                let s = next_slot;
                next_slot += 1;
                s
            });
        };
        for ev in &min_events {
            let mut roles: Vec<(&str, &SemanticValue)> =
                ev.roles.iter().map(|(k, v)| (k.as_str(), v)).collect();
            roles.sort_unstable_by_key(|(k, _)| *k);
            for (_, v) in roles {
                if let SemanticValue::Entity(id) = v {
                    touch_min(*id);
                }
            }
        }
        for &fid in &needed_fact_ids {
            if let Some(f) = fact_by_id.get(&fid) {
                touch_min(f.subject);
                let mut args: Vec<(&str, &SemanticValue)> =
                    f.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
                args.sort_unstable_by_key(|(k, _)| *k);
                for (_, v) in args {
                    if let SemanticValue::Entity(id) = v {
                        touch_min(*id);
                    }
                }
            }
        }
        for &bid in &needed_belief_ids {
            if let Some(b) = belief_by_id.get(&bid) {
                touch_min(b.holder_entity_id);
                if let Some(ah) = b.about_holder_entity_id {
                    touch_min(ah);
                }
            }
        }
        for obs in &self.observations {
            if needed_obs_ids.contains(&obs.id) {
                touch_min(obs.observer_entity_id);
            }
        }

        let hash_fact_norm = |f: &FactRec, slot_map: &BTreeMap<u32, u32>| -> u64 {
            let mut f_buf = Vec::with_capacity(64);
            push_str_len(&mut f_buf, &f.predicate);
            let s_slot = slot_map.get(&f.subject).copied().unwrap_or(u32::MAX);
            f_buf.extend_from_slice(&s_slot.to_le_bytes());
            let mut args: Vec<(&str, &SemanticValue)> =
                f.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
            args.sort_unstable_by_key(|(k, _)| *k);
            f_buf.extend_from_slice(&(args.len() as u32).to_le_bytes());
            for (ak, av) in args {
                push_str_len(&mut f_buf, ak);
                push_norm_value(&mut f_buf, av, slot_map);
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
            xxh3_64(&f_buf)
        };

        // 5. minimal_dep_graph_hash (dense relative event indices, no distractor gaps)
        let mut min_fact_sig: BTreeMap<u32, u64> = BTreeMap::new();
        let mut min_fact_sigs_sorted: Vec<u64> = Vec::with_capacity(needed_fact_ids.len());
        for &fid in &needed_fact_ids {
            if let Some(f) = fact_by_id.get(&fid) {
                let fh = hash_fact_norm(f, &min_ent_slot);
                min_fact_sig.insert(fid, fh);
                min_fact_sigs_sorted.push(fh);
            }
        }
        min_fact_sigs_sorted.sort_unstable();

        let mut dg_buf = Vec::with_capacity(192);
        dg_buf.extend_from_slice(&(min_events.len() as u32).to_le_bytes());
        for (rel_idx, ev) in min_events.iter().enumerate() {
            dg_buf.extend_from_slice(&(rel_idx as u32).to_le_bytes());
            push_str_len(&mut dg_buf, &ev.relation);
            let mut roles: Vec<(&str, &SemanticValue)> =
                ev.roles.iter().map(|(k, v)| (k.as_str(), v)).collect();
            roles.sort_unstable_by_key(|(k, _)| *k);
            dg_buf.extend_from_slice(&(roles.len() as u32).to_le_bytes());
            for (rk, rv) in roles {
                push_str_len(&mut dg_buf, rk);
                push_norm_value(&mut dg_buf, rv, &min_ent_slot);
                if let SemanticValue::Entity(id) = rv {
                    push_str_len(&mut dg_buf, ent_kind.get(id).copied().unwrap_or(""));
                    dg_buf.push(ent_anchor.get(id).copied().unwrap_or(2));
                }
            }
            dg_buf.push(polarity_tag(ev.polarity));
            dg_buf.push(modality_tag(ev.modality));
            dg_buf.push(tense_tag(ev.tense));
            dg_buf.push(evid_tag(ev.evidentiality));
            dg_buf.push(epi_tag(ev.epistemic));
            match &ev.visibility {
                VisibilitySpec::Global => dg_buf.extend_from_slice(&[0, 0]),
                VisibilitySpec::Hidden => dg_buf.extend_from_slice(&[2, 0]),
                VisibilitySpec::Agents(ids) => {
                    dg_buf.push(1);
                    dg_buf.push(ids.len().min(u8::MAX as usize) as u8);
                }
            }
            let mut cls_h: Vec<u64> = ev
                .closed_fact_ids
                .iter()
                .filter_map(|id| min_fact_sig.get(id).copied())
                .collect();
            cls_h.sort_unstable();
            dg_buf.extend_from_slice(&(cls_h.len() as u32).to_le_bytes());
            for h in cls_h {
                dg_buf.extend_from_slice(&h.to_le_bytes());
            }
            let mut add_h: Vec<u64> = ev
                .added_fact_ids
                .iter()
                .filter_map(|id| min_fact_sig.get(id).copied())
                .collect();
            add_h.sort_unstable();
            dg_buf.extend_from_slice(&(add_h.len() as u32).to_le_bytes());
            for h in add_h {
                dg_buf.extend_from_slice(&h.to_le_bytes());
            }
        }
        dg_buf.extend_from_slice(&(min_fact_sigs_sorted.len() as u32).to_le_bytes());
        for h in min_fact_sigs_sorted {
            dg_buf.extend_from_slice(&h.to_le_bytes());
        }
        let mut sup_edges: Vec<(u64, u64, u8)> = Vec::new();
        for &fid in &needed_fact_ids {
            if let Some(f) = fact_by_id.get(&fid)
                && let Some(prev) = f.bitemporal.supersedes_fact_id
                && let (Some(&ph), Some(&ch)) = (min_fact_sig.get(&prev), min_fact_sig.get(&fid))
            {
                sup_edges.push((ph, ch, rev_tag(f.bitemporal.revision_kind)));
            }
        }
        sup_edges.sort_unstable();
        dg_buf.extend_from_slice(&(sup_edges.len() as u32).to_le_bytes());
        for (ph, ch, rk) in sup_edges {
            dg_buf.extend_from_slice(&ph.to_le_bytes());
            dg_buf.extend_from_slice(&ch.to_le_bytes());
            dg_buf.push(rk);
        }
        let mut min_belief_sigs: Vec<(u32, u32, u8, u64, u8, u8)> = Vec::with_capacity(needed_belief_ids.len());
        for &bid in &needed_belief_ids {
            if let Some(b) = belief_by_id.get(&bid) {
                let mut depth = 0u8;
                let mut cur = b.about_belief_id;
                while let Some(nid) = cur {
                    if depth >= 16 {
                        break;
                    }
                    depth += 1;
                    cur = belief_by_id.get(&nid).and_then(|nb| nb.about_belief_id);
                }
                let h_slot = min_ent_slot.get(&b.holder_entity_id).copied().unwrap_or(u32::MAX);
                let ah_slot = b
                    .about_holder_entity_id
                    .and_then(|id| min_ent_slot.get(&id).copied())
                    .unwrap_or(u32::MAX);
                let f_sig = min_fact_sig.get(&b.fact_id).copied().unwrap_or(0);
                min_belief_sigs.push((
                    h_slot,
                    ah_slot,
                    depth,
                    f_sig,
                    epi_tag(b.epistemic),
                    rel_tag(b.source_reliability),
                ));
            }
        }
        min_belief_sigs.sort_unstable();
        dg_buf.extend_from_slice(&(min_belief_sigs.len() as u32).to_le_bytes());
        for (hs, ahs, d, fs, ep, rl) in &min_belief_sigs {
            dg_buf.extend_from_slice(&hs.to_le_bytes());
            dg_buf.extend_from_slice(&ahs.to_le_bytes());
            dg_buf.push(*d);
            dg_buf.extend_from_slice(&fs.to_le_bytes());
            dg_buf.push(*ep);
            dg_buf.push(*rl);
        }
        let mut obs_sigs: Vec<(u32, u8)> = self
            .observations
            .iter()
            .filter(|o| needed_obs_ids.contains(&o.id))
            .map(|o| {
                let os = min_ent_slot.get(&o.observer_entity_id).copied().unwrap_or(u32::MAX);
                let om = match o.mode {
                    ObservationMode::Direct => 0,
                    ObservationMode::Communicated => 1,
                    ObservationMode::Inferred => 2,
                    ObservationMode::Unobserved => 3,
                };
                (os, om)
            })
            .collect();
        obs_sigs.sort_unstable();
        dg_buf.extend_from_slice(&(obs_sigs.len() as u32).to_le_bytes());
        for (os, om) in obs_sigs {
            dg_buf.extend_from_slice(&os.to_le_bytes());
            dg_buf.push(om);
        }
        let mut info_sigs: Vec<(u8, u8, u8, u8)> = self
            .info_trace
            .iter()
            .filter(|s| needed_info_steps.contains(&s.step))
            .map(|s| {
                let role = match s.role {
                    InfoStepRole::Initial => 0,
                    InfoStepRole::Informative => 1,
                    InfoStepRole::Redundant => 2,
                    InfoStepRole::Contradiction => 3,
                };
                (
                    role,
                    u8::from(s.target_variable.is_some()),
                    u8::from(!s.optimal_next_queries.is_empty()),
                    s.unsat_core_steps.len().min(u8::MAX as usize) as u8,
                )
            })
            .collect();
        info_sigs.sort_unstable();
        dg_buf.extend_from_slice(&(info_sigs.len() as u32).to_le_bytes());
        for (r, ht, ho, uc) in info_sigs {
            dg_buf.extend_from_slice(&[r, ht, ho, uc]);
        }
        dg_buf.extend_from_slice(&(query_kind_tags.len() as u32).to_le_bytes());
        dg_buf.extend_from_slice(&query_kind_tags);
        let minimal_dep_graph_hash = xxh3_64(&dg_buf);

        // 6. minimal_supporting_facts_hash (own entity slot map strictly from support_fact_ids + needed_belief_ids)
        let mut sup_ent_slot: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next_sup_slot = 0u32;
        let mut touch_sup = |id: u32| {
            sup_ent_slot.entry(id).or_insert_with(|| {
                let s = next_sup_slot;
                next_sup_slot += 1;
                s
            });
        };
        for &fid in &support_fact_ids {
            if let Some(f) = fact_by_id.get(&fid) {
                touch_sup(f.subject);
                let mut args: Vec<(&str, &SemanticValue)> =
                    f.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
                args.sort_unstable_by_key(|(k, _)| *k);
                for (_, v) in args {
                    if let SemanticValue::Entity(id) = v {
                        touch_sup(*id);
                    }
                }
            }
        }
        for &bid in &needed_belief_ids {
            if let Some(b) = belief_by_id.get(&bid) {
                touch_sup(b.holder_entity_id);
                if let Some(ah) = b.about_holder_entity_id {
                    touch_sup(ah);
                }
            }
        }
        let mut sup_sigs: Vec<u64> = support_fact_ids
            .iter()
            .filter_map(|fid| fact_by_id.get(fid).map(|f| hash_fact_norm(f, &sup_ent_slot)))
            .collect();
        sup_sigs.sort_unstable();
        let mut sup_belief_sigs: Vec<(u8, u8)> =
            min_belief_sigs.iter().map(|(_, _, d, _, ep, _)| (*d, *ep)).collect();
        sup_belief_sigs.sort_unstable();
        let mut sf_buf = Vec::with_capacity(64);
        sf_buf.extend_from_slice(&(sup_sigs.len() as u32).to_le_bytes());
        for h in sup_sigs {
            sf_buf.extend_from_slice(&h.to_le_bytes());
        }
        sf_buf.extend_from_slice(&(sup_belief_sigs.len() as u32).to_le_bytes());
        for (d, ep) in sup_belief_sigs {
            sf_buf.extend_from_slice(&[d, ep]);
        }
        sf_buf.extend_from_slice(&(query_kind_tags.len() as u32).to_le_bytes());
        sf_buf.extend_from_slice(&query_kind_tags);
        let minimal_supporting_facts_hash = xxh3_64(&sf_buf);

        // 7. solution_strategy_hash (coarse solver operator set)
        let mut ops: BTreeSet<String> = BTreeSet::new();
        for &qt in &query_kind_tags {
            ops.insert(
                match qt {
                    0 => "q_final_state",
                    1 => "q_bitemporal",
                    2 => "q_agent_belief",
                    3 => "q_epistemic",
                    4 => "q_missing_info",
                    5 => "q_ordering",
                    _ => "q_exact_fact",
                }
                .to_owned(),
            );
        }
        ops.insert(
            match causal_depth {
                0 => "depth_0",
                1 => "depth_1",
                2..=3 => "depth_2_3",
                4..=6 => "depth_4_6",
                7..=12 => "depth_7_12",
                _ => "depth_13_plus",
            }
            .to_owned(),
        );
        if sup_subjects.len() > 1 {
            ops.insert("multi_subject".to_owned());
        }
        for ev in &min_events {
            ops.insert(format!("op_ev:{}", ev.relation));
            if !matches!(ev.visibility, VisibilitySpec::Global) {
                ops.insert("del_asymmetric".to_owned());
            }
            if !ev.commits_world_state {
                if ev.polarity == Polarity::Negative {
                    ops.insert("guard_neg".to_owned());
                }
                match ev.modality {
                    Modality::Planned => {
                        ops.insert("guard_planned".to_owned());
                    }
                    Modality::Hypothetical => {
                        ops.insert("guard_hypothetical".to_owned());
                    }
                    Modality::Possible => {
                        ops.insert("guard_possible".to_owned());
                    }
                    _ => {}
                }
            }
        }
        for &fid in &needed_fact_ids {
            if let Some(f) = fact_by_id.get(&fid) {
                match f.bitemporal.revision_kind {
                    RevisionKind::WorldUpdate => {
                        ops.insert("rev_world_update".to_owned());
                    }
                    RevisionKind::Correction => {
                        ops.insert("rev_correction".to_owned());
                    }
                    RevisionKind::Retraction => {
                        ops.insert("rev_retraction".to_owned());
                    }
                    RevisionKind::Initial => {}
                }
                match f.epistemic {
                    EpistemicStatus::SourceSupportedClaim => {
                        ops.insert("ep_source_supported".to_owned());
                    }
                    EpistemicStatus::ConflictingClaims => {
                        ops.insert("ep_conflicting".to_owned());
                    }
                    _ => {}
                }
            }
        }
        for &bid in &needed_belief_ids {
            if let Some(b) = belief_by_id.get(&bid)
                && b.about_belief_id.is_some()
            {
                ops.insert("del_nested_belief".to_owned());
            }
        }
        for s in &self.info_trace {
            if !needed_info_steps.contains(&s.step) {
                continue;
            }
            ops.insert("csp_info_gain".to_owned());
            if s.role == InfoStepRole::Contradiction || !s.unsat_core_steps.is_empty() {
                ops.insert("csp_unsat_core".to_owned());
            }
            if s.target_variable.is_some() || !s.optimal_next_queries.is_empty() {
                ops.insert("csp_target_eig".to_owned());
            }
        }
        let mut ss_buf = Vec::with_capacity(ops.len() * 16);
        for op in &ops {
            push_str_len(&mut ss_buf, op);
        }
        let solution_strategy_hash = xxh3_64(&ss_buf);

        // 8. ordered_strategy_hash (operator order, RLE repetition, dep edges, branching & revisit topology)
        let mut os_buf = Vec::with_capacity(192);
        let ev_op_tags: Vec<String> = min_events
            .iter()
            .map(|ev| {
                let mode = if ev.commits_world_state {
                    "commit"
                } else if ev.polarity == Polarity::Negative {
                    "guard_neg"
                } else {
                    match ev.modality {
                        Modality::Planned => "guard_plan",
                        Modality::Hypothetical => "guard_hyp",
                        Modality::Possible => "guard_poss",
                        _ => "noncommit",
                    }
                };
                let vis = if matches!(ev.visibility, VisibilitySpec::Global) {
                    "global"
                } else {
                    "asym"
                };
                format!("ev:{}:{mode}:{vis}", ev.relation)
            })
            .collect();
        // Run-length encoded ordered operator sequence
        let mut rle: Vec<(&str, u8)> = Vec::new();
        let mut run_len = 0usize;
        for tag in &ev_op_tags {
            if let Some((last, _)) = rle.last()
                && *last == tag.as_str()
            {
                run_len += 1;
            } else {
                if let Some(last_entry) = rle.last_mut() {
                    last_entry.1 = count_bucket(run_len);
                }
                rle.push((tag.as_str(), 1));
                run_len = 1;
            }
        }
        if let Some(last_entry) = rle.last_mut() {
            last_entry.1 = count_bucket(run_len);
        }
        os_buf.extend_from_slice(&(rle.len() as u32).to_le_bytes());
        for (tag, bucket) in rle {
            push_str_len(&mut os_buf, tag);
            os_buf.push(bucket);
        }
        // Non-event epistemic/revision/CSP operators
        let mut aux_ops: BTreeSet<&str> = BTreeSet::new();
        for &fid in &needed_fact_ids {
            if let Some(f) = fact_by_id.get(&fid) {
                match f.bitemporal.revision_kind {
                    RevisionKind::Correction => {
                        aux_ops.insert("rev_corr");
                    }
                    RevisionKind::Retraction => {
                        aux_ops.insert("rev_retract");
                    }
                    _ => {}
                }
                if f.epistemic == EpistemicStatus::ConflictingClaims {
                    aux_ops.insert("ep_conflict");
                }
            }
        }
        if needed_belief_ids
            .iter()
            .any(|bid| belief_by_id.get(bid).is_some_and(|b| b.about_belief_id.is_some()))
        {
            aux_ops.insert("del_nested");
        }
        for s in &self.info_trace {
            if !needed_info_steps.contains(&s.step) {
                continue;
            }
            if s.target_variable.is_some() || !s.optimal_next_queries.is_empty() {
                aux_ops.insert("csp_eig");
            }
            if s.role == InfoStepRole::Contradiction || !s.unsat_core_steps.is_empty() {
                aux_ops.insert("csp_unsat");
            }
        }
        os_buf.extend_from_slice(&(aux_ops.len() as u32).to_le_bytes());
        for a in aux_ops {
            push_str_len(&mut os_buf, a);
        }

        // Inter-operator dependency edges & branching/revisit topology
        let n_ev = min_events.len();
        let mut in_deg = vec![0usize; n_ev];
        let mut out_deg = vec![0usize; n_ev];
        let mut ev_layer = vec![0usize; n_ev];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_ev];
        let mut dep_edges: Vec<(usize, usize, u8)> = Vec::new();
        let added_sets: Vec<BTreeSet<u32>> = min_events
            .iter()
            .map(|ev| {
                ev.added_fact_ids
                    .iter()
                    .copied()
                    .filter(|fid| needed_fact_ids.contains(fid))
                    .collect()
            })
            .collect();
        let closed_sets: Vec<BTreeSet<u32>> = min_events
            .iter()
            .map(|ev| {
                ev.closed_fact_ids
                    .iter()
                    .copied()
                    .filter(|fid| needed_fact_ids.contains(fid))
                    .collect()
            })
            .collect();
        let ev_subjs: Vec<BTreeSet<u32>> = min_events
            .iter()
            .map(|ev| {
                ev.roles
                    .iter()
                    .filter_map(|(_, v)| match v {
                        SemanticValue::Entity(id) => Some(*id),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        for j in 0..n_ev {
            let mut fact_preds_j = 0usize;
            let mut subj_preds_j = Vec::new();
            for i in 0..j {
                let fact_flow = !added_sets[i].is_disjoint(&closed_sets[j]);
                if fact_flow {
                    fact_preds_j += 1;
                    subj_preds_j.push(i);
                } else if !ev_subjs[i].is_disjoint(&ev_subjs[j]) && min_events[i].commits_world_state && !min_events[j].commits_world_state {
                    subj_preds_j.push(i);
                }
            }
            for i in subj_preds_j {
                let kind = if !matches!(min_events[j].visibility, VisibilitySpec::Global) {
                    2u8 // epistemic_fork
                } else if fact_preds_j >= 2 {
                    1u8 // branch_join
                } else {
                    0u8 // state_chain
                };
                dep_edges.push((i, j, kind));
                in_deg[j] += 1;
                out_deg[i] += 1;
                adj[i].push(j);
                adj[j].push(i);
                if ev_layer[i] + 1 > ev_layer[j] {
                    ev_layer[j] = ev_layer[i] + 1;
                }
            }
        }
        let mut edge_sigs: Vec<(&str, &str, u8)> = dep_edges
            .iter()
            .map(|&(i, j, k)| (ev_op_tags[i].as_str(), ev_op_tags[j].as_str(), k))
            .collect();
        edge_sigs.sort_unstable();
        edge_sigs.dedup();
        os_buf.extend_from_slice(&(edge_sigs.len() as u32).to_le_bytes());
        for (a, b, k) in edge_sigs {
            push_str_len(&mut os_buf, a);
            push_str_len(&mut os_buf, b);
            os_buf.push(k);
        }
        let mut in_hist: BTreeMap<u8, u16> = BTreeMap::new();
        let mut out_hist: BTreeMap<u8, u16> = BTreeMap::new();
        for &d in &in_deg {
            *in_hist.entry(count_bucket(d)).or_default() += 1;
        }
        for &d in &out_deg {
            *out_hist.entry(count_bucket(d)).or_default() += 1;
        }
        let mut layer_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &ly in &ev_layer {
            *layer_counts.entry(ly).or_default() += 1;
        }
        let max_branch_width = layer_counts.values().copied().max().unwrap_or(0);
        // Connected components count
        let mut visited = vec![false; n_ev];
        let mut components = 0u32;
        for start in 0..n_ev {
            if visited[start] {
                continue;
            }
            components += 1;
            let mut stack = vec![start];
            visited[start] = true;
            while let Some(u) = stack.pop() {
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
        }
        // Detect non-consecutive entity revisit (CycleReturn indicator)
        let mut last_seen_step: BTreeMap<u32, usize> = BTreeMap::new();
        let mut has_entity_revisit = false;
        for (idx, ev) in min_events.iter().enumerate() {
            for (_, v) in &ev.roles {
                if let SemanticValue::Entity(eid) = v {
                    let slot = min_ent_slot.get(eid).copied().unwrap_or(u32::MAX);
                    if let Some(&prev) = last_seen_step.get(&slot)
                        && idx > prev + 1
                    {
                        has_entity_revisit = true;
                    }
                    last_seen_step.insert(slot, idx);
                }
            }
        }
        os_buf.extend_from_slice(&(in_hist.len() as u32).to_le_bytes());
        for (b, c) in in_hist {
            os_buf.push(b);
            os_buf.extend_from_slice(&c.to_le_bytes());
        }
        os_buf.extend_from_slice(&(out_hist.len() as u32).to_le_bytes());
        for (b, c) in out_hist {
            os_buf.push(b);
            os_buf.extend_from_slice(&c.to_le_bytes());
        }
        os_buf.push(count_bucket(max_branch_width));
        os_buf.extend_from_slice(&components.min(16).to_le_bytes());
        os_buf.push(u8::from(has_entity_revisit));
        os_buf.push(count_bucket(n_ev));
        os_buf.push(count_bucket(causal_depth as usize));
        os_buf.extend_from_slice(&(per_q_ev_buckets.len() as u32).to_le_bytes());
        for (qt, eb) in per_q_ev_buckets {
            os_buf.push(qt);
            os_buf.push(eb);
        }
        let ordered_strategy_hash = xxh3_64(&os_buf);

        let total_events = self.events.len() as u32;
        let minimal_events = min_events.len() as u32;
        let sorted_ev_ids: Vec<u32> = needed_event_ids.into_iter().collect();
        (
            MinimalReasoningFingerprints {
                minimal_dep_graph_hash,
                minimal_supporting_facts_hash,
                solution_strategy_hash,
                ordered_strategy_hash,
                total_events,
                minimal_events,
                irrelevant_events: total_events.saturating_sub(minimal_events),
                total_facts: self.facts.len() as u32,
                minimal_facts: needed_fact_ids.len() as u32,
                minimal_supporting_facts: support_fact_ids.len() as u32,
                causal_depth,
                parallel_width: max_branch_width as u32,
            },
            sorted_ev_ids,
            derivation_path_count,
        )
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ent(id: u32, kind: &str, name: &str) -> EntityNode {
        EntityNode {
            id,
            kind: kind.to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: name.to_owned(),
            aliases: Vec::new(),
            external_ref: None,
        }
    }

    fn mk_owner_fact(id: u32, obj: u32, holder: u32, vf: i64, vu: Option<i64>, sup: Option<u32>, rev: RevisionKind) -> FactRec {
        FactRec {
            id,
            predicate: "owner".to_owned(),
            subject: obj,
            args: vec![("holder".to_owned(), SemanticValue::Entity(holder))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(vf)),
                valid_until: vu.map(TimePoint::Step),
                recorded_from: Some(TimePoint::Step(vf)),
                recorded_until: None,
                supersedes_fact_id: sup,
                revision_kind: rev,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_transfer(id: u32, step: i64, agent: u32, recip: u32, obj: u32, commits: bool, closed: Vec<u32>, added: Vec<u32>) -> EventRec {
        EventRec {
            id,
            step,
            relation: "transfer".to_owned(),
            roles: vec![
                ("agent".to_owned(), SemanticValue::Entity(agent)),
                ("recipient".to_owned(), SemanticValue::Entity(recip)),
                ("theme".to_owned(), SemanticValue::Entity(obj)),
            ],
            polarity: if commits { Polarity::Positive } else { Polarity::Negative },
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            visibility: VisibilitySpec::Global,
            commits_world_state: commits,
            added_fact_ids: added,
            closed_fact_ids: closed,
            unchanged_entity_ids: Vec::new(),
        }
    }

    #[test]
    fn minimal_reasoning_fingerprints_distractor_invariance_and_strategy_collapse() {
        let base_facts = vec![
            mk_owner_fact(1, 3, 0, 0, Some(1), None, RevisionKind::Initial),
            mk_owner_fact(2, 3, 1, 1, Some(2), Some(1), RevisionKind::WorldUpdate),
            mk_owner_fact(3, 3, 2, 2, None, Some(2), RevisionKind::WorldUpdate),
        ];
        let base = WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: 1,
            episode_group_id: 1,
            producer: "lexq".to_owned(),
            domain_id: "lexq.world.compositional".to_owned(),
            compound_tags: vec!["transfer".to_owned()],
            entities: vec![
                mk_ent(0, "person", "Alice"),
                mk_ent(1, "person", "Bob"),
                mk_ent(2, "person", "Clara"),
                mk_ent(3, "object", "book"),
            ],
            facts: base_facts.clone(),
            events: vec![
                mk_transfer(10, 1, 0, 1, 3, true, vec![1], vec![2]),
                mk_transfer(11, 2, 1, 2, 3, true, vec![2], vec![3]),
            ],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: Vec::new(),
            queries: vec![EpisodeQuery {
                query_id: "q_final".to_owned(),
                kind: QueryKind::FinalState,
                question_en: "Who owns the book?".to_owned(),
                question_tr: None,
                expected_facts: vec![base_facts[2].clone()],
                expected_answer: Some("Clara".to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: Vec::new(),
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        };

        let mut noisy = base.clone();
        noisy.entities.push(mk_ent(90, "object", "lamp"));
        noisy.entities.push(mk_ent(91, "location", "garden"));
        noisy.entities.push(mk_ent(92, "location", "attic"));
        noisy.facts.push(FactRec {
            id: 900,
            predicate: "at_location".to_owned(),
            subject: 90,
            args: vec![("place".to_owned(), SemanticValue::Entity(91))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
        });
        noisy.facts.push(FactRec {
            id: 901,
            predicate: "at_location".to_owned(),
            subject: 90,
            args: vec![("place".to_owned(), SemanticValue::Entity(92))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan::unbounded(RevisionKind::WorldUpdate),
        });
        noisy.facts.push(FactRec {
            id: 902,
            predicate: "reported_tag".to_owned(),
            subject: 90,
            args: vec![("label".to_owned(), SemanticValue::Str("source:x".to_owned()))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Present,
            evidentiality: Evidentiality::Reported,
            epistemic: EpistemicStatus::SourceSupportedClaim,
            source_reliability: SourceReliability::UnverifiedReport,
            source_id: Some("source:x".to_owned()),
            bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
        });
        // Interleave 3 irrelevant events (move on lamp, non-commit transfer on lamp, another move on lamp)
        noisy.events = vec![
            EventRec {
                id: 800,
                step: 1,
                relation: "move".to_owned(),
                roles: vec![
                    ("agent".to_owned(), SemanticValue::Entity(0)),
                    ("theme".to_owned(), SemanticValue::Entity(90)),
                    ("from".to_owned(), SemanticValue::Entity(91)),
                    ("to".to_owned(), SemanticValue::Entity(92)),
                ],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                visibility: VisibilitySpec::Global,
                commits_world_state: true,
                added_fact_ids: vec![901],
                closed_fact_ids: vec![900],
                unchanged_entity_ids: Vec::new(),
            },
            mk_transfer(10, 2, 0, 1, 3, true, vec![1], vec![2]),
            mk_transfer(801, 3, 0, 2, 90, false, Vec::new(), Vec::new()),
            mk_transfer(11, 4, 1, 2, 3, true, vec![2], vec![3]),
            EventRec {
                id: 802,
                step: 5,
                relation: "move".to_owned(),
                roles: vec![
                    ("agent".to_owned(), SemanticValue::Entity(1)),
                    ("theme".to_owned(), SemanticValue::Entity(90)),
                    ("from".to_owned(), SemanticValue::Entity(92)),
                    ("to".to_owned(), SemanticValue::Entity(91)),
                ],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                visibility: VisibilitySpec::Global,
                commits_world_state: true,
                added_fact_ids: vec![900],
                closed_fact_ids: vec![901],
                unchanged_entity_ids: Vec::new(),
            },
        ];

        let base_sf = base.structural_fingerprints();
        let noisy_sf = noisy.structural_fingerprints();
        assert_ne!(base_sf.full_structural_hash, noisy_sf.full_structural_hash);

        let base_mr = base.minimal_reasoning_fingerprints();
        let noisy_mr = noisy.minimal_reasoning_fingerprints();
        assert_eq!(base_mr.minimal_dep_graph_hash, noisy_mr.minimal_dep_graph_hash);
        assert_eq!(base_mr.minimal_supporting_facts_hash, noisy_mr.minimal_supporting_facts_hash);
        assert_eq!(base_mr.solution_strategy_hash, noisy_mr.solution_strategy_hash);
        assert_eq!(base_mr.minimal_events, 2);
        assert_eq!(base_mr.irrelevant_events, 0);
        assert_eq!(noisy_mr.total_events, 5);
        assert_eq!(noisy_mr.minimal_events, 2);
        assert_eq!(noisy_mr.irrelevant_events, 3);
        assert_eq!(base_mr.causal_depth, 2);
        assert_eq!(noisy_mr.causal_depth, 2);

        // Adding a real committing hop on the queried object MUST change minimal_dep_graph_hash
        let mut longer = base.clone();
        longer.facts[2].bitemporal.valid_until = Some(TimePoint::Step(3));
        let f4 = mk_owner_fact(4, 3, 0, 3, None, Some(3), RevisionKind::WorldUpdate);
        longer.facts.push(f4.clone());
        longer.events.push(mk_transfer(12, 3, 2, 0, 3, true, vec![3], vec![4]));
        longer.queries[0].expected_facts = vec![f4];
        let longer_mr = longer.minimal_reasoning_fingerprints();
        assert_ne!(base_mr.minimal_dep_graph_hash, longer_mr.minimal_dep_graph_hash);
        assert_eq!(longer_mr.causal_depth, 3);
    }

    #[test]
    fn per_query_metrics_and_ordered_strategy_discrimination() {
        // Build episode with two independent queries: q0 tracks obj 10 (1 transfer),
        // q1 tracks obj 11 (2 transfers). Per-query slicing must separate them cleanly.
        let f10_0 = mk_owner_fact(1, 10, 0, 0, Some(1), None, RevisionKind::Initial);
        let f10_1 = mk_owner_fact(2, 10, 1, 1, None, Some(1), RevisionKind::WorldUpdate);
        let f11_0 = mk_owner_fact(3, 11, 2, 0, Some(2), None, RevisionKind::Initial);
        let f11_1 = mk_owner_fact(4, 11, 3, 2, Some(3), Some(3), RevisionKind::WorldUpdate);
        let f11_2 = mk_owner_fact(5, 11, 0, 3, None, Some(4), RevisionKind::WorldUpdate);
        let ep = WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: 99,
            episode_group_id: 99,
            producer: "lexq".to_owned(),
            domain_id: "lexq.world.test".to_owned(),
            compound_tags: vec!["multi_q".to_owned()],
            entities: vec![
                mk_ent(0, "person", "A"),
                mk_ent(1, "person", "B"),
                mk_ent(2, "person", "C"),
                mk_ent(3, "person", "D"),
                mk_ent(10, "object", "book"),
                mk_ent(11, "object", "key"),
            ],
            facts: vec![f10_0, f10_1.clone(), f11_0, f11_1, f11_2.clone()],
            events: vec![
                mk_transfer(10, 1, 0, 1, 10, true, vec![1], vec![2]),
                mk_transfer(11, 2, 2, 3, 11, true, vec![3], vec![4]),
                mk_transfer(12, 3, 3, 0, 11, true, vec![4], vec![5]),
            ],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: Vec::new(),
            queries: vec![
                EpisodeQuery {
                    query_id: "q0".to_owned(),
                    kind: QueryKind::FinalState,
                    question_en: "Who owns book?".to_owned(),
                    question_tr: None,
                    expected_facts: vec![f10_1],
                    expected_answer: Some("B".to_owned()),
                    expected_best_query_id: None,
                },
                EpisodeQuery {
                    query_id: "q1".to_owned(),
                    kind: QueryKind::FinalState,
                    question_en: "Who owns key?".to_owned(),
                    question_tr: None,
                    expected_facts: vec![f11_2],
                    expected_answer: Some("A".to_owned()),
                    expected_best_query_id: None,
                },
            ],
            contrasts: Vec::new(),
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        };
        let pq = ep.per_query_reasoning_metrics();
        assert_eq!(pq.len(), 2);
        assert_eq!(pq[0].query_minimal_events, 1);
        assert_eq!(pq[0].query_irrelevant_events, 2);
        assert_eq!(pq[0].query_causal_depth, 1);
        assert_eq!(pq[1].query_minimal_events, 2);
        assert_eq!(pq[1].query_irrelevant_events, 1);
        assert_eq!(pq[1].query_causal_depth, 2);
        assert_eq!(pq[0].derivation_path_count, 1);

        // Same coarse solution_strategy_hash, different operator ORDER: [transfer, move] vs [move, transfer]
        let mk_seq = |first_move: bool| -> WorldEpisode {
            let f0 = mk_owner_fact(1, 10, 0, 0, Some(1), None, RevisionKind::Initial);
            let f1 = mk_owner_fact(2, 10, 1, 1, None, Some(1), RevisionKind::WorldUpdate);
            let l0 = FactRec {
                id: 3,
                predicate: "at_location".to_owned(),
                subject: 10,
                args: vec![("place".to_owned(), SemanticValue::Entity(20))],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                source_id: None,
                bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
            };
            let l1 = FactRec { id: 4, args: vec![("place".to_owned(), SemanticValue::Entity(21))], bitemporal: BitemporalSpan { supersedes_fact_id: Some(3), revision_kind: RevisionKind::WorldUpdate, ..BitemporalSpan::unbounded(RevisionKind::WorldUpdate) }, ..l0.clone() };
            let ev_tr = mk_transfer(10, if first_move { 2 } else { 1 }, 0, 1, 10, true, vec![1], vec![2]);
            let ev_mv = EventRec {
                id: 11,
                step: if first_move { 1 } else { 2 },
                relation: "move".to_owned(),
                roles: vec![
                    ("agent".to_owned(), SemanticValue::Entity(0)),
                    ("theme".to_owned(), SemanticValue::Entity(10)),
                    ("from".to_owned(), SemanticValue::Entity(20)),
                    ("to".to_owned(), SemanticValue::Entity(21)),
                ],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                visibility: VisibilitySpec::Global,
                commits_world_state: true,
                added_fact_ids: vec![4],
                closed_fact_ids: vec![3],
                unchanged_entity_ids: Vec::new(),
            };
            let events = if first_move { vec![ev_mv, ev_tr] } else { vec![ev_tr, ev_mv] };
            WorldEpisode {
                schema_version: WORLD_EPISODE_SCHEMA_VERSION,
                episode_id: 1,
                episode_group_id: 1,
                producer: "lexq".to_owned(),
                domain_id: "lexq.world.test".to_owned(),
                compound_tags: Vec::new(),
                entities: vec![
                    mk_ent(0, "person", "A"),
                    mk_ent(1, "person", "B"),
                    mk_ent(10, "object", "book"),
                    mk_ent(20, "location", "room"),
                    mk_ent(21, "location", "hall"),
                ],
                facts: vec![f0, f1.clone(), l0, l1.clone()],
                events,
                observations: Vec::new(),
                beliefs: Vec::new(),
                info_trace: Vec::new(),
                surfaces: Vec::new(),
                queries: vec![EpisodeQuery {
                    query_id: "q".to_owned(),
                    kind: QueryKind::FinalState,
                    question_en: "Where and who?".to_owned(),
                    question_tr: None,
                    expected_facts: vec![f1, l1],
                    expected_answer: None,
                    expected_best_query_id: None,
                }],
                contrasts: Vec::new(),
                descriptive_hints: DescriptiveHints::default(),
                domain_ext: None,
            }
        };
        let s_tm = mk_seq(false).minimal_reasoning_fingerprints();
        let s_mt = mk_seq(true).minimal_reasoning_fingerprints();
        assert_eq!(s_tm.solution_strategy_hash, s_mt.solution_strategy_hash);
        assert_ne!(s_tm.ordered_strategy_hash, s_mt.ordered_strategy_hash);

        // Multi-path ForkJoin vs single-path chain
        let fj_f1 = mk_owner_fact(1, 10, 0, 0, Some(1), None, RevisionKind::Initial);
        let fj_f2 = mk_owner_fact(2, 11, 1, 0, Some(1), None, RevisionKind::Initial);
        let fj_f3 = mk_owner_fact(3, 10, 1, 1, None, Some(1), RevisionKind::WorldUpdate);
        let fj = WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: 2,
            episode_group_id: 2,
            producer: "lexq".to_owned(),
            domain_id: "lexq.world.test".to_owned(),
            compound_tags: Vec::new(),
            entities: vec![mk_ent(0, "person", "A"), mk_ent(1, "person", "B"), mk_ent(10, "object", "book"), mk_ent(11, "object", "key")],
            facts: vec![fj_f1, fj_f2, fj_f3.clone()],
            events: vec![EventRec {
                id: 50,
                step: 1,
                relation: "join_transfer".to_owned(),
                roles: vec![("agent".to_owned(), SemanticValue::Entity(0)), ("marker".to_owned(), SemanticValue::Entity(11))],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                visibility: VisibilitySpec::Global,
                commits_world_state: true,
                added_fact_ids: vec![3],
                closed_fact_ids: vec![1, 2],
                unchanged_entity_ids: Vec::new(),
            }],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: Vec::new(),
            queries: vec![EpisodeQuery {
                query_id: "q0".to_owned(),
                kind: QueryKind::FinalState,
                question_en: "Who owns book?".to_owned(),
                question_tr: None,
                expected_facts: vec![fj_f3],
                expected_answer: Some("B".to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: Vec::new(),
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        };
        let fj_pq = fj.per_query_reasoning_metrics();
        assert_eq!(fj_pq[0].derivation_path_count, 2);
        assert_ne!(fj_pq[0].ordered_strategy_hash, pq[0].ordered_strategy_hash);
    }
}
