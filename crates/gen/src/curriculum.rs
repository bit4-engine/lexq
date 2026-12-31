//! DAG-first controlled-depth `WorldEpisode` generator, counterfactual-intervention & exhaustive
//! removal minimality verifier, and architecture-agnostic Parametric Curriculum API.
//!
//! Strictly MAYA-independent: emits only standard `WorldEpisode` v1 records (`schema_version = 1`)
//! and never references MAYA opcodes, registers, or VM formats.

use std::collections::{BTreeMap, BTreeSet};

use lexq_core::episode::{
    AnchorMode, BeliefRec, BitemporalSpan, ContrastKind, ContrastLink, DescriptiveHints,
    EntityNode, EpistemicStatus, EpisodeQuery, EpisodeSplitMode, EpisodeViewMask, EventRec,
    Evidentiality, FactRec, MentionKind, Modality, ObservationMode, ObservationRec, Polarity,
    QueryKind, RevisionKind, SemanticValue, SourceReliability, SpanTarget, SurfaceRealization,
    Tense, TextSpan, TimePoint, VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION, WorldEpisode,
    allows_episode_split,
};
use lexq_core::json::{JsonVal, parse_json_bytes, write_json_str};
use lexq_core::tr_morph::{tr_accusative, tr_genitive, tr_locative};
use lexq_core::types::{Lang, PackSplit};
use lexq_core::SplitMix64;
use lexq_verify::audit_world_episode;

const ACTORS_EN: &[&str] = &[
    "Ahmet", "Mehmet", "Ayse", "Zeynep", "Can", "Elif", "Emre", "Deniz", "Arda", "Defne", "Kaan",
    "Selin", "Mert", "Ece", "Burak", "Derya", "Kerem", "Nisa", "Omer", "Sena", "Tarik", "Melis",
    "Yusuf", "Irem", "Alice", "Bruno", "Clara", "David", "Elena", "Felix", "Grace", "Hector",
];
const ACTORS_TR: &[&str] = &[
    "Ahmet", "Mehmet", "Ayşe", "Zeynep", "Can", "Elif", "Emre", "Deniz", "Arda", "Defne", "Kaan",
    "Selin", "Mert", "Ece", "Burak", "Derya", "Kerem", "Nisa", "Ömer", "Sena", "Tarık", "Melis",
    "Yusuf", "İrem", "Alice", "Bruno", "Clara", "David", "Elena", "Felix", "Grace", "Hector",
];
const OBJECTS_BILINGUAL: &[(&str, &str)] = &[
    ("red book", "kırmızı kitap"),
    ("brass key", "pirinç anahtar"),
    ("glass vial", "cam şişe"),
    ("silver coin", "gümüş sikke"),
    ("sealed letter", "mühürlü mektup"),
    ("wooden compass", "ahşap pusula"),
    ("copper ring", "bakır yüzük"),
    ("folded map", "katlanmış harita"),
    ("blue notebook", "mavi defter"),
    ("steel watch", "çelik saat"),
    ("amber lens", "kehribar mercek"),
    ("clay lamp", "toprak lamba"),
    ("jade token", "yeşim jeton"),
    ("iron lantern", "demir fener"),
    ("silk pouch", "ipek kese"),
    ("oak flute", "meşe flüt"),
];
const ACTOR_TITLES: &[(&str, &str)] = &[
    ("Dr.", "Dr."),
    ("Captain", "Kaptan"),
    ("Professor", "Profesör"),
    ("Inspector", "Müfettiş"),
    ("Chief", "Şef"),
    ("Director", "Müdür"),
    ("Agent", "Ajan"),
    ("Officer", "Memur"),
];
const OBJECTS_1WORD: &[(&str, &str)] = &[
    ("key", "anahtar"),
    ("lantern", "fener"),
    ("compass", "pusula"),
    ("ring", "yüzük"),
    ("coin", "sikke"),
    ("vial", "şişe"),
    ("flute", "flüt"),
    ("notebook", "defter"),
    ("pouch", "kese"),
    ("medal", "madalya"),
    ("watch", "saat"),
    ("badge", "rozet"),
    ("lamp", "lamba"),
    ("letter", "mektup"),
    ("token", "jeton"),
    ("book", "kitap"),
];
const OBJECTS_3WORD: &[(&str, &str)] = &[
    ("old brass key", "eski bakır anahtar"),
    ("small red book", "küçük kırmızı kitap"),
    ("heavy iron lantern", "ağır demir fener"),
    ("carved wooden compass", "oyma ahşap pusula"),
    ("bright silver coin", "parlak gümüş sikke"),
    ("sealed glass vial", "mühürlü cam şişe"),
    ("blue silk pouch", "mavi ipek kese"),
    ("bright bronze medal", "parlak bronz madalya"),
    ("thin steel watch", "ince çelik saat"),
    ("worn leather satchel", "eski deri çanta"),
    ("dark amber lens", "koyu kehribar mercek"),
    ("tall clay lamp", "uzun toprak lamba"),
    ("green jade token", "yeşil yeşim taş"),
    ("round copper ring", "yuvarlak bakır yüzük"),
    ("folded wax letter", "katlı balmumu mektup"),
    ("long oak flute", "uzun meşe flüt"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TopologyKind {
    LinearChain,
    ForkJoin,
    BranchingTree,
    CycleReturn,
    NestedEpistemic,
    ConditionalGate,
}

impl TopologyKind {
    pub const ALL: [TopologyKind; 6] = [
        TopologyKind::LinearChain,
        TopologyKind::ForkJoin,
        TopologyKind::BranchingTree,
        TopologyKind::CycleReturn,
        TopologyKind::NestedEpistemic,
        TopologyKind::ConditionalGate,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            TopologyKind::LinearChain => "linear_chain",
            TopologyKind::ForkJoin => "fork_join",
            TopologyKind::BranchingTree => "branching_tree",
            TopologyKind::CycleReturn => "cycle_return",
            TopologyKind::NestedEpistemic => "nested_epistemic",
            TopologyKind::ConditionalGate => "conditional_gate",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear_chain" | "linear" | "chain" => Some(TopologyKind::LinearChain),
            "fork_join" | "forkjoin" | "diamond" => Some(TopologyKind::ForkJoin),
            "branching_tree" | "tree" => Some(TopologyKind::BranchingTree),
            "cycle_return" | "cycle" => Some(TopologyKind::CycleReturn),
            "nested_epistemic" | "epistemic" | "nested" => Some(TopologyKind::NestedEpistemic),
            "conditional_gate" | "cond_gate" | "conditional" => Some(TopologyKind::ConditionalGate),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PhenomenonTag {
    StateRelaySwap,
    NonCommittingGuard,
    AsymmetricObserver,
    NestedBelief,
    BitemporalCorrection,
    BitemporalRetraction,
    SourceClaim,
    SourceConflict,
    Coreference,
    CounterfactualSibling,
}

impl PhenomenonTag {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            PhenomenonTag::StateRelaySwap => "state_relay_swap",
            PhenomenonTag::NonCommittingGuard => "non_committing_guard",
            PhenomenonTag::AsymmetricObserver => "asymmetric_observer",
            PhenomenonTag::NestedBelief => "nested_belief",
            PhenomenonTag::BitemporalCorrection => "bitemporal_correction",
            PhenomenonTag::BitemporalRetraction => "bitemporal_retraction",
            PhenomenonTag::SourceClaim => "source_claim",
            PhenomenonTag::SourceConflict => "source_conflict",
            PhenomenonTag::Coreference => "coreference",
            PhenomenonTag::CounterfactualSibling => "counterfactual_sibling",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "state_relay_swap" | "swap" => Some(PhenomenonTag::StateRelaySwap),
            "non_committing_guard" | "guard" => Some(PhenomenonTag::NonCommittingGuard),
            "asymmetric_observer" | "observer" => Some(PhenomenonTag::AsymmetricObserver),
            "nested_belief" | "nested" => Some(PhenomenonTag::NestedBelief),
            "bitemporal_correction" | "correction" => Some(PhenomenonTag::BitemporalCorrection),
            "bitemporal_retraction" | "retraction" => Some(PhenomenonTag::BitemporalRetraction),
            "source_claim" => Some(PhenomenonTag::SourceClaim),
            "source_conflict" => Some(PhenomenonTag::SourceConflict),
            "coreference" | "coref" => Some(PhenomenonTag::Coreference),
            "counterfactual_sibling" | "counterfactual" => Some(PhenomenonTag::CounterfactualSibling),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FailureBucket {
    pub bucket_id: String,
    pub target_depth: Option<usize>,
    pub topology: Option<TopologyKind>,
    pub required_phenomena: Vec<PhenomenonTag>,
    pub fail_rate: f64,
    pub prev_fail_rate: Option<f64>,
    /// Optional explicit positive learning progress `[0, 1]` (improvement = drop in fail rate).
    pub learning_progress: Option<f64>,
    /// Optional explicit forgetting signal `[0, 1]` (regression = rise in fail rate).
    pub forgetting_rate: Option<f64>,
    pub sample_count: u64,
    pub frozen_on_orig_rate: f64,
}

#[inline]
fn sanitize_unit(x: f64) -> f64 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg(x: f64) -> f64 {
    if x.is_finite() && x > 0.0 {
        x
    } else {
        0.0
    }
}

impl FailureBucket {
    /// Strictly positive learning-progress signal `(prev_fail - curr_fail).max(0.0)`.
    /// Never conflates regression/forgetting with learning progress.
    pub fn learning_progress_signal(&self) -> f64 {
        let raw = self.learning_progress.unwrap_or_else(|| {
            self.prev_fail_rate
                .map(|p| (sanitize_unit(p) - sanitize_unit(self.fail_rate)).max(0.0))
                .unwrap_or(0.0)
        });
        sanitize_unit(raw)
    }

    /// Strictly non-negative forgetting/regression signal `(curr_fail - prev_fail).max(0.0)`.
    pub fn forgetting_signal(&self) -> f64 {
        let raw = self.forgetting_rate.unwrap_or_else(|| {
            self.prev_fail_rate
                .map(|p| (sanitize_unit(self.fail_rate) - sanitize_unit(p)).max(0.0))
                .unwrap_or(0.0)
        });
        sanitize_unit(raw)
    }

    /// Priority weight for the targeted learning arm (uses positive learning progress only).
    pub fn targeted_priority_score(&self) -> f64 {
        let fr = sanitize_unit(self.fail_rate);
        let lp = self.learning_progress_signal();
        let staleness = 1.0 / (1.0 + self.sample_count as f64).sqrt();
        (0.50 * fr + 0.35 * lp + 0.15 * staleness).max(0.01)
    }

    /// Priority weight for the anti-forgetting replay arm (boosts regressing skills directly).
    pub fn replay_priority_score(&self) -> f64 {
        let fr = sanitize_unit(self.fail_rate);
        let fg = self.forgetting_signal();
        let staleness = 1.0 / (1.0 + self.sample_count as f64).sqrt();
        (0.65 * fg + 0.20 * (1.0 - fr) + 0.15 * staleness).max(0.01)
    }

    /// Backward-compatible alias for [`Self::targeted_priority_score`].
    #[inline]
    pub fn priority_score(&self) -> f64 {
        self.targeted_priority_score()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CurriculumMixRatios {
    pub targeted_ratio: f64,
    pub exploration_ratio: f64,
    pub replay_ratio: f64,
}

impl Default for CurriculumMixRatios {
    fn default() -> Self {
        Self {
            targeted_ratio: 0.60,
            exploration_ratio: 0.20,
            replay_ratio: 0.20,
        }
    }
}

impl CurriculumMixRatios {
    pub fn normalized(self) -> (f64, f64, f64) {
        let t = sanitize_nonneg(self.targeted_ratio);
        let e = sanitize_nonneg(self.exploration_ratio);
        let r = sanitize_nonneg(self.replay_ratio);
        let sum = t + e + r;
        if sum <= 1e-12 || !sum.is_finite() {
            (0.60, 0.20, 0.20)
        } else {
            (t / sum, e / sum, r / sum)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SyntacticStyle {
    Canonical,
    Passive,
    Inverted,
    ObjectFronted,
    PronounCoref,
    ProDrop,
}

impl SyntacticStyle {
    pub const ALL: [SyntacticStyle; 6] = [
        SyntacticStyle::Canonical,
        SyntacticStyle::Passive,
        SyntacticStyle::Inverted,
        SyntacticStyle::ObjectFronted,
        SyntacticStyle::PronounCoref,
        SyntacticStyle::ProDrop,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            SyntacticStyle::Canonical => "canonical",
            SyntacticStyle::Passive => "passive",
            SyntacticStyle::Inverted => "inverted",
            SyntacticStyle::ObjectFronted => "object_fronted",
            SyntacticStyle::PronounCoref => "pronoun_coref",
            SyntacticStyle::ProDrop => "pro_drop",
        }
    }

    #[inline]
    pub const fn style_tag(self) -> &'static str {
        match self {
            SyntacticStyle::Canonical => "active",
            SyntacticStyle::Passive => "passive",
            SyntacticStyle::Inverted => "inverted",
            SyntacticStyle::ObjectFronted => "object_fronted",
            SyntacticStyle::PronounCoref => "pronoun_coref",
            SyntacticStyle::ProDrop => "pro_drop",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "canonical" | "active" => Some(SyntacticStyle::Canonical),
            "passive" | "edilgen" => Some(SyntacticStyle::Passive),
            "inverted" | "devrik" => Some(SyntacticStyle::Inverted),
            "object_fronted" | "obj_front" | "nesne_onde" => Some(SyntacticStyle::ObjectFronted),
            "pronoun_coref" | "pronoun" | "coref" | "zamir" => Some(SyntacticStyle::PronounCoref),
            "pro_drop" | "prodrop" | "ozne_dusmesi" => Some(SyntacticStyle::ProDrop),
            _ => None,
        }
    }
}

/// Orthogonal Stage 2D variance controls separating syntactic/lexical surface diversity,
/// epistemic/visibility complexity, and counterfactual twin generation.
#[derive(Debug, Clone)]
pub struct VarianceControls {
    /// Allowed syntactic templates (empty defaults to `[SyntacticStyle::Canonical]`).
    pub syntactic_styles: Vec<SyntacticStyle>,
    /// Rotate across multiple EN/TR verb lexemes instead of a single fixed verb.
    pub lexical_verb_diversity: bool,
    /// Optional probability `[0, 1]` of switching an episode's style to `PronounCoref`.
    pub pronoun_coref_rate: f64,
    /// Emit a meaning-preserving `ContrastKind::Paraphrase` sibling in an alternate style.
    pub emit_paraphrase_sibling: bool,
    /// Probability `[0, 1]` of enabling epistemic complexity on an episode group.
    pub epistemic_rate: f64,
    /// Allow private `VisibilitySpec::Agents(ids)` (`{"kind":"agents","ids":[...]}`) overlays.
    pub allow_asymmetric_visibility: bool,
    /// Allow `Evidentiality::Reported` phrasing when epistemic overlay is active.
    pub allow_reported_evidentiality: bool,
    /// Allow optional bitemporal correction overlays on non-`ConditionalGate` worlds.
    pub allow_bitemporal_overlay: bool,
    /// Allow optional source-claim overlays on non-`ConditionalGate` worlds.
    pub allow_source_claim_overlay: bool,
    /// Probability `[0, 1]` of emitting a non-meaning-preserving counterfactual twin.
    pub counterfactual_rate: f64,
    /// Counterfactual mutation kinds (empty defaults to `[ContrastKind::PolarityFlip]`).
    pub counterfactual_kinds: Vec<ContrastKind>,
    /// Emit a BoW-invariant event-order permutation sibling with a strictly different answer.
    pub emit_order_permutation_sibling: bool,
    /// Emit an equifinal sibling with the same final answer but a different intermediate trajectory.
    pub emit_equifinal_sibling: bool,
    /// Append a non-interfering active-agent tail swap (breaks `d=0` last-swap recency shortcut).
    pub anti_recency_tail_swaps: bool,
    /// Rotate `step=0` opening sentences across 6 agent-fronted & object-fronted/passive styles.
    pub opening_style_diversity: bool,
    /// Probability `[0, 1]` per entity of using titled 2-word actors and 1- or 3-word objects.
    pub multiword_entity_rate: f64,
    /// Rotate `question_en`/`question_tr` across 4-6 natural paraphrases per query kind.
    pub query_paraphrase_diversity: bool,
    /// Explicit probability `[0, 1]` of appending a non-event `bitemporal_note` distractor.
    /// `None` preserves legacy implicit exploration/overlay behavior.
    pub bitemporal_note_rate: Option<f64>,
    /// Explicit probability `[0, 1]` of appending a non-event `external_report` distractor.
    /// `None` preserves legacy implicit exploration/overlay behavior.
    pub external_report_rate: Option<f64>,
    /// Explicit probability `[0, 1]` of adding `"According to a report, ..."` / `"Bir rapora göre ..."`.
    /// `None` preserves legacy `epistemic_rate && allow_reported_evidentiality` behavior.
    pub evidential_prefix_rate: Option<f64>,
    /// Independent probability `[0, 1]` per secondary object of intentionally reusing an earlier
    /// object's head noun / substring (e.g. `"wooden compass"` + `"carved wooden compass"`).
    /// `0.0` guarantees zero substring or head-noun overlap within an episode.
    pub entity_name_overlap_rate: f64,
}

impl Default for VarianceControls {
    fn default() -> Self {
        Self {
            syntactic_styles: Vec::new(),
            lexical_verb_diversity: false,
            pronoun_coref_rate: 0.0,
            emit_paraphrase_sibling: false,
            epistemic_rate: 0.0,
            allow_asymmetric_visibility: true,
            allow_reported_evidentiality: false,
            allow_bitemporal_overlay: false,
            allow_source_claim_overlay: false,
            counterfactual_rate: 1.0,
            counterfactual_kinds: Vec::new(),
            emit_order_permutation_sibling: false,
            emit_equifinal_sibling: false,
            anti_recency_tail_swaps: false,
            opening_style_diversity: false,
            multiword_entity_rate: 0.0,
            query_paraphrase_diversity: false,
            bitemporal_note_rate: None,
            external_report_rate: None,
            evidential_prefix_rate: None,
            entity_name_overlap_rate: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RenderOpts {
    style: SyntacticStyle,
    lexical_verbs: bool,
    verb_seed: usize,
    reported: bool,
    opening_diversity: bool,
    opening_seed: usize,
    query_diversity: bool,
    query_seed: usize,
}

impl Default for RenderOpts {
    fn default() -> Self {
        Self {
            style: SyntacticStyle::Canonical,
            lexical_verbs: false,
            verb_seed: 0,
            reported: false,
            opening_diversity: false,
            opening_seed: 0,
            query_diversity: false,
            query_seed: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CurriculumSpec {
    pub seed: u64,
    pub shard_id: u32,
    pub count: usize,
    pub target_depth_min: usize,
    pub target_depth_max: usize,
    pub topologies: Vec<TopologyKind>,
    pub distractor_count: usize,
    pub mix: CurriculumMixRatios,
    pub failure_buckets: Vec<FailureBucket>,
    pub replay_buckets: Vec<FailureBucket>,
    pub include_contrasts: bool,
    pub variance: VarianceControls,
    pub view_mask: EpisodeViewMask,
    pub split_mode: EpisodeSplitMode,
    pub excluded_eval_group_ids: BTreeSet<u64>,
    pub excluded_eval_compound_sigs: BTreeSet<u64>,
}

impl Default for CurriculumSpec {
    fn default() -> Self {
        Self {
            seed: 2026,
            shard_id: 0,
            count: 64,
            target_depth_min: 2,
            target_depth_max: 8,
            topologies: Vec::new(),
            distractor_count: 0,
            mix: CurriculumMixRatios::default(),
            failure_buckets: Vec::new(),
            replay_buckets: Vec::new(),
            include_contrasts: true,
            variance: VarianceControls::default(),
            view_mask: EpisodeViewMask::FULL,
            split_mode: EpisodeSplitMode::GroupRandom,
            excluded_eval_group_ids: BTreeSet::new(),
            excluded_eval_compound_sigs: BTreeSet::new(),
        }
    }
}

fn parse_bucket_json(v: &JsonVal) -> Result<FailureBucket, String> {
    let bucket_id = v
        .get("bucket_id")
        .and_then(JsonVal::as_str)
        .unwrap_or("bucket")
        .to_owned();
    let target_depth = v
        .get("target_depth")
        .and_then(JsonVal::as_i64)
        .and_then(|n| if n > 0 { Some(n as usize) } else { None });
    let topology = match v.get("topology").and_then(JsonVal::as_str) {
        Some(s) if !s.is_empty() => {
            Some(TopologyKind::parse(s).ok_or_else(|| format!("unknown topology: {s}"))?)
        }
        _ => None,
    };
    let mut required_phenomena = Vec::new();
    if let Some(arr) = v.get("required_phenomena").and_then(JsonVal::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                let p = PhenomenonTag::parse(s)
                    .ok_or_else(|| format!("unknown phenomenon tag: {s}"))?;
                required_phenomena.push(p);
            }
        }
    }
    let fail_rate = v
        .get("fail_rate")
        .and_then(JsonVal::as_f64)
        .unwrap_or(0.5);
    let prev_fail_rate = v.get("prev_fail_rate").and_then(JsonVal::as_f64);
    let learning_progress = v.get("learning_progress").and_then(JsonVal::as_f64);
    let forgetting_rate = v.get("forgetting_rate").and_then(JsonVal::as_f64);
    let sample_count = v
        .get("sample_count")
        .and_then(JsonVal::as_i64)
        .unwrap_or(0)
        .max(0) as u64;
    let frozen_on_orig_rate = v
        .get("frozen_on_orig_rate")
        .and_then(JsonVal::as_f64)
        .unwrap_or(0.0);
    Ok(FailureBucket {
        bucket_id,
        target_depth,
        topology,
        required_phenomena,
        fail_rate,
        prev_fail_rate,
        learning_progress,
        forgetting_rate,
        sample_count,
        frozen_on_orig_rate,
    })
}

fn parse_u64_set(v: &JsonVal, key: &str) -> BTreeSet<u64> {
    let mut set = BTreeSet::new();
    if let Some(arr) = v.get(key).and_then(JsonVal::as_array) {
        for item in arr {
            match item {
                JsonVal::Int(n) if *n >= 0 => {
                    set.insert(*n as u64);
                }
                JsonVal::Str(s) => {
                    if let Ok(x) = s.parse::<u64>() {
                        set.insert(x);
                    }
                }
                _ => {}
            }
        }
    }
    set
}

impl CurriculumSpec {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let v = parse_json_bytes(bytes)?;
        let mut spec = Self::default();
        if let Some(n) = v.get("seed").and_then(JsonVal::as_i64) {
            spec.seed = n as u64;
        }
        if let Some(n) = v.get("shard_id").and_then(JsonVal::as_i64) {
            spec.shard_id = n.max(0) as u32;
        }
        if let Some(n) = v.get("count").and_then(JsonVal::as_i64) {
            spec.count = n.max(0) as usize;
        }
        if let Some(n) = v.get("target_depth_min").and_then(JsonVal::as_i64) {
            spec.target_depth_min = (n.max(1) as usize).clamp(1, 48);
        }
        if let Some(n) = v.get("target_depth_max").and_then(JsonVal::as_i64) {
            spec.target_depth_max = (n.max(1) as usize).clamp(1, 48);
        }
        if spec.target_depth_max < spec.target_depth_min {
            spec.target_depth_max = spec.target_depth_min;
        }
        if let Some(arr) = v.get("topologies").and_then(JsonVal::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let t = TopologyKind::parse(s)
                        .ok_or_else(|| format!("unknown topology: {s}"))?;
                    if !spec.topologies.contains(&t) {
                        spec.topologies.push(t);
                    }
                }
            }
        }
        if let Some(n) = v.get("distractor_count").and_then(JsonVal::as_i64) {
            spec.distractor_count = n.max(0) as usize;
        }
        if let Some(mix_v) = v.get("mix") {
            if let Some(x) = mix_v.get("targeted_ratio").and_then(JsonVal::as_f64) {
                spec.mix.targeted_ratio = x;
            }
            if let Some(x) = mix_v.get("exploration_ratio").and_then(JsonVal::as_f64) {
                spec.mix.exploration_ratio = x;
            }
            if let Some(x) = mix_v.get("replay_ratio").and_then(JsonVal::as_f64) {
                spec.mix.replay_ratio = x;
            }
        }
        if let Some(arr) = v.get("failure_buckets").and_then(JsonVal::as_array) {
            for item in arr {
                spec.failure_buckets.push(parse_bucket_json(item)?);
            }
        }
        if let Some(arr) = v.get("replay_buckets").and_then(JsonVal::as_array) {
            for item in arr {
                spec.replay_buckets.push(parse_bucket_json(item)?);
            }
        }
        if let Some(b) = v.get("include_contrasts").and_then(JsonVal::as_bool) {
            spec.include_contrasts = b;
        }
        if let Some(vv) = v.get("variance") {
            if let Some(arr) = vv.get("syntactic_styles").and_then(JsonVal::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let st = SyntacticStyle::parse(s)
                            .ok_or_else(|| format!("unknown syntactic_style: {s}"))?;
                        if !spec.variance.syntactic_styles.contains(&st) {
                            spec.variance.syntactic_styles.push(st);
                        }
                    }
                }
            }
            if let Some(b) = vv.get("lexical_verb_diversity").and_then(JsonVal::as_bool) {
                spec.variance.lexical_verb_diversity = b;
            }
            if let Some(x) = vv.get("pronoun_coref_rate").and_then(JsonVal::as_f64) {
                spec.variance.pronoun_coref_rate = sanitize_unit(x);
            }
            if let Some(b) = vv.get("emit_paraphrase_sibling").and_then(JsonVal::as_bool) {
                spec.variance.emit_paraphrase_sibling = b;
            }
            if let Some(x) = vv.get("epistemic_rate").and_then(JsonVal::as_f64) {
                spec.variance.epistemic_rate = sanitize_unit(x);
            }
            if let Some(b) = vv.get("allow_asymmetric_visibility").and_then(JsonVal::as_bool) {
                spec.variance.allow_asymmetric_visibility = b;
            }
            if let Some(b) = vv.get("allow_reported_evidentiality").and_then(JsonVal::as_bool) {
                spec.variance.allow_reported_evidentiality = b;
            }
            if let Some(b) = vv.get("allow_bitemporal_overlay").and_then(JsonVal::as_bool) {
                spec.variance.allow_bitemporal_overlay = b;
            }
            if let Some(b) = vv.get("allow_source_claim_overlay").and_then(JsonVal::as_bool) {
                spec.variance.allow_source_claim_overlay = b;
            }
            if let Some(x) = vv.get("counterfactual_rate").and_then(JsonVal::as_f64) {
                spec.variance.counterfactual_rate = sanitize_unit(x);
            }
            if let Some(arr) = vv.get("counterfactual_kinds").and_then(JsonVal::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let ck = ContrastKind::parse(s)
                            .map_err(|_| format!("unknown counterfactual_kind: {s}"))?;
                        if matches!(
                            ck,
                            ContrastKind::PolarityFlip
                                | ContrastKind::ModalityFlip
                                | ContrastKind::RoleSwap
                        ) && !spec.variance.counterfactual_kinds.contains(&ck)
                        {
                            spec.variance.counterfactual_kinds.push(ck);
                        }
                    }
                }
            }
            if let Some(b) = vv
                .get("emit_order_permutation_sibling")
                .and_then(JsonVal::as_bool)
            {
                spec.variance.emit_order_permutation_sibling = b;
            }
            if let Some(b) = vv.get("emit_equifinal_sibling").and_then(JsonVal::as_bool) {
                spec.variance.emit_equifinal_sibling = b;
            }
            if let Some(b) = vv.get("anti_recency_tail_swaps").and_then(JsonVal::as_bool) {
                spec.variance.anti_recency_tail_swaps = b;
            }
            if let Some(b) = vv.get("opening_style_diversity").and_then(JsonVal::as_bool) {
                spec.variance.opening_style_diversity = b;
            }
            if let Some(x) = vv.get("multiword_entity_rate").and_then(JsonVal::as_f64) {
                spec.variance.multiword_entity_rate = sanitize_unit(x);
            }
            if let Some(b) = vv
                .get("query_paraphrase_diversity")
                .and_then(JsonVal::as_bool)
            {
                spec.variance.query_paraphrase_diversity = b;
            }
            if let Some(x) = vv.get("bitemporal_note_rate").and_then(JsonVal::as_f64) {
                spec.variance.bitemporal_note_rate = Some(sanitize_unit(x));
            }
            if let Some(x) = vv.get("external_report_rate").and_then(JsonVal::as_f64) {
                spec.variance.external_report_rate = Some(sanitize_unit(x));
            }
            if let Some(x) = vv.get("evidential_prefix_rate").and_then(JsonVal::as_f64) {
                spec.variance.evidential_prefix_rate = Some(sanitize_unit(x));
            }
            if let Some(x) = vv.get("entity_name_overlap_rate").and_then(JsonVal::as_f64) {
                spec.variance.entity_name_overlap_rate = sanitize_unit(x);
            }
        }
        if let Some(s) = v.get("split_mode").and_then(JsonVal::as_str) {
            spec.split_mode = match s.trim().to_ascii_lowercase().as_str() {
                "group" | "group_random" => EpisodeSplitMode::GroupRandom,
                "compound_ood" | "compound" => EpisodeSplitMode::CompoundOod,
                other => return Err(format!("unknown split_mode: {other}")),
            };
        }
        if let Some(s) = v.get("view_mask").and_then(JsonVal::as_str) {
            spec.view_mask = match s.trim().to_ascii_lowercase().as_str() {
                "full" | "" => EpisodeViewMask::FULL,
                "surfaces_only" => EpisodeViewMask::SURFACES_ONLY,
                "surfaces_and_spans" | "surfaces_spans" => EpisodeViewMask::SURFACES_AND_SPANS,
                "surfaces_and_outcomes" | "surfaces_outcomes" => {
                    EpisodeViewMask::SURFACES_AND_OUTCOMES
                }
                "hide_events" => EpisodeViewMask::SURFACES_AND_STATES_HIDE_EVENTS,
                other => return Err(format!("unknown view_mask: {other}")),
            };
        }
        spec.excluded_eval_group_ids = parse_u64_set(&v, "excluded_eval_group_ids");
        spec.excluded_eval_compound_sigs = parse_u64_set(&v, "excluded_eval_compound_sigs");
        Ok(spec)
    }
}

#[derive(Debug, Clone, Default)]
pub struct CurriculumBatchReport {
    pub total_episodes: usize,
    pub targeted_episodes: usize,
    pub exploration_episodes: usize,
    pub replay_episodes: usize,
    pub replay_from_forgetting_episodes: usize,
    pub eval_rejected_attempts: usize,
    pub audit_failed: usize,
    pub unique_minimal_dep_graphs: usize,
    pub unique_solution_strategies: usize,
    pub unique_ordered_strategies: usize,
    pub avg_per_query_causal_depth: f64,
    pub max_single_bucket_share: f64,
    pub by_topology: BTreeMap<String, usize>,
    pub by_bucket: BTreeMap<String, usize>,
    pub by_bucket_targeted: BTreeMap<String, usize>,
    pub by_bucket_replay: BTreeMap<String, usize>,
    pub by_depth: BTreeMap<usize, usize>,
    pub by_syntactic_style: BTreeMap<String, usize>,
    pub counterfactual_siblings: usize,
    pub paraphrase_siblings: usize,
    pub order_permutation_siblings: usize,
    pub equifinal_siblings: usize,
    pub private_visibility_events: usize,
}

impl CurriculumBatchReport {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(640);
        out.push_str("{\"total_episodes\":");
        out.push_str(&self.total_episodes.to_string());
        out.push_str(",\"targeted_episodes\":");
        out.push_str(&self.targeted_episodes.to_string());
        out.push_str(",\"exploration_episodes\":");
        out.push_str(&self.exploration_episodes.to_string());
        out.push_str(",\"replay_episodes\":");
        out.push_str(&self.replay_episodes.to_string());
        out.push_str(",\"replay_from_forgetting_episodes\":");
        out.push_str(&self.replay_from_forgetting_episodes.to_string());
        out.push_str(",\"eval_rejected_attempts\":");
        out.push_str(&self.eval_rejected_attempts.to_string());
        out.push_str(",\"audit_failed\":");
        out.push_str(&self.audit_failed.to_string());
        out.push_str(",\"unique_minimal_dep_graphs\":");
        out.push_str(&self.unique_minimal_dep_graphs.to_string());
        out.push_str(",\"unique_solution_strategies\":");
        out.push_str(&self.unique_solution_strategies.to_string());
        out.push_str(",\"unique_ordered_strategies\":");
        out.push_str(&self.unique_ordered_strategies.to_string());
        out.push_str(&format!(
            ",\"avg_per_query_causal_depth\":{:.3},\"max_single_bucket_share\":{:.4}",
            self.avg_per_query_causal_depth, self.max_single_bucket_share
        ));
        out.push_str(",\"by_topology\":{");
        for (i, (k, v)) in self.by_topology.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            out.push(':');
            out.push_str(&v.to_string());
        }
        out.push_str("},\"by_bucket\":{");
        for (i, (k, v)) in self.by_bucket.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            out.push(':');
            out.push_str(&v.to_string());
        }
        out.push_str("},\"by_bucket_targeted\":{");
        for (i, (k, v)) in self.by_bucket_targeted.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            out.push(':');
            out.push_str(&v.to_string());
        }
        out.push_str("},\"by_bucket_replay\":{");
        for (i, (k, v)) in self.by_bucket_replay.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            out.push(':');
            out.push_str(&v.to_string());
        }
        out.push_str("},\"by_depth\":{");
        for (i, (k, v)) in self.by_depth.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, &k.to_string());
            out.push(':');
            out.push_str(&v.to_string());
        }
        out.push_str("},\"by_syntactic_style\":{");
        for (i, (k, v)) in self.by_syntactic_style.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, k);
            out.push(':');
            out.push_str(&v.to_string());
        }
        out.push_str(&format!(
            "}},\"counterfactual_siblings\":{},\"paraphrase_siblings\":{},\"order_permutation_siblings\":{},\"equifinal_siblings\":{},\"private_visibility_events\":{}}}",
            self.counterfactual_siblings,
            self.paraphrase_siblings,
            self.order_permutation_siblings,
            self.equifinal_siblings,
            self.private_visibility_events,
        ));
        out
    }
}

/// Depth, parallelism, work, and subset-cardinality minimality report for a [`DagSimPlan`].
///
/// **Important scope note:** exhaustive `2^n` minimality (`single_init_*` and
/// `universal_transform_*`) searches strictly over **subsets of the episode's existing events**,
/// NOT over arbitrary external programs.
#[derive(Debug, Clone)]
pub struct MinimalityAuditReport {
    /// Requested critical-path depth passed to the DAG-first generator.
    pub generation_depth: usize,
    /// Measured causal DAG critical-path length (`max` path hops in `minimal_slice_for_query(0)`).
    pub critical_path_depth: u32,
    /// Maximum number of concurrent minimal events sharing the same DAG depth layer.
    pub parallel_width: u32,
    /// Total number of minimal events in the backward-closure slice (`closure_steps.len()`).
    pub total_work: usize,
    pub total_steps: usize,
    pub closure_steps: Vec<usize>,
    pub intervention_necessary_steps: Vec<usize>,
    pub closure_precision: f64,
    pub closure_recall: f64,
    pub exact_intervention_match: bool,
    pub exhaustive_checked: bool,
    /// Smallest existing-event subset cardinality preserving the single concrete initial state's outcome.
    pub single_init_min_subset_size: usize,
    pub single_init_minimal_subsets_count: usize,
    pub single_init_closure_exact_minimal: bool,
    /// Smallest existing-event subset cardinality preserving ALL valid initial states' outcomes.
    pub universal_transform_min_subset_size: usize,
    pub universal_transform_minimal_subsets_count: usize,
    pub universal_transform_closure_exact_minimal: bool,
}

// -----------------------------------------------------------------------------
// DAG-First Controlled-Depth Plan & Deterministic Simulator
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum DagStep {
    Swap {
        u: u32,
        v: u32,
        asymmetric_viewers: Option<Vec<u32>>,
        nested_for: Option<(u32, u32)>,
        non_committing: Option<(Polarity, Modality)>,
    },
    JoinTransfer {
        donor: u32,
        marker_obj: u32,
    },
    CondTransition {
        gate_obj: u32,
        expected_level: u32,
        next_level: u32,
    },
    CondJoin {
        gate_a: u32,
        req_a: u32,
        gate_b: u32,
        req_b: u32,
        target_obj: u32,
        target_level: u32,
    },
    CondBlockedDistractor {
        gate_obj: u32,
        expected_level: u32,
        next_level: u32,
    },
    DistractorSwap {
        u: u32,
        v: u32,
    },
    DistractorNonCommit {
        u: u32,
        v: u32,
        pol: Polarity,
        modality: Modality,
    },
    BitemporalNote {
        obj: u32,
        wrong_val: i64,
        right_val: i64,
        is_retraction: bool,
    },
    SourceClaimNote {
        obj: u32,
        conflicting: bool,
    },
}

impl DagStep {
    #[inline]
    pub fn is_event_step(&self) -> bool {
        matches!(
            self,
            DagStep::Swap { .. }
                | DagStep::JoinTransfer { .. }
                | DagStep::CondTransition { .. }
                | DagStep::CondJoin { .. }
                | DagStep::CondBlockedDistractor { .. }
                | DagStep::DistractorSwap { .. }
                | DagStep::DistractorNonCommit { .. }
        )
    }

    #[inline]
    pub fn is_backbone_candidate(&self) -> bool {
        matches!(
            self,
            DagStep::Swap {
                non_committing: None,
                ..
            } | DagStep::JoinTransfer { .. }
                | DagStep::CondTransition { .. }
                | DagStep::CondJoin { .. }
        )
    }
}

#[derive(Debug, Clone)]
pub struct DagSimPlan {
    pub topology: TopologyKind,
    pub target_depth: usize,
    pub n_agents: usize,
    pub n_objects: usize,
    pub actor_idxs: Vec<usize>,
    /// Bilingual actor display names `(en, tr)` (supports optional multiword/titled names).
    pub actor_names: Vec<(String, String)>,
    pub obj_tuples: Vec<(usize, String, String)>,
    /// Initial owner agent index for each object index `0..n_objects`.
    pub init_owners: Vec<u32>,
    /// Primary queried object index (always `0`).
    pub primary_obj: usize,
    /// Optional secondary branch object index (for `BranchingTree`).
    pub secondary_obj: Option<usize>,
    /// Optional outside observer entity index (for `NestedEpistemic`).
    pub observer_agent: Option<u32>,
    pub extra_phenomena: Vec<PhenomenonTag>,
    pub steps: Vec<DagStep>,
}

/// Pure masked simulation of `obj` ownership from an arbitrary `init_owners` slice.
pub fn simulate_obj_owner_from_init(
    plan: &DagSimPlan,
    active: &[bool],
    init_owners: &[u32],
    target_obj: usize,
) -> u32 {
    let mut owner_of_obj: Vec<u32> = init_owners.to_vec();
    for (idx, step) in plan.steps.iter().enumerate() {
        if !active.get(idx).copied().unwrap_or(false) {
            continue;
        }
        match step {
            DagStep::Swap {
                u,
                v,
                non_committing: None,
                ..
            }
            | DagStep::DistractorSwap { u, v } => {
                for holder in &mut owner_of_obj {
                    if *holder == *u {
                        *holder = *v;
                    } else if *holder == *v {
                        *holder = *u;
                    }
                }
            }
            DagStep::JoinTransfer { donor, marker_obj } => {
                let marker_holder = owner_of_obj[*marker_obj as usize];
                if marker_holder != *donor {
                    for holder in &mut owner_of_obj {
                        if *holder == *donor {
                            *holder = marker_holder;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    owner_of_obj[target_obj]
}

/// Fast pure simulation of `obj0` ownership under an arbitrary boolean mask over `plan.steps`.
pub fn simulate_obj_owner_masked(plan: &DagSimPlan, active: &[bool], target_obj: usize) -> u32 {
    simulate_obj_owner_from_init(plan, active, &plan.init_owners, target_obj)
}

/// Pure masked simulation of `ConditionalGate` levels from an arbitrary `init_levels` slice.
pub fn simulate_cond_gate_from_init(
    plan: &DagSimPlan,
    active: &[bool],
    init_levels: &[u32],
    target_obj: usize,
) -> u32 {
    let mut levels = init_levels.to_vec();
    for (idx, step) in plan.steps.iter().enumerate() {
        if !active.get(idx).copied().unwrap_or(false) {
            continue;
        }
        match step {
            DagStep::CondTransition {
                gate_obj,
                expected_level,
                next_level,
            }
            | DagStep::CondBlockedDistractor {
                gate_obj,
                expected_level,
                next_level,
            } => {
                let gi = *gate_obj as usize;
                if gi < levels.len() && levels[gi] == *expected_level {
                    levels[gi] = *next_level;
                }
            }
            DagStep::CondJoin {
                gate_a,
                req_a,
                gate_b,
                req_b,
                target_obj: tgt,
                target_level,
            } => {
                let ga = *gate_a as usize;
                let gb = *gate_b as usize;
                let ti = *tgt as usize;
                if ga < levels.len()
                    && gb < levels.len()
                    && ti < levels.len()
                    && levels[ga] == *req_a
                    && levels[gb] == *req_b
                {
                    levels[ti] = *target_level;
                }
            }
            _ => {}
        }
    }
    levels.get(target_obj).copied().unwrap_or(0)
}

fn simulate_primary_outcome_from_init(plan: &DagSimPlan, active: &[bool], init_state: &[u32]) -> u32 {
    if plan.topology == TopologyKind::ConditionalGate {
        simulate_cond_gate_from_init(plan, active, init_state, plan.primary_obj)
    } else {
        simulate_obj_owner_from_init(plan, active, init_state, plan.primary_obj)
    }
}

fn valid_init_states(plan: &DagSimPlan) -> Vec<Vec<u32>> {
    if plan.topology == TopologyKind::ConditionalGate {
        let mut out = Vec::with_capacity(4);
        let base = vec![0u32; plan.n_objects];
        out.push(base.clone());
        if plan.n_objects >= 3 {
            let mut s1 = base.clone();
            s1[1] = 1;
            let mut s2 = base.clone();
            s2[2] = 1;
            let mut s3 = base;
            s3[1] = 1;
            s3[2] = 1;
            out.push(s1);
            out.push(s2);
            out.push(s3);
        }
        return out;
    }

    let mut out = vec![plan.init_owners.clone()];
    if matches!(plan.topology, TopologyKind::ForkJoin | TopologyKind::BranchingTree) && plan.n_agents >= 6 {
        // Vary (obj0_holder in 0..3, obj1_holder in 3..6) while keeping all other agents bijectively assigned
        for a0 in 0u32..3 {
            for a1 in 3u32..6 {
                if a0 == plan.init_owners[0] && a1 == plan.init_owners[1] {
                    continue;
                }
                let mut owners = plan.init_owners.clone();
                let mut pool_a: Vec<u32> = (0u32..3).filter(|&x| x != a0).collect();
                let mut pool_b: Vec<u32> = (3u32..6).filter(|&x| x != a1).collect();
                owners[0] = a0;
                owners[1] = a1;
                // Objects 2, 3 originally live in 0..3 / 3..6 respectively
                if owners.len() > 2 && let Some(v) = pool_a.pop() {
                    owners[2] = v;
                }
                if owners.len() > 3 && let Some(v) = pool_b.pop() {
                    owners[3] = v;
                }
                if owners.len() > 4 && let Some(v) = pool_a.pop() {
                    owners[4] = v;
                }
                if owners.len() > 5 && let Some(v) = pool_b.pop() {
                    owners[5] = v;
                }
                out.push(owners);
            }
        }
    } else {
        // Rotate active agents' starting possessions (excluding idle distractor agents at the tail)
        let active_n = match plan.topology {
            TopologyKind::NestedEpistemic => 4,
            _ => 4,
        }
        .min(plan.n_agents);
        for shift in 1..active_n {
            let mut owners = plan.init_owners.clone();
            for o in owners.iter_mut().take(active_n) {
                *o = (*o + shift as u32) % (active_n as u32);
            }
            out.push(owners);
        }
    }
    out
}

fn synthetic_fact(
    id: u32,
    predicate: &str,
    subject: u32,
    args: Vec<(String, SemanticValue)>,
    bitemporal: BitemporalSpan,
) -> FactRec {
    FactRec {
        id,
        predicate: predicate.to_owned(),
        subject,
        args,
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        tense: Tense::Past,
        evidentiality: Evidentiality::Direct,
        epistemic: EpistemicStatus::SyntheticWorldTruth,
        source_reliability: SourceReliability::SyntheticOracle,
        source_id: None,
        bitemporal,
    }
}

fn non_zero_group_id(seed: u64, shard_id: u32, slot: u64) -> u64 {
    let mut rng = SplitMix64::from_coords(seed, shard_id, slot, 0xDA9F_1571);
    let id = rng.next_u64();
    if id == 0 { 1 } else { id }
}

fn pick_distinct_indices(len: usize, k: usize, rng: &mut SplitMix64) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..len).collect();
    let take = k.min(len);
    for i in 0..take {
        let j = i + rng.gen_range_usize(len - i);
        pool.swap(i, j);
    }
    pool.truncate(take);
    pool
}

fn pick_object_bilingual(rng: &mut SplitMix64, used: &mut BTreeSet<usize>) -> (usize, String, String) {
    let idx = if used.len() < OBJECTS_BILINGUAL.len() {
        let mut pick = rng.gen_range_usize(OBJECTS_BILINGUAL.len());
        while used.contains(&pick) {
            pick = (pick + 1) % OBJECTS_BILINGUAL.len();
        }
        used.insert(pick);
        pick
    } else {
        rng.gen_range_usize(OBJECTS_BILINGUAL.len())
    };
    let (en, tr) = OBJECTS_BILINGUAL[idx];
    (idx, en.to_owned(), tr.to_owned())
}

fn find_word_span_in_sentence(
    sent: &str,
    base_offset: usize,
    needle: &str,
    target: SpanTarget,
    mention_kind: MentionKind,
) -> Option<TextSpan> {
    if needle.is_empty() {
        return None;
    }
    let mut search_from = 0usize;
    while let Some(rel) = sent[search_from..].find(needle) {
        let start = search_from + rel;
        let end = start + needle.len();
        if sent.is_char_boundary(start) && sent.is_char_boundary(end) {
            let prev_alpha = sent[..start]
                .chars()
                .next_back()
                .is_some_and(char::is_alphabetic);
            let next_alpha = sent[end..].chars().next().is_some_and(char::is_alphabetic);
            if !prev_alpha && !next_alpha {
                return Some(TextSpan {
                    byte_start: base_offset + start,
                    byte_end: base_offset + end,
                    target,
                    mention_kind,
                });
            }
        }
        let step = sent[start..].chars().next().map(char::len_utf8).unwrap_or(1);
        search_from = start + step;
    }
    None
}

fn objects_overlap(a: &str, b: &str) -> bool {
    let al = a.to_lowercase();
    let bl = b.to_lowercase();
    if al == bl || al.contains(&bl) || bl.contains(&al) {
        return true;
    }
    let ah = al.split_whitespace().last().unwrap_or("");
    let bh = bl.split_whitespace().last().unwrap_or("");
    !ah.is_empty() && ah == bh
}

fn push_entity_mentions_in_sentence(
    sent: &str,
    base_offset: usize,
    spans: &mut Vec<TextSpan>,
    mentions: &[(String, u32, MentionKind)],
) {
    let mut seen: BTreeSet<(usize, usize, u32)> = BTreeSet::new();
    for (needle, eid, mk) in mentions {
        if let Some(sp) =
            find_word_span_in_sentence(sent, base_offset, needle, SpanTarget::Entity(*eid), *mk)
            && seen.insert((sp.byte_start, sp.byte_end, *eid))
        {
            let overlaps_same_ent = spans.iter().any(|ex| {
                matches!(ex.target, SpanTarget::Entity(x) if x == *eid)
                    && ex.byte_start < sp.byte_end
                    && sp.byte_start < ex.byte_end
                    && ex.byte_start >= base_offset
            });
            if !overlaps_same_ent {
                spans.push(sp);
            }
        }
    }
}

fn push_init_sent_with_fact_span(
    sents: &mut Vec<String>,
    byte_offset: &mut usize,
    spans: &mut Vec<TextSpan>,
    sent: String,
    fact_id: u32,
) {
    if !sents.is_empty() {
        *byte_offset += 1;
    }
    let base = *byte_offset;
    let slen = sent.len();
    *byte_offset += slen;
    spans.push(TextSpan {
        byte_start: base,
        byte_end: base + slen,
        target: SpanTarget::Fact(fact_id),
        mention_kind: MentionKind::Verbatim,
    });
    sents.push(sent);
}

fn push_init_sent_with_spans(
    sents: &mut Vec<String>,
    byte_offset: &mut usize,
    spans: &mut Vec<TextSpan>,
    sent: String,
    fact_id: u32,
    mentions: &[(String, u32, MentionKind)],
) {
    let base = if sents.is_empty() { 0 } else { *byte_offset + 1 };
    push_init_sent_with_fact_span(sents, byte_offset, spans, sent, fact_id);
    if let Some(s_ref) = sents.last() {
        push_entity_mentions_in_sentence(s_ref, base, spans, mentions);
    }
}

fn push_note_sent_with_spans(
    sents: &mut Vec<String>,
    byte_offset: &mut usize,
    spans: &mut Vec<TextSpan>,
    sent: String,
    fact_id: u32,
    source_evidence: bool,
    mentions: &[(String, u32, MentionKind)],
) {
    if !sents.is_empty() {
        *byte_offset += 1;
    }
    let base = *byte_offset;
    let slen = sent.len();
    *byte_offset += slen;
    spans.push(TextSpan {
        byte_start: base,
        byte_end: base + slen,
        target: SpanTarget::Fact(fact_id),
        mention_kind: MentionKind::Verbatim,
    });
    if source_evidence {
        spans.push(TextSpan {
            byte_start: base,
            byte_end: base + slen,
            target: SpanTarget::SourceEvidence(fact_id),
            mention_kind: MentionKind::Verbatim,
        });
    }
    push_entity_mentions_in_sentence(&sent, base, spans, mentions);
    sents.push(sent);
}

fn push_event_sent_with_entity_spans(
    sents: &mut Vec<String>,
    byte_offset: &mut usize,
    spans: &mut Vec<TextSpan>,
    sent: String,
    event_id: u32,
    pronouns: &[(&str, SpanTarget)],
    mentions: &[(String, u32, MentionKind)],
) {
    let base = if sents.is_empty() { 0 } else { *byte_offset + 1 };
    push_sent_with_spans(sents, byte_offset, spans, sent, Some(event_id), pronouns);
    if let Some(s_ref) = sents.last() {
        push_entity_mentions_in_sentence(s_ref, base, spans, mentions);
    }
}

fn format_reported_prefix(step_num: i64, en_body: &str, tr_body: &str, opts: RenderOpts) -> (String, String) {
    if !opts.reported {
        return (
            format!("At step {step_num}, {en_body}"),
            format!("{step_num}. adımda {tr_body}"),
        );
    }
    let pick = if opts.lexical_verbs {
        opts.verb_seed % 4
    } else {
        0
    };
    match pick {
        0 => (
            format!("According to a report, at step {step_num}, {en_body}"),
            format!("Bir rapora göre {step_num}. adımda {tr_body}"),
        ),
        1 => (
            format!("As a log states, at step {step_num}, {en_body}"),
            format!("Bir kayda göre {step_num}. adımda {tr_body}"),
        ),
        2 => (
            format!("Reportedly, at step {step_num}, {en_body}"),
            format!("Aktarıldığına göre {step_num}. adımda {tr_body}"),
        ),
        _ => (
            format!("Per an external memo, at step {step_num}, {en_body}"),
            format!("Bir dış nota göre {step_num}. adımda {tr_body}"),
        ),
    }
}

fn render_owner_opening_sentence(
    ae: &str,
    at: &str,
    oe: &str,
    ot: &str,
    obj_idx: usize,
    opts: RenderOpts,
) -> (String, String) {
    let pick = if opts.opening_diversity {
        opts.opening_seed.wrapping_add(obj_idx) % 6
    } else {
        0
    };
    let ot_acc = tr_accusative(ot, false);
    let at_gen = tr_genitive(at, true);
    let at_loc = tr_locative(at, true);
    match pick {
        0 => (
            format!("Initially, {ae} held the {oe}."),
            format!("Başlangıçta {at} {ot_acc} tutuyordu."),
        ),
        1 => (
            format!("The {oe} was initially held by {ae}."),
            format!("Başlangıçta {ot} {at_gen} elindeydi."),
        ),
        2 => (
            format!("At the start, {ae} carried the {oe}."),
            format!("Açılışta {at} {ot_acc} taşıyordu."),
        ),
        3 => (
            format!("Starting out, the {oe} belonged to {ae}."),
            format!("İlk durumda {ot} {at_gen} sorumluluğundaydı."),
        ),
        4 => (
            format!("Before the first step, {ae} had the {oe}."),
            format!("İlk adımdan önce {at} {ot_acc} yanında bulunduruyordu."),
        ),
        _ => (
            format!("At step 0, the {oe} was carried by {ae}."),
            format!("0. adımda {ot} {at_loc} bulunuyordu."),
        ),
    }
}

fn render_gate_opening_sentence(
    oe: &str,
    ot: &str,
    obj_idx: usize,
    opts: RenderOpts,
) -> (String, String) {
    let pick = if opts.opening_diversity {
        opts.opening_seed.wrapping_add(obj_idx) % 6
    } else {
        0
    };
    match pick {
        0 => (
            format!("Initially, the {oe} is at level 0."),
            format!("Başlangıçta {ot} seviye 0 durumundadır."),
        ),
        1 => (
            format!("Level 0 is the starting state of the {oe}."),
            format!("Açılışta seviye 0 konumunda {ot} yer alır."),
        ),
        2 => (
            format!("At the start, the {oe} begins at level 0."),
            format!("İlk durumda {ot} seviye 0 noktasından başlar."),
        ),
        3 => (
            format!("Starting out, the {oe} stands at level 0."),
            format!("Başlangıçta {ot} için seviye 0 geçerlidir."),
        ),
        4 => (
            format!("Before the first step, the {oe} sits at level 0."),
            format!("İlk adımdan önce {ot} seviye 0 değerindedir."),
        ),
        _ => (
            format!("At step 0, the {oe} is set to level 0."),
            format!("0. adımda {ot} seviye 0 olarak ayarlanmıştır."),
        ),
    }
}

fn render_final_owner_query(
    obj_en: &str,
    obj_tr: &str,
    slot_offset: usize,
    opts: RenderOpts,
) -> (String, String) {
    let pick = if opts.query_diversity {
        opts.query_seed.wrapping_add(slot_offset) % 6
    } else {
        0
    };
    match pick {
        0 => (
            format!("Who holds the {obj_en} at the end?"),
            format!("Senaryo sonunda {obj_tr} kimdedir?"),
        ),
        1 => (
            format!("At the end, who has the {obj_en}?"),
            format!("En sonunda {obj_tr} kimin elindedir?"),
        ),
        2 => (
            format!("Which person ends up holding the {obj_en}?"),
            format!("Sonuçta {obj_tr} hangi kişide kalır?"),
        ),
        3 => (
            format!("Who is carrying the {obj_en} after the final step?"),
            format!("Son adımdan sonra {obj_tr} kimde bulunur?"),
        ),
        4 => (
            format!("After all steps, who possesses the {obj_en}?"),
            format!("Tüm adımlardan sonra {obj_tr} kime aittir?"),
        ),
        _ => (
            format!("To whom does the {obj_en} belong at the end?"),
            format!("Süreç bittiğinde {obj_tr} kimin üzerindedir?"),
        ),
    }
}

fn render_final_gate_query(obj_en: &str, obj_tr: &str, opts: RenderOpts) -> (String, String) {
    let pick = if opts.query_diversity {
        opts.query_seed % 5
    } else {
        0
    };
    match pick {
        0 => (
            format!("What is the final level of the {obj_en}?"),
            format!("Senaryo sonunda {obj_tr} hangi seviyededir?"),
        ),
        1 => (
            format!("Which level does the {obj_en} reach at the end?"),
            format!("En sonunda {obj_tr} kaçıncı seviyeye ulaşır?"),
        ),
        2 => (
            format!("After all steps, what level is the {obj_en} at?"),
            format!("Tüm adımlardan sonra {obj_tr} seviyesi nedir?"),
        ),
        3 => (
            format!("At the end, what is the status level of the {obj_en}?"),
            format!("Son adımda {obj_tr} hangi düzeydedir?"),
        ),
        _ => (
            format!("What level does the {obj_en} finish on?"),
            format!("Süreç bittiğinde {obj_tr} hangi seviyede kalır?"),
        ),
    }
}

fn render_agent_belief_query(
    obs_en: &str,
    obs_tr: &str,
    obj_en: &str,
    obj_tr: &str,
    opts: RenderOpts,
) -> (String, String) {
    let pick = if opts.query_diversity {
        opts.query_seed % 5
    } else {
        0
    };
    let obj_tr_gen = tr_genitive(obj_tr, false);
    let obs_tr_gen = tr_genitive(obs_tr, true);
    match pick {
        0 => (
            format!("Who does {obs_en} believe holds the {obj_en}?"),
            format!("{obs_tr} {obj_tr_gen} kimde olduğuna inanıyor?"),
        ),
        1 => (
            format!("According to {obs_en}'s belief, who has the {obj_en}?"),
            format!("{obs_tr_gen} görüşüne göre {obj_tr} kimin elindedir?"),
        ),
        2 => (
            format!("In {obs_en}'s view, who is holding the {obj_en}?"),
            format!("{obs_tr} açısından {obj_tr} şu an kimdedir?"),
        ),
        3 => (
            format!("Who does {obs_en} think ends up with the {obj_en}?"),
            format!("{obs_tr} {obj_tr_gen} kimde olduğunu sanıyor?"),
        ),
        _ => (
            format!("Which person does {obs_en} assume carries the {obj_en}?"),
            format!("{obs_tr_gen} tahminine göre {obj_tr} hangi kişidedir?"),
        ),
    }
}

fn push_sent_with_spans(
    sents: &mut Vec<String>,
    byte_offset: &mut usize,
    spans: &mut Vec<TextSpan>,
    sent: String,
    event_id: Option<u32>,
    pronouns: &[(&str, SpanTarget)],
) {
    if !sents.is_empty() {
        *byte_offset += 1;
    }
    let base = *byte_offset;
    let slen = sent.len();
    *byte_offset += slen;
    if let Some(eid) = event_id {
        spans.push(TextSpan {
            byte_start: base,
            byte_end: base + slen,
            target: SpanTarget::Event(eid),
            mention_kind: MentionKind::Verbatim,
        });
    }
    for (needle, target) in pronouns {
        if let Some(sp) =
            find_word_span_in_sentence(&sent, base, needle, target.clone(), MentionKind::Pronoun)
        {
            spans.push(sp);
        }
    }
    sents.push(sent);
}

/// Builds a `Vec<DagStep>` of exact length `depth` tracking `obj` on agent slice `[agent_lo..agent_hi)`.
/// Guarantees every single swap in the chain is strictly leave-one-out necessary!
fn build_verified_swap_chain(
    depth: usize,
    init_carrier: u32,
    agent_lo: u32,
    agent_hi: u32,
    revisit_mid: bool,
    rng: &mut SplitMix64,
) -> (Vec<(u32, u32)>, u32) {
    let pool_len = (agent_hi - agent_lo) as usize;
    let mut swaps: Vec<(u32, u32)> = Vec::with_capacity(depth);
    let mut carrier = init_carrier;
    let mut prev_partner: Option<u32> = None;

    for i in 0..depth {
        let partner = if revisit_mid && depth >= 3 && i == depth / 2 && carrier != init_carrier {
            init_carrier
        } else {
            // Avoid immediately undoing the previous swap (u, v) -> (v, u)
            let mut candidates: Vec<u32> = (agent_lo..agent_hi)
                .filter(|&a| a != carrier && Some(a) != prev_partner)
                .collect();
            if candidates.is_empty() {
                candidates = (agent_lo..agent_hi).filter(|&a| a != carrier).collect();
            }
            candidates[rng.gen_range_usize(candidates.len())]
        };
        swaps.push((carrier, partner));
        prev_partner = Some(carrier);
        carrier = partner;
    }

    // Verify every single step `i` is strictly necessary via leave-one-out simulation.
    // Because each swap pairs the current carrier with a new agent, skipping step `i` strands
    // `obj` at `swaps[i].0` unless a later step happens to revisit `swaps[i].0` and redirect it.
    let sim_chain = |seq: &[(u32, u32)], skip: Option<usize>| -> u32 {
        let mut cur = init_carrier;
        for (idx, &(u, v)) in seq.iter().enumerate() {
            if skip == Some(idx) {
                continue;
            }
            if cur == u {
                cur = v;
            } else if cur == v {
                cur = u;
            }
        }
        cur
    };

    if pool_len >= 3 {
        for _attempt in 0..24 {
            let full = sim_chain(&swaps, None);
            let mut bad_idx = None;
            for i in 0..swaps.len() {
                if sim_chain(&swaps, Some(i)) == full {
                    bad_idx = Some(i);
                    break;
                }
            }
            let Some(bi) = bad_idx else {
                break;
            };
            // Re-roll partner at `bi` (or the final step if `bi` is trapped) and re-track suffix
            let target_i = bi;
            let cur_at_t = if target_i == 0 {
                init_carrier
            } else {
                sim_chain(&swaps[..target_i], None)
            };
            let avoid = swaps[target_i].1;
            let alts: Vec<u32> = (agent_lo..agent_hi)
                .filter(|&a| a != cur_at_t && a != avoid)
                .collect();
            let mut c = alts[rng.gen_range_usize(alts.len())];
            swaps[target_i] = (cur_at_t, c);
            let mut prev = cur_at_t;
            for step in &mut swaps[(target_i + 1)..] {
                let mut opts: Vec<u32> = (agent_lo..agent_hi)
                    .filter(|&a| a != c && a != prev)
                    .collect();
                if opts.is_empty() {
                    opts = (agent_lo..agent_hi).filter(|&a| a != c).collect();
                }
                let np = opts[rng.gen_range_usize(opts.len())];
                *step = (c, np);
                prev = c;
                c = np;
            }
        }
    }

    let final_carrier = sim_chain(&swaps, None);
    // Randomly orient every (u, v) pair because SWAP is symmetric: eliminates the
    // order-blind degree shortcut `argmax(count(agent_b) - count(agent_a))`.
    for pair in &mut swaps {
        if rng.gen_bool() {
            *pair = (pair.1, pair.0);
        }
    }
    debug_assert_eq!(sim_chain(&swaps, None), final_carrier);
    (swaps, final_carrier)
}

/// Builds a DAG-first plan whose primary query `q_primary` targets exact causal depth `depth`.
pub fn build_dag_sim_plan(
    topology: TopologyKind,
    target_depth: usize,
    distractor_count: usize,
    extra_phenomena: &[PhenomenonTag],
    rng: &mut SplitMix64,
) -> DagSimPlan {
    let d = target_depth.clamp(1, 48);
    let eff_topo = if d == 1 && matches!(topology, TopologyKind::ForkJoin | TopologyKind::BranchingTree) {
        TopologyKind::LinearChain
    } else {
        topology
    };

    if eff_topo == TopologyKind::ConditionalGate {
        let n_agents = 1usize;
        let has_decoy = distractor_count > 0
            || extra_phenomena.contains(&PhenomenonTag::NonCommittingGuard);
        let n_objects = if d == 1 {
            if has_decoy { 2 } else { 1 }
        } else if has_decoy {
            4
        } else {
            3
        };
        let actor_idxs = pick_distinct_indices(ACTORS_EN.len(), n_agents, rng);
        let mut used_objs = BTreeSet::new();
        let obj_tuples: Vec<(usize, String, String)> = (0..n_objects)
            .map(|_| pick_object_bilingual(rng, &mut used_objs))
            .collect();
        let init_owners = vec![0u32; n_objects];

        let mut backbone_steps: Vec<DagStep> = Vec::new();
        let mut join_tail: Option<DagStep> = None;
        if d == 1 {
            backbone_steps.push(DagStep::CondTransition {
                gate_obj: 0,
                expected_level: 0,
                next_level: 1 + rng.gen_range_usize(3) as u32,
            });
        } else {
            let d_a = d - 1;
            let d_b = ((d - 1) / 2).max(1);
            let mut ia = 0usize;
            let mut ib = 0usize;
            while ia < d_a || ib < d_b {
                let take_a = if ia >= d_a {
                    false
                } else if ib >= d_b {
                    true
                } else {
                    rng.gen_bool()
                };
                if take_a {
                    backbone_steps.push(DagStep::CondTransition {
                        gate_obj: 1,
                        expected_level: ia as u32,
                        next_level: (ia + 1) as u32,
                    });
                    ia += 1;
                } else {
                    backbone_steps.push(DagStep::CondTransition {
                        gate_obj: 2,
                        expected_level: ib as u32,
                        next_level: (ib + 1) as u32,
                    });
                    ib += 1;
                }
            }
            join_tail = Some(DagStep::CondJoin {
                gate_a: 1,
                req_a: d_a as u32,
                gate_b: 2,
                req_b: d_b as u32,
                target_obj: 0,
                target_level: 1 + rng.gen_range_usize(3) as u32,
            });
        }

        let mut extras: Vec<DagStep> = Vec::new();
        if has_decoy {
            let decoy_obj = (n_objects - 1) as u32;
            let nd = distractor_count.max(if distractor_count > 0 { distractor_count } else { 1 });
            for di in 0..nd {
                let exp = 1 + (di as u32 % (d.max(2) as u32));
                extras.push(DagStep::CondBlockedDistractor {
                    gate_obj: decoy_obj,
                    expected_level: exp,
                    next_level: exp + 1,
                });
            }
        }
        let mut steps = Vec::with_capacity(backbone_steps.len() + extras.len() + 1);
        let mut bi = 0usize;
        let mut ei = 0usize;
        while bi < backbone_steps.len() || ei < extras.len() {
            let pick_extra = if ei >= extras.len() {
                false
            } else if bi >= backbone_steps.len() {
                true
            } else {
                rng.gen_range_usize(backbone_steps.len() + extras.len()) < extras.len()
            };
            if pick_extra {
                steps.push(extras[ei].clone());
                ei += 1;
            } else {
                steps.push(backbone_steps[bi].clone());
                bi += 1;
            }
        }
        if let Some(jt) = join_tail {
            steps.push(jt);
        }
        let actor_names: Vec<(String, String)> = actor_idxs
            .iter()
            .map(|&ai| (ACTORS_EN[ai].to_owned(), ACTORS_TR[ai].to_owned()))
            .collect();
        return DagSimPlan {
            topology: TopologyKind::ConditionalGate,
            target_depth: d,
            n_agents,
            n_objects,
            actor_idxs,
            actor_names,
            obj_tuples,
            init_owners,
            primary_obj: 0,
            secondary_obj: None,
            observer_agent: None,
            extra_phenomena: extra_phenomena.to_vec(),
            steps,
        };
    }

    let (active_agents, secondary_obj, observer_agent): (usize, Option<usize>, Option<u32>) =
        match eff_topo {
            TopologyKind::LinearChain => (4, None, None),
            TopologyKind::ForkJoin => (6, Some(1), None),
            TopologyKind::BranchingTree => (6, Some(1), None),
            TopologyKind::CycleReturn => (4, None, None),
            TopologyKind::NestedEpistemic => (5, None, Some(4)),
            TopologyKind::ConditionalGate => unreachable!(),
        };
    let idle_agents = if distractor_count > 0
        || extra_phenomena.contains(&PhenomenonTag::NonCommittingGuard)
    {
        2
    } else {
        0
    };
    let n_agents = active_agents + idle_agents;
    let n_objects = n_agents;

    let actor_idxs = pick_distinct_indices(ACTORS_EN.len(), n_agents, rng);
    let mut used_objs = BTreeSet::new();
    let obj_tuples: Vec<(usize, String, String)> = (0..n_objects)
        .map(|_| pick_object_bilingual(rng, &mut used_objs))
        .collect();
    let init_owners: Vec<u32> = (0..n_agents as u32).collect();

    let mut backbone_steps: Vec<DagStep> = Vec::new();

    match eff_topo {
        TopologyKind::LinearChain => {
            let (swaps, _) = build_verified_swap_chain(d, 0, 0, active_agents as u32, false, rng);
            for (u, v) in swaps {
                backbone_steps.push(DagStep::Swap {
                    u,
                    v,
                    asymmetric_viewers: None,
                    nested_for: None,
                    non_committing: None,
                });
            }
        }
        TopologyKind::CycleReturn => {
            let (swaps, _) = build_verified_swap_chain(d, 0, 0, active_agents as u32, true, rng);
            for (u, v) in swaps {
                backbone_steps.push(DagStep::Swap {
                    u,
                    v,
                    asymmetric_viewers: None,
                    nested_for: None,
                    non_committing: None,
                });
            }
        }
        TopologyKind::NestedEpistemic => {
            let obs = observer_agent.unwrap();
            let (swaps, _) = build_verified_swap_chain(d, 0, 0, obs, false, rng);
            let last_idx = swaps.len().saturating_sub(1);
            for (i, (u, v)) in swaps.into_iter().enumerate() {
                if i == last_idx {
                    backbone_steps.push(DagStep::Swap {
                        u,
                        v,
                        asymmetric_viewers: Some(vec![u, v]),
                        nested_for: Some((u, obs)),
                        non_committing: None,
                    });
                } else {
                    backbone_steps.push(DagStep::Swap {
                        u,
                        v,
                        asymmetric_viewers: None,
                        nested_for: None,
                        non_committing: None,
                    });
                }
            }
        }
        TopologyKind::ConditionalGate => unreachable!(),
        TopologyKind::ForkJoin | TopologyKind::BranchingTree => {
            let d1 = d - 1;
            let d2 = match eff_topo {
                TopologyKind::ForkJoin => ((d - 1) / 2).max(1),
                TopologyKind::BranchingTree => ((d - 1) / 3).max(1),
                _ => 1,
            };
            // Note: init_owners[0] = 0 (Branch 1: agents 0..3), init_owners[1] = 1?
            // We put obj1 on agent 3 so Branch 2 runs cleanly on disjoint agents 3..6!
            let (swaps1, h0) = build_verified_swap_chain(d1, 0, 0, 3, false, rng);
            let (swaps2, _h1) = build_verified_swap_chain(d2, 3, 3, 6, false, rng);
            // Interleave Branch 1 and Branch 2 preserving internal order of both branches
            let mut i1 = 0usize;
            let mut i2 = 0usize;
            while i1 < swaps1.len() || i2 < swaps2.len() {
                let take_b1 = if i1 >= swaps1.len() {
                    false
                } else if i2 >= swaps2.len() {
                    true
                } else {
                    rng.gen_bool()
                };
                let (u, v) = if take_b1 {
                    let s = swaps1[i1];
                    i1 += 1;
                    s
                } else {
                    let s = swaps2[i2];
                    i2 += 1;
                    s
                };
                backbone_steps.push(DagStep::Swap {
                    u,
                    v,
                    asymmetric_viewers: None,
                    nested_for: None,
                    non_committing: None,
                });
            }
            backbone_steps.push(DagStep::JoinTransfer {
                donor: h0,
                marker_obj: 1,
            });
        }
    }

    // Reassign init_owners[1] = 3 when ForkJoin/BranchingTree so branches start completely disjoint
    let mut final_init_owners = init_owners;
    if matches!(eff_topo, TopologyKind::ForkJoin | TopologyKind::BranchingTree) {
        final_init_owners.swap(1, 3);
    }

    // Collect distractors & secondary phenomenon notes (kept disjoint from active objects)
    let mut extras: Vec<DagStep> = Vec::new();
    if idle_agents >= 2 {
        let d_u = active_agents as u32;
        let d_v = d_u + 1;
        for di in 0..distractor_count {
            let (u, v) = if rng.gen_bool() {
                (d_v, d_u)
            } else {
                (d_u, d_v)
            };
            if di % 2 == 1 {
                let (pol, modality) = match rng.gen_range_usize(3) {
                    0 => (Polarity::Negative, Modality::Actual),
                    1 => (Polarity::Positive, Modality::Planned),
                    _ => (Polarity::Positive, Modality::Hypothetical),
                };
                extras.push(DagStep::DistractorNonCommit {
                    u,
                    v,
                    pol,
                    modality,
                });
            } else {
                extras.push(DagStep::DistractorSwap { u, v });
            }
        }
        if extra_phenomena.contains(&PhenomenonTag::NonCommittingGuard) && distractor_count == 0 {
            extras.push(DagStep::DistractorNonCommit {
                u: d_u,
                v: d_v,
                pol: Polarity::Negative,
                modality: Modality::Actual,
            });
        }
    }
    if extra_phenomena.contains(&PhenomenonTag::BitemporalCorrection) {
        let wrong = 10 + rng.gen_range_usize(20) as i64;
        extras.push(DagStep::BitemporalNote {
            obj: 0,
            wrong_val: wrong,
            right_val: wrong + 1 + rng.gen_range_usize(10) as i64,
            is_retraction: false,
        });
    }
    if extra_phenomena.contains(&PhenomenonTag::BitemporalRetraction) {
        extras.push(DagStep::BitemporalNote {
            obj: 0,
            wrong_val: 0,
            right_val: 0,
            is_retraction: true,
        });
    }
    if extra_phenomena.contains(&PhenomenonTag::SourceConflict) {
        extras.push(DagStep::SourceClaimNote {
            obj: 0,
            conflicting: true,
        });
    } else if extra_phenomena.contains(&PhenomenonTag::SourceClaim) {
        extras.push(DagStep::SourceClaimNote {
            obj: 0,
            conflicting: false,
        });
    }

    // Interleave distractors across backbone steps (always keep JoinTransfer last for ForkJoin/Tree)
    let mut steps = Vec::with_capacity(backbone_steps.len() + extras.len());
    let join_tail = if matches!(eff_topo, TopologyKind::ForkJoin | TopologyKind::BranchingTree) {
        backbone_steps.pop()
    } else {
        None
    };
    let mut bi = 0usize;
    let mut ei = 0usize;
    while bi < backbone_steps.len() || ei < extras.len() {
        let pick_extra = if ei >= extras.len() {
            false
        } else if bi >= backbone_steps.len() {
            true
        } else {
            rng.gen_range_usize(backbone_steps.len() + extras.len()) < extras.len()
        };
        if pick_extra {
            steps.push(extras[ei].clone());
            ei += 1;
        } else {
            steps.push(backbone_steps[bi].clone());
            bi += 1;
        }
    }
    if let Some(jt) = join_tail {
        steps.push(jt);
    }

    let actor_names: Vec<(String, String)> = actor_idxs
        .iter()
        .map(|&ai| (ACTORS_EN[ai].to_owned(), ACTORS_TR[ai].to_owned()))
        .collect();
    DagSimPlan {
        topology: eff_topo,
        target_depth: d,
        n_agents,
        n_objects,
        actor_idxs,
        actor_names,
        obj_tuples,
        init_owners: final_init_owners,
        primary_obj: 0,
        secondary_obj,
        observer_agent,
        extra_phenomena: extra_phenomena.to_vec(),
        steps,
    }
}

#[derive(Debug, Clone, Copy)]
enum PronounRef {
    SwapU,
    SwapV,
}

type SwapRenderOutput = (
    String,
    String,
    Vec<(&'static str, PronounRef)>,
    Vec<(&'static str, PronounRef)>,
);

#[allow(clippy::too_many_arguments)]
fn render_swap_sentence(
    step_num: i64,
    ue: &str,
    ve: &str,
    ut: &str,
    vt: &str,
    viewers: Option<(&str, &str)>,
    pol: Polarity,
    modality: Modality,
    opts: RenderOpts,
    content_key: usize,
) -> SwapRenderOutput {
    const EN_VERBS: [(&str, &str, &str); 5] = [
        ("swapped", "swap", "swapped"),
        ("traded", "trade", "traded"),
        ("exchanged", "exchange", "exchanged"),
        ("switched", "switch", "switched"),
        ("bartered", "barter", "bartered"),
    ];
    type TrSwapVerb = (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str);
    const TR_VERBS: [TrSwapVerb; 5] = [
        ("takas etti", "takas etmedi", "takas edildi", "takas edilmedi", "takas etmeyi planladı", "takas edebilir", "takas edilmesi planlandı", "takas edilebilir"),
        ("değiş tokuş yaptı", "değiş tokuş yapmadı", "değiş tokuş edildi", "değiş tokuş edilmedi", "değiş tokuş yapmayı planladı", "değiş tokuş yapabilir", "değiş tokuş edilmesi planlandı", "değiş tokuş edilebilir"),
        ("karşılıklı değiştirdi", "karşılıklı değiştirmedi", "karşılıklı değiştirildi", "karşılıklı değiştirilmedi", "karşılıklı değiştirmeyi planladı", "karşılıklı değiştirebilir", "karşılıklı değiştirilmesi planlandı", "karşılıklı değiştirilebilir"),
        ("birbirine devretti", "birbirine devretmedi", "birbirine devredildi", "birbirine devredilmedi", "birbirine devretmeyi planladı", "birbirine devredebilir", "birbirine devredilmesi planlandı", "birbirine devredilebilir"),
        ("karşılıklı aktardı", "karşılıklı aktarmadı", "karşılıklı aktarıldı", "karşılıklı aktarılmadı", "karşılıklı aktarmayı planladı", "karşılıklı aktarabilir", "karşılıklı aktarılması planlandı", "karşılıklı aktarılabilir"),
    ];
    // Natural singular-comitative verbs for Turkish `pro_drop` ("elindekini onunla ...").
    const TR_PRODROP_VERBS: [(&str, &str, &str, &str); 5] = [
        ("takas etti", "takas etmedi", "takas etmeyi planladı", "takas edebilir"),
        ("değiştirdi", "değiştirmedi", "değiştirmeyi planladı", "değiştirebilir"),
        ("değiş tokuş yaptı", "değiş tokuş yapmadı", "değiş tokuş yapmayı planladı", "değiş tokuş yapabilir"),
        ("trampa etti", "trampa etmedi", "trampa etmeyi planladı", "trampa edebilir"),
        ("değişti", "değişmedi", "değişmeyi planladı", "değişebilir"),
    ];
    let vi = if opts.lexical_verbs {
        (opts.verb_seed.wrapping_add(content_key)) % EN_VERBS.len()
    } else {
        0
    };
    let (v_past, v_base, v_pp) = EN_VERBS[vi];
    let (t_act, t_neg, t_pas, t_pas_neg, t_plan, t_hyp, t_pas_plan, t_pas_hyp) = TR_VERBS[vi];
    let (tp_act, tp_neg, tp_plan, tp_hyp) = TR_PRODROP_VERBS[vi];

    let is_neg = pol == Polarity::Negative;
    let is_plan = modality == Modality::Planned;
    let is_hyp = modality == Modality::Hypothetical;
    let is_poss = modality == Modality::Possible;

    let (en_act, en_pas, en_inv, tr_act, tr_pas, tr_pd) = if is_neg {
        (
            format!("did not {v_base}"),
            format!("were not {v_pp}"),
            format!("never {v_pp} were"),
            t_neg,
            t_pas_neg,
            tp_neg,
        )
    } else if is_plan {
        (
            format!("planned to {v_base}"),
            format!("were scheduled to be {v_pp}"),
            format!("scheduled to be {v_pp} were"),
            t_plan,
            t_pas_plan,
            tp_plan,
        )
    } else if is_hyp {
        (
            format!("might {v_base}"),
            format!("might be {v_pp}"),
            format!("possibly to be {v_pp} were"),
            t_hyp,
            t_pas_hyp,
            tp_hyp,
        )
    } else if is_poss {
        (
            format!("could possibly {v_base}"),
            format!("could possibly be {v_pp}"),
            format!("tentatively to be {v_pp} were"),
            t_hyp,
            t_pas_hyp,
            tp_hyp,
        )
    } else {
        (
            v_past.to_owned(),
            format!("were {v_pp}"),
            format!("{v_pp} were"),
            t_act,
            t_pas,
            tp_act,
        )
    };

    let vt_gen = tr_genitive(vt, true);
    let (en_body, tr_body, en_pr, tr_pr) = match opts.style {
        SyntacticStyle::Canonical => (
            format!("{ue} and {ve} {en_act} the items they were holding."),
            format!("{ut} ile {vt} ellerindeki nesneleri {tr_act}."),
            Vec::new(),
            Vec::new(),
        ),
        SyntacticStyle::Passive => (
            format!("the items held by {ue} and {ve} {en_pas}."),
            format!("{ut} ile {vt_gen} ellerindeki nesneler {tr_pas}."),
            Vec::new(),
            Vec::new(),
        ),
        SyntacticStyle::Inverted => (
            format!("{en_inv} the items held by {ue} and {ve}."),
            format!("{tr_pas} {ut} ile {vt_gen} ellerindeki nesneler."),
            Vec::new(),
            Vec::new(),
        ),
        SyntacticStyle::ObjectFronted => (
            format!("the items that {ue} and {ve} carried {en_pas}."),
            format!("ellerindeki nesneleri {ut} ile {vt} {tr_act}."),
            Vec::new(),
            Vec::new(),
        ),
        SyntacticStyle::PronounCoref => (
            format!("{ue} met {ve}, and the former {en_act} items with the latter."),
            format!("{ut} {vt} ile karşılaştı; ilki ve diğeri ellerindekileri {tr_act}."),
            vec![
                ("the former", PronounRef::SwapU),
                ("the latter", PronounRef::SwapV),
            ],
            vec![("ilki", PronounRef::SwapU), ("diğeri", PronounRef::SwapV)],
        ),
        SyntacticStyle::ProDrop => (
            format!("{ue} met {ve} and {en_act} items with them."),
            format!("{ut} {vt_gen} yanına geldi; elindekini onunla {tr_pd}."),
            vec![("them", PronounRef::SwapV)],
            vec![("onunla", PronounRef::SwapV)],
        ),
    };

    let (en_s, tr_s) = if let Some((vn_en, vn_tr)) = viewers {
        let vp = if opts.lexical_verbs {
            opts.verb_seed.wrapping_add(content_key) % 4
        } else {
            0
        };
        let (ve_clause, vt_clause) = match vp {
            0 => (
                format!("privately seen only by {vn_en}, {en_body}"),
                format!("yalnızca {vn_tr} görürken {tr_body}"),
            ),
            1 => (
                format!("observed exclusively by {vn_en}, {en_body}"),
                format!("sadece {vn_tr} tanık olurken {tr_body}"),
            ),
            2 => (
                format!("in private view of {vn_en} alone, {en_body}"),
                format!("yalnız {vn_tr} tarafından görülerek {tr_body}"),
            ),
            _ => (
                format!("witnessed only by {vn_en}, {en_body}"),
                format!("başka kimse görmeden yalnızca {vn_tr} önünde {tr_body}"),
            ),
        };
        format_reported_prefix(step_num, &ve_clause, &vt_clause, opts)
    } else {
        format_reported_prefix(step_num, &en_body, &tr_body, opts)
    };
    (en_s, tr_s, en_pr, tr_pr)
}

fn render_join_sentence(
    step_num: i64,
    de: &str,
    dt: &str,
    me: &str,
    mt: &str,
    opts: RenderOpts,
    content_key: usize,
) -> (String, String, Option<&'static str>, Option<&'static str>) {
    const EN_J: [(&str, &str); 4] = [
        ("handed", "was handed"),
        ("passed", "was passed"),
        ("transferred", "was transferred"),
        ("gave", "was given"),
    ];
    const TR_J: [(&str, &str); 4] = [
        ("verdi", "verildi"),
        ("aktardı", "aktarıldı"),
        ("devretti", "devredildi"),
        ("iletti", "iletildi"),
    ];
    let vi = if opts.lexical_verbs {
        (opts.verb_seed.wrapping_add(content_key)) % EN_J.len()
    } else {
        0
    };
    let (ej, ejp) = EN_J[vi];
    let (tj, tjp) = TR_J[vi];
    let mt_acc = tr_accusative(mt, false);
    let dt_gen = tr_genitive(dt, true);
    let (en_b, tr_b, pr_en, pr_tr) = match opts.style {
        SyntacticStyle::Canonical => (
            format!("{de} {ej} their current item to whoever was holding the {me}."),
            format!("{dt} elindeki nesneyi o anda {mt_acc} tutan kişiye {tj}."),
            None,
            None,
        ),
        SyntacticStyle::Passive => (
            format!("{de}'s current item {ejp} to whoever held the {me}."),
            format!("{dt_gen} elindeki nesne o anda {mt_acc} tutan kişiye {tjp}."),
            None,
            None,
        ),
        SyntacticStyle::Inverted => (
            format!("to whoever held the {me}, {de}'s current item {ejp}."),
            format!("{tjp} o anda {mt_acc} tutan kişiye {dt_gen} elindeki nesne."),
            None,
            None,
        ),
        SyntacticStyle::ObjectFronted => (
            format!("their current item {de} {ej} to whoever held the {me}."),
            format!("elindeki nesneyi {dt} o anda {mt_acc} tutan kişiye {tj}."),
            None,
            None,
        ),
        SyntacticStyle::PronounCoref => (
            format!("{de} took their item; whoever held the {me} waited as {de} {ej} it to them."),
            format!("{dt} elindeki nesneyi aldı; onu o anda {mt_acc} tutan kişiye {tj}."),
            Some("them"),
            Some("onu"),
        ),
        SyntacticStyle::ProDrop => (
            format!("{de} checked who held the {me} and {ej} the item to them."),
            format!("{dt} {mt_acc} tutan kişiyi buldu; elindeki nesneyi ona {tj}."),
            Some("them"),
            Some("ona"),
        ),
    };
    let (en_s, tr_s) = format_reported_prefix(step_num, &en_b, &tr_b, opts);
    (en_s, tr_s, pr_en, pr_tr)
}

fn render_cond_transition_sentence(
    step_num: i64,
    ge: &str,
    gt: &str,
    exp: u32,
    nxt: u32,
    opts: RenderOpts,
    content_key: usize,
) -> (String, String, Option<(&'static str, &'static str)>) {
    const EN_C: [(&str, &str); 4] = [
        ("advance it to", "be advanced to"),
        ("move it to", "be moved to"),
        ("promote it to", "be promoted to"),
        ("update it to", "be updated to"),
    ];
    const TR_C: [(&str, &str); 4] = [
        ("geçir", "geçirilsin"),
        ("taşı", "taşınsın"),
        ("yükselt", "yükseltilsin"),
        ("getir", "getirilsin"),
    ];
    let vi = if opts.lexical_verbs {
        (opts.verb_seed.wrapping_add(content_key)) % EN_C.len()
    } else {
        0
    };
    let (ec, ecp) = EN_C[vi];
    let (tc, tcp) = TR_C[vi];
    match opts.style {
        SyntacticStyle::Canonical => (
            format!("At step {step_num}, if the {ge} is at level {exp}, {ec} level {nxt}; otherwise leave it unchanged."),
            format!("{step_num}. adımda {gt} seviye {exp} durumundaysa seviye {nxt} durumuna {tc}, değilse değiştirme."),
            None,
        ),
        SyntacticStyle::Passive => (
            format!("At step {step_num}, if the {ge} is at level {exp}, it shall {ecp} level {nxt}; otherwise it stays unchanged."),
            format!("{step_num}. adımda {gt} seviye {exp} durumundaysa seviye {nxt} durumuna {tcp}, değilse sabit kalsın."),
            None,
        ),
        SyntacticStyle::Inverted => (
            format!("Level {nxt} is reached at step {step_num} only if the {ge} is at level {exp}; otherwise no change occurs."),
            format!("Seviye {nxt} durumuna {tcp} {step_num}. adımda {gt} seviye {exp} durumundaysa, değilse sabit kalsın."),
            None,
        ),
        SyntacticStyle::ObjectFronted => (
            format!("The {ge}, if found at level {exp} at step {step_num}, shall {ecp} level {nxt}; otherwise it stays put."),
            format!("Seviye {exp} koşulunda {gt} {step_num}. adımda seviye {nxt} durumuna {tcp}, değilse değişmesin."),
            None,
        ),
        SyntacticStyle::PronounCoref => (
            format!("At step {step_num}, the {ge} was checked: if it stood at level {exp}, {ec} level {nxt}; otherwise leave it unchanged."),
            format!("{step_num}. adımda {gt} kontrol edildi: seviye {exp} durumundaysa onu seviye {nxt} durumuna {tc}, değilse bırak."),
            Some(("it", "onu")),
        ),
        SyntacticStyle::ProDrop => (
            format!("At step {step_num}, check the {ge}; if at level {exp}, {ec} level {nxt}, else leave it."),
            format!("{step_num}. adımda {gt} incelendi; seviye {exp} ise onu seviye {nxt} durumuna {tc}, değilse dokunma."),
            Some(("it", "onu")),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_cond_join_sentence(
    step_num: i64,
    gae: &str,
    gbe: &str,
    te: &str,
    gat: &str,
    gbt: &str,
    tt: &str,
    req_a: u32,
    req_b: u32,
    target_level: u32,
    opts: RenderOpts,
    content_key: usize,
) -> (String, String, Option<(&'static str, &'static str)>) {
    const EN_U: [(&str, &str); 3] = [
        ("unlock", "is unlocked to"),
        ("open", "is opened to"),
        ("activate", "is activated to"),
    ];
    const TR_U: [(&str, &str); 3] = [
        ("aç", "açılsın"),
        ("etkinleştir", "etkinleştirilsin"),
        ("serbest bırak", "serbest bırakılsın"),
    ];
    let vi = if opts.lexical_verbs {
        (opts.verb_seed.wrapping_add(content_key)) % EN_U.len()
    } else {
        0
    };
    let (eu, eup) = EN_U[vi];
    let (tu, tup) = TR_U[vi];
    let tt_acc = tr_accusative(tt, false);
    match opts.style {
        SyntacticStyle::Canonical => (
            format!("At step {step_num}, if the {gae} is at level {req_a} and the {gbe} is at level {req_b}, {eu} the {te} to level {target_level}; otherwise leave it locked."),
            format!("{step_num}. adımda {gat} seviye {req_a} ve {gbt} seviye {req_b} durumundaysa {tt} kilidini seviye {target_level} olarak {tu}, değilse kilitli bırak."),
            None,
        ),
        SyntacticStyle::Passive => (
            format!("At step {step_num}, when the {gae} is at level {req_a} and the {gbe} is at level {req_b}, the {te} {eup} level {target_level}; otherwise it remains locked."),
            format!("{step_num}. adımda {gat} seviye {req_a} ve {gbt} seviye {req_b} durumundaysa {tt} seviye {target_level} olarak {tup}, değilse kilitli kalsın."),
            None,
        ),
        SyntacticStyle::Inverted => (
            format!("Unlocked to level {target_level} at step {step_num} is the {te} only if the {gae} is at level {req_a} and the {gbe} is at level {req_b}; otherwise it stays locked."),
            format!("Seviye {target_level} olarak {tup} {tt} {step_num}. adımda {gat} seviye {req_a} ve {gbt} seviye {req_b} ise, değilse kilitli kalsın."),
            None,
        ),
        SyntacticStyle::ObjectFronted => (
            format!("The {te} {eup} level {target_level} at step {step_num} only if the {gae} is at level {req_a} and the {gbe} is at level {req_b}; otherwise locked."),
            format!("{tt_acc} {step_num}. adımda {gat} seviye {req_a} ve {gbt} seviye {req_b} ise seviye {target_level} olarak {tu}, değilse kilitli bırak."),
            None,
        ),
        SyntacticStyle::PronounCoref => (
            format!("At step {step_num}, check the {gae} (level {req_a}) and the {gbe} (level {req_b}): if both match, {eu} the {te} to level {target_level}; otherwise leave it locked."),
            format!("{step_num}. adımda {gat} ({req_a}) ve {gbt} ({req_b}) denetlendi: ikisi de uygunsa {tt_acc} seviye {target_level} olarak {tu}, değilse onu kilitli bırak."),
            Some(("it", "onu")),
        ),
        SyntacticStyle::ProDrop => (
            format!("At step {step_num}, check the {gae} ({req_a}) and {gbe} ({req_b}); if matched, {eu} the {te} to level {target_level}, else keep it locked."),
            format!("{step_num}. adımda {gat} ({req_a}) ve {gbt} ({req_b}) kontrol edildi; uygunsa {tt_acc} seviye {target_level} olarak {tu}, değilse onu kilitli tut."),
            Some(("it", "onu")),
        ),
    }
}

/// Realizes a [`DagSimPlan`] into a standard `WorldEpisode` v1 record and returns `(episode, step_to_event_id)`.
pub fn realize_dag_plan(
    plan: &DagSimPlan,
    episode_id: u64,
    group_id: u64,
    contrasts: Vec<ContrastLink>,
) -> (WorldEpisode, BTreeMap<usize, u32>) {
    realize_dag_plan_opts(plan, episode_id, group_id, contrasts, RenderOpts::default())
}

fn realize_dag_plan_opts(
    plan: &DagSimPlan,
    episode_id: u64,
    group_id: u64,
    contrasts: Vec<ContrastLink>,
    opts: RenderOpts,
) -> (WorldEpisode, BTreeMap<usize, u32>) {
    if plan.topology == TopologyKind::ConditionalGate {
        return realize_conditional_gate_plan(plan, episode_id, group_id, contrasts, opts);
    }
    let mut entities: Vec<EntityNode> = Vec::with_capacity(plan.n_agents + plan.n_objects);
    for (i, &ai) in plan.actor_idxs.iter().enumerate() {
        let (a_en, a_tr) = plan
            .actor_names
            .get(i)
            .map(|(e, t)| (e.clone(), t.clone()))
            .unwrap_or_else(|| (ACTORS_EN[ai].to_owned(), ACTORS_TR[ai].to_owned()));
        entities.push(EntityNode {
            id: i as u32,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: a_en,
            aliases: vec![a_tr],
            external_ref: Some(format!("agent:{ai}")),
        });
    }
    let obj_base = plan.n_agents as u32;
    for (i, (oidx, oe, ot)) in plan.obj_tuples.iter().enumerate() {
        entities.push(EntityNode {
            id: obj_base + i as u32,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: oe.clone(),
            aliases: vec![ot.clone()],
            external_ref: Some(format!("obj:{oidx}")),
        });
    }

    let mut facts: Vec<FactRec> = Vec::new();
    let mut events: Vec<EventRec> = Vec::new();
    let mut observations: Vec<ObservationRec> = Vec::new();
    let mut beliefs: Vec<BeliefRec> = Vec::new();
    let mut step_to_event_id: BTreeMap<usize, u32> = BTreeMap::new();

    let mut next_fact_id = 1u32;
    let mut next_ev_id = 1u32;
    let mut next_obs_id = 1u32;
    let mut next_belief_id = 1u32;

    let mut owner_of_obj: Vec<u32> = plan.init_owners.clone();
    let mut cur_owner_fact: Vec<u32> = vec![0u32; plan.n_objects];
    let mut obs_belief_holder: Option<u32> =
        plan.observer_agent.map(|_| plan.init_owners[plan.primary_obj]);
    let mut obs_belief_fact: Option<u32> = None;
    let mut obs_belief_id: Option<u32> = None;

    let mut sents_en: Vec<String> = Vec::new();
    let mut sents_tr: Vec<String> = Vec::new();
    let mut off_en = 0usize;
    let mut off_tr = 0usize;
    let mut spans_en: Vec<TextSpan> = Vec::new();
    let mut spans_tr: Vec<TextSpan> = Vec::new();

    // Initial state at step 0
    for (oi, &ag) in plan.init_owners.iter().enumerate() {
        let fid = next_fact_id;
        next_fact_id += 1;
        let oid = obj_base + oi as u32;
        facts.push(synthetic_fact(
            fid,
            "owner",
            oid,
            vec![("holder".to_owned(), SemanticValue::Entity(ag))],
            BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        ));
        cur_owner_fact[oi] = fid;
        if oi == plan.primary_obj
            && let Some(obs_ag) = plan.observer_agent
        {
            observations.push(ObservationRec {
                id: next_obs_id,
                step: 0,
                observer_entity_id: obs_ag,
                target_event_id: None,
                target_fact_id: Some(fid),
                observed_at: TimePoint::Step(0),
                mode: ObservationMode::Direct,
            });
            next_obs_id += 1;
            let bid = next_belief_id;
            next_belief_id += 1;
            beliefs.push(BeliefRec {
                id: bid,
                holder_entity_id: obs_ag,
                about_holder_entity_id: None,
                about_belief_id: None,
                fact_id: fid,
                epistemic: EpistemicStatus::AgentBelief,
                source_reliability: SourceReliability::VerifiedReference,
                bitemporal: BitemporalSpan {
                    valid_from: Some(TimePoint::Step(0)),
                    valid_until: None,
                    recorded_from: Some(TimePoint::Step(0)),
                    recorded_until: None,
                    supersedes_fact_id: None,
                    revision_kind: RevisionKind::Initial,
                },
            });
            obs_belief_fact = Some(fid);
            obs_belief_id = Some(bid);
        }
        let ae = &entities[ag as usize].canonical;
        let at = &entities[ag as usize].aliases[0];
        let oe = &entities[oid as usize].canonical;
        let ot = &entities[oid as usize].aliases[0];
        let (en_init, tr_init) = render_owner_opening_sentence(ae, at, oe, ot, oi, opts);
        let init_en_m = vec![
            (ae.clone(), ag, MentionKind::Canonical),
            (oe.clone(), oid, MentionKind::Canonical),
        ];
        let init_tr_m = vec![
            (tr_genitive(at, true), ag, MentionKind::Inflected),
            (tr_locative(at, true), ag, MentionKind::Inflected),
            (at.clone(), ag, MentionKind::Canonical),
            (tr_accusative(ot, false), oid, MentionKind::Inflected),
            (ot.clone(), oid, MentionKind::Canonical),
        ];
        push_init_sent_with_spans(&mut sents_en, &mut off_en, &mut spans_en, en_init, fid, &init_en_m);
        push_init_sent_with_spans(&mut sents_tr, &mut off_tr, &mut spans_tr, tr_init, fid, &init_tr_m);
    }

    let mut has_bitemporal = false;
    let mut last_bitemp_step = 0i64;
    let mut source_claim_fids: Vec<u32> = Vec::new();
    let mut tags: Vec<String> = vec![
        "dag_controlled".to_owned(),
        plan.topology.as_str().to_owned(),
        format!("depth_{}", plan.target_depth),
    ];
    for p in &plan.extra_phenomena {
        // ConditionalGate only realizes NonCommittingGuard and CounterfactualSibling; never emit
        // unrealized phenomenon tags that would mislead CompoundOod or downstream consumers.
        if matches!(
            p,
            PhenomenonTag::NonCommittingGuard | PhenomenonTag::CounterfactualSibling
        ) {
            tags.push(p.as_str().to_owned());
        }
    }

    for (s_idx, step) in plan.steps.iter().enumerate() {
        let step_num = (s_idx + 1) as i64;
        match step {
            DagStep::Swap {
                u,
                v,
                asymmetric_viewers,
                nested_for,
                non_committing,
            } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                let (pol, modality, commits) = match non_committing {
                    Some((p, m)) => (*p, *m, false),
                    None => (Polarity::Positive, Modality::Actual, true),
                };
                let mut closed = Vec::new();
                let mut added = Vec::new();
                let mut primary_new_fid: Option<u32> = None;

                if commits {
                    let updates: Vec<(usize, u32)> = owner_of_obj
                        .iter()
                        .enumerate()
                        .filter_map(|(oi, &h)| {
                            if h == *u {
                                Some((oi, *v))
                            } else if h == *v {
                                Some((oi, *u))
                            } else {
                                None
                            }
                        })
                        .collect();
                    for (oi, new_holder) in updates {
                        let old_fid = cur_owner_fact[oi];
                        if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_fid) {
                            old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                        }
                        closed.push(old_fid);
                        let nfid = next_fact_id;
                        next_fact_id += 1;
                        facts.push(synthetic_fact(
                            nfid,
                            "owner",
                            obj_base + oi as u32,
                            vec![("holder".to_owned(), SemanticValue::Entity(new_holder))],
                            BitemporalSpan {
                                valid_from: Some(TimePoint::Step(step_num)),
                                valid_until: None,
                                recorded_from: Some(TimePoint::Step(step_num)),
                                recorded_until: None,
                                supersedes_fact_id: Some(old_fid),
                                revision_kind: RevisionKind::WorldUpdate,
                            },
                        ));
                        cur_owner_fact[oi] = nfid;
                        owner_of_obj[oi] = new_holder;
                        added.push(nfid);
                        if oi == plan.primary_obj {
                            primary_new_fid = Some(nfid);
                        }
                    }
                }

                let vis = match asymmetric_viewers {
                    Some(ids) => {
                        tags.push("asymmetric_observer".to_owned());
                        VisibilitySpec::Agents(ids.clone())
                    }
                    None => VisibilitySpec::Global,
                };
                let unchanged: Vec<u32> = (0..plan.n_agents as u32)
                    .filter(|id| !commits || (*id != *u && *id != *v))
                    .collect();
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "swap".to_owned(),
                    roles: vec![
                        ("agent_a".to_owned(), SemanticValue::Entity(*u)),
                        ("agent_b".to_owned(), SemanticValue::Entity(*v)),
                    ],
                    polarity: pol,
                    modality,
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: vis,
                    commits_world_state: commits,
                    added_fact_ids: added,
                    closed_fact_ids: closed,
                    unchanged_entity_ids: unchanged,
                });

                // Update outside observer's belief when this swap is visible to them.
                // Uses obs_belief_holder so stale/diverged beliefs stay faithful even after
                // an unseen private swap followed by a globally visible swap.
                if commits
                    && let Some(obs_ag) = plan.observer_agent
                {
                    let obs_saw = match asymmetric_viewers {
                        None => true,
                        Some(ids) => ids.contains(&obs_ag),
                    };
                    if obs_saw {
                        if let Some(bh) = obs_belief_holder
                            && (bh == *u || bh == *v)
                        {
                            let new_bh = if bh == *u { *v } else { *u };
                            let bf_fid = match primary_new_fid {
                                Some(pnf) if owner_of_obj[plan.primary_obj] == new_bh => pnf,
                                _ => {
                                    let nfid = next_fact_id;
                                    next_fact_id += 1;
                                    facts.push(FactRec {
                                        id: nfid,
                                        predicate: "owner".to_owned(),
                                        subject: obj_base + plan.primary_obj as u32,
                                        args: vec![(
                                            "holder".to_owned(),
                                            SemanticValue::Entity(new_bh),
                                        )],
                                        polarity: Polarity::Positive,
                                        modality: Modality::Actual,
                                        tense: Tense::Past,
                                        evidentiality: Evidentiality::Inferred,
                                        epistemic: EpistemicStatus::AgentBelief,
                                        source_reliability: SourceReliability::VerifiedReference,
                                        source_id: None,
                                        bitemporal: BitemporalSpan {
                                            valid_from: Some(TimePoint::Step(step_num)),
                                            valid_until: None,
                                            recorded_from: Some(TimePoint::Step(step_num)),
                                            recorded_until: None,
                                            supersedes_fact_id: obs_belief_fact,
                                            revision_kind: RevisionKind::WorldUpdate,
                                        },
                                    });
                                    nfid
                                }
                            };
                            observations.push(ObservationRec {
                                id: next_obs_id,
                                step: step_num,
                                observer_entity_id: obs_ag,
                                target_event_id: Some(ev_id),
                                target_fact_id: Some(bf_fid),
                                observed_at: TimePoint::Step(step_num),
                                mode: ObservationMode::Direct,
                            });
                            next_obs_id += 1;
                            let bid = next_belief_id;
                            next_belief_id += 1;
                            beliefs.push(BeliefRec {
                                id: bid,
                                holder_entity_id: obs_ag,
                                about_holder_entity_id: None,
                                about_belief_id: None,
                                fact_id: bf_fid,
                                epistemic: EpistemicStatus::AgentBelief,
                                source_reliability: SourceReliability::VerifiedReference,
                                bitemporal: BitemporalSpan {
                                    valid_from: Some(TimePoint::Step(step_num)),
                                    valid_until: None,
                                    recorded_from: Some(TimePoint::Step(step_num)),
                                    recorded_until: None,
                                    supersedes_fact_id: obs_belief_id,
                                    revision_kind: RevisionKind::WorldUpdate,
                                },
                            });
                            obs_belief_holder = Some(new_bh);
                            obs_belief_fact = Some(bf_fid);
                            obs_belief_id = Some(bid);
                        }
                    } else if let Some((holder, about)) = *nested_for
                        && let (Some(bfid), Some(bid)) = (obs_belief_fact, obs_belief_id)
                    {
                        tags.push("nested_belief".to_owned());
                        let nbid = next_belief_id;
                        next_belief_id += 1;
                        beliefs.push(BeliefRec {
                            id: nbid,
                            holder_entity_id: holder,
                            about_holder_entity_id: Some(about),
                            about_belief_id: Some(bid),
                            fact_id: bfid,
                            epistemic: EpistemicStatus::AgentBelief,
                            source_reliability: SourceReliability::VerifiedReference,
                            bitemporal: BitemporalSpan {
                                valid_from: Some(TimePoint::Step(step_num)),
                                valid_until: None,
                                recorded_from: Some(TimePoint::Step(step_num)),
                                recorded_until: None,
                                supersedes_fact_id: None,
                                revision_kind: RevisionKind::Initial,
                            },
                        });
                    }
                }

                let ue = &entities[*u as usize].canonical;
                let ve = &entities[*v as usize].canonical;
                let ut = &entities[*u as usize].aliases[0];
                let vt = &entities[*v as usize].aliases[0];
                let (vn_en, vn_tr): (String, String);
                let viewers_pair = if let Some(viewers) = asymmetric_viewers {
                    vn_en = viewers
                        .iter()
                        .map(|&id| entities[id as usize].canonical.as_str())
                        .collect::<Vec<_>>()
                        .join(" and ");
                    vn_tr = viewers
                        .iter()
                        .map(|&id| entities[id as usize].aliases[0].as_str())
                        .collect::<Vec<_>>()
                        .join(" ve ");
                    Some((vn_en.as_str(), vn_tr.as_str()))
                } else {
                    None
                };
                let content_key = (*u.min(v) as usize) * 31 + (*u.max(v) as usize);
                let (en_s, tr_s, en_pr, tr_pr) = render_swap_sentence(
                    step_num,
                    ue,
                    ve,
                    ut,
                    vt,
                    viewers_pair,
                    pol,
                    modality,
                    opts,
                    content_key,
                );
                let map_pr = |r: PronounRef| match r {
                    PronounRef::SwapU => SpanTarget::Entity(*u),
                    PronounRef::SwapV => SpanTarget::Entity(*v),
                };
                let pr_en_t: Vec<(&str, SpanTarget)> =
                    en_pr.into_iter().map(|(s, r)| (s, map_pr(r))).collect();
                let pr_tr_t: Vec<(&str, SpanTarget)> =
                    tr_pr.into_iter().map(|(s, r)| (s, map_pr(r))).collect();
                let sw_en_m = vec![
                    (ue.clone(), *u, MentionKind::Canonical),
                    (ve.clone(), *v, MentionKind::Canonical),
                ];
                let sw_tr_m = vec![
                    (ut.clone(), *u, MentionKind::Canonical),
                    (tr_genitive(vt, true), *v, MentionKind::Inflected),
                    (vt.clone(), *v, MentionKind::Canonical),
                ];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &sw_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &sw_tr_m,
                );
            }
            DagStep::JoinTransfer { donor, marker_obj } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                let mi = *marker_obj as usize;
                let marker_holder = owner_of_obj[mi];
                let marker_fact_id = cur_owner_fact[mi];
                let mut closed = Vec::new();
                let mut added = Vec::new();
                let held_by_donor: Vec<usize> = owner_of_obj
                    .iter()
                    .enumerate()
                    .filter_map(|(oi, &h)| (h == *donor).then_some(oi))
                    .collect();
                let transferred_item = held_by_donor.first().copied();
                if !held_by_donor.is_empty() && marker_holder != *donor {
                    if !held_by_donor.contains(&mi) {
                        closed.push(marker_fact_id);
                    }
                    for item in held_by_donor {
                        let old_item_fid = cur_owner_fact[item];
                        if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_item_fid) {
                            old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                        }
                        if !closed.contains(&old_item_fid) {
                            closed.push(old_item_fid);
                        }
                        let nfid = next_fact_id;
                        next_fact_id += 1;
                        facts.push(synthetic_fact(
                            nfid,
                            "owner",
                            obj_base + item as u32,
                            vec![("holder".to_owned(), SemanticValue::Entity(marker_holder))],
                            BitemporalSpan {
                                valid_from: Some(TimePoint::Step(step_num)),
                                valid_until: None,
                                recorded_from: Some(TimePoint::Step(step_num)),
                                recorded_until: None,
                                supersedes_fact_id: Some(old_item_fid),
                                revision_kind: RevisionKind::WorldUpdate,
                            },
                        ));
                        cur_owner_fact[item] = nfid;
                        owner_of_obj[item] = marker_holder;
                        added.push(nfid);
                    }
                }
                let unchanged: Vec<u32> = (0..plan.n_agents as u32)
                    .filter(|&id| id != *donor && id != marker_holder)
                    .collect();
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "join_transfer".to_owned(),
                    roles: vec![
                        ("donor".to_owned(), SemanticValue::Entity(*donor)),
                        ("marker_obj".to_owned(), SemanticValue::Entity(obj_base + *marker_obj)),
                    ],
                    polarity: Polarity::Positive,
                    modality: Modality::Actual,
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: true,
                    added_fact_ids: added,
                    closed_fact_ids: closed,
                    unchanged_entity_ids: unchanged,
                });
                let de = &entities[*donor as usize].canonical;
                let dt = &entities[*donor as usize].aliases[0];
                let me = &entities[(obj_base + *marker_obj) as usize].canonical;
                let mt = &entities[(obj_base + *marker_obj) as usize].aliases[0];
                let content_key = (*donor as usize) * 31 + (*marker_obj as usize);
                let (en_s, tr_s, pr_en, pr_tr) =
                    render_join_sentence(step_num, de, dt, me, mt, opts, content_key);
                let tr_pronoun_target = transferred_item
                    .map(|item| obj_base + item as u32)
                    .unwrap_or(obj_base + *marker_obj);
                let mut pr_en_t: Vec<(&str, SpanTarget)> = pr_en
                    .into_iter()
                    .map(|s| (s, SpanTarget::Entity(marker_holder)))
                    .collect();
                if opts.style == SyntacticStyle::PronounCoref {
                    pr_en_t.push(("it", SpanTarget::Entity(tr_pronoun_target)));
                }
                let pr_tr_t: Vec<(&str, SpanTarget)> = pr_tr
                    .into_iter()
                    .map(|s| {
                        let tgt = if s == "onu" {
                            SpanTarget::Entity(tr_pronoun_target)
                        } else {
                            SpanTarget::Entity(marker_holder)
                        };
                        (s, tgt)
                    })
                    .collect();
                let jt_en_m = vec![
                    (de.clone(), *donor, MentionKind::Canonical),
                    (me.clone(), obj_base + *marker_obj, MentionKind::Canonical),
                ];
                let jt_tr_m = vec![
                    (tr_genitive(dt, true), *donor, MentionKind::Inflected),
                    (dt.clone(), *donor, MentionKind::Canonical),
                    (tr_accusative(mt, false), obj_base + *marker_obj, MentionKind::Inflected),
                    (mt.clone(), obj_base + *marker_obj, MentionKind::Canonical),
                ];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &jt_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &jt_tr_m,
                );
            }
            DagStep::DistractorSwap { u, v } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                let mut closed = Vec::new();
                let mut added = Vec::new();
                let updates: Vec<(usize, u32)> = owner_of_obj
                    .iter()
                    .enumerate()
                    .filter_map(|(oi, &h)| {
                        if h == *u {
                            Some((oi, *v))
                        } else if h == *v {
                            Some((oi, *u))
                        } else {
                            None
                        }
                    })
                    .collect();
                for (oi, new_holder) in updates {
                    let old_fid = cur_owner_fact[oi];
                    if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_fid) {
                        old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                    }
                    closed.push(old_fid);
                    let nfid = next_fact_id;
                    next_fact_id += 1;
                    facts.push(synthetic_fact(
                        nfid,
                        "owner",
                        obj_base + oi as u32,
                        vec![("holder".to_owned(), SemanticValue::Entity(new_holder))],
                        BitemporalSpan {
                            valid_from: Some(TimePoint::Step(step_num)),
                            valid_until: None,
                            recorded_from: Some(TimePoint::Step(step_num)),
                            recorded_until: None,
                            supersedes_fact_id: Some(old_fid),
                            revision_kind: RevisionKind::WorldUpdate,
                        },
                    ));
                    cur_owner_fact[oi] = nfid;
                    owner_of_obj[oi] = new_holder;
                    added.push(nfid);
                }
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "swap".to_owned(),
                    roles: vec![
                        ("agent_a".to_owned(), SemanticValue::Entity(*u)),
                        ("agent_b".to_owned(), SemanticValue::Entity(*v)),
                    ],
                    polarity: Polarity::Positive,
                    modality: Modality::Actual,
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: true,
                    added_fact_ids: added,
                    closed_fact_ids: closed,
                    unchanged_entity_ids: Vec::new(),
                });
                tags.push("distractor_swap".to_owned());
                // Globally visible DistractorSwap also updates outside observer's belief when
                // it moves the agent that obs_ag currently believes holds primary_obj.
                if let Some(obs_ag) = plan.observer_agent
                    && let Some(bh) = obs_belief_holder
                    && (bh == *u || bh == *v)
                {
                    let new_bh = if bh == *u { *v } else { *u };
                    let bf_fid = if owner_of_obj[plan.primary_obj] == new_bh {
                        cur_owner_fact[plan.primary_obj]
                    } else {
                        let nfid = next_fact_id;
                        next_fact_id += 1;
                        facts.push(FactRec {
                            id: nfid,
                            predicate: "owner".to_owned(),
                            subject: obj_base + plan.primary_obj as u32,
                            args: vec![("holder".to_owned(), SemanticValue::Entity(new_bh))],
                            polarity: Polarity::Positive,
                            modality: Modality::Actual,
                            tense: Tense::Past,
                            evidentiality: Evidentiality::Inferred,
                            epistemic: EpistemicStatus::AgentBelief,
                            source_reliability: SourceReliability::VerifiedReference,
                            source_id: None,
                            bitemporal: BitemporalSpan {
                                valid_from: Some(TimePoint::Step(step_num)),
                                valid_until: None,
                                recorded_from: Some(TimePoint::Step(step_num)),
                                recorded_until: None,
                                supersedes_fact_id: obs_belief_fact,
                                revision_kind: RevisionKind::WorldUpdate,
                            },
                        });
                        nfid
                    };
                    observations.push(ObservationRec {
                        id: next_obs_id,
                        step: step_num,
                        observer_entity_id: obs_ag,
                        target_event_id: Some(ev_id),
                        target_fact_id: Some(bf_fid),
                        observed_at: TimePoint::Step(step_num),
                        mode: ObservationMode::Direct,
                    });
                    next_obs_id += 1;
                    let bid = next_belief_id;
                    next_belief_id += 1;
                    beliefs.push(BeliefRec {
                        id: bid,
                        holder_entity_id: obs_ag,
                        about_holder_entity_id: None,
                        about_belief_id: None,
                        fact_id: bf_fid,
                        epistemic: EpistemicStatus::AgentBelief,
                        source_reliability: SourceReliability::VerifiedReference,
                        bitemporal: BitemporalSpan {
                            valid_from: Some(TimePoint::Step(step_num)),
                            valid_until: None,
                            recorded_from: Some(TimePoint::Step(step_num)),
                            recorded_until: None,
                            supersedes_fact_id: obs_belief_id,
                            revision_kind: RevisionKind::WorldUpdate,
                        },
                    });
                    obs_belief_holder = Some(new_bh);
                    obs_belief_fact = Some(bf_fid);
                    obs_belief_id = Some(bid);
                }
                let ue = &entities[*u as usize].canonical;
                let ve = &entities[*v as usize].canonical;
                let ut = &entities[*u as usize].aliases[0];
                let vt = &entities[*v as usize].aliases[0];
                let content_key = (*u.min(v) as usize) * 31 + (*u.max(v) as usize);
                let (en_s, tr_s, en_pr, tr_pr) = render_swap_sentence(
                    step_num,
                    ue,
                    ve,
                    ut,
                    vt,
                    None,
                    Polarity::Positive,
                    Modality::Actual,
                    opts,
                    content_key,
                );
                let map_pr = |r: PronounRef| match r {
                    PronounRef::SwapU => SpanTarget::Entity(*u),
                    PronounRef::SwapV => SpanTarget::Entity(*v),
                };
                let pr_en_t: Vec<(&str, SpanTarget)> =
                    en_pr.into_iter().map(|(s, r)| (s, map_pr(r))).collect();
                let pr_tr_t: Vec<(&str, SpanTarget)> =
                    tr_pr.into_iter().map(|(s, r)| (s, map_pr(r))).collect();
                let sw_en_m = vec![
                    (ue.clone(), *u, MentionKind::Canonical),
                    (ve.clone(), *v, MentionKind::Canonical),
                ];
                let sw_tr_m = vec![
                    (ut.clone(), *u, MentionKind::Canonical),
                    (tr_genitive(vt, true), *v, MentionKind::Inflected),
                    (vt.clone(), *v, MentionKind::Canonical),
                ];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &sw_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &sw_tr_m,
                );
            }
            DagStep::DistractorNonCommit { u, v, pol, modality } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "swap".to_owned(),
                    roles: vec![
                        ("agent_a".to_owned(), SemanticValue::Entity(*u)),
                        ("agent_b".to_owned(), SemanticValue::Entity(*v)),
                    ],
                    polarity: *pol,
                    modality: *modality,
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: false,
                    added_fact_ids: Vec::new(),
                    closed_fact_ids: Vec::new(),
                    unchanged_entity_ids: vec![*u, *v],
                });
                tags.push("non_committing_guard".to_owned());
                let ue = &entities[*u as usize].canonical;
                let ve = &entities[*v as usize].canonical;
                let ut = &entities[*u as usize].aliases[0];
                let vt = &entities[*v as usize].aliases[0];
                let content_key = (*u.min(v) as usize) * 31 + (*u.max(v) as usize);
                let (en_s, tr_s, en_pr, tr_pr) = render_swap_sentence(
                    step_num,
                    ue,
                    ve,
                    ut,
                    vt,
                    None,
                    *pol,
                    *modality,
                    opts,
                    content_key,
                );
                let map_pr = |r: PronounRef| match r {
                    PronounRef::SwapU => SpanTarget::Entity(*u),
                    PronounRef::SwapV => SpanTarget::Entity(*v),
                };
                let pr_en_t: Vec<(&str, SpanTarget)> =
                    en_pr.into_iter().map(|(s, r)| (s, map_pr(r))).collect();
                let pr_tr_t: Vec<(&str, SpanTarget)> =
                    tr_pr.into_iter().map(|(s, r)| (s, map_pr(r))).collect();
                let sw_en_m = vec![
                    (ue.clone(), *u, MentionKind::Canonical),
                    (ve.clone(), *v, MentionKind::Canonical),
                ];
                let sw_tr_m = vec![
                    (ut.clone(), *u, MentionKind::Canonical),
                    (tr_genitive(vt, true), *v, MentionKind::Inflected),
                    (vt.clone(), *v, MentionKind::Canonical),
                ];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &sw_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &sw_tr_m,
                );
            }
            DagStep::BitemporalNote {
                obj,
                wrong_val,
                right_val,
                is_retraction,
            } => {
                has_bitemporal = true;
                last_bitemp_step = step_num;
                let oid = obj_base + *obj;
                if *is_retraction {
                    let fid = next_fact_id;
                    next_fact_id += 1;
                    facts.push(FactRec {
                        id: fid,
                        predicate: "tentative_alert".to_owned(),
                        subject: oid,
                        args: vec![("active".to_owned(), SemanticValue::Bool(true))],
                        polarity: Polarity::Positive,
                        modality: Modality::Possible,
                        tense: Tense::Past,
                        evidentiality: Evidentiality::Reported,
                        epistemic: EpistemicStatus::AgentBelief,
                        source_reliability: SourceReliability::UnverifiedReport,
                        source_id: Some("memo:temp".to_owned()),
                        bitemporal: BitemporalSpan {
                            valid_from: Some(TimePoint::Step(0)),
                            valid_until: Some(TimePoint::Step(step_num + 5)),
                            recorded_from: Some(TimePoint::Step(step_num - 1)),
                            recorded_until: Some(TimePoint::Step(step_num)),
                            supersedes_fact_id: None,
                            revision_kind: RevisionKind::Retraction,
                        },
                    });
                    let oe = &entities[oid as usize].canonical;
                    let ot = &entities[oid as usize].aliases[0];
                    let ret_pick = if opts.lexical_verbs {
                        opts.verb_seed.wrapping_add(*obj as usize) % 3
                    } else {
                        0
                    };
                    let (ret_en, ret_tr) = match ret_pick {
                        0 => (
                            format!("At step {step_num}, a tentative note about the {oe} was retracted."),
                            format!("{step_num}. adımda {ot} hakkındaki geçici not geri çekildi."),
                        ),
                        1 => (
                            format!("At step {step_num}, a provisional remark on the {oe} was withdrawn."),
                            format!("{step_num}. adımda {ot} ile ilgili taslak kayıt iptal edildi."),
                        ),
                        _ => (
                            format!("At step {step_num}, an earlier memo concerning the {oe} was revoked."),
                            format!("{step_num}. adımda {ot} için düşülen eski not geri alındı."),
                        ),
                    };
                    push_note_sent_with_spans(
                        &mut sents_en,
                        &mut off_en,
                        &mut spans_en,
                        ret_en,
                        fid,
                        false,
                        &[(oe.clone(), oid, MentionKind::Canonical)],
                    );
                    push_note_sent_with_spans(
                        &mut sents_tr,
                        &mut off_tr,
                        &mut spans_tr,
                        ret_tr,
                        fid,
                        false,
                        &[(ot.clone(), oid, MentionKind::Canonical)],
                    );
                } else {
                    let f_err = next_fact_id;
                    next_fact_id += 1;
                    facts.push(FactRec {
                        id: f_err,
                        predicate: "reading_val".to_owned(),
                        subject: oid,
                        args: vec![("val".to_owned(), SemanticValue::Int(*wrong_val))],
                        polarity: Polarity::Positive,
                        modality: Modality::Actual,
                        tense: Tense::Past,
                        evidentiality: Evidentiality::Reported,
                        epistemic: EpistemicStatus::SourceSupportedClaim,
                        source_reliability: SourceReliability::UnverifiedReport,
                        source_id: Some("log:early".to_owned()),
                        bitemporal: BitemporalSpan {
                            valid_from: Some(TimePoint::Step(0)),
                            valid_until: Some(TimePoint::Step(step_num + 5)),
                            recorded_from: Some(TimePoint::Step(0)),
                            recorded_until: Some(TimePoint::Step(step_num)),
                            supersedes_fact_id: None,
                            revision_kind: RevisionKind::Initial,
                        },
                    });
                    let f_corr = next_fact_id;
                    next_fact_id += 1;
                    facts.push(FactRec {
                        id: f_corr,
                        predicate: "reading_val".to_owned(),
                        subject: oid,
                        args: vec![("val".to_owned(), SemanticValue::Int(*right_val))],
                        polarity: Polarity::Positive,
                        modality: Modality::Actual,
                        tense: Tense::Past,
                        evidentiality: Evidentiality::Direct,
                        epistemic: EpistemicStatus::SourceSupportedClaim,
                        source_reliability: SourceReliability::VerifiedReference,
                        source_id: Some("log:calibrated".to_owned()),
                        bitemporal: BitemporalSpan {
                            valid_from: Some(TimePoint::Step(0)),
                            valid_until: Some(TimePoint::Step(step_num + 5)),
                            recorded_from: Some(TimePoint::Step(step_num)),
                            recorded_until: None,
                            supersedes_fact_id: Some(f_err),
                            revision_kind: RevisionKind::Correction,
                        },
                    });
                    let oe = &entities[oid as usize].canonical;
                    let ot = &entities[oid as usize].aliases[0];
                    let bt_pick = if opts.lexical_verbs {
                        opts.verb_seed.wrapping_add(*wrong_val as usize) % 4
                    } else {
                        0
                    };
                    let (bt_en, bt_tr) = match bt_pick {
                        0 => (
                            format!("At step {step_num}, the reading for the {oe} was corrected from {wrong_val} to {right_val}."),
                            format!("{step_num}. adımda {ot} ölçümü {wrong_val} değerinden {right_val} değerine düzeltildi."),
                        ),
                        1 => (
                            format!("At step {step_num}, a calibration log revised the {oe} value from {wrong_val} to {right_val}."),
                            format!("{step_num}. adımda {ot} için kayıtlı değer {wrong_val} iken {right_val} olarak güncellendi."),
                        ),
                        2 => (
                            format!("At step {step_num}, the recorded figure for the {oe} changed from {wrong_val} to {right_val}."),
                            format!("{step_num}. adımda {ot} verisi {wrong_val} yerine {right_val} şeklinde revize edildi."),
                        ),
                        _ => (
                            format!("At step {step_num}, staff amended the {oe} log entry from {wrong_val} to {right_val}."),
                            format!("{step_num}. adımda {ot} defter kaydı {wrong_val} sayısından {right_val} sayısına düzeltildi."),
                        ),
                    };
                    push_note_sent_with_spans(
                        &mut sents_en,
                        &mut off_en,
                        &mut spans_en,
                        bt_en,
                        f_corr,
                        false,
                        &[(oe.clone(), oid, MentionKind::Canonical)],
                    );
                    push_note_sent_with_spans(
                        &mut sents_tr,
                        &mut off_tr,
                        &mut spans_tr,
                        bt_tr,
                        f_corr,
                        false,
                        &[(ot.clone(), oid, MentionKind::Canonical)],
                    );
                }
            }
            DagStep::SourceClaimNote { obj, conflicting } => {
                let oid = obj_base + *obj;
                let fid = next_fact_id;
                next_fact_id += 1;
                let (ep_s, rel, src) = if *conflicting {
                    (
                        EpistemicStatus::ConflictingClaims,
                        SourceReliability::Conflicting,
                        "source:conflict",
                    )
                } else {
                    (
                        EpistemicStatus::SourceSupportedClaim,
                        SourceReliability::VerifiedReference,
                        "source:report_a",
                    )
                };
                facts.push(FactRec {
                    id: fid,
                    predicate: "reported_tag".to_owned(),
                    subject: oid,
                    args: vec![("label".to_owned(), SemanticValue::Str(src.to_owned()))],
                    polarity: Polarity::Positive,
                    modality: Modality::Actual,
                    tense: Tense::Present,
                    evidentiality: Evidentiality::Reported,
                    epistemic: ep_s,
                    source_reliability: rel,
                    source_id: Some(src.to_owned()),
                    bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
                });
                source_claim_fids.push(fid);
                let oe = &entities[oid as usize].canonical;
                let ot = &entities[oid as usize].aliases[0];
                let er_pick = if opts.lexical_verbs {
                    opts.verb_seed.wrapping_add(*obj as usize) % 4
                } else {
                    0
                };
                let (er_en, er_tr) = if *conflicting {
                    match er_pick {
                        0 => (
                            format!("Two external reports conflicted on the {oe}."),
                            format!("İki dış rapor {ot} hakkında çelişti."),
                        ),
                        1 => (
                            format!("Outside sources disagreed about the {oe}."),
                            format!("Dış kaynaklar {ot} konusunda uyuşmadı."),
                        ),
                        2 => (
                            format!("Conflicting claims were filed regarding the {oe}."),
                            format!("{ot} üzerine çelişen iddialar bildirildi."),
                        ),
                        _ => (
                            format!("Independent memos contradicted each other on the {oe}."),
                            format!("Bağımsız notlar {ot} hakkında birbirini yalanladı."),
                        ),
                    }
                } else {
                    match er_pick {
                        0 => (
                            format!("An external report tagged the {oe}."),
                            format!("Bir dış rapor {ot} hakkında kayıt düştü."),
                        ),
                        1 => (
                            format!("An outside dispatch referenced the {oe}."),
                            format!("Bir dış bildirim {ot} nesnesine atıf yaptı."),
                        ),
                        2 => (
                            format!("A third-party log noted the {oe}."),
                            format!("Üçüncü taraf kaydı {ot} hakkında not ekledi."),
                        ),
                        _ => (
                            format!("A filed bulletin mentioned the {oe}."),
                            format!("Bir bülten {ot} hakkında bilgi paylaştı."),
                        ),
                    }
                };
                push_note_sent_with_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    er_en,
                    fid,
                    true,
                    &[(oe.clone(), oid, MentionKind::Canonical)],
                );
                push_note_sent_with_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    er_tr,
                    fid,
                    true,
                    &[(ot.clone(), oid, MentionKind::Canonical)],
                );
            }
            DagStep::CondTransition { .. }
            | DagStep::CondJoin { .. }
            | DagStep::CondBlockedDistractor { .. } => {}
        }
    }

    let text_en = sents_en.join(" ");
    let text_tr = sents_tr.join(" ");

    tags.sort_unstable();
    tags.dedup();

    let p_fid = cur_owner_fact[plan.primary_obj];
    let p_fact = facts.iter().find(|f| f.id == p_fid).cloned().unwrap();
    let p_owner_name = entities[owner_of_obj[plan.primary_obj] as usize].canonical.clone();
    let p_obj_en = &entities[(obj_base + plan.primary_obj as u32) as usize].canonical;
    let p_obj_tr = &entities[(obj_base + plan.primary_obj as u32) as usize].aliases[0];

    let (q_en, q_tr) = render_final_owner_query(p_obj_en, p_obj_tr, 0, opts);
    let mut queries = vec![EpisodeQuery {
        query_id: "q_primary".to_owned(),
        kind: QueryKind::FinalState,
        question_en: q_en,
        question_tr: Some(q_tr),
        expected_facts: vec![p_fact],
        expected_answer: Some(p_owner_name),
        expected_best_query_id: None,
    }];

    if let Some(sec_oi) = plan.secondary_obj {
        let sfid = cur_owner_fact[sec_oi];
        if let Some(sf) = facts.iter().find(|f| f.id == sfid).cloned() {
            let so_en = &entities[(obj_base + sec_oi as u32) as usize].canonical;
            let so_tr = &entities[(obj_base + sec_oi as u32) as usize].aliases[0];
            let (sq_en, sq_tr) = render_final_owner_query(so_en, so_tr, 1, opts);
            queries.push(EpisodeQuery {
                query_id: "q_branch_marker".to_owned(),
                kind: QueryKind::FinalState,
                question_en: sq_en,
                question_tr: Some(sq_tr),
                expected_facts: vec![sf],
                expected_answer: Some(entities[owner_of_obj[sec_oi] as usize].canonical.clone()),
                expected_best_query_id: None,
            });
        }
    }

    if let (Some(obs_ag), Some(bfid)) = (plan.observer_agent, obs_belief_fact)
        && let Some(bf) = facts.iter().find(|f| f.id == bfid).cloned()
    {
        let believed_holder_name = bf
            .args
            .iter()
            .find(|(k, _)| k == "holder")
            .and_then(|(_, v)| match v {
                SemanticValue::Entity(eid) => entities.get(*eid as usize).map(|e| e.canonical.clone()),
                _ => None,
            });
        let (bq_en, bq_tr) = render_agent_belief_query(
            &entities[obs_ag as usize].canonical,
            &entities[obs_ag as usize].aliases[0],
            p_obj_en,
            p_obj_tr,
            opts,
        );
        queries.push(EpisodeQuery {
            query_id: "q_agent_belief".to_owned(),
            kind: QueryKind::AgentBelief {
                holder_entity_id: obs_ag,
                valid_at: TimePoint::Step(plan.steps.len() as i64),
                recorded_at: TimePoint::Step(plan.steps.len() as i64),
            },
            question_en: bq_en,
            question_tr: Some(bq_tr),
            expected_facts: vec![bf],
            expected_answer: believed_holder_name,
            expected_best_query_id: None,
        });
    }

    let mut ep = WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: "lexq.world.dag_controlled".to_owned(),
        compound_tags: tags,
        entities,
        facts,
        events,
        observations,
        beliefs,
        info_trace: Vec::new(),
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_en".to_owned(),
                lang: Lang::En,
                text: text_en,
                style_tags: vec![
                    "dag_controlled".to_owned(),
                    "non_shortcuttable".to_owned(),
                    opts.style.style_tag().to_owned(),
                ],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: text_tr,
                style_tags: vec![
                    "dag_controlled".to_owned(),
                    "non_shortcuttable".to_owned(),
                    opts.style.style_tag().to_owned(),
                ],
                spans: spans_tr,
            },
        ],
        queries: Vec::new(),
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint: Some(format!("dag_{}_d{}", plan.topology.as_str(), plan.target_depth)),
            ambiguity_tags: Vec::new(),
            notes: vec!["DAG-first controlled-depth episode with verified minimal dependency".to_owned()],
        },
        domain_ext: None,
    };

    if has_bitemporal {
        let bt_facts: Vec<FactRec> = ep
            .facts_as_of(&TimePoint::Step(0), &TimePoint::Step(last_bitemp_step))
            .into_iter()
            .cloned()
            .collect();
        let ids_csv = bt_facts
            .iter()
            .map(|f| f.id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let bt_ans = format!("{} active facts (ids: {ids_csv})", bt_facts.len());
        let (btq_en, btq_tr) = match if opts.query_diversity {
            opts.query_seed % 4
        } else {
            0
        } {
            0 => (
                format!("Which facts were active for valid=0 as recorded at step {last_bitemp_step}?"),
                format!("{last_bitemp_step}. adımdaki kayda göre valid=0 için hangi olgular geçerliydi?"),
            ),
            1 => (
                format!("As recorded at step {last_bitemp_step}, which facts held for valid=0?"),
                format!("Adım {last_bitemp_step} kayıtlarına göre valid=0 anında hangi olgular aktifti?"),
            ),
            2 => (
                format!("List the facts valid at step 0 according to the record at step {last_bitemp_step}."),
                format!("{last_bitemp_step}. adımda bilinen kayda göre 0. adımda geçerli olgular hangileridir?"),
            ),
            _ => (
                format!("What facts applied at valid=0 under step {last_bitemp_step}'s record?"),
                format!("{last_bitemp_step}. adım kaydı altında valid=0 için geçerli olguları belirt."),
            ),
        };
        queries.push(EpisodeQuery {
            query_id: "q_bitemporal".to_owned(),
            kind: QueryKind::BitemporalAsOf {
                valid_at: TimePoint::Step(0),
                recorded_at: TimePoint::Step(last_bitemp_step),
            },
            question_en: btq_en,
            question_tr: Some(btq_tr),
            expected_facts: bt_facts,
            expected_answer: Some(bt_ans),
            expected_best_query_id: None,
        });
    }
    if !source_claim_fids.is_empty() {
        let claim_facts: Vec<FactRec> = source_claim_fids
            .iter()
            .filter_map(|&fid| ep.facts.iter().find(|f| f.id == fid).cloned())
            .collect();
        let statuses_csv = claim_facts
            .iter()
            .map(|f| f.epistemic.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let (epq_en, epq_tr) = match if opts.query_diversity {
            opts.query_seed % 4
        } else {
            0
        } {
            0 => (
                "What is the epistemic status of the external reports?",
                "Dış raporların epistemik durumu nedir?",
            ),
            1 => (
                "How should the external reports be classified epistemically?",
                "Dış raporlar epistemik açıdan nasıl sınıflandırılır?",
            ),
            2 => (
                "Which epistemic status applies to the external report records?",
                "Dış rapor kayıtları hangi epistemik statüdedir?",
            ),
            _ => (
                "Report the epistemic status assigned to external claims.",
                "Dış iddialara atanan epistemik durum nedir?",
            ),
        };
        queries.push(EpisodeQuery {
            query_id: "q_source_epistemic".to_owned(),
            kind: QueryKind::EpistemicStatus,
            question_en: epq_en.to_owned(),
            question_tr: Some(epq_tr.to_owned()),
            expected_facts: claim_facts,
            expected_answer: Some(statuses_csv),
            expected_best_query_id: None,
        });
    }
    ep.queries = queries;
    (ep, step_to_event_id)
}

fn realize_conditional_gate_plan(
    plan: &DagSimPlan,
    episode_id: u64,
    group_id: u64,
    contrasts: Vec<ContrastLink>,
    opts: RenderOpts,
) -> (WorldEpisode, BTreeMap<usize, u32>) {
    let mut entities: Vec<EntityNode> = Vec::with_capacity(plan.n_objects);
    for (i, (oidx, oe, ot)) in plan.obj_tuples.iter().enumerate() {
        entities.push(EntityNode {
            id: i as u32,
            kind: "gate".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: oe.clone(),
            aliases: vec![ot.clone()],
            external_ref: Some(format!("gate:{oidx}")),
        });
    }

    let mut facts: Vec<FactRec> = Vec::new();
    let mut events: Vec<EventRec> = Vec::new();
    let mut step_to_event_id: BTreeMap<usize, u32> = BTreeMap::new();
    let mut cur_level = vec![0u32; plan.n_objects];
    let mut cur_fact = vec![0u32; plan.n_objects];
    let mut next_fact_id = 1u32;
    let mut next_ev_id = 1u32;
    let mut sents_en: Vec<String> = Vec::new();
    let mut sents_tr: Vec<String> = Vec::new();
    let mut off_en = 0usize;
    let mut off_tr = 0usize;
    let mut spans_en: Vec<TextSpan> = Vec::new();
    let mut spans_tr: Vec<TextSpan> = Vec::new();

    for oi in 0..plan.n_objects {
        let fid = next_fact_id;
        next_fact_id += 1;
        facts.push(synthetic_fact(
            fid,
            "gate_level",
            oi as u32,
            vec![("level".to_owned(), SemanticValue::Int(0))],
            BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        ));
        cur_fact[oi] = fid;
        let oe = &entities[oi].canonical;
        let ot = &entities[oi].aliases[0];
        let (en_init, tr_init) = render_gate_opening_sentence(oe, ot, oi, opts);
        push_init_sent_with_spans(
            &mut sents_en,
            &mut off_en,
            &mut spans_en,
            en_init,
            fid,
            &[(oe.clone(), oi as u32, MentionKind::Canonical)],
        );
        push_init_sent_with_spans(
            &mut sents_tr,
            &mut off_tr,
            &mut spans_tr,
            tr_init,
            fid,
            &[(ot.clone(), oi as u32, MentionKind::Canonical)],
        );
    }

    let mut tags: Vec<String> = vec![
        "dag_controlled".to_owned(),
        "conditional_gate".to_owned(),
        format!("depth_{}", plan.target_depth),
    ];
    for p in &plan.extra_phenomena {
        // ConditionalGate only realizes NonCommittingGuard and CounterfactualSibling; never emit
        // unrealized phenomenon tags that would mislead CompoundOod or downstream consumers.
        if matches!(
            p,
            PhenomenonTag::NonCommittingGuard | PhenomenonTag::CounterfactualSibling
        ) {
            tags.push(p.as_str().to_owned());
        }
    }

    for (s_idx, step) in plan.steps.iter().enumerate() {
        let step_num = (s_idx + 1) as i64;
        match step {
            DagStep::CondTransition {
                gate_obj,
                expected_level,
                next_level,
            } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                let gi = *gate_obj as usize;
                let fires = gi < cur_level.len() && cur_level[gi] == *expected_level;
                let mut closed = Vec::new();
                let mut added = Vec::new();
                if fires {
                    let old_fid = cur_fact[gi];
                    if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_fid) {
                        old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                    }
                    closed.push(old_fid);
                    let nfid = next_fact_id;
                    next_fact_id += 1;
                    facts.push(synthetic_fact(
                        nfid,
                        "gate_level",
                        *gate_obj,
                        vec![("level".to_owned(), SemanticValue::Int(*next_level as i64))],
                        BitemporalSpan {
                            valid_from: Some(TimePoint::Step(step_num)),
                            valid_until: None,
                            recorded_from: Some(TimePoint::Step(step_num)),
                            recorded_until: None,
                            supersedes_fact_id: Some(old_fid),
                            revision_kind: RevisionKind::WorldUpdate,
                        },
                    ));
                    cur_fact[gi] = nfid;
                    cur_level[gi] = *next_level;
                    added.push(nfid);
                }
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "cond_transition".to_owned(),
                    roles: vec![
                        ("gate".to_owned(), SemanticValue::Entity(*gate_obj)),
                        ("expected".to_owned(), SemanticValue::Int(*expected_level as i64)),
                        ("next".to_owned(), SemanticValue::Int(*next_level as i64)),
                    ],
                    polarity: Polarity::Positive,
                    modality: if fires { Modality::Actual } else { Modality::Hypothetical },
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: fires,
                    added_fact_ids: added,
                    closed_fact_ids: closed,
                    unchanged_entity_ids: (0..plan.n_objects as u32)
                        .filter(|&id| !fires || id != *gate_obj)
                        .collect(),
                });
                let ge = &entities[gi].canonical;
                let gt = &entities[gi].aliases[0];
                let content_key =
                    (*gate_obj as usize) * 37 + (*expected_level as usize) * 7 + (*next_level as usize);
                let (en_s, tr_s, pr) = render_cond_transition_sentence(
                    step_num,
                    ge,
                    gt,
                    *expected_level,
                    *next_level,
                    opts,
                    content_key,
                );
                let pr_en_t: Vec<(&str, SpanTarget)> = pr
                    .into_iter()
                    .map(|(pe, _)| (pe, SpanTarget::Entity(*gate_obj)))
                    .collect();
                let pr_tr_t: Vec<(&str, SpanTarget)> = pr
                    .into_iter()
                    .map(|(_, pt)| (pt, SpanTarget::Entity(*gate_obj)))
                    .collect();
                let g_en_m = vec![(ge.clone(), *gate_obj, MentionKind::Canonical)];
                let g_tr_m = vec![(gt.clone(), *gate_obj, MentionKind::Canonical)];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &g_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &g_tr_m,
                );
            }
            DagStep::CondJoin {
                gate_a,
                req_a,
                gate_b,
                req_b,
                target_obj,
                target_level,
            } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                let ga = *gate_a as usize;
                let gb = *gate_b as usize;
                let ti = *target_obj as usize;
                let fires = ga < cur_level.len()
                    && gb < cur_level.len()
                    && ti < cur_level.len()
                    && cur_level[ga] == *req_a
                    && cur_level[gb] == *req_b;
                let mut closed = Vec::new();
                let mut added = Vec::new();
                if fires {
                    let old_tfid = cur_fact[ti];
                    if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_tfid) {
                        old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                    }
                    closed.push(old_tfid);
                    closed.push(cur_fact[ga]);
                    closed.push(cur_fact[gb]);
                    let nfid = next_fact_id;
                    next_fact_id += 1;
                    facts.push(synthetic_fact(
                        nfid,
                        "gate_level",
                        *target_obj,
                        vec![("level".to_owned(), SemanticValue::Int(*target_level as i64))],
                        BitemporalSpan {
                            valid_from: Some(TimePoint::Step(step_num)),
                            valid_until: None,
                            recorded_from: Some(TimePoint::Step(step_num)),
                            recorded_until: None,
                            supersedes_fact_id: Some(old_tfid),
                            revision_kind: RevisionKind::WorldUpdate,
                        },
                    ));
                    cur_fact[ti] = nfid;
                    cur_level[ti] = *target_level;
                    added.push(nfid);
                }
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "cond_join".to_owned(),
                    roles: vec![
                        ("gate_a".to_owned(), SemanticValue::Entity(*gate_a)),
                        ("req_a".to_owned(), SemanticValue::Int(*req_a as i64)),
                        ("gate_b".to_owned(), SemanticValue::Entity(*gate_b)),
                        ("req_b".to_owned(), SemanticValue::Int(*req_b as i64)),
                        ("target".to_owned(), SemanticValue::Entity(*target_obj)),
                        ("target_level".to_owned(), SemanticValue::Int(*target_level as i64)),
                    ],
                    polarity: Polarity::Positive,
                    modality: if fires { Modality::Actual } else { Modality::Hypothetical },
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: fires,
                    added_fact_ids: added,
                    closed_fact_ids: closed,
                    unchanged_entity_ids: (0..plan.n_objects as u32)
                        .filter(|&id| !fires || id != *target_obj)
                        .collect(),
                });
                let gae = &entities[ga].canonical;
                let gbe = &entities[gb].canonical;
                let te = &entities[ti].canonical;
                let gat = &entities[ga].aliases[0];
                let gbt = &entities[gb].aliases[0];
                let tt = &entities[ti].aliases[0];
                let content_key =
                    (*gate_a as usize) * 41 + (*gate_b as usize) * 19 + (*target_obj as usize);
                let (en_s, tr_s, pr) = render_cond_join_sentence(
                    step_num,
                    gae,
                    gbe,
                    te,
                    gat,
                    gbt,
                    tt,
                    *req_a,
                    *req_b,
                    *target_level,
                    opts,
                    content_key,
                );
                let pr_en_t: Vec<(&str, SpanTarget)> = pr
                    .into_iter()
                    .map(|(pe, _)| (pe, SpanTarget::Entity(*target_obj)))
                    .collect();
                let pr_tr_t: Vec<(&str, SpanTarget)> = pr
                    .into_iter()
                    .map(|(_, pt)| (pt, SpanTarget::Entity(*target_obj)))
                    .collect();
                let cj_en_m = vec![
                    (gae.clone(), *gate_a, MentionKind::Canonical),
                    (gbe.clone(), *gate_b, MentionKind::Canonical),
                    (te.clone(), *target_obj, MentionKind::Canonical),
                ];
                let cj_tr_m = vec![
                    (gat.clone(), *gate_a, MentionKind::Canonical),
                    (gbt.clone(), *gate_b, MentionKind::Canonical),
                    (tr_accusative(tt, false), *target_obj, MentionKind::Inflected),
                    (tt.clone(), *target_obj, MentionKind::Canonical),
                ];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &cj_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &cj_tr_m,
                );
            }
            DagStep::CondBlockedDistractor {
                gate_obj,
                expected_level,
                next_level,
            } => {
                let ev_id = next_ev_id;
                next_ev_id += 1;
                step_to_event_id.insert(s_idx, ev_id);
                let gi = *gate_obj as usize;
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "cond_transition".to_owned(),
                    roles: vec![
                        ("gate".to_owned(), SemanticValue::Entity(*gate_obj)),
                        ("expected".to_owned(), SemanticValue::Int(*expected_level as i64)),
                        ("next".to_owned(), SemanticValue::Int(*next_level as i64)),
                    ],
                    polarity: Polarity::Positive,
                    modality: Modality::Hypothetical,
                    tense: Tense::Past,
                    evidentiality: if opts.reported {
                        Evidentiality::Reported
                    } else {
                        Evidentiality::Direct
                    },
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: false,
                    added_fact_ids: Vec::new(),
                    closed_fact_ids: Vec::new(),
                    unchanged_entity_ids: (0..plan.n_objects as u32).collect(),
                });
                tags.push("non_committing_guard".to_owned());
                let ge = &entities[gi].canonical;
                let gt = &entities[gi].aliases[0];
                let content_key =
                    (*gate_obj as usize) * 37 + (*expected_level as usize) * 7 + (*next_level as usize);
                let (en_s, tr_s, pr) = render_cond_transition_sentence(
                    step_num,
                    ge,
                    gt,
                    *expected_level,
                    *next_level,
                    opts,
                    content_key,
                );
                let pr_en_t: Vec<(&str, SpanTarget)> = pr
                    .into_iter()
                    .map(|(pe, _)| (pe, SpanTarget::Entity(*gate_obj)))
                    .collect();
                let pr_tr_t: Vec<(&str, SpanTarget)> = pr
                    .into_iter()
                    .map(|(_, pt)| (pt, SpanTarget::Entity(*gate_obj)))
                    .collect();
                let g_en_m = vec![(ge.clone(), *gate_obj, MentionKind::Canonical)];
                let g_tr_m = vec![(gt.clone(), *gate_obj, MentionKind::Canonical)];
                push_event_sent_with_entity_spans(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    ev_id,
                    &pr_en_t,
                    &g_en_m,
                );
                push_event_sent_with_entity_spans(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    ev_id,
                    &pr_tr_t,
                    &g_tr_m,
                );
            }
            _ => {}
        }
    }

    let text_en = sents_en.join(" ");
    let text_tr = sents_tr.join(" ");

    tags.sort_unstable();
    tags.dedup();
    let p_fact = facts.iter().find(|f| f.id == cur_fact[0]).cloned().unwrap();
    let p_en = entities[0].canonical.clone();
    let p_tr = entities[0].aliases[0].clone();
    let ep = WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: "lexq.world.dag_controlled".to_owned(),
        compound_tags: tags,
        entities,
        facts,
        events,
        observations: Vec::new(),
        beliefs: Vec::new(),
        info_trace: Vec::new(),
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_en".to_owned(),
                lang: Lang::En,
                text: text_en,
                style_tags: vec![
                    "dag_controlled".to_owned(),
                    "conditional_gate".to_owned(),
                    opts.style.style_tag().to_owned(),
                ],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: text_tr,
                style_tags: vec![
                    "dag_controlled".to_owned(),
                    "conditional_gate".to_owned(),
                    opts.style.style_tag().to_owned(),
                ],
                spans: spans_tr,
            },
        ],
        queries: vec![{
            let (gq_en, gq_tr) = render_final_gate_query(&p_en, &p_tr, opts);
            EpisodeQuery {
                query_id: "q_primary".to_owned(),
                kind: QueryKind::FinalState,
                question_en: gq_en,
                question_tr: Some(gq_tr),
                expected_facts: vec![p_fact],
                expected_answer: Some(format!("level_{}", cur_level[0])),
                expected_best_query_id: None,
            }
        }],
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint: Some(format!("dag_conditional_gate_d{}", plan.target_depth)),
            ambiguity_tags: Vec::new(),
            notes: vec!["Precondition-gated conditional dependency world with exact universal minimality".to_owned()],
        },
        domain_ext: None,
    };
    (ep, step_to_event_id)
}

/// Builds a DAG-first episode group (root + optional counterfactual sibling via deterministic re-simulation).
#[allow(clippy::too_many_arguments)]
pub fn build_dag_first_world_group(
    topology: TopologyKind,
    target_depth: usize,
    distractor_count: usize,
    extra_phenomena: &[PhenomenonTag],
    include_contrasts: bool,
    group_id: u64,
    base_ep_id: u64,
    rng: &mut SplitMix64,
) -> (Vec<WorldEpisode>, DagSimPlan) {
    let var = VarianceControls {
        counterfactual_rate: if include_contrasts { 1.0 } else { 0.0 },
        ..VarianceControls::default()
    };
    build_dag_first_world_group_with_variance(
        topology,
        target_depth,
        distractor_count,
        extra_phenomena,
        &var,
        group_id,
        base_ep_id,
        rng,
    )
}

fn helper_obj_owner_at_step(plan: &DagSimPlan, end_step_inclusive: usize, obj_idx: usize) -> u32 {
    let mut active = vec![false; plan.steps.len()];
    for a in active.iter_mut().take(end_step_inclusive + 1) {
        *a = true;
    }
    simulate_obj_owner_masked(plan, &active, obj_idx)
}

fn helper_owner_at_step(plan: &DagSimPlan, end_step_inclusive: usize) -> u32 {
    helper_obj_owner_at_step(plan, end_step_inclusive, plan.primary_obj)
}

fn helper_cond_levels_at_step(plan: &DagSimPlan, end_step_inclusive: usize) -> (u32, u32) {
    let mut active = vec![false; plan.steps.len()];
    for a in active.iter_mut().take(end_step_inclusive + 1) {
        *a = true;
    }
    let lv1 = if plan.n_objects > 1 {
        simulate_cond_gate_from_init(plan, &active, &plan.init_owners, 1)
    } else {
        0
    };
    let lv2 = if plan.n_objects > 2 {
        simulate_cond_gate_from_init(plan, &active, &plan.init_owners, 2)
    } else {
        0
    };
    (lv1, lv2)
}

fn build_equifinal_swap_plan(
    plan: &DagSimPlan,
    rng: &mut SplitMix64,
) -> Option<(DagSimPlan, usize)> {
    let all_on = vec![true; plan.steps.len()];

    // Case 1: ConditionalGate — swap adjacent independent gate-1 / gate-2 transitions
    if plan.topology == TopologyKind::ConditionalGate {
        let root_final = simulate_cond_gate_from_init(plan, &all_on, &plan.init_owners, plan.primary_obj);
        for i in 0..plan.steps.len().saturating_sub(1) {
            let indep = matches!(
                (&plan.steps[i], &plan.steps[i + 1]),
                (
                    DagStep::CondTransition { gate_obj: 1, .. },
                    DagStep::CondTransition { gate_obj: 2, .. }
                ) | (
                    DagStep::CondTransition { gate_obj: 2, .. },
                    DagStep::CondTransition { gate_obj: 1, .. }
                )
            );
            if !indep {
                continue;
            }
            let mut p_eq = plan.clone();
            p_eq.steps.swap(i, i + 1);
            let eq_final = simulate_cond_gate_from_init(&p_eq, &all_on, &p_eq.init_owners, p_eq.primary_obj);
            if eq_final == root_final
                && helper_cond_levels_at_step(&p_eq, i) != helper_cond_levels_at_step(plan, i)
            {
                return Some((p_eq, i));
            }
        }
        return None;
    }

    // Case 2: ForkJoin / BranchingTree — try rerouting Branch 1, else swap disjoint branch steps
    if matches!(plan.topology, TopologyKind::ForkJoin | TopologyKind::BranchingTree) {
        let root_final = simulate_obj_owner_masked(plan, &all_on, plan.primary_obj);
        let b1_idxs: Vec<usize> = plan
            .steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                DagStep::Swap { u, v, non_committing: None, .. } if *u < 3 && *v < 3 => Some(i),
                _ => None,
            })
            .collect();
        if b1_idxs.len() >= 2 {
            let first_bi = b1_idxs[0];
            let orig_mid1 = helper_owner_at_step(plan, first_bi);
            let last_bi = *b1_idxs.last().unwrap();
            let h0 = helper_owner_at_step(plan, last_bi);
            let d1 = b1_idxs.len();
            let mid_cands: Vec<u32> = (0u32..3)
                .filter(|&a| a != 0 && a != orig_mid1 && (d1 >= 3 || a != h0))
                .collect();
            for _ in 0..32 {
                if mid_cands.is_empty() {
                    break;
                }
                let mid1 = mid_cands[rng.gen_range_usize(mid_cands.len())];
                let mut seq = Vec::with_capacity(d1);
                seq.push((0u32, mid1));
                let mut cur = mid1;
                let mut prev = 0u32;
                let mut ok = true;
                for step_k in 1..(d1 - 1) {
                    let mut cands: Vec<u32> = (0u32..3).filter(|&a| a != cur && a != prev).collect();
                    if step_k + 1 == d1 - 1 {
                        cands.retain(|&a| a != h0);
                    }
                    if cands.is_empty() {
                        ok = false;
                        break;
                    }
                    let nxt = cands[rng.gen_range_usize(cands.len())];
                    seq.push((cur, nxt));
                    prev = cur;
                    cur = nxt;
                }
                if ok && cur != h0 {
                    seq.push((cur, h0));
                    if seq.len() == d1 {
                        for pair in &mut seq {
                            if rng.gen_bool() {
                                *pair = (pair.1, pair.0);
                            }
                        }
                        let mut p_eq = plan.clone();
                        for (k, &bi) in b1_idxs.iter().enumerate() {
                            if let DagStep::Swap { u, v, .. } = &mut p_eq.steps[bi] {
                                *u = seq[k].0;
                                *v = seq[k].1;
                            }
                        }
                        if simulate_obj_owner_masked(&p_eq, &all_on, p_eq.primary_obj) == root_final
                            && helper_owner_at_step(&p_eq, first_bi) != orig_mid1
                        {
                            return Some((p_eq, first_bi));
                        }
                    }
                }
            }
        }
        // Fallback guaranteed across all d >= 2 ForkJoin/BranchingTree: swap adjacent disjoint branch steps!
        for i in 0..plan.steps.len().saturating_sub(1) {
            let disjoint = match (&plan.steps[i], &plan.steps[i + 1]) {
                (
                    DagStep::Swap { u: u1, v: v1, non_committing: None, .. },
                    DagStep::Swap { u: u2, v: v2, non_committing: None, .. },
                ) => (*u1 < 3 && *v1 < 3 && *u2 >= 3 && *v2 >= 3)
                    || (*u1 >= 3 && *v1 >= 3 && *u2 < 3 && *v2 < 3),
                _ => false,
            };
            if !disjoint {
                continue;
            }
            let mut p_eq = plan.clone();
            p_eq.steps.swap(i, i + 1);
            let eq_final = simulate_obj_owner_masked(&p_eq, &all_on, p_eq.primary_obj);
            let s1 = (
                helper_obj_owner_at_step(plan, i, 0),
                helper_obj_owner_at_step(plan, i, 1),
            );
            let s2 = (
                helper_obj_owner_at_step(&p_eq, i, 0),
                helper_obj_owner_at_step(&p_eq, i, 1),
            );
            if eq_final == root_final && s1 != s2 {
                return Some((p_eq, i));
            }
        }
        return None;
    }

    // Case 3: LinearChain / CycleReturn / NestedEpistemic
    let backbone_idxs: Vec<usize> = plan
        .steps
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            if matches!(s, DagStep::Swap { non_committing: None, .. }) {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let d = backbone_idxs.len();
    if d < 2 || plan.n_agents < 4 {
        return None;
    }
    let hi = match plan.topology {
        TopologyKind::NestedEpistemic => plan.observer_agent.unwrap_or(4).min(plan.n_agents as u32),
        _ => 4u32.min(plan.n_agents as u32),
    };
    if hi < 4 {
        return None;
    }

    let init_carrier = plan.init_owners[plan.primary_obj];
    let final_carrier = simulate_obj_owner_masked(plan, &all_on, plan.primary_obj);
    let first_bi = backbone_idxs[0];
    let orig_mid1 = helper_owner_at_step(plan, first_bi);

    let mut chosen_seq: Option<Vec<(u32, u32)>> = None;
    if d == 2 {
        let alts: Vec<u32> = (0..hi)
            .filter(|&a| a != init_carrier && a != orig_mid1 && a != final_carrier)
            .collect();
        if let Some(&mid1) = alts.get(rng.gen_range_usize(alts.len().max(1))) {
            chosen_seq = Some(vec![(init_carrier, mid1), (mid1, final_carrier)]);
        }
    } else {
        let mid_cands: Vec<u32> = (0..hi)
            .filter(|&a| a != init_carrier && a != orig_mid1)
            .collect();
        for _ in 0..64 {
            if mid_cands.is_empty() {
                break;
            }
            let mid1 = mid_cands[rng.gen_range_usize(mid_cands.len())];
            let mut seq = Vec::with_capacity(d);
            seq.push((init_carrier, mid1));
            let mut cur = mid1;
            let mut prev = init_carrier;
            let mut ok = true;
            for step_k in 1..(d - 1) {
                let mut cands: Vec<u32> = (0..hi).filter(|&a| a != cur && a != prev).collect();
                if step_k + 1 == d - 1 {
                    cands.retain(|&a| a != final_carrier);
                }
                if cands.is_empty() {
                    ok = false;
                    break;
                }
                let nxt = cands[rng.gen_range_usize(cands.len())];
                seq.push((cur, nxt));
                prev = cur;
                cur = nxt;
            }
            if ok && cur != final_carrier {
                seq.push((cur, final_carrier));
                if seq.len() == d {
                    chosen_seq = Some(seq);
                    break;
                }
            }
        }
    }

    let mut seq = chosen_seq?;
    for pair in &mut seq {
        if rng.gen_bool() {
            *pair = (pair.1, pair.0);
        }
    }

    let mut p_eq = plan.clone();
    let last_k = d - 1;
    for (k, &bi) in backbone_idxs.iter().enumerate() {
        let (nu, nv) = seq[k];
        if let DagStep::Swap {
            u,
            v,
            asymmetric_viewers,
            nested_for,
            ..
        } = &mut p_eq.steps[bi]
        {
            *u = nu;
            *v = nv;
            if asymmetric_viewers.is_some() {
                *asymmetric_viewers = Some(vec![nu, nv]);
            }
            if nested_for.is_some() {
                if let Some(obs) = plan.observer_agent {
                    *nested_for = Some((nu, obs));
                }
            } else if plan.topology == TopologyKind::NestedEpistemic
                && k == last_k
                && let Some(obs) = plan.observer_agent
            {
                *asymmetric_viewers = Some(vec![nu, nv]);
                *nested_for = Some((nu, obs));
            }
        }
    }
    let eq_final = simulate_obj_owner_masked(&p_eq, &all_on, p_eq.primary_obj);
    let eq_mid1 = helper_owner_at_step(&p_eq, first_bi);
    if eq_final == final_carrier && eq_mid1 != orig_mid1 {
        Some((p_eq, first_bi))
    } else {
        None
    }
}

fn attach_mid_state_query(
    ep: &mut WorldEpisode,
    plan: &DagSimPlan,
    mid_step_idx: usize,
    opts: RenderOpts,
) {
    let step_num = (mid_step_idx + 1) as i64;
    let tp = TimePoint::Step(step_num);
    let mid_facts: Vec<FactRec> = ep.facts_as_of(&tp, &tp).into_iter().cloned().collect();
    let pick = if opts.query_diversity {
        opts.query_seed
    } else {
        0
    };
    let (question_en, question_tr, expected_answer) = match plan.topology {
        TopologyKind::ConditionalGate => {
            let (lv1, lv2) = helper_cond_levels_at_step(plan, mid_step_idx);
            let (qe, qt) = match pick % 4 {
                0 => (
                    format!("What were the levels of the two input gates right after step {step_num}?"),
                    format!("{step_num}. adımdan hemen sonra iki giriş kapısının seviyeleri neydi?"),
                ),
                1 => (
                    format!("Right after step {step_num}, at what levels stood the two input gates?"),
                    format!("Adım {step_num} tamamlandığında iki giriş kapısı hangi seviyelerdeydi?"),
                ),
                2 => (
                    format!("As of step {step_num}, report the levels of both input gates."),
                    format!("{step_num}. adım itibarıyla her iki giriş kapısının seviyeleri nedir?"),
                ),
                _ => (
                    format!("Following step {step_num}, what were the two input gates' levels?"),
                    format!("{step_num}. adımı takiben iki giriş kapısının seviye değerleri neydi?"),
                ),
            };
            (qe, qt, format!("gate1=level_{lv1},gate2=level_{lv2}"))
        }
        TopologyKind::ForkJoin | TopologyKind::BranchingTree => {
            let h0 = helper_obj_owner_at_step(plan, mid_step_idx, 0);
            let h1 = helper_obj_owner_at_step(plan, mid_step_idx, 1);
            let h0_nm = ep.entities[h0 as usize].canonical.clone();
            let h1_nm = ep.entities[h1 as usize].canonical.clone();
            let o0_en = &ep.entities[plan.n_agents].canonical;
            let o1_en = &ep.entities[plan.n_agents + 1].canonical;
            let o0_tr = &ep.entities[plan.n_agents].aliases[0];
            let o1_tr = &ep.entities[plan.n_agents + 1].aliases[0];
            let (qe, qt) = match pick % 4 {
                0 => (
                    format!("Who held the {o0_en} and the {o1_en} right after step {step_num}?"),
                    format!("{step_num}. adımdan hemen sonra {o0_tr} ve {o1_tr} kimdeydi?"),
                ),
                1 => (
                    format!("Right after step {step_num}, who had the {o0_en} and the {o1_en}?"),
                    format!("Adım {step_num} sonunda {o0_tr} ile {o1_tr} kimlerin elindeydi?"),
                ),
                2 => (
                    format!("As of step {step_num}, who possessed the {o0_en} and the {o1_en}?"),
                    format!("{step_num}. adım itibarıyla {o0_tr} ve {o1_tr} kimlerde bulunuyordu?"),
                ),
                _ => (
                    format!("Following step {step_num}, who carried the {o0_en} and the {o1_en}?"),
                    format!("{step_num}. adımı takiben {o0_tr} ve {o1_tr} kimin üzerindeydi?"),
                ),
            };
            (qe, qt, format!("obj0={h0_nm},obj1={h1_nm}"))
        }
        _ => {
            let holder_id = helper_owner_at_step(plan, mid_step_idx);
            let holder_name = ep.entities[holder_id as usize].canonical.clone();
            let obj_ent_id = plan.n_agents + plan.primary_obj;
            let obj_en = ep.entities[obj_ent_id].canonical.clone();
            let obj_tr = ep.entities[obj_ent_id].aliases[0].clone();
            let (qe, qt) = match pick % 5 {
                0 => (
                    format!("Who held the {obj_en} right after step {step_num}?"),
                    format!("{step_num}. adımdan hemen sonra {obj_tr} kimdeydi?"),
                ),
                1 => (
                    format!("Right after step {step_num}, who had the {obj_en}?"),
                    format!("Adım {step_num} bittiğinde {obj_tr} kimin elindeydi?"),
                ),
                2 => (
                    format!("As of step {step_num}, who was holding the {obj_en}?"),
                    format!("{step_num}. adım itibarıyla {obj_tr} kimde bulunuyordu?"),
                ),
                3 => (
                    format!("Following step {step_num}, who possessed the {obj_en}?"),
                    format!("{step_num}. adımı takiben {obj_tr} kimdeydi?"),
                ),
                _ => (
                    format!("At step {step_num}, which person held the {obj_en}?"),
                    format!("{step_num}. adımda {obj_tr} hangi kişideydi?"),
                ),
            };
            (qe, qt, holder_name)
        }
    };
    ep.queries.push(EpisodeQuery {
        query_id: "q_mid_state".to_owned(),
        kind: QueryKind::BitemporalAsOf {
            valid_at: tp.clone(),
            recorded_at: tp,
        },
        question_en,
        question_tr: Some(question_tr),
        expected_facts: mid_facts,
        expected_answer: Some(expected_answer),
        expected_best_query_id: None,
    });
}

/// Builds a DAG-first episode group with independent orthogonal Stage 2D variance controls
/// (syntactic/lexical surface diversity, epistemic/visibility overlays, counterfactual twins,
/// BoW-invariant order-permutation pairs, and equifinal same-answer pairs).
#[allow(clippy::too_many_arguments)]
pub fn build_dag_first_world_group_with_variance(
    topology: TopologyKind,
    target_depth: usize,
    distractor_count: usize,
    extra_phenomena: &[PhenomenonTag],
    variance: &VarianceControls,
    group_id: u64,
    base_ep_id: u64,
    rng: &mut SplitMix64,
) -> (Vec<WorldEpisode>, DagSimPlan) {
    let mut plan = build_dag_sim_plan(topology, target_depth, distractor_count, extra_phenomena, rng);

    // Strictly decoupled child RNG streams so changing one variance axis never perturbs another.
    let base_mix = rng.next_u64();
    let mut rng_syn = SplitMix64::from_coords(base_mix, 1, group_id, 0x51A7);
    let mut rng_epi = SplitMix64::from_coords(base_mix, 2, group_id, 0xE915);
    let mut rng_cf = SplitMix64::from_coords(base_mix, 3, group_id, 0xCF01);
    let mut rng_min = SplitMix64::from_coords(base_mix, 4, group_id, 0xA1B2);
    let mut rng_ent = SplitMix64::from_coords(base_mix, 5, group_id, 0xE471);
    let mut rng_ovl = SplitMix64::from_coords(base_mix, 6, group_id, 0x07E7);

    // 0. Variable-length / multiword entity axis (strictly decoupled RNG stream)
    let mw_rate = sanitize_unit(variance.multiword_entity_rate);
    let ovl_rate = sanitize_unit(variance.entity_name_overlap_rate);
    if mw_rate > 0.0 {
        for (a_en, a_tr) in &mut plan.actor_names {
            if ((rng_ent.next_u64() as f64) / (u64::MAX as f64)) < mw_rate {
                let (te, tt) = ACTOR_TITLES[rng_ent.gen_range_usize(ACTOR_TITLES.len())];
                *a_en = format!("{te} {a_en}");
                *a_tr = format!("{tt} {a_tr}");
            }
        }
        let mut used_en: Vec<String> = plan.obj_tuples.iter().map(|(_, e, _)| e.clone()).collect();
        let mut used_tr: Vec<String> = plan.obj_tuples.iter().map(|(_, _, t)| t.clone()).collect();
        for oi in 0..plan.obj_tuples.len() {
            if ((rng_ent.next_u64() as f64) / (u64::MAX as f64)) < mw_rate {
                let pool = if rng_ent.gen_bool() {
                    OBJECTS_1WORD
                } else {
                    OBJECTS_3WORD
                };
                let start = rng_ent.gen_range_usize(pool.len());
                let mut picked = None;
                for off in 0..pool.len() {
                    let (oe, ot) = pool[(start + off) % pool.len()];
                    let conflict = (0..used_en.len()).any(|j| {
                        j != oi
                            && if ovl_rate > 0.0 {
                                used_en[j].eq_ignore_ascii_case(oe)
                                    || used_tr[j].eq_ignore_ascii_case(ot)
                            } else {
                                objects_overlap(&used_en[j], oe) || objects_overlap(&used_tr[j], ot)
                            }
                    });
                    if !conflict {
                        picked = Some((oe, ot));
                        break;
                    }
                }
                if let Some((oe, ot)) = picked {
                    plan.obj_tuples[oi].1 = oe.to_owned();
                    plan.obj_tuples[oi].2 = ot.to_owned();
                    used_en[oi] = oe.to_owned();
                    used_tr[oi] = ot.to_owned();
                }
            }
        }
    }

    // 0b. Orthogonal entity-name overlap axis: when ovl_rate > 0.0, intentionally introduce
    // realistic substring / shared-head-noun pairs (e.g. "wooden compass" + "carved wooden compass"
    // or "red book" + "book") on secondary objects using an independent RNG stream.
    if ovl_rate > 0.0 && plan.obj_tuples.len() >= 2 {
        let combined: Vec<(&str, &str)> = OBJECTS_1WORD
            .iter()
            .chain(OBJECTS_3WORD.iter())
            .chain(OBJECTS_BILINGUAL.iter())
            .copied()
            .collect();
        for oi in 1..plan.obj_tuples.len() {
            if ((rng_ovl.next_u64() as f64) / (u64::MAX as f64)) < ovl_rate {
                let target_j = rng_ovl.gen_range_usize(oi);
                let ref_en = plan.obj_tuples[target_j].1.clone();
                let ref_tr = plan.obj_tuples[target_j].2.clone();
                let start = rng_ovl.gen_range_usize(combined.len());
                let mut picked = None;
                for off in 0..combined.len() {
                    let (oe, ot) = combined[(start + off) % combined.len()];
                    if oe.eq_ignore_ascii_case(&ref_en) || ot.eq_ignore_ascii_case(&ref_tr) {
                        continue;
                    }
                    let exact_dup = (0..plan.obj_tuples.len()).any(|j| {
                        j != oi
                            && (plan.obj_tuples[j].1.eq_ignore_ascii_case(oe)
                                || plan.obj_tuples[j].2.eq_ignore_ascii_case(ot))
                    });
                    if !exact_dup && (objects_overlap(&ref_en, oe) || objects_overlap(&ref_tr, ot)) {
                        picked = Some((oe, ot));
                        break;
                    }
                }
                if let Some((oe, ot)) = picked {
                    plan.obj_tuples[oi].1 = oe.to_owned();
                    plan.obj_tuples[oi].2 = ot.to_owned();
                }
            }
        }
    }

    // 1. Syntactic/lexical axis (independent of epistemic and counterfactual axes)
    let active_styles: &[SyntacticStyle] = if variance.syntactic_styles.is_empty() {
        &[SyntacticStyle::Canonical]
    } else {
        &variance.syntactic_styles
    };
    let mut style = active_styles[rng_syn.gen_range_usize(active_styles.len())];
    let pr_rate = sanitize_unit(variance.pronoun_coref_rate);
    if pr_rate > 0.0 && ((rng_syn.next_u64() as f64) / (u64::MAX as f64)) < pr_rate {
        style = SyntacticStyle::PronounCoref;
    }
    let verb_seed = rng_syn.next_u64() as usize;
    let opening_seed = rng_syn.next_u64() as usize;
    let query_seed = rng_syn.next_u64() as usize;

    // 2. Epistemic axis (independent of syntactic and counterfactual axes)
    let ep_rate = sanitize_unit(variance.epistemic_rate);
    let enable_epistemic =
        ep_rate > 0.0 && ((rng_epi.next_u64() as f64) / (u64::MAX as f64)) < ep_rate;
    let mut reported = false;
    if enable_epistemic
        && variance.allow_asymmetric_visibility
        && !matches!(
            plan.topology,
            TopologyKind::NestedEpistemic | TopologyKind::ConditionalGate
        )
        && let Some(last_swap) = plan
            .steps
            .iter_mut()
            .rev()
            .find(|s| matches!(s, DagStep::Swap { non_committing: None, asymmetric_viewers: None, .. }))
        && let DagStep::Swap {
            u,
            v,
            asymmetric_viewers,
            ..
        } = last_swap
    {
        *asymmetric_viewers = Some(vec![*u, *v]);
    }
    if let Some(ev_r) = variance.evidential_prefix_rate {
        let r = sanitize_unit(ev_r);
        reported = r > 0.0 && ((rng_epi.next_u64() as f64) / (u64::MAX as f64)) < r;
    } else if enable_epistemic && variance.allow_reported_evidentiality {
        reported = true;
    }
    let add_bitemp = if let Some(bt_r) = variance.bitemporal_note_rate {
        let r = sanitize_unit(bt_r);
        r > 0.0 && ((rng_epi.next_u64() as f64) / (u64::MAX as f64)) < r
    } else {
        enable_epistemic && variance.allow_bitemporal_overlay
    };
    if add_bitemp
        && plan.topology != TopologyKind::ConditionalGate
        && !plan
            .steps
            .iter()
            .any(|s| matches!(s, DagStep::BitemporalNote { .. }))
    {
        let wv = 10 + rng_epi.gen_range_usize(20) as i64;
        plan.steps.push(DagStep::BitemporalNote {
            obj: 0,
            wrong_val: wv,
            right_val: wv + 1 + rng_epi.gen_range_usize(10) as i64,
            is_retraction: false,
        });
    }
    let add_ext_rep = if let Some(er_r) = variance.external_report_rate {
        let r = sanitize_unit(er_r);
        r > 0.0 && ((rng_epi.next_u64() as f64) / (u64::MAX as f64)) < r
    } else {
        enable_epistemic && variance.allow_source_claim_overlay
    };
    if add_ext_rep
        && plan.topology != TopologyKind::ConditionalGate
        && !plan
            .steps
            .iter()
            .any(|s| matches!(s, DagStep::SourceClaimNote { .. }))
    {
        plan.steps.push(DagStep::SourceClaimNote {
            obj: 0,
            conflicting: rng_epi.gen_bool(),
        });
    }

    let opts = RenderOpts {
        style,
        lexical_verbs: variance.lexical_verb_diversity,
        verb_seed,
        reported,
        opening_diversity: variance.opening_style_diversity,
        opening_seed,
        query_diversity: variance.query_paraphrase_diversity,
        query_seed,
    };

    // Optional anti-recency tail swaps calibrated to exact equilibrium (0: 50%, 1: 25%, 2: 25%):
    // keeps P(final carrier in last swap) near 0.50 (2/4 uniform for 4 active agents) so neither
    // positive recency (pick_last) nor inverse recency (elim_last) creates a shortcut.
    if variance.anti_recency_tail_swaps
        && matches!(
            plan.topology,
            TopologyKind::LinearChain | TopologyKind::CycleReturn | TopologyKind::NestedEpistemic
        )
        && plan.n_agents >= 4
    {
        let pre_all_on = vec![true; plan.steps.len()];
        let fc = simulate_obj_owner_masked(&plan, &pre_all_on, plan.primary_obj);
        let hi = match plan.topology {
            TopologyKind::NestedEpistemic => {
                plan.observer_agent.unwrap_or(4).min(plan.n_agents as u32)
            }
            _ => 4u32.min(plan.n_agents as u32),
        };
        let idle_active: Vec<u32> = (0..hi).filter(|&a| a != fc).collect();
        if idle_active.len() >= 2 {
            let tail_roll = rng_min.gen_range_usize(4);
            let k_tail = match tail_roll {
                0 | 1 => 0usize, // 50%: final carrier remains in last swap (exact 2/4 uniform equilibrium)
                2 => 1usize,     // 25%: 1 non-carrier tail swap
                _ => 2usize,     // 25%: 2 non-carrier tail swaps (breaks 2nd-to-last shortcut too)
            };
            let mut prev_pair: Option<(u32, u32)> = None;
            for _ in 0..k_tail {
                let mut i0 = rng_min.gen_range_usize(idle_active.len());
                let mut i1 =
                    (i0 + 1 + rng_min.gen_range_usize(idle_active.len() - 1)) % idle_active.len();
                let (mut u, mut v) = if rng_min.gen_bool() {
                    (idle_active[i0], idle_active[i1])
                } else {
                    (idle_active[i1], idle_active[i0])
                };
                if idle_active.len() >= 3
                    && let Some((pu, pv)) = prev_pair
                    && ((u == pu && v == pv) || (u == pv && v == pu))
                {
                    i0 = (i0 + 1) % idle_active.len();
                    i1 = (i0 + 1 + rng_min.gen_range_usize(idle_active.len() - 1))
                        % idle_active.len();
                    u = idle_active[i0];
                    v = idle_active[i1];
                    if rng_min.gen_bool() {
                        std::mem::swap(&mut u, &mut v);
                    }
                }
                prev_pair = Some((u, v));
                plan.steps.push(DagStep::DistractorSwap { u, v });
            }
        }
    }

    let all_on = vec![true; plan.steps.len()];
    let root_outcome = simulate_primary_outcome_from_init(&plan, &all_on, &plan.init_owners);

    // 3. Counterfactual & paraphrase & minimal-pair sibling axes
    let cf_rate = sanitize_unit(variance.counterfactual_rate);
    let emit_cf = cf_rate > 0.0
        && (cf_rate >= 1.0 || ((rng_cf.next_u64() as f64) / (u64::MAX as f64)) < cf_rate);
    let mut next_sib_id = base_ep_id.wrapping_add(1);
    let mut root_contrasts = Vec::new();

    let cf_spec = if emit_cf {
        let kinds: &[ContrastKind] = if variance.counterfactual_kinds.is_empty() {
            &[ContrastKind::PolarityFlip]
        } else {
            &variance.counterfactual_kinds
        };
        let chosen_kind = kinds[rng_cf.gen_range_usize(kinds.len())];
        let cf_id = next_sib_id;
        next_sib_id = next_sib_id.wrapping_add(1);

        if plan.topology == TopologyKind::ConditionalGate {
            let mut built_cg = None;
            let (ck, axes) = match chosen_kind {
                ContrastKind::ModalityFlip => (
                    ContrastKind::ModalityFlip,
                    vec!["precondition".to_owned(), "modality".to_owned()],
                ),
                _ => (ContrastKind::PolarityFlip, vec!["precondition".to_owned()]),
            };
            // Prefer BoW-invariant order-swap of two consecutive transitions on the same gate
            // (zero magic numbers like `99`!) when depth >= 3.
            let try_order_swap = plan.target_depth >= 3 && rng_cf.gen_bool();
            if try_order_swap {
                let g1_idxs: Vec<usize> = plan
                    .steps
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| match s {
                        DagStep::CondTransition { gate_obj: 1, .. } => Some(i),
                        _ => None,
                    })
                    .collect();
                if g1_idxs.len() >= 2 {
                    let pick = rng_cf.gen_range_usize(g1_idxs.len() - 1);
                    let mut p2 = plan.clone();
                    p2.steps.swap(g1_idxs[pick], g1_idxs[pick + 1]);
                    if simulate_primary_outcome_from_init(&p2, &all_on, &p2.init_owners)
                        != root_outcome
                    {
                        p2.extra_phenomena.push(PhenomenonTag::CounterfactualSibling);
                        let sw_axes = vec!["event_order".to_owned(), "precondition".to_owned()];
                        built_cg = Some((cf_id, p2, ck, sw_axes));
                    }
                }
            }
            if built_cg.is_none() {
                let ct_idxs: Vec<usize> = plan
                    .steps
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| match s {
                        DagStep::CondTransition { .. } => Some(i),
                        _ => None,
                    })
                    .collect();
                if !ct_idxs.is_empty() {
                    let start_k = rng_cf.gen_range_usize(ct_idxs.len());
                    for off in 0..ct_idxs.len() {
                        let ci = ct_idxs[(start_k + off) % ct_idxs.len()];
                        let mut p2 = plan.clone();
                        if let DagStep::CondTransition {
                            expected_level,
                            next_level,
                            ..
                        } = &mut p2.steps[ci]
                        {
                            // Realistic in-range threshold bump (NEVER magic 99!)
                            let bump = 1u32;
                            *expected_level = expected_level.saturating_add(bump);
                            *next_level = expected_level.saturating_add(1);
                        }
                        if simulate_primary_outcome_from_init(&p2, &all_on, &p2.init_owners)
                            != root_outcome
                        {
                            p2.extra_phenomena.push(PhenomenonTag::CounterfactualSibling);
                            built_cg = Some((cf_id, p2, ck, axes));
                            break;
                        }
                    }
                }
            }
            if let Some((_, _, ck_f, ref axes_f)) = built_cg {
                root_contrasts.push(ContrastLink {
                    target_episode_id: cf_id,
                    kind: ck_f,
                    changed_axes: axes_f.clone(),
                    preserves_meaning: false,
                });
            }
            built_cg
        } else {
            let swap_idxs: Vec<usize> = plan
                .steps
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s {
                    DagStep::Swap { non_committing: None, .. } => Some(i),
                    _ => None,
                })
                .collect();
            let mut built = None;
            if chosen_kind == ContrastKind::RoleSwap {
                'search: for &li in swap_idxs.iter().rev() {
                    if let DagStep::Swap { u, v, .. } = plan.steps[li] {
                        let (lo, hi) = if matches!(
                            plan.topology,
                            TopologyKind::ForkJoin | TopologyKind::BranchingTree
                        ) {
                            if u < 3 { (0u32, 3u32) } else { (3u32, 6u32) }
                        } else {
                            (0u32, 4u32.min(plan.n_agents as u32))
                        };
                        let alts: Vec<u32> = (lo..hi).filter(|&a| a != u && a != v).collect();
                        for flip_v in [true, false] {
                            for &alt in &alts {
                                let mut p2 = plan.clone();
                                let mut axis_name = "agent_b";
                                if let DagStep::Swap {
                                    u: pu,
                                    v: pv,
                                    asymmetric_viewers,
                                    nested_for,
                                    ..
                                } = &mut p2.steps[li]
                                {
                                    let old_end = if flip_v { *pv } else { *pu };
                                    if flip_v {
                                        *pv = alt;
                                        axis_name = "agent_b";
                                    } else {
                                        *pu = alt;
                                        axis_name = "agent_a";
                                    }
                                    let nu = *pu;
                                    let nv = *pv;
                                    // Keep asymmetric_viewers & nested_for synchronized with actual participants.
                                    if let Some(ids) = asymmetric_viewers.as_mut() {
                                        for id in ids.iter_mut() {
                                            if *id == old_end {
                                                *id = alt;
                                            }
                                        }
                                        if ids.len() != 2 || !ids.contains(&nu) || !ids.contains(&nv)
                                        {
                                            *ids = vec![nu, nv];
                                        }
                                    }
                                    if let Some((holder, _about)) = nested_for.as_mut()
                                        && *holder == old_end
                                    {
                                        *holder = alt;
                                    }
                                }
                                if simulate_primary_outcome_from_init(&p2, &all_on, &p2.init_owners)
                                    != root_outcome
                                {
                                    p2.extra_phenomena.push(PhenomenonTag::CounterfactualSibling);
                                    let axes = vec![axis_name.to_owned()];
                                    root_contrasts.push(ContrastLink {
                                        target_episode_id: cf_id,
                                        kind: ContrastKind::RoleSwap,
                                        changed_axes: axes.clone(),
                                        preserves_meaning: false,
                                    });
                                    built = Some((cf_id, p2, ContrastKind::RoleSwap, axes));
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            if built.is_none()
                && let Some(&si) = swap_idxs.first()
            {
                let mut p2 = plan.clone();
                let (pol, modality, ck, axes) = match chosen_kind {
                    ContrastKind::ModalityFlip => {
                        let m = if rng_cf.gen_bool() {
                            Modality::Planned
                        } else {
                            Modality::Hypothetical
                        };
                        (
                            Polarity::Positive,
                            m,
                            ContrastKind::ModalityFlip,
                            vec!["modality".to_owned()],
                        )
                    }
                    _ => (
                        Polarity::Negative,
                        Modality::Actual,
                        ContrastKind::PolarityFlip,
                        vec!["polarity".to_owned()],
                    ),
                };
                if let DagStep::Swap { non_committing, .. } = &mut p2.steps[si] {
                    *non_committing = Some((pol, modality));
                }
                if simulate_primary_outcome_from_init(&p2, &all_on, &p2.init_owners) != root_outcome
                {
                    p2.extra_phenomena.push(PhenomenonTag::CounterfactualSibling);
                    root_contrasts.push(ContrastLink {
                        target_episode_id: cf_id,
                        kind: ck,
                        changed_axes: axes.clone(),
                        preserves_meaning: false,
                    });
                    built = Some((cf_id, p2, ck, axes));
                }
            }
            built
        }
    } else {
        None
    };

    let para_spec = if variance.emit_paraphrase_sibling {
        let mut alt_styles: Vec<SyntacticStyle> = active_styles
            .iter()
            .copied()
            .filter(|&s| s != style)
            .collect();
        if alt_styles.is_empty() {
            alt_styles = SyntacticStyle::ALL
                .iter()
                .copied()
                .filter(|&s| s != style)
                .collect();
        }
        let para_style = alt_styles[rng_syn.gen_range_usize(alt_styles.len())];
        let para_id = next_sib_id;
        next_sib_id = next_sib_id.wrapping_add(1);
        root_contrasts.push(ContrastLink {
            target_episode_id: para_id,
            kind: ContrastKind::Paraphrase,
            changed_axes: vec!["surface_syntax".to_owned()],
            preserves_meaning: true,
        });
        Some((para_id, para_style))
    } else {
        None
    };

    // Order-permutation (100% BoW-invariant, strictly different outcome) sibling
    let ord_spec = if variance.emit_order_permutation_sibling {
        let mut found: Option<DagSimPlan> = None;
        // Pass 1: clean same-family adjacent swaps / same-gate transitions
        for i in 0..plan.steps.len().saturating_sub(1) {
            let compatible = match (&plan.steps[i], &plan.steps[i + 1]) {
                (
                    DagStep::Swap {
                        non_committing: None,
                        ..
                    },
                    DagStep::Swap {
                        non_committing: None,
                        ..
                    },
                ) => true,
                (
                    DagStep::CondTransition { gate_obj: ga, .. },
                    DagStep::CondTransition { gate_obj: gb, .. },
                ) => ga == gb,
                (
                    DagStep::Swap {
                        non_committing: None,
                        ..
                    },
                    DagStep::JoinTransfer { .. },
                ) => true,
                (DagStep::CondTransition { .. }, DagStep::CondJoin { .. }) => true,
                _ => false,
            };
            if !compatible {
                continue;
            }
            let mut p_ord = plan.clone();
            p_ord.steps.swap(i, i + 1);
            if simulate_primary_outcome_from_init(&p_ord, &all_on, &p_ord.init_owners)
                != root_outcome
            {
                found = Some(p_ord);
                break;
            }
        }
        // Pass 2: if a distractor sat between the last backbone step and JoinTransfer/CondJoin,
        // try swapping any backbone step with JoinTransfer / CondJoin.
        if found.is_none()
            && let Some(tail_i) = plan.steps.iter().position(|s| {
                matches!(s, DagStep::JoinTransfer { .. } | DagStep::CondJoin { .. })
            })
        {
            for i in (0..tail_i).rev() {
                let compat = matches!(
                    (&plan.steps[i], &plan.steps[tail_i]),
                    (
                        DagStep::Swap {
                            non_committing: None,
                            ..
                        },
                        DagStep::JoinTransfer { .. }
                    ) | (DagStep::CondTransition { .. }, DagStep::CondJoin { .. })
                );
                if !compat {
                    continue;
                }
                let mut p_ord = plan.clone();
                p_ord.steps.swap(i, tail_i);
                if simulate_primary_outcome_from_init(&p_ord, &all_on, &p_ord.init_owners)
                    != root_outcome
                {
                    found = Some(p_ord);
                    break;
                }
            }
        }
        found.map(|p_ord| {
            let ord_id = next_sib_id;
            next_sib_id = next_sib_id.wrapping_add(1);
            let axes = vec!["event_order".to_owned(), "bow_invariant".to_owned()];
            root_contrasts.push(ContrastLink {
                target_episode_id: ord_id,
                kind: ContrastKind::SpanMutation,
                changed_axes: axes.clone(),
                preserves_meaning: false,
            });
            (ord_id, p_ord, axes)
        })
    } else {
        None
    };

    // Equifinal (same final answer, different intermediate causal trajectory) sibling
    let eq_spec = if variance.emit_equifinal_sibling {
        build_equifinal_swap_plan(&plan, &mut rng_min).map(|(p_eq, mid_idx)| {
            let eq_id = next_sib_id;
            let axes = vec![
                "causal_trajectory".to_owned(),
                "equifinal_same_answer".to_owned(),
            ];
            root_contrasts.push(ContrastLink {
                target_episode_id: eq_id,
                kind: ContrastKind::SpanMutation,
                changed_axes: axes.clone(),
                preserves_meaning: false,
            });
            (eq_id, p_eq, mid_idx, axes)
        })
    } else {
        None
    };

    let (mut root, _) = realize_dag_plan_opts(&plan, base_ep_id, group_id, root_contrasts, opts);
    if let Some((_, _, mid_idx, _)) = &eq_spec {
        attach_mid_state_query(&mut root, &plan, *mid_idx, opts);
    }
    let root_en = root
        .surfaces
        .iter()
        .find(|s| s.lang == Lang::En)
        .map(|s| s.text.clone());
    let root_tr = root
        .surfaces
        .iter()
        .find(|s| s.lang == Lang::Tr)
        .map(|s| s.text.clone());

    let mut out = vec![root];
    if let Some((cf_id, p2, ck, axes)) = cf_spec {
        let (mut sib, _) = realize_dag_plan_opts(
            &p2,
            cf_id,
            group_id,
            vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ck,
                changed_axes: axes,
                preserves_meaning: false,
            }],
            opts,
        );
        if let Some((_, _, mid_idx, _)) = &eq_spec {
            attach_mid_state_query(&mut sib, &p2, *mid_idx, opts);
        }
        let sib_en = sib
            .surfaces
            .iter()
            .find(|s| s.lang == Lang::En)
            .map(|s| s.text.as_str());
        let sib_tr = sib
            .surfaces
            .iter()
            .find(|s| s.lang == Lang::Tr)
            .map(|s| s.text.as_str());
        debug_assert_ne!(
            sib_en,
            root_en.as_deref(),
            "counterfactual sibling EN surface must differ from root"
        );
        debug_assert_ne!(
            sib_tr,
            root_tr.as_deref(),
            "counterfactual sibling TR surface must differ from root"
        );
        if sib_en != root_en.as_deref() && sib_tr != root_tr.as_deref() {
            out.push(sib);
        }
    }
    if let Some((para_id, para_style)) = para_spec {
        let para_opts = RenderOpts {
            style: para_style,
            lexical_verbs: true,
            verb_seed: verb_seed.wrapping_add(1),
            reported,
            opening_diversity: variance.opening_style_diversity,
            opening_seed: if variance.opening_style_diversity {
                opening_seed.wrapping_add(1)
            } else {
                opening_seed
            },
            query_diversity: variance.query_paraphrase_diversity,
            query_seed,
        };
        let (mut para, _) = realize_dag_plan_opts(
            &plan,
            para_id,
            group_id,
            vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::Paraphrase,
                changed_axes: vec!["surface_syntax".to_owned()],
                preserves_meaning: true,
            }],
            para_opts,
        );
        if let Some((_, _, mid_idx, _)) = &eq_spec {
            attach_mid_state_query(&mut para, &plan, *mid_idx, para_opts);
        }
        out.push(para);
    }
    if let Some((ord_id, p_ord, axes)) = ord_spec {
        let (mut ord_ep, _) = realize_dag_plan_opts(
            &p_ord,
            ord_id,
            group_id,
            vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::SpanMutation,
                changed_axes: axes,
                preserves_meaning: false,
            }],
            opts,
        );
        if let Some((_, _, mid_idx, _)) = &eq_spec {
            attach_mid_state_query(&mut ord_ep, &p_ord, *mid_idx, opts);
        }
        out.push(ord_ep);
    }
    if let Some((eq_id, p_eq, mid_idx, axes)) = eq_spec {
        let (mut eq_ep, _) = realize_dag_plan_opts(
            &p_eq,
            eq_id,
            group_id,
            vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::SpanMutation,
                changed_axes: axes,
                preserves_meaning: false,
            }],
            opts,
        );
        attach_mid_state_query(&mut eq_ep, &p_eq, mid_idx, opts);
        out.push(eq_ep);
    }
    (out, plan)
}

/// Verifies that the static backward-closure slice for `q_primary` (query 0) matches true
/// counterfactual intervention necessity — and for small plans (`<= 10` event steps), runs exact
/// exhaustive `2^n` subset removal search under BOTH single-initial-state endpoint preservation
/// AND universal all-valid-initial-states functional equivalence.
pub fn verify_plan_minimality(plan: &DagSimPlan) -> MinimalityAuditReport {
    let n = plan.steps.len();
    let (ep, step_to_ev) = realize_dag_plan(plan, 1, 1, Vec::new());
    let ev_to_step: BTreeMap<u32, usize> =
        step_to_ev.iter().map(|(&si, &eid)| (eid, si)).collect();

    let (critical_path_depth, parallel_width, closure_set): (u32, u32, BTreeSet<usize>) = ep
        .minimal_slice_for_query(0)
        .map(|(fp, ev_ids, _)| {
            let s = ev_ids
                .into_iter()
                .filter_map(|eid| ev_to_step.get(&eid).copied())
                .collect();
            (fp.causal_depth, fp.parallel_width, s)
        })
        .unwrap_or_default();

    let init_states = valid_init_states(plan);
    let base_init = &init_states[0];
    let all_on = vec![true; n];
    let gold_outcome = simulate_primary_outcome_from_init(plan, &all_on, base_init);
    let gold_table: Vec<u32> = init_states
        .iter()
        .map(|st| simulate_primary_outcome_from_init(plan, &all_on, st))
        .collect();

    let mut necessary_set: BTreeSet<usize> = BTreeSet::new();
    let mut mask = vec![true; n];
    for i in 0..n {
        if !plan.steps[i].is_backbone_candidate() {
            continue;
        }
        mask[i] = false;
        let alt = simulate_primary_outcome_from_init(plan, &mask, base_init);
        if alt != gold_outcome {
            necessary_set.insert(i);
        }
        mask[i] = true;
    }

    let inter = closure_set.intersection(&necessary_set).count();
    let precision = if closure_set.is_empty() {
        if necessary_set.is_empty() { 1.0 } else { 0.0 }
    } else {
        inter as f64 / closure_set.len() as f64
    };
    let recall = if necessary_set.is_empty() {
        1.0
    } else {
        inter as f64 / necessary_set.len() as f64
    };
    let exact_intervention_match = closure_set == necessary_set;

    let filter_minimal = |valid: &[u32]| -> Vec<u32> {
        let mut mins = Vec::new();
        for &vm in valid {
            if !valid.iter().any(|&other| other != vm && (other & vm) == other) {
                mins.push(vm);
            }
        }
        mins
    };

    // Exact exhaustive 2^n subset removal check on small event plans
    let event_step_idxs: Vec<usize> = (0..n).filter(|&i| plan.steps[i].is_event_step()).collect();
    let m = event_step_idxs.len();
    let (
        exhaustive_checked,
        single_init_min_solution_depth,
        single_init_minimal_subsets_count,
        single_init_closure_exact_minimal,
        universal_transform_min_depth,
        universal_transform_minimal_subsets_count,
        universal_transform_closure_exact_minimal,
    ) = if m <= 10 {
        let total_masks = 1usize << m;
        let mut single_valid: Vec<u32> = Vec::new();
        let mut univ_valid: Vec<u32> = Vec::new();
        let mut test_mask = vec![false; n];
        for bits in 0..total_masks {
            for (bi, &si) in event_step_idxs.iter().enumerate() {
                test_mask[si] = ((bits >> bi) & 1) == 1;
            }
            if simulate_primary_outcome_from_init(plan, &test_mask, base_init) == gold_outcome {
                single_valid.push(bits as u32);
                let all_match = init_states
                    .iter()
                    .zip(gold_table.iter())
                    .all(|(st, &exp)| simulate_primary_outcome_from_init(plan, &test_mask, st) == exp);
                if all_match {
                    univ_valid.push(bits as u32);
                }
            }
        }
        let mut closure_bits = 0u32;
        for (bi, &si) in event_step_idxs.iter().enumerate() {
            if closure_set.contains(&si) {
                closure_bits |= 1u32 << bi;
            }
        }
        let s_mins = filter_minimal(&single_valid);
        let u_mins = filter_minimal(&univ_valid);
        let s_min_sz = s_mins.iter().map(|b| b.count_ones() as usize).min().unwrap_or(0);
        let u_min_sz = u_mins.iter().map(|b| b.count_ones() as usize).min().unwrap_or(0);
        (
            true,
            s_min_sz,
            s_mins.len(),
            s_mins.contains(&closure_bits),
            u_min_sz,
            u_mins.len(),
            u_mins.contains(&closure_bits),
        )
    } else {
        (
            false,
            necessary_set.len(),
            0,
            exact_intervention_match,
            necessary_set.len(),
            0,
            exact_intervention_match,
        )
    };

    let total_work = closure_set.len();
    MinimalityAuditReport {
        generation_depth: plan.target_depth,
        critical_path_depth,
        parallel_width,
        total_work,
        total_steps: n,
        closure_steps: closure_set.into_iter().collect(),
        intervention_necessary_steps: necessary_set.into_iter().collect(),
        closure_precision: precision,
        closure_recall: recall,
        exact_intervention_match,
        exhaustive_checked,
        single_init_min_subset_size: single_init_min_solution_depth,
        single_init_minimal_subsets_count,
        single_init_closure_exact_minimal,
        universal_transform_min_subset_size: universal_transform_min_depth,
        universal_transform_minimal_subsets_count,
        universal_transform_closure_exact_minimal,
    }
}

// -----------------------------------------------------------------------------
// Parametric Curriculum API (Targeted + Exploration + Replay, Hard Eval Isolation)
// -----------------------------------------------------------------------------

fn sample_weighted_bucket<'a>(
    buckets: &'a [FailureBucket],
    for_replay: bool,
    rng: &mut SplitMix64,
) -> Option<&'a FailureBucket> {
    if buckets.is_empty() {
        return None;
    }
    let weights: Vec<f64> = buckets
        .iter()
        .map(|b| {
            if for_replay {
                b.replay_priority_score()
            } else {
                b.targeted_priority_score()
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Some(&buckets[rng.gen_range_usize(buckets.len())]);
    }
    let r = (rng.next_u64() as f64) / (u64::MAX as f64) * total;
    let mut acc = 0.0;
    for (b, w) in buckets.iter().zip(weights.iter()) {
        acc += *w;
        if r <= acc {
            return Some(b);
        }
    }
    buckets.last()
}

/// Generates a deterministic, audited batch of `WorldEpisode` records mixing targeted
/// failure-driven generation, independent random exploration, and anti-forgetting replay.
///
/// **Hard eval-set isolation:** ALWAYS enforces `PackSplit::Train` split routing AND rejects
/// any group whose `group_id` or `compound_signature` appears in `spec.excluded_eval_*`.
pub fn generate_curriculum_episodes(spec: &CurriculumSpec) -> (Vec<WorldEpisode>, CurriculumBatchReport) {
    let mut report = CurriculumBatchReport::default();
    if spec.count == 0 {
        return (Vec::new(), report);
    }

    let (t_ratio, e_ratio, _r_ratio) = spec.mix.normalized();
    let target_targeted = ((spec.count as f64) * t_ratio).round() as usize;
    let target_explore = ((spec.count as f64) * e_ratio).round() as usize;
    let target_replay = spec.count.saturating_sub(target_targeted + target_explore);

    let active_topos: &[TopologyKind] = if spec.topologies.is_empty() {
        &TopologyKind::ALL
    } else {
        &spec.topologies
    };
    let d_min = spec.target_depth_min.clamp(1, 48);
    let d_max = spec.target_depth_max.clamp(d_min, 48);

    let mut out = Vec::with_capacity(spec.count);
    let mut min_dg_set = BTreeSet::new();
    let mut strat_set = BTreeSet::new();
    let mut ord_strat_set = BTreeSet::new();
    let mut depth_sum = 0u64;
    let mut pq_cnt = 0u64;

    let mut slot = 0u64;
    let max_attempts = (spec.count as u64).saturating_mul(24).max(256);
    let mut next_ep_id = (spec.shard_id as u64)
        .wrapping_mul(1_000_000)
        .wrapping_add(1);

    let mut done_t = 0usize;
    let mut done_e = 0usize;
    let mut done_r = 0usize;

    // Effective replay pool: explicit replay_buckets + any failure_bucket showing forgetting/regression
    let mut replay_pool: Vec<FailureBucket> = spec.replay_buckets.clone();
    for fb in &spec.failure_buckets {
        if fb.forgetting_signal() > 0.0 {
            replay_pool.push(fb.clone());
        }
    }

    while out.len() < spec.count && slot < max_attempts {
        let mut rng = SplitMix64::from_coords(spec.seed, spec.shard_id, slot, 0xC077_1C01);
        let group_id = non_zero_group_id(spec.seed, spec.shard_id, slot);
        slot += 1;

        let arm = if done_t < target_targeted {
            0u8
        } else if done_e < target_explore {
            1u8
        } else if done_r < target_replay {
            2u8
        } else {
            0u8
        };

        let (topo, depth, phenomena, contrasts, bucket_label, is_forgetting_replay) = match arm {
            0 => {
                if let Some(b) = sample_weighted_bucket(&spec.failure_buckets, false, &mut rng) {
                    let tp = b
                        .topology
                        .unwrap_or_else(|| active_topos[rng.gen_range_usize(active_topos.len())]);
                    let dp = b
                        .target_depth
                        .unwrap_or_else(|| d_min + rng.gen_range_usize(d_max - d_min + 1))
                        .clamp(1, 48);
                    let force_cf = spec.include_contrasts || b.frozen_on_orig_rate > 0.25;
                    (tp, dp, b.required_phenomena.clone(), force_cf, b.bucket_id.clone(), false)
                } else {
                    let tp = active_topos[rng.gen_range_usize(active_topos.len())];
                    let dp = d_min + rng.gen_range_usize(d_max - d_min + 1);
                    (tp, dp, Vec::new(), spec.include_contrasts, "explore_fallback".to_owned(), false)
                }
            }
            1 => {
                let tp = active_topos[rng.gen_range_usize(active_topos.len())];
                let dp = d_min + rng.gen_range_usize(d_max - d_min + 1);
                let mut ph = Vec::new();
                if spec.variance.bitemporal_note_rate.is_none() && rng.gen_bool() {
                    ph.push(PhenomenonTag::BitemporalCorrection);
                }
                if spec.variance.external_report_rate.is_none() && rng.gen_bool() {
                    ph.push(PhenomenonTag::SourceClaim);
                }
                (tp, dp, ph, spec.include_contrasts, "exploration".to_owned(), false)
            }
            _ => {
                if let Some(b) = sample_weighted_bucket(&replay_pool, true, &mut rng) {
                    let tp = b
                        .topology
                        .unwrap_or_else(|| active_topos[rng.gen_range_usize(active_topos.len())]);
                    let dp = b
                        .target_depth
                        .unwrap_or_else(|| 2 + rng.gen_range_usize(3))
                        .clamp(1, 48);
                    let is_fg = b.forgetting_signal() > 0.0;
                    (tp, dp, b.required_phenomena.clone(), spec.include_contrasts, b.bucket_id.clone(), is_fg)
                } else {
                    let tp = active_topos[rng.gen_range_usize(active_topos.len())];
                    let dp = (2 + rng.gen_range_usize(3)).min(d_max);
                    (tp, dp, Vec::new(), spec.include_contrasts, "replay_default".to_owned(), false)
                }
            }
        };

        let d_count = if arm == 1 && spec.distractor_count > 0 {
            rng.gen_range_usize(spec.distractor_count + 1)
        } else {
            spec.distractor_count
        };

        let remaining = spec.count - out.len();
        let mut group_var = spec.variance.clone();
        if !contrasts || remaining <= 1 {
            group_var.counterfactual_rate = 0.0;
        }
        // Reserve sibling budget strictly within `remaining` so groups never split and leave dangling links.
        let mut budget = remaining.saturating_sub(1);
        if group_var.counterfactual_rate > 0.0 {
            if budget == 0 {
                group_var.counterfactual_rate = 0.0;
            } else {
                budget -= 1;
            }
        }
        if group_var.emit_paraphrase_sibling {
            if budget == 0 {
                group_var.emit_paraphrase_sibling = false;
            } else {
                budget -= 1;
            }
        }
        if group_var.emit_order_permutation_sibling {
            if budget == 0 {
                group_var.emit_order_permutation_sibling = false;
            } else {
                budget -= 1;
            }
        }
        if group_var.emit_equifinal_sibling && budget == 0 {
            group_var.emit_equifinal_sibling = false;
        }
        let (mut group, base_plan) = build_dag_first_world_group_with_variance(
            topo,
            depth,
            d_count,
            &phenomena,
            &group_var,
            group_id,
            next_ep_id,
            &mut rng,
        );
        // Balance ConditionalGate roots-only (`cf=0`, no order_perm) datasets between blocked
        // (`level_0`) and firing (`level_1..3`) outcomes without touching `build_dag_sim_plan`.
        if topo == TopologyKind::ConditionalGate
            && group_var.counterfactual_rate == 0.0
            && !group_var.emit_order_permutation_sibling
            && !group_var.emit_paraphrase_sibling
            && !group_var.emit_equifinal_sibling
            && !group.is_empty()
            && rng.gen_bool()
        {
            let mut blocked_plan = base_plan;
            let all_on = vec![true; blocked_plan.steps.len()];
            let orig_out =
                simulate_primary_outcome_from_init(&blocked_plan, &all_on, &blocked_plan.init_owners);
            let mut did_block = false;
            if blocked_plan.target_depth >= 3 {
                let g1_idxs: Vec<usize> = blocked_plan
                    .steps
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| match s {
                        DagStep::CondTransition { gate_obj: 1, .. } => Some(i),
                        _ => None,
                    })
                    .collect();
                if g1_idxs.len() >= 2 {
                    blocked_plan.steps.swap(g1_idxs[0], g1_idxs[1]);
                    if simulate_primary_outcome_from_init(
                        &blocked_plan,
                        &all_on,
                        &blocked_plan.init_owners,
                    ) != orig_out
                    {
                        did_block = true;
                    } else {
                        blocked_plan.steps.swap(g1_idxs[0], g1_idxs[1]);
                    }
                }
            }
            if !did_block
                && let Some(ci) = blocked_plan
                    .steps
                    .iter()
                    .position(|s| matches!(s, DagStep::CondTransition { .. }))
            {
                if let DagStep::CondTransition {
                    expected_level,
                    next_level,
                    ..
                } = &mut blocked_plan.steps[ci]
                {
                    *expected_level = expected_level.saturating_add(1);
                    *next_level = expected_level.saturating_add(1);
                }
                did_block = simulate_primary_outcome_from_init(
                    &blocked_plan,
                    &all_on,
                    &blocked_plan.init_owners,
                ) != orig_out;
            }
            if did_block {
                let active_styles: &[SyntacticStyle] = if group_var.syntactic_styles.is_empty() {
                    &[SyntacticStyle::Canonical]
                } else {
                    &group_var.syntactic_styles
                };
                let style_tag = group[0]
                    .surfaces
                    .iter()
                    .find(|s| s.lang == Lang::En)
                    .and_then(|s| {
                        s.style_tags
                            .iter()
                            .find_map(|t| SyntacticStyle::parse(t))
                    })
                    .unwrap_or(active_styles[0]);
                let re_opts = RenderOpts {
                    style: style_tag,
                    lexical_verbs: group_var.lexical_verb_diversity,
                    verb_seed: slot as usize,
                    reported: false,
                    opening_diversity: group_var.opening_style_diversity,
                    opening_seed: slot as usize,
                    query_diversity: group_var.query_paraphrase_diversity,
                    query_seed: slot as usize,
                };
                let old_id = group[0].episode_id;
                let old_contrasts = group[0].contrasts.clone();
                let (new_root, _) =
                    realize_dag_plan_opts(&blocked_plan, old_id, group_id, old_contrasts, re_opts);
                group[0] = new_root;
            }
        }
        if group.is_empty() {
            continue;
        }
        if group.len() > remaining {
            group.truncate(remaining);
        }
        // Prune any ContrastLink whose target episode is not retained in this group.
        let retained_ids: BTreeSet<u64> = group.iter().map(|ep| ep.episode_id).collect();
        for ep in &mut group {
            ep.contrasts
                .retain(|c| retained_ids.contains(&c.target_episode_id));
        }

        // Hard eval-set isolation guard: ALWAYS verify Train split routing and exclusion lists
        // across EVERY episode in the group (root + counterfactual sibling) so sibling compound
        // tags cannot leak into Eval under `EpisodeSplitMode::CompoundOod`.
        let group_isolated = !spec.excluded_eval_group_ids.contains(&group_id)
            && group.iter().all(|ep| {
                let sig = ep.compound_signature();
                !spec.excluded_eval_compound_sigs.contains(&sig)
                    && allows_episode_split(PackSplit::Train, group_id, sig, spec.split_mode)
            });
        if !group_isolated {
            report.eval_rejected_attempts += 1;
            continue;
        }

        let all_ok = group.iter().all(|ep| audit_world_episode(ep).ok);
        if !all_ok {
            report.audit_failed += 1;
            continue;
        }

        let root_ep_id = next_ep_id;
        next_ep_id = next_ep_id.wrapping_add(group.len() as u64 + 1);
        for ep in group {
            let mr = ep.minimal_reasoning_fingerprints();
            min_dg_set.insert(mr.minimal_dep_graph_hash);
            strat_set.insert(mr.solution_strategy_hash);
            ord_strat_set.insert(mr.ordered_strategy_hash);
            if let Some(pq0) = ep.per_query_reasoning_metrics().into_iter().next() {
                depth_sum += pq0.query_causal_depth as u64;
                pq_cnt += 1;
            }
            *report.by_topology.entry(topo.as_str().to_owned()).or_default() += 1;
            *report.by_bucket.entry(bucket_label.clone()).or_default() += 1;
            *report.by_depth.entry(depth).or_default() += 1;
            if let Some(en_s) = ep.surfaces.iter().find(|s| s.lang == Lang::En) {
                for st_tag in &en_s.style_tags {
                    if matches!(
                        st_tag.as_str(),
                        "active"
                            | "passive"
                            | "inverted"
                            | "object_fronted"
                            | "pronoun_coref"
                            | "pro_drop"
                    ) {
                        *report.by_syntactic_style.entry(st_tag.clone()).or_default() += 1;
                        break;
                    }
                }
            }
            if ep.episode_id != root_ep_id {
                if ep
                    .contrasts
                    .iter()
                    .any(|c| c.changed_axes.iter().any(|a| a == "bow_invariant"))
                {
                    report.order_permutation_siblings += 1;
                } else if ep
                    .contrasts
                    .iter()
                    .any(|c| c.changed_axes.iter().any(|a| a == "equifinal_same_answer"))
                {
                    report.equifinal_siblings += 1;
                } else if ep
                    .contrasts
                    .iter()
                    .any(|c| c.kind == ContrastKind::Paraphrase && c.preserves_meaning)
                {
                    report.paraphrase_siblings += 1;
                } else if ep.contrasts.iter().any(|c| !c.preserves_meaning) {
                    report.counterfactual_siblings += 1;
                }
            }
            report.private_visibility_events += ep
                .events
                .iter()
                .filter(|ev| !matches!(ev.visibility, VisibilitySpec::Global))
                .count();
            match arm {
                0 => {
                    done_t += 1;
                    report.targeted_episodes += 1;
                    *report
                        .by_bucket_targeted
                        .entry(bucket_label.clone())
                        .or_default() += 1;
                }
                1 => {
                    done_e += 1;
                    report.exploration_episodes += 1;
                }
                _ => {
                    done_r += 1;
                    report.replay_episodes += 1;
                    *report
                        .by_bucket_replay
                        .entry(bucket_label.clone())
                        .or_default() += 1;
                    if is_forgetting_replay {
                        report.replay_from_forgetting_episodes += 1;
                    }
                }
            }
            out.push(ep.masked_view(spec.view_mask));
            if out.len() >= spec.count {
                break;
            }
        }
    }

    report.total_episodes = out.len();
    report.unique_minimal_dep_graphs = min_dg_set.len();
    report.unique_solution_strategies = strat_set.len();
    report.unique_ordered_strategies = ord_strat_set.len();
    report.avg_per_query_causal_depth = if pq_cnt > 0 {
        depth_sum as f64 / pq_cnt as f64
    } else {
        0.0
    };
    let max_b = report.by_bucket.values().copied().max().unwrap_or(0);
    report.max_single_bucket_share = if report.total_episodes > 0 {
        (max_b as f64) / (report.total_episodes as f64)
    } else {
        0.0
    };
    (out, report)
}
