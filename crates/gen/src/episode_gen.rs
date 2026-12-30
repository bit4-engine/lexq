//! Architecture-agnostic `WorldEpisode` universe generators & extractors across 6 families:
//! 1. `CspInfoGain` — exact/bounded world-count narrowing, redundant clue detection,
//!    target-variable EIG + query cost, and minimal UNSAT core contradiction siblings.
//! 2. `StateTransferCounterfactual` — Markov state transitions with frame-axiom
//!    `unchanged_entity_ids`, non-committing negative/planned/hypothetical events, EN+TR
//!    paraphrases/coreference, and linked counterfactual siblings.
//! 3. `BitemporalRevision` — `WorldUpdate`, `Correction`, and `Retraction` intervals with
//!    `BitemporalAsOf` queries.
//! 4. `MultiAgentObserver` — Dynamic Epistemic Logic visibility/observation/belief separation
//!    including 2nd-order nested beliefs.
//! 5. `PolysemyContrast` — EN+TR homonym / word-sense contrast pairs (with optional `.pack`
//!    Kaikki multi-sense extraction).
//! 6. `WikiSourceEpistemic` — strict `SourceSupportedClaim` / `ConflictingClaims` / span-mutation
//!    siblings (never conflated with `SyntheticWorldTruth`).

#[cfg(feature = "native")]
use core::fmt::Write as _;
#[cfg(feature = "native")]
use std::collections::BTreeMap;
#[cfg(feature = "native")]
use std::fs::{self, File};
#[cfg(feature = "native")]
use std::io::{BufWriter, Write};
#[cfg(feature = "native")]
use std::path::PathBuf;

use lexq_core::episode::{
    AnchorMode, BeliefRec, BitemporalSpan, CandidateQuery, ContrastKind, ContrastLink,
    CountPrecision, DescriptiveHints, EntityNode, EpistemicStatus, EpisodeQuery, EpisodeSplitMode,
    EpisodeViewMask, EventRec, Evidentiality, FactRec, InfoStepRec, InfoStepRole, MentionKind,
    Modality, ObservationMode, ObservationRec, Polarity, QueryKind, RevisionKind, SemanticValue,
    SourceReliability, SpanTarget, SurfaceRealization, Tense, TextSpan, TimePoint, VarEntropy,
    VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION, WorldEpisode, allows_episode_split,
    compute_eig_per_cost, entropy_bits_from_counts, entropy_bits_from_uniform_count,
    expected_info_gain_target, expected_info_gain_world, info_gain_bits_from_counts,
};
#[cfg(feature = "native")]
use lexq_core::episode_bin::write_lxep_file;
use lexq_core::pack::schema::{KAIKKI_ACTION_TRANSITIVE, KAIKKI_COUNTABLE, VAL_KIND_STR};
#[cfg(feature = "native")]
use lexq_core::types::{Compression, PackError};
use lexq_core::types::{Lang, PackSplit};
use lexq_core::{KnowledgePack, SplitMix64};
use lexq_verify::audit_world_episode;
#[cfg(feature = "native")]
use lexq_verify::write_json_str;

use crate::csp::{OrderClue, compute_minimal_unsat_core_order, enumerate_order_solutions};
use crate::index::PackGenIndex;

const ENUM_SOLUTION_CAP: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EpisodeFamily {
    CspInfoGain,
    StateTransferCounterfactual,
    BitemporalRevision,
    MultiAgentObserver,
    PolysemyContrast,
    WikiSourceEpistemic,
}

impl EpisodeFamily {
    pub const ALL: [EpisodeFamily; 6] = [
        EpisodeFamily::CspInfoGain,
        EpisodeFamily::StateTransferCounterfactual,
        EpisodeFamily::BitemporalRevision,
        EpisodeFamily::MultiAgentObserver,
        EpisodeFamily::PolysemyContrast,
        EpisodeFamily::WikiSourceEpistemic,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            EpisodeFamily::CspInfoGain => "csp_info_gain",
            EpisodeFamily::StateTransferCounterfactual => "state_transfer_counterfactual",
            EpisodeFamily::BitemporalRevision => "bitemporal_revision",
            EpisodeFamily::MultiAgentObserver => "multi_agent_observer",
            EpisodeFamily::PolysemyContrast => "polysemy_contrast",
            EpisodeFamily::WikiSourceEpistemic => "wiki_source_epistemic",
        }
    }

    #[inline]
    pub const fn domain_id(self) -> &'static str {
        match self {
            EpisodeFamily::CspInfoGain => "lexq.csp.info_gain",
            EpisodeFamily::StateTransferCounterfactual => "lexq.drt.state_transfer",
            EpisodeFamily::BitemporalRevision => "lexq.bitemporal.revision",
            EpisodeFamily::MultiAgentObserver => "lexq.epistemic.observer",
            EpisodeFamily::PolysemyContrast => "lexq.ling.polysemy",
            EpisodeFamily::WikiSourceEpistemic => "lexq.wiki.epistemic",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "csp_info_gain" | "csp" => Some(EpisodeFamily::CspInfoGain),
            "state_transfer_counterfactual" | "state_transfer" | "transfer" => {
                Some(EpisodeFamily::StateTransferCounterfactual)
            }
            "bitemporal_revision" | "bitemporal" => Some(EpisodeFamily::BitemporalRevision),
            "multi_agent_observer" | "observer" | "del" => Some(EpisodeFamily::MultiAgentObserver),
            "polysemy_contrast" | "polysemy" => Some(EpisodeFamily::PolysemyContrast),
            "wiki_source_epistemic" | "wiki_epistemic" | "wiki" => {
                Some(EpisodeFamily::WikiSourceEpistemic)
            }
            _ => None,
        }
    }

    pub fn parse_csv(csv: &str) -> Result<Vec<Self>, String> {
        let trimmed = csv.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for part in trimmed.split(',') {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            let fam = Self::parse(t).ok_or_else(|| format!("unknown episode family: {t}"))?;
            if !out.contains(&fam) {
                out.push(fam);
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct EpisodeGenConfig {
    pub seed: u64,
    pub shard_id: u32,
    pub count: usize,
    pub split: PackSplit,
    pub split_mode: EpisodeSplitMode,
    pub families: Vec<EpisodeFamily>,
    pub view_mask: EpisodeViewMask,
    pub include_contrasts: bool,
}

impl Default for EpisodeGenConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            shard_id: 0,
            count: 24,
            split: PackSplit::All,
            split_mode: EpisodeSplitMode::GroupRandom,
            families: Vec::new(),
            view_mask: EpisodeViewMask::FULL,
            include_contrasts: true,
        }
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

const ACTORS_EN: &[&str] = &[
    "Ahmet", "Mehmet", "Ayse", "Zeynep", "Can", "Elif", "Emre", "Deniz",
    "Arda", "Defne", "Kaan", "Selin", "Mert", "Ece", "Burak", "Derya",
    "Kerem", "Nisa", "Omer", "Sena", "Tarik", "Melis", "Yusuf", "Irem",
    "Alice", "Bruno", "Clara", "David", "Elena", "Felix", "Grace", "Hector",
];
const ACTORS_TR: &[&str] = &[
    "Ahmet", "Mehmet", "Ayşe", "Zeynep", "Can", "Elif", "Emre", "Deniz",
    "Arda", "Defne", "Kaan", "Selin", "Mert", "Ece", "Burak", "Derya",
    "Kerem", "Nisa", "Ömer", "Sena", "Tarık", "Melis", "Yusuf", "İrem",
    "Alice", "Bruno", "Clara", "David", "Elena", "Felix", "Grace", "Hector",
];
const ADJ_BILINGUAL: &[(&str, &str)] = &[
    ("red", "kırmızı"),
    ("blue", "mavi"),
    ("brass", "pirinç"),
    ("silver", "gümüş"),
    ("wooden", "ahşap"),
    ("glass", "cam"),
    ("heavy", "ağır"),
    ("small", "küçük"),
];
const BASE_OBJECTS_BILINGUAL: &[(&str, &str)] = &[
    ("book", "kitap"),
    ("compass", "pusula"),
    ("notebook", "defter"),
    ("key", "anahtar"),
    ("prism", "prizma"),
    ("map", "harita"),
    ("lantern", "fener"),
    ("clock", "saat"),
    ("folder", "dosya"),
    ("box", "kutu"),
    ("meter", "ölçer"),
    ("cable", "kablo"),
    ("ruler", "cetvel"),
    ("lens", "mercek"),
    ("pencil", "kalem"),
    ("badge", "rozet"),
    ("bottle", "şişe"),
    ("radio", "radyo"),
    ("tablet", "tablet"),
    ("case", "çanta"),
    ("lamp", "lamba"),
    ("disc", "disk"),
    ("journal", "günlük"),
    ("wrench", "anahtarlık"),
];
const LOCATIONS_BILINGUAL: &[(&str, &str)] = &[
    ("library", "kütüphane"),
    ("workshop", "atölye"),
    ("archive", "arşiv"),
    ("laboratory", "laboratuvar"),
    ("corridor", "koridor"),
    ("courtyard", "avlu"),
    ("office", "ofis"),
    ("depot", "depo"),
    ("studio", "stüdyo"),
    ("station", "istasyon"),
    ("hangar", "hangar"),
    ("vault", "kasa odası"),
    ("lobby", "lobi"),
    ("gallery", "galeri"),
    ("terrace", "teras"),
    ("basement", "bodrum"),
    ("atrium", "atrium"),
    ("conservatory", "sera"),
    ("bunker", "sığınak"),
    ("annex", "ek bina"),
];

fn pick_object_bilingual(rng: &mut SplitMix64) -> (usize, String, String) {
    let ai = rng.gen_range_usize(ADJ_BILINGUAL.len());
    let oi = rng.gen_range_usize(BASE_OBJECTS_BILINGUAL.len());
    let (ae, at) = ADJ_BILINGUAL[ai];
    let (oe, ot) = BASE_OBJECTS_BILINGUAL[oi];
    (ai * BASE_OBJECTS_BILINGUAL.len() + oi, format!("{ae} {oe}"), format!("{at} {ot}"))
}

fn span_for(text: &str, needle: &str, target: SpanTarget, mention_kind: MentionKind) -> Option<TextSpan> {
    let start = text.find(needle)?;
    Some(TextSpan {
        byte_start: start,
        byte_end: start + needle.len(),
        target,
        mention_kind,
    })
}

fn non_zero_group_id(seed: u64, shard_id: u32, slot: u64) -> u64 {
    let mut r = SplitMix64::from_coords(seed ^ 0xE915_0DE0_0000_0001, shard_id, slot, 0);
    let v = r.next_u64();
    if v == 0 { 1 } else { v }
}

fn pick_distinct_indices(len: usize, k: usize, rng: &mut SplitMix64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..len).collect();
    rng.shuffle(&mut v);
    v.truncate(k);
    v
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

fn order_marginal_counts(n: usize, solutions: &[Vec<usize>], target_ent: usize) -> Vec<u64> {
    let mut counts = vec![0u64; n];
    for sol in solutions {
        if let Some(pos) = sol.iter().position(|&e| e == target_ent) {
            counts[pos] += 1;
        }
    }
    counts
}

// -----------------------------------------------------------------------------
// Family 1: CSP Information Gain, Target EIG, Cost & Minimal UNSAT Core
// -----------------------------------------------------------------------------

fn build_csp_info_gain_group(
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    let n = 4usize;
    let idxs = pick_distinct_indices(ACTORS_TR.len(), n, rng);
    let names: Vec<&str> = idxs.iter().map(|&i| ACTORS_TR[i]).collect();

    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let a = perm[0];
    let b = perm[1];
    let c = perm[2];
    let d = perm[3];

    let target_ent = a;
    let target_var = format!("pos[{}]", names[target_ent]);

    // Step 1: a < b (informative), Step 2: c < d (informative),
    // Step 3: a < d (redundant once we know a < b < c < d? Wait: put b < c at step 3, a < d at step 4 -> REDUNDANT!)
    let clues = [
        OrderClue::Before(a, b),
        OrderClue::Before(c, d),
        OrderClue::Before(b, c),
        OrderClue::Before(a, d), // mathematically implied by a < b < c < d => IG == 0!
    ];
    let clue_en = [
        format!("{} arrives before {}.", names[a], names[b]),
        format!("{} arrives before {}.", names[c], names[d]),
        format!("{} arrives before {}.", names[b], names[c]),
        format!("{} arrives before {}.", names[a], names[d]),
    ];
    let clue_tr = [
        format!("{} {}'dan önce gelir.", names[a], names[b]),
        format!("{} {}'dan önce gelir.", names[c], names[d]),
        format!("{} {}'dan önce gelir.", names[b], names[c]),
        format!("{} {}'dan önce gelir.", names[a], names[d]),
    ];

    let entities: Vec<EntityNode> = names
        .iter()
        .enumerate()
        .map(|(i, &nm)| EntityNode {
            id: i as u32,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: nm.to_owned(),
            aliases: Vec::new(),
            external_ref: Some(format!("csp:item:{i}")),
        })
        .collect();

    let mut events = Vec::new();
    let mut info_trace = Vec::new();
    let mut prefix_clues: Vec<OrderClue> = Vec::new();
    let mut prev_res = enumerate_order_solutions(n, &prefix_clues, ENUM_SOLUTION_CAP);
    let mut best_query_id = String::new();
    let mut best_query_step_idx = 0usize;

    for (step_idx, &clue) in clues.iter().enumerate() {
        let step_num = (step_idx + 1) as i64;
        let ev_id = (step_idx + 1) as u32;
        let (ra, rb) = match clue {
            OrderClue::Before(x, y) => (x, y),
            _ => unreachable!(),
        };
        prefix_clues.push(clue);
        let cur_res = enumerate_order_solutions(n, &prefix_clues, ENUM_SOLUTION_CAP);

        let before_n = prev_res.solutions.len() as u64;
        let after_n = cur_res.solutions.len() as u64;
        let exact = prev_res.exact && cur_res.exact;
        let precision = if exact {
            CountPrecision::Exact
        } else {
            CountPrecision::LowerBound
        };

        let h_before = entropy_bits_from_uniform_count(before_n);
        let h_after = entropy_bits_from_uniform_count(after_n);
        let ig = info_gain_bits_from_counts(before_n, after_n);

        let marg_before = order_marginal_counts(n, &prev_res.solutions, target_ent);
        let marg_after = order_marginal_counts(n, &cur_res.solutions, target_ent);
        let th_before = entropy_bits_from_counts(&marg_before);
        let th_after = entropy_bits_from_counts(&marg_after);
        let t_ig = match (th_before, th_after) {
            (Some(b0), Some(a0)) => Some((b0 - a0).max(0.0)),
            _ => None,
        };

        let role = if after_n == 0 {
            InfoStepRole::Contradiction
        } else if ig.is_some_and(|g| g.abs() < 1e-9) {
            InfoStepRole::Redundant
        } else {
            InfoStepRole::Informative
        };

        let mut unresolved_vars = Vec::new();
        if after_n > 1 {
            for (ent_i, &ent_name) in names.iter().enumerate().take(n) {
                let mc = order_marginal_counts(n, &cur_res.solutions, ent_i);
                let cand_vals = mc.iter().filter(|&&c| c > 0).count() as u64;
                if cand_vals > 1 {
                    let h_var = entropy_bits_from_counts(&mc).unwrap_or(0.0);
                    unresolved_vars.push(VarEntropy {
                        variable: format!("pos[{ent_name}]"),
                        candidate_values: cand_vals,
                        entropy_bits: h_var,
                        precision,
                    });
                }
            }
        }

        // At step 2 (after a<b and c<d, 6 worlds remain), evaluate 3 candidate binary queries
        // with distinct costs so EIG-per-cost optimization is grounded in exact counts.
        let mut optimal_next_queries = Vec::new();
        if step_idx == 1 && cur_res.solutions.len() >= 2 {
            let candidates = [
                ("q_b_before_c", b, c, 0.5f64),
                ("q_a_before_c", a, c, 1.0f64),
                ("q_b_before_d", b, d, 2.0f64),
            ];
            for (qid, qx, qy, cost) in candidates {
                let mut yes_target = vec![0u64; n];
                let mut no_target = vec![0u64; n];
                let mut yes_cnt = 0u64;
                let mut no_cnt = 0u64;
                for sol in &cur_res.solutions {
                    let px = sol.iter().position(|&e| e == qx).unwrap();
                    let py = sol.iter().position(|&e| e == qy).unwrap();
                    let pt = sol.iter().position(|&e| e == target_ent).unwrap();
                    if px < py {
                        yes_cnt += 1;
                        yes_target[pt] += 1;
                    } else {
                        no_cnt += 1;
                        no_target[pt] += 1;
                    }
                }
                let world_eig = expected_info_gain_world(&[yes_cnt, no_cnt]);
                let target_eig = expected_info_gain_target(&[yes_target, no_target]);
                let epc = compute_eig_per_cost(target_eig, cost);
                optimal_next_queries.push(CandidateQuery {
                    query_id: qid.to_owned(),
                    prompt_hint: format!("Does {} arrive before {}?", names[qx], names[qy]),
                    target_variable: Some(target_var.clone()),
                    world_eig_bits: world_eig,
                    target_eig_bits: Some(target_eig),
                    query_cost: cost,
                    eig_per_cost: epc,
                    precision,
                });
            }
            optimal_next_queries.sort_by(|x, y| {
                y.eig_per_cost
                    .partial_cmp(&x.eig_per_cost)
                    .unwrap_or(core::cmp::Ordering::Equal)
            });
            best_query_id = optimal_next_queries[0].query_id.clone();
            best_query_step_idx = step_idx;
        }

        events.push(EventRec {
            id: ev_id,
            step: step_num,
            relation: "order_before".to_owned(),
            roles: vec![
                ("earlier".to_owned(), SemanticValue::Entity(ra as u32)),
                ("later".to_owned(), SemanticValue::Entity(rb as u32)),
            ],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Timeless,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            visibility: VisibilitySpec::Global,
            commits_world_state: true,
            added_fact_ids: Vec::new(),
            closed_fact_ids: Vec::new(),
            unchanged_entity_ids: Vec::new(),
        });

        info_trace.push(InfoStepRec {
            step: step_num,
            event_id: Some(ev_id),
            world_count_before: before_n,
            world_count_after: after_n,
            precision,
            world_entropy_before_bits: h_before,
            world_entropy_after_bits: h_after,
            world_ig_bits: ig,
            target_variable: Some(target_var.clone()),
            target_entropy_before_bits: th_before,
            target_entropy_after_bits: th_after,
            target_ig_bits: t_ig,
            observation_cost: 1.0,
            role,
            unsat_core_steps: Vec::new(),
            unresolved_vars,
            optimal_next_queries,
        });

        prev_res = cur_res;
    }

    // Final unique ordering facts
    let facts: Vec<FactRec> = perm
        .iter()
        .enumerate()
        .map(|(pos, &ent)| {
            synthetic_fact(
                (pos + 1) as u32,
                "order_rank",
                ent as u32,
                vec![("rank".to_owned(), SemanticValue::Int(pos as i64))],
                BitemporalSpan::unbounded(RevisionKind::Initial),
            )
        })
        .collect();

    let text_en = clue_en.join(" ");
    let text_tr = clue_tr.join(" ");
    let mut spans_en = Vec::new();
    let mut spans_tr = Vec::new();
    for (i, nm) in names.iter().enumerate() {
        if let Some(sp) = span_for(&text_en, nm, SpanTarget::Entity(i as u32), MentionKind::Canonical) {
            spans_en.push(sp);
        }
        if let Some(sp) = span_for(&text_tr, nm, SpanTarget::Entity(i as u32), MentionKind::Canonical) {
            spans_tr.push(sp);
        }
    }
    for (i, ev_line) in clue_en.iter().enumerate() {
        if let Some(sp) = span_for(&text_en, ev_line, SpanTarget::Event((i + 1) as u32), MentionKind::Verbatim) {
            spans_en.push(sp);
        }
    }
    for (i, ev_line) in clue_tr.iter().enumerate() {
        if let Some(sp) = span_for(&text_tr, ev_line, SpanTarget::Event((i + 1) as u32), MentionKind::Verbatim) {
            spans_tr.push(sp);
        }
    }

    let csp_style_tag = if rng.gen_bool() { "arrival" } else { "dispatch" };
    let csp_cost_tag = if rng.gen_bool() { "asymmetric_cost" } else { "uniform_cost" };

    let ordered_str = perm
        .iter()
        .map(|&e| names[e])
        .collect::<Vec<_>>()
        .join(" < ");

    let queries = vec![
        EpisodeQuery {
            query_id: "q_order".to_owned(),
            kind: QueryKind::Ordering,
            question_en: "What is the unique arrival order from first to last?".to_owned(),
            question_tr: Some("İlkten sona tekil varış sırası nedir?".to_owned()),
            expected_facts: facts.clone(),
            expected_answer: Some(ordered_str),
            expected_best_query_id: None,
        },
        EpisodeQuery {
            query_id: "q_best_next".to_owned(),
            kind: QueryKind::MissingInfoBestQuery,
            question_en: format!(
                "After step {}, which binary question gives the highest target EIG per cost for {target_var}?",
                best_query_step_idx + 1
            ),
            question_tr: Some(format!(
                "{}. adımdan sonra {target_var} için maliyet başına en yüksek hedef EIG sağlayan soru hangisidir?",
                best_query_step_idx + 1
            )),
            expected_facts: Vec::new(),
            expected_answer: (!best_query_id.is_empty()).then_some(best_query_id.clone()),
            expected_best_query_id: (!best_query_id.is_empty()).then_some(best_query_id),
        },
    ];

    let contra_id = base_ep_id.wrapping_add(1);
    let mut contrasts = Vec::new();
    if include_contrasts {
        contrasts.push(ContrastLink {
            target_episode_id: contra_id,
            kind: ContrastKind::PolarityFlip,
            changed_axes: vec!["satisfiability".to_owned(), "world_count".to_owned()],
            preserves_meaning: false,
        });
    }

    let root = WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: base_ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: EpisodeFamily::CspInfoGain.domain_id().to_owned(),
        compound_tags: vec![
            "csp".to_owned(),
            "order".to_owned(),
            "info_gain".to_owned(),
            csp_style_tag.to_owned(),
            csp_cost_tag.to_owned(),
        ],
        entities: entities.clone(),
        facts,
        events: events.clone(),
        observations: Vec::new(),
        beliefs: Vec::new(),
        info_trace: info_trace.clone(),
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_en".to_owned(),
                lang: Lang::En,
                text: text_en.clone(),
                style_tags: vec!["declarative".to_owned()],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: text_tr.clone(),
                style_tags: vec!["declarative".to_owned()],
                spans: spans_tr,
            },
        ],
        queries,
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("csp_ordering_narrowing".to_owned()),
            ambiguity_tags: vec!["includes_redundant_step".to_owned()],
            notes: vec!["Exact enumeration up to cap 4096; non-binding hint".to_owned()],
        },
        domain_ext: None,
    };

    let mut out = vec![root];

    if include_contrasts {
        // Append cycle-closing clue d < a -> UNSAT with exact minimal unsat core!
        let mut bad_clues = clues.to_vec();
        bad_clues.push(OrderClue::Before(d, a));
        let core_indices = compute_minimal_unsat_core_order(n, &bad_clues);
        let core_steps: Vec<i64> = core_indices.into_iter().map(|i| (i + 1) as i64).collect();
        let mut bad_events = events;
        bad_events.push(EventRec {
            id: 5,
            step: 5,
            relation: "order_before".to_owned(),
            roles: vec![
                ("earlier".to_owned(), SemanticValue::Entity(d as u32)),
                ("later".to_owned(), SemanticValue::Entity(a as u32)),
            ],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Timeless,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            visibility: VisibilitySpec::Global,
            commits_world_state: true,
            added_fact_ids: Vec::new(),
            closed_fact_ids: Vec::new(),
            unchanged_entity_ids: Vec::new(),
        });
        let mut bad_trace = info_trace;
        bad_trace.push(InfoStepRec {
            step: 5,
            event_id: Some(5),
            world_count_before: 1,
            world_count_after: 0,
            precision: CountPrecision::Exact,
            world_entropy_before_bits: Some(0.0),
            world_entropy_after_bits: None,
            world_ig_bits: None,
            target_variable: Some(target_var),
            target_entropy_before_bits: Some(0.0),
            target_entropy_after_bits: None,
            target_ig_bits: None,
            observation_cost: 1.0,
            role: InfoStepRole::Contradiction,
            unsat_core_steps: core_steps,
            unresolved_vars: Vec::new(),
            optimal_next_queries: Vec::new(),
        });
        let c_en = format!("{text_en} {} arrives before {}.", names[d], names[a]);
        let c_tr = format!("{text_tr} {} {}'dan önce gelir.", names[d], names[a]);
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: contra_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::CspInfoGain.domain_id().to_owned(),
            compound_tags: vec![
                "csp".to_owned(),
                "order".to_owned(),
                "contradiction".to_owned(),
                "unsat_core".to_owned(),
            ],
            entities,
            facts: Vec::new(),
            events: bad_events,
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: bad_trace,
            surfaces: vec![
                SurfaceRealization {
                    surface_id: "s_en".to_owned(),
                    lang: Lang::En,
                    text: c_en,
                    style_tags: vec!["contradiction".to_owned()],
                    spans: Vec::new(),
                },
                SurfaceRealization {
                    surface_id: "s_tr".to_owned(),
                    lang: Lang::Tr,
                    text: c_tr,
                    style_tags: vec!["contradiction".to_owned()],
                    spans: Vec::new(),
                },
            ],
            queries: vec![EpisodeQuery {
                query_id: "q_unsat".to_owned(),
                kind: QueryKind::EpistemicStatus,
                question_en: "Are these arrival constraints satisfiable?".to_owned(),
                question_tr: Some("Bu varış kısıtları tutarlı mı?".to_owned()),
                expected_facts: Vec::new(),
                expected_answer: Some("Contradiction".to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::PolarityFlip,
                changed_axes: vec!["satisfiability".to_owned()],
                preserves_meaning: false,
            }],
            descriptive_hints: DescriptiveHints {
                structure_hint: Some("csp_unsat_core".to_owned()),
                ambiguity_tags: vec!["contradiction".to_owned()],
                notes: vec!["Minimal unsatisfiable subset computed exactly".to_owned()],
            },
            domain_ext: None,
        });
    }

    out
}

// -----------------------------------------------------------------------------
// Family 2: State Transfer, Frame Axiom, Non-Committing Events & Counterfactuals
// -----------------------------------------------------------------------------

fn build_state_transfer_group(
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    let actors = pick_distinct_indices(ACTORS_TR.len(), 3, rng);
    let (obj_idx, obj_en_s, obj_tr_s) = pick_object_bilingual(rng);
    let (a_en, b_en, c_en) = (ACTORS_EN[actors[0]], ACTORS_EN[actors[1]], ACTORS_EN[actors[2]]);
    let (a_tr, b_tr, c_tr) = (ACTORS_TR[actors[0]], ACTORS_TR[actors[1]], ACTORS_TR[actors[2]]);
    let (obj_en, obj_tr) = (obj_en_s.as_str(), obj_tr_s.as_str());
    let rel_tag = match rng.gen_range_usize(3) {
        0 => "handover",
        1 => "delivery",
        _ => "loan",
    };
    let evid_choice = rng.gen_range_usize(2);
    let evid_tag = if evid_choice == 0 { "direct" } else { "reported" };

    let non_commit_mode = rng.gen_range_usize(3);
    let (ev2_pol, ev2_mod, ev2_en, ev2_tr, mod_tag) = match non_commit_mode {
        0 => (
            Polarity::Negative,
            Modality::Actual,
            format!("{b_en} did not give the {obj_en} to {c_en}."),
            format!("{b_tr} {obj_tr}'ı {c_tr}'e vermedi."),
            "negated",
        ),
        1 => (
            Polarity::Positive,
            Modality::Planned,
            format!("{b_en} planned to give the {obj_en} to {c_en}."),
            format!("{b_tr} {obj_tr}'ı {c_tr}'e vermeyi planladı."),
            "planned",
        ),
        _ => (
            Polarity::Positive,
            Modality::Hypothetical,
            format!("{b_en} might give the {obj_en} to {c_en}."),
            format!("{b_tr} {obj_tr}'ı {c_tr}'e verebilir."),
            "hypothetical",
        ),
    };

    let entities = vec![
        EntityNode {
            id: 0,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: a_en.to_owned(),
            aliases: vec![a_tr.to_owned()],
            external_ref: Some(format!("person:{}", actors[0])),
        },
        EntityNode {
            id: 1,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: b_en.to_owned(),
            aliases: vec![b_tr.to_owned()],
            external_ref: Some(format!("person:{}", actors[1])),
        },
        EntityNode {
            id: 2,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: c_en.to_owned(),
            aliases: vec![c_tr.to_owned()],
            external_ref: Some(format!("person:{}", actors[2])),
        },
        EntityNode {
            id: 3,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: obj_en.to_owned(),
            aliases: vec![obj_tr.to_owned()],
            external_ref: Some(format!("obj:{obj_idx}")),
        },
    ];

    let f0 = synthetic_fact(
        1,
        "owner",
        3,
        vec![("holder".to_owned(), SemanticValue::Entity(0))],
        BitemporalSpan {
            valid_from: Some(TimePoint::Step(0)),
            valid_until: Some(TimePoint::Step(1)),
            recorded_from: Some(TimePoint::Step(0)),
            recorded_until: None,
            supersedes_fact_id: None,
            revision_kind: RevisionKind::Initial,
        },
    );
    let f1 = synthetic_fact(
        2,
        "owner",
        3,
        vec![("holder".to_owned(), SemanticValue::Entity(1))],
        BitemporalSpan {
            valid_from: Some(TimePoint::Step(1)),
            valid_until: None,
            recorded_from: Some(TimePoint::Step(1)),
            recorded_until: None,
            supersedes_fact_id: Some(1),
            revision_kind: RevisionKind::WorldUpdate,
        },
    );

    let ev1 = EventRec {
        id: 10,
        step: 1,
        relation: "transfer".to_owned(),
        roles: vec![
            ("agent".to_owned(), SemanticValue::Entity(0)),
            ("recipient".to_owned(), SemanticValue::Entity(1)),
            ("theme".to_owned(), SemanticValue::Entity(3)),
        ],
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        tense: Tense::Past,
        evidentiality: Evidentiality::Direct,
        epistemic: EpistemicStatus::SyntheticWorldTruth,
        source_reliability: SourceReliability::SyntheticOracle,
        visibility: VisibilitySpec::Global,
        commits_world_state: true,
        added_fact_ids: vec![2],
        closed_fact_ids: vec![1],
        unchanged_entity_ids: vec![2], // frame axiom: third actor unchanged
    };
    let ev2 = EventRec {
        id: 11,
        step: 2,
        relation: "transfer".to_owned(),
        roles: vec![
            ("agent".to_owned(), SemanticValue::Entity(1)),
            ("recipient".to_owned(), SemanticValue::Entity(2)),
            ("theme".to_owned(), SemanticValue::Entity(3)),
        ],
        polarity: ev2_pol,
        modality: ev2_mod,
        tense: Tense::Past,
        evidentiality: Evidentiality::Direct,
        epistemic: EpistemicStatus::SyntheticWorldTruth,
        source_reliability: SourceReliability::SyntheticOracle,
        visibility: VisibilitySpec::Global,
        commits_world_state: false,
        added_fact_ids: Vec::new(),
        closed_fact_ids: Vec::new(),
        unchanged_entity_ids: vec![0, 1, 2, 3],
    };

    let ev1_en_sent = format!("{a_en} gave the {obj_en} to {b_en}.");
    let text_en_active = format!("{ev1_en_sent} {ev2_en}");
    let text_en_converse = format!("{b_en} received the {obj_en} from {a_en}. {ev2_en}");
    let ev1_en_coref = format!("{a_en} held the {obj_en} and handed it to {b_en}.");
    let text_en_coref = format!("{ev1_en_coref} {ev2_en}");
    let ev1_tr_sent = format!("{a_tr} {obj_tr}'ı {b_tr}'e verdi.");
    let text_tr_sov = format!("{ev1_tr_sent} {ev2_tr}");
    let ev1_tr_coref = format!("{a_tr} {obj_tr}'ı aldı ve onu {b_tr}'e verdi.");
    let text_tr_coref = format!("{ev1_tr_coref} {ev2_tr}");

    let mut spans_en = Vec::new();
    for (needle, eid) in [(a_en, 0u32), (b_en, 1), (c_en, 2), (obj_en, 3)] {
        if let Some(sp) = span_for(&text_en_active, needle, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_en.push(sp);
        }
    }
    if let Some(sp) = span_for(&text_en_active, &ev1_en_sent, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_en.push(sp);
    }
    if let Some(sp) = span_for(&text_en_active, &ev2_en, SpanTarget::Event(11), MentionKind::Verbatim) {
        spans_en.push(sp);
    }
    if let Some(sp) = span_for(&text_en_active, a_en, SpanTarget::Role { event_id: 10, role: "agent".to_owned() }, MentionKind::Canonical) {
        spans_en.push(sp);
    }
    if let Some(sp) = span_for(&text_en_active, obj_en, SpanTarget::Role { event_id: 10, role: "theme".to_owned() }, MentionKind::Canonical) {
        spans_en.push(sp);
    }
    let mut spans_coref = Vec::new();
    if let Some(sp) = span_for(&text_en_coref, " it ", SpanTarget::Entity(3), MentionKind::Pronoun) {
        spans_coref.push(TextSpan {
            byte_start: sp.byte_start + 1,
            byte_end: sp.byte_end - 1,
            target: sp.target,
            mention_kind: sp.mention_kind,
        });
    }
    if let Some(sp) = span_for(&text_en_coref, &ev1_en_coref, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_coref.push(sp);
    }
    let mut spans_tr = Vec::new();
    for (needle, eid, mk) in [
        (a_tr, 0u32, MentionKind::Canonical),
        (b_tr, 1, MentionKind::Inflected),
        (c_tr, 2, MentionKind::Inflected),
        (obj_tr, 3, MentionKind::Inflected),
    ] {
        if let Some(sp) = span_for(&text_tr_sov, needle, SpanTarget::Entity(eid), mk) {
            spans_tr.push(sp);
        }
    }
    if let Some(sp) = span_for(&text_tr_sov, &ev1_tr_sent, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_tr.push(sp);
    }
    if let Some(sp) = span_for(&text_tr_sov, &ev2_tr, SpanTarget::Event(11), MentionKind::Verbatim) {
        spans_tr.push(sp);
    }
    let mut spans_tr_coref = Vec::new();
    if let Some(sp) = span_for(&text_tr_coref, "onu", SpanTarget::Entity(3), MentionKind::Pronoun) {
        spans_tr_coref.push(sp);
    }
    if let Some(sp) = span_for(&text_tr_coref, &ev1_tr_coref, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_tr_coref.push(sp);
    }

    let para_id = base_ep_id.wrapping_add(1);
    let swap_id = base_ep_id.wrapping_add(2);
    let pol_id = base_ep_id.wrapping_add(3);

    let mut contrasts = Vec::new();
    if include_contrasts {
        contrasts.push(ContrastLink {
            target_episode_id: para_id,
            kind: ContrastKind::Paraphrase,
            changed_axes: vec!["voice".to_owned()],
            preserves_meaning: true,
        });
        contrasts.push(ContrastLink {
            target_episode_id: swap_id,
            kind: ContrastKind::RoleSwap,
            changed_axes: vec!["recipient".to_owned()],
            preserves_meaning: false,
        });
        contrasts.push(ContrastLink {
            target_episode_id: pol_id,
            kind: ContrastKind::PolarityFlip,
            changed_axes: vec!["polarity".to_owned()],
            preserves_meaning: false,
        });
    }

    let root = WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: base_ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
        compound_tags: vec![
            "transfer".to_owned(),
            mod_tag.to_owned(),
            rel_tag.to_owned(),
            evid_tag.to_owned(),
        ],
        entities: entities.clone(),
        facts: vec![f0.clone(), f1.clone()],
        events: vec![ev1.clone(), ev2.clone()],
        observations: Vec::new(),
        beliefs: Vec::new(),
        info_trace: Vec::new(),
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_en_active".to_owned(),
                lang: Lang::En,
                text: text_en_active,
                style_tags: vec!["active".to_owned()],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_en_coref".to_owned(),
                lang: Lang::En,
                text: text_en_coref,
                style_tags: vec!["coref".to_owned()],
                spans: spans_coref,
            },
            SurfaceRealization {
                surface_id: "s_tr_sov".to_owned(),
                lang: Lang::Tr,
                text: text_tr_sov,
                style_tags: vec!["sov".to_owned()],
                spans: spans_tr,
            },
            SurfaceRealization {
                surface_id: "s_tr_coref".to_owned(),
                lang: Lang::Tr,
                text: text_tr_coref,
                style_tags: vec!["coref".to_owned()],
                spans: spans_tr_coref,
            },
        ],
        queries: vec![EpisodeQuery {
            query_id: "q_final_owner".to_owned(),
            kind: QueryKind::FinalState,
            question_en: format!("Who owns the {obj_en} at the end?"),
            question_tr: Some(format!("Sonunda {obj_tr} kimin elindedir?")),
            expected_facts: vec![f1.clone()],
            expected_answer: Some(b_en.to_owned()),
            expected_best_query_id: None,
        }],
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("markov_state_with_frame_axiom".to_owned()),
            ambiguity_tags: vec![mod_tag.to_owned(), "coreference".to_owned()],
            notes: vec!["Non-committing step 2 must leave world ownership unchanged".to_owned()],
        },
        domain_ext: None,
    };

    let mut out = vec![root];
    if include_contrasts {
        // 1. Paraphrase sibling (preserves meaning, same final owner = b)
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: para_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
            compound_tags: vec!["transfer".to_owned(), "converse".to_owned(), mod_tag.to_owned()],
            entities: entities.clone(),
            facts: vec![f0.clone(), f1],
            events: vec![ev1.clone(), ev2.clone()],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![SurfaceRealization {
                surface_id: "s_en_converse".to_owned(),
                lang: Lang::En,
                text: text_en_converse,
                style_tags: vec!["converse".to_owned()],
                spans: Vec::new(),
            }],
            queries: vec![EpisodeQuery {
                query_id: "q_final_owner".to_owned(),
                kind: QueryKind::FinalState,
                question_en: format!("Who owns the {obj_en} at the end?"),
                question_tr: None,
                expected_facts: vec![synthetic_fact(
                    2,
                    "owner",
                    3,
                    vec![("holder".to_owned(), SemanticValue::Entity(1))],
                    BitemporalSpan {
                        valid_from: Some(TimePoint::Step(1)),
                        valid_until: None,
                        recorded_from: Some(TimePoint::Step(1)),
                        recorded_until: None,
                        supersedes_fact_id: Some(1),
                        revision_kind: RevisionKind::WorldUpdate,
                    },
                )],
                expected_answer: Some(b_en.to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::Paraphrase,
                changed_axes: vec!["voice".to_owned()],
                preserves_meaning: true,
            }],
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        });

        // 2. RoleSwap sibling (a gave to c instead of b -> final owner = c!)
        let f_swap = synthetic_fact(
            2,
            "owner",
            3,
            vec![("holder".to_owned(), SemanticValue::Entity(2))],
            BitemporalSpan {
                valid_from: Some(TimePoint::Step(1)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(1)),
                recorded_until: None,
                supersedes_fact_id: Some(1),
                revision_kind: RevisionKind::WorldUpdate,
            },
        );
        let mut ev1_swap = ev1;
        ev1_swap.roles = vec![
            ("agent".to_owned(), SemanticValue::Entity(0)),
            ("recipient".to_owned(), SemanticValue::Entity(2)),
            ("theme".to_owned(), SemanticValue::Entity(3)),
        ];
        ev1_swap.unchanged_entity_ids = vec![1];
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: swap_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
            compound_tags: vec!["transfer".to_owned(), "role_swap".to_owned()],
            entities: entities.clone(),
            facts: vec![f0.clone(), f_swap.clone()],
            events: vec![ev1_swap],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![SurfaceRealization {
                surface_id: "s_en_swap".to_owned(),
                lang: Lang::En,
                text: format!("{a_en} gave the {obj_en} to {c_en}."),
                style_tags: vec!["role_swap".to_owned()],
                spans: Vec::new(),
            }],
            queries: vec![EpisodeQuery {
                query_id: "q_final_owner".to_owned(),
                kind: QueryKind::FinalState,
                question_en: format!("Who owns the {obj_en} at the end?"),
                question_tr: None,
                expected_facts: vec![f_swap],
                expected_answer: Some(c_en.to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::RoleSwap,
                changed_axes: vec!["recipient".to_owned()],
                preserves_meaning: false,
            }],
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        });

        // 3. PolarityFlip sibling (a did NOT give to b -> final owner remains a!)
        let f_stay = synthetic_fact(
            1,
            "owner",
            3,
            vec![("holder".to_owned(), SemanticValue::Entity(0))],
            BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        );
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: pol_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
            compound_tags: vec!["transfer".to_owned(), "negated".to_owned(), "polarity_flip".to_owned()],
            entities,
            facts: vec![f_stay.clone()],
            events: vec![EventRec {
                id: 10,
                step: 1,
                relation: "transfer".to_owned(),
                roles: vec![
                    ("agent".to_owned(), SemanticValue::Entity(0)),
                    ("recipient".to_owned(), SemanticValue::Entity(1)),
                    ("theme".to_owned(), SemanticValue::Entity(3)),
                ],
                polarity: Polarity::Negative,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                visibility: VisibilitySpec::Global,
                commits_world_state: false,
                added_fact_ids: Vec::new(),
                closed_fact_ids: Vec::new(),
                unchanged_entity_ids: vec![0, 1, 2, 3],
            }],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![SurfaceRealization {
                surface_id: "s_en_neg".to_owned(),
                lang: Lang::En,
                text: format!("{a_en} did not give the {obj_en} to {b_en}."),
                style_tags: vec!["negated".to_owned()],
                spans: Vec::new(),
            }],
            queries: vec![EpisodeQuery {
                query_id: "q_final_owner".to_owned(),
                kind: QueryKind::FinalState,
                question_en: format!("Who owns the {obj_en} at the end?"),
                question_tr: None,
                expected_facts: vec![f_stay],
                expected_answer: Some(a_en.to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::PolarityFlip,
                changed_axes: vec!["polarity".to_owned()],
                preserves_meaning: false,
            }],
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        });
    }

    out
}

// -----------------------------------------------------------------------------
// Family 3: Bitemporal Revision (WorldUpdate + Correction + Retraction)
// -----------------------------------------------------------------------------

fn build_bitemporal_group(
    group_id: u64,
    base_ep_id: u64,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    let actors = pick_distinct_indices(ACTORS_TR.len(), 2, rng);
    let loc_idx = rng.gen_range_usize(LOCATIONS_BILINGUAL.len());
    let (p1, p2) = (ACTORS_TR[actors[0]], ACTORS_TR[actors[1]]);
    let (loc_en, loc_tr) = LOCATIONS_BILINGUAL[loc_idx];
    let wrong_temp = 18 + rng.gen_range_usize(4) as i64;
    let right_temp = wrong_temp + 6;

    let entities = vec![
        EntityNode {
            id: 0,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: p1.to_owned(),
            aliases: Vec::new(),
            external_ref: Some(format!("p:{}", actors[0])),
        },
        EntityNode {
            id: 1,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: p2.to_owned(),
            aliases: Vec::new(),
            external_ref: Some(format!("p:{}", actors[1])),
        },
        EntityNode {
            id: 2,
            kind: "location".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: loc_en.to_owned(),
            aliases: vec![loc_tr.to_owned()],
            external_ref: Some(format!("loc:{loc_idx}")),
        },
    ];

    let f_mgr_old = synthetic_fact(
        1,
        "manager_of",
        2,
        vec![("person".to_owned(), SemanticValue::Entity(0))],
        BitemporalSpan {
            valid_from: Some(TimePoint::Step(0)),
            valid_until: Some(TimePoint::Step(2)),
            recorded_from: Some(TimePoint::Step(0)),
            recorded_until: None,
            supersedes_fact_id: None,
            revision_kind: RevisionKind::Initial,
        },
    );
    let f_mgr_new = synthetic_fact(
        2,
        "manager_of",
        2,
        vec![("person".to_owned(), SemanticValue::Entity(1))],
        BitemporalSpan {
            valid_from: Some(TimePoint::Step(2)),
            valid_until: None,
            recorded_from: Some(TimePoint::Step(2)),
            recorded_until: None,
            supersedes_fact_id: Some(1),
            revision_kind: RevisionKind::WorldUpdate,
        },
    );
    let f_temp_err = FactRec {
        id: 3,
        predicate: "temp_c".to_owned(),
        subject: 2,
        args: vec![("value".to_owned(), SemanticValue::Int(wrong_temp))],
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        tense: Tense::Past,
        evidentiality: Evidentiality::Reported,
        epistemic: EpistemicStatus::SourceSupportedClaim,
        source_reliability: SourceReliability::UnverifiedReport,
        source_id: Some("log:old_sensor".to_owned()),
        bitemporal: BitemporalSpan {
            valid_from: Some(TimePoint::Step(0)),
            valid_until: Some(TimePoint::Step(10)),
            recorded_from: Some(TimePoint::Step(0)),
            recorded_until: Some(TimePoint::Step(4)),
            supersedes_fact_id: None,
            revision_kind: RevisionKind::Initial,
        },
    };
    let f_temp_corr = FactRec {
        id: 4,
        predicate: "temp_c".to_owned(),
        subject: 2,
        args: vec![("value".to_owned(), SemanticValue::Int(right_temp))],
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        tense: Tense::Past,
        evidentiality: Evidentiality::Direct,
        epistemic: EpistemicStatus::SourceSupportedClaim,
        source_reliability: SourceReliability::VerifiedReference,
        source_id: Some("log:calibrated_sensor".to_owned()),
        bitemporal: BitemporalSpan {
            valid_from: Some(TimePoint::Step(0)),
            valid_until: Some(TimePoint::Step(10)),
            recorded_from: Some(TimePoint::Step(4)),
            recorded_until: None,
            supersedes_fact_id: Some(3),
            revision_kind: RevisionKind::Correction,
        },
    };
    let f_retracted = FactRec {
        id: 5,
        predicate: "maintenance_alert".to_owned(),
        subject: 2,
        args: vec![("active".to_owned(), SemanticValue::Bool(true))],
        polarity: Polarity::Positive,
        modality: Modality::Possible,
        tense: Tense::Past,
        evidentiality: Evidentiality::Reported,
        epistemic: EpistemicStatus::AgentBelief,
        source_reliability: SourceReliability::UnverifiedReport,
        source_id: Some("memo:1".to_owned()),
        bitemporal: BitemporalSpan {
            valid_from: Some(TimePoint::Step(0)),
            valid_until: Some(TimePoint::Step(10)),
            recorded_from: Some(TimePoint::Step(1)),
            recorded_until: Some(TimePoint::Step(3)),
            supersedes_fact_id: None,
            revision_kind: RevisionKind::Retraction,
        },
    };

    let text_en = format!(
        "{p1} managed the {loc_en} for steps 0-1; at step 2 {p2} took over. \
         Initially the log recorded {wrong_temp} C for the {loc_en}, but at step 4 it was corrected to {right_temp} C. \
         An alert logged at step 1 was retracted at step 3."
    );
    let text_tr = format!(
        "{p1} 0-1. adımlarda {loc_tr} sorumlusu olarak görev yaptı; 2. adımda {p2} devraldı. \
         Başlangıçta {loc_tr} sıcaklığı {wrong_temp} C kaydedildi, 4. adımda {right_temp} C olarak düzeltildi. \
         1. adımda girilen uyarı 3. adımda geri çekildi."
    );
    let mut spans_en = Vec::new();
    for (nm, eid) in [(p1, 0u32), (p2, 1), (loc_en, 2)] {
        if let Some(sp) = span_for(&text_en, nm, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_en.push(sp);
        }
    }
    let mut spans_tr = Vec::new();
    for (nm, eid) in [(p1, 0u32), (p2, 1), (loc_tr, 2)] {
        if let Some(sp) = span_for(&text_tr, nm, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_tr.push(sp);
        }
    }

    let topic_tag = match rng.gen_range_usize(3) {
        0 => "management",
        1 => "telemetry",
        _ => "registry",
    };
    let rev_focus_tag = match rng.gen_range_usize(3) {
        0 => "world_update",
        1 => "correction",
        _ => "retraction",
    };
    let mut ep = WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: base_ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: EpisodeFamily::BitemporalRevision.domain_id().to_owned(),
        compound_tags: vec![
            "bitemporal".to_owned(),
            topic_tag.to_owned(),
            rev_focus_tag.to_owned(),
        ],
        entities,
        facts: vec![f_mgr_old, f_mgr_new, f_temp_err, f_temp_corr, f_retracted],
        events: Vec::new(),
        observations: Vec::new(),
        beliefs: Vec::new(),
        info_trace: Vec::new(),
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_en".to_owned(),
                lang: Lang::En,
                text: text_en,
                style_tags: vec!["narrative".to_owned(), "bitemporal".to_owned()],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: text_tr,
                style_tags: vec!["narrative".to_owned(), "bitemporal".to_owned()],
                spans: spans_tr,
            },
        ],
        queries: Vec::new(),
        contrasts: Vec::new(),
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("bitemporal_history".to_owned()),
            ambiguity_tags: vec!["valid_vs_recorded_time".to_owned()],
            notes: vec!["Queries reconstruct exact knowledge state as of (valid_at, recorded_at)".to_owned()],
        },
        domain_ext: None,
    };

    let q1_facts: Vec<FactRec> = ep
        .facts_as_of(&TimePoint::Step(1), &TimePoint::Step(2))
        .into_iter()
        .cloned()
        .collect();
    let q2_facts: Vec<FactRec> = ep
        .facts_as_of(&TimePoint::Step(2), &TimePoint::Step(5))
        .into_iter()
        .cloned()
        .collect();
    ep.queries = vec![
        EpisodeQuery {
            query_id: "q_as_of_v1_r2".to_owned(),
            kind: QueryKind::BitemporalAsOf {
                valid_at: TimePoint::Step(1),
                recorded_at: TimePoint::Step(2),
            },
            question_en: "Which facts were active for valid=1 according to the record at step 2?".to_owned(),
            question_tr: Some("2. adımdaki kayda göre valid=1 için hangi olgular geçerliydi?".to_owned()),
            expected_facts: q1_facts,
            expected_answer: Some(format!("{p1}; {wrong_temp} C; alert")),
            expected_best_query_id: None,
        },
        EpisodeQuery {
            query_id: "q_as_of_v2_r5".to_owned(),
            kind: QueryKind::BitemporalAsOf {
                valid_at: TimePoint::Step(2),
                recorded_at: TimePoint::Step(5),
            },
            question_en: "Which facts were active for valid=2 according to the record at step 5?".to_owned(),
            question_tr: Some("5. adımdaki kayda göre valid=2 için hangi olgular geçerliydi?".to_owned()),
            expected_facts: q2_facts,
            expected_answer: Some(format!("{p2}; {right_temp} C")),
            expected_best_query_id: None,
        },
    ];

    vec![ep]
}

// -----------------------------------------------------------------------------
// Family 4: Multi-Agent Observer (DEL Visibility / Observation / Nested Belief)
// -----------------------------------------------------------------------------

fn build_multi_agent_observer_group(
    group_id: u64,
    base_ep_id: u64,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    let actors = pick_distinct_indices(ACTORS_TR.len(), 2, rng);
    let locs = pick_distinct_indices(LOCATIONS_BILINGUAL.len(), 2, rng);
    let (obj_idx, obj_en_s, obj_tr_s) = pick_object_bilingual(rng);
    let (a, b) = (ACTORS_TR[actors[0]], ACTORS_TR[actors[1]]);
    let (l1_en, l1_tr) = LOCATIONS_BILINGUAL[locs[0]];
    let (l2_en, l2_tr) = LOCATIONS_BILINGUAL[locs[1]];
    let (obj_en, obj_tr) = (obj_en_s.as_str(), obj_tr_s.as_str());
    let obs_action_tag = match rng.gen_range_usize(3) {
        0 => "move",
        1 => "hide",
        _ => "relocate",
    };
    let obs_vis_tag = if rng.gen_bool() {
        "asymmetric_2agent"
    } else {
        "nested_2nd_order"
    };

    let entities = vec![
        EntityNode {
            id: 0,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: a.to_owned(),
            aliases: Vec::new(),
            external_ref: Some(format!("agent:{}", actors[0])),
        },
        EntityNode {
            id: 1,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: b.to_owned(),
            aliases: Vec::new(),
            external_ref: Some(format!("agent:{}", actors[1])),
        },
        EntityNode {
            id: 2,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: obj_en.to_owned(),
            aliases: vec![obj_tr.to_owned()],
            external_ref: Some(format!("obj:{obj_idx}")),
        },
        EntityNode {
            id: 3,
            kind: "location".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: l1_en.to_owned(),
            aliases: vec![l1_tr.to_owned()],
            external_ref: Some(format!("loc:{}", locs[0])),
        },
        EntityNode {
            id: 4,
            kind: "location".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: l2_en.to_owned(),
            aliases: vec![l2_tr.to_owned()],
            external_ref: Some(format!("loc:{}", locs[1])),
        },
    ];

    let f_loc1 = synthetic_fact(
        1,
        "at_location",
        2,
        vec![("place".to_owned(), SemanticValue::Entity(3))],
        BitemporalSpan {
            valid_from: Some(TimePoint::Step(0)),
            valid_until: Some(TimePoint::Step(1)),
            recorded_from: Some(TimePoint::Step(0)),
            recorded_until: None,
            supersedes_fact_id: None,
            revision_kind: RevisionKind::Initial,
        },
    );
    let f_loc2 = synthetic_fact(
        2,
        "at_location",
        2,
        vec![("place".to_owned(), SemanticValue::Entity(4))],
        BitemporalSpan {
            valid_from: Some(TimePoint::Step(1)),
            valid_until: None,
            recorded_from: Some(TimePoint::Step(1)),
            recorded_until: None,
            supersedes_fact_id: Some(1),
            revision_kind: RevisionKind::WorldUpdate,
        },
    );

    let ev_move = EventRec {
        id: 10,
        step: 1,
        relation: "move".to_owned(),
        roles: vec![
            ("agent".to_owned(), SemanticValue::Entity(1)),
            ("theme".to_owned(), SemanticValue::Entity(2)),
            ("from".to_owned(), SemanticValue::Entity(3)),
            ("to".to_owned(), SemanticValue::Entity(4)),
        ],
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        tense: Tense::Past,
        evidentiality: Evidentiality::Direct,
        epistemic: EpistemicStatus::SyntheticWorldTruth,
        source_reliability: SourceReliability::SyntheticOracle,
        visibility: VisibilitySpec::Agents(vec![1]),
        commits_world_state: true,
        added_fact_ids: vec![2],
        closed_fact_ids: vec![1],
        unchanged_entity_ids: vec![0],
    };

    let observations = vec![
        ObservationRec {
            id: 20,
            step: 0,
            observer_entity_id: 0,
            target_event_id: None,
            target_fact_id: Some(1),
            observed_at: TimePoint::Step(0),
            mode: ObservationMode::Direct,
        },
        ObservationRec {
            id: 21,
            step: 0,
            observer_entity_id: 1,
            target_event_id: None,
            target_fact_id: Some(1),
            observed_at: TimePoint::Step(0),
            mode: ObservationMode::Direct,
        },
        ObservationRec {
            id: 22,
            step: 1,
            observer_entity_id: 1,
            target_event_id: Some(10),
            target_fact_id: Some(2),
            observed_at: TimePoint::Step(1),
            mode: ObservationMode::Direct,
        },
    ];

    let beliefs = vec![
        // Agent A still believes object is at l1 (never observed step 1)
        BeliefRec {
            id: 30,
            holder_entity_id: 0,
            about_holder_entity_id: None,
            about_belief_id: None,
            fact_id: 1,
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
        },
        // Agent B knows object is at l2 at step 1
        BeliefRec {
            id: 31,
            holder_entity_id: 1,
            about_holder_entity_id: None,
            about_belief_id: None,
            fact_id: 2,
            epistemic: EpistemicStatus::AgentBelief,
            source_reliability: SourceReliability::VerifiedReference,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(1)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(1)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::WorldUpdate,
            },
        },
        // 2nd-order nested belief: B knows that A still believes fact 1 (belief 30)
        BeliefRec {
            id: 32,
            holder_entity_id: 1,
            about_holder_entity_id: Some(0),
            about_belief_id: Some(30),
            fact_id: 1,
            epistemic: EpistemicStatus::AgentBelief,
            source_reliability: SourceReliability::VerifiedReference,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(1)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(1)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
    ];

    let text_en = format!(
        "At step 0 both {a} and {b} saw the {obj_en} in the {l1_en}. \
         After {a} left, {b} moved the {obj_en} to the {l2_en}."
    );
    let text_tr = format!(
        "0. adımda hem {a} hem {b} {obj_tr}'ı {l1_tr} içinde gördü. \
         {a} ayrıldıktan sonra {b} {obj_tr}'ı {l2_tr} içine taşıdı."
    );
    let ev_move_en = format!("After {a} left, {b} moved the {obj_en} to the {l2_en}.");
    let ev_move_tr = format!("{a} ayrıldıktan sonra {b} {obj_tr}'ı {l2_tr} içine taşıdı.");
    let mut spans_en = Vec::new();
    for (nm, eid) in [(a, 0u32), (b, 1), (obj_en, 2), (l1_en, 3), (l2_en, 4)] {
        if let Some(sp) = span_for(&text_en, nm, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_en.push(sp);
        }
    }
    if let Some(sp) = span_for(&text_en, &ev_move_en, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_en.push(sp);
    }
    let mut spans_tr = Vec::new();
    for (nm, eid) in [(a, 0u32), (b, 1), (obj_tr, 2), (l1_tr, 3), (l2_tr, 4)] {
        if let Some(sp) = span_for(&text_tr, nm, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_tr.push(sp);
        }
    }
    if let Some(sp) = span_for(&text_tr, &ev_move_tr, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_tr.push(sp);
    }

    vec![WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: base_ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: EpisodeFamily::MultiAgentObserver.domain_id().to_owned(),
        compound_tags: vec![
            "observer".to_owned(),
            obs_action_tag.to_owned(),
            obs_vis_tag.to_owned(),
        ],
        entities,
        facts: vec![f_loc1.clone(), f_loc2.clone()],
        events: vec![ev_move],
        observations,
        beliefs,
        info_trace: Vec::new(),
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_en".to_owned(),
                lang: Lang::En,
                text: text_en,
                style_tags: vec!["del_narrative".to_owned()],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: text_tr,
                style_tags: vec!["del_narrative".to_owned()],
                spans: spans_tr,
            },
        ],
        queries: vec![
            EpisodeQuery {
                query_id: "q_agent_a_belief".to_owned(),
                kind: QueryKind::AgentBelief {
                    holder_entity_id: 0,
                    valid_at: TimePoint::Step(1),
                    recorded_at: TimePoint::Step(1),
                },
                question_en: format!("Where does {a} believe the {obj_en} is after step 1?"),
                question_tr: Some(format!("1. adımdan sonra {a} {obj_tr}'ın nerede olduğuna inanır?")),
                expected_facts: vec![f_loc1],
                expected_answer: Some(l1_en.to_owned()),
                expected_best_query_id: None,
            },
            EpisodeQuery {
                query_id: "q_agent_b_belief".to_owned(),
                kind: QueryKind::AgentBelief {
                    holder_entity_id: 1,
                    valid_at: TimePoint::Step(1),
                    recorded_at: TimePoint::Step(1),
                },
                question_en: format!("Where does {b} believe the {obj_en} is after step 1?"),
                question_tr: Some(format!("1. adımdan sonra {b} {obj_tr}'ın nerede olduğuna inanır?")),
                expected_facts: vec![f_loc2],
                expected_answer: Some(l2_en.to_owned()),
                expected_best_query_id: None,
            },
        ],
        contrasts: Vec::new(),
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("del_false_belief".to_owned()),
            ambiguity_tags: vec!["asymmetric_observation".to_owned(), "nested_belief".to_owned()],
            notes: vec!["Visibility, observation, and belief are stored independently".to_owned()],
        },
        domain_ext: None,
    }]
}

// -----------------------------------------------------------------------------
// Family 5: Polysemy / Homonym Contrast Pairs (EN + TR + optional Kaikki pack)
// -----------------------------------------------------------------------------

const POLYSEMY_CURATED: &[(&str, Lang, &str, &str, &str, &str)] = &[
    ("bank", Lang::En, "finance_institution", "She deposited the check at the bank before closing.", "river_shore", "They sat along the muddy bank watching the boats."),
    ("bat", Lang::En, "sports_equipment", "He swung the wooden bat across the plate.", "flying_mammal", "A brown bat flew out of the cave at dusk."),
    ("spring", Lang::En, "season", "Flowers bloom quickly in early spring.", "coil_device", "The broken spring inside the clock lost tension."),
    ("crane", Lang::En, "bird", "A white crane stood near the calm marsh.", "lifting_machine", "The tower crane lifted steel beams onto the roof."),
    ("bark", Lang::En, "tree_outer_layer", "Rough bark protects the trunk of an oak tree.", "dog_sound", "A sharp bark echoed from behind the garden gate."),
    ("match", Lang::En, "fire_stick", "He struck a dry match to light the lantern.", "sports_contest", "The final match ended in a narrow victory."),
    ("scale", Lang::En, "weighing_device", "Place the brass weight on the balance scale.", "fish_covering", "Each shiny scale reflected the morning light."),
    ("palm", Lang::En, "hand_surface", "She held the silver coin inside her palm.", "tropical_tree", "A tall palm shaded the quiet stone bench."),
    ("yüz", Lang::Tr, "human_face", "Soğuk rüzgar yüzüne vurunca atkısını sardı.", "number_hundred", "Depoda tam yüz kutu malzeme sayıldı."),
    ("yaz", Lang::Tr, "summer_season", "Bu yaz sahilde oldukça sıcak geçti.", "verb_write", "Raporun özetini defterine temizçe yaz."),
    ("çay", Lang::Tr, "tea_beverage", "Kahvaltıda sıcak bir bardak çay içti.", "small_river", "Köyün kenarındaki çay ilkbaharda taştı."),
    ("kaz", Lang::Tr, "goose_bird", "Bahçede iki beyaz kaz yan yana yürüyordu.", "verb_dig", "Çukuru işaretli noktadan dikkatlice kaz."),
    ("gül", Lang::Tr, "rose_flower", "Vazoda kırmızı bir gül özenle duruyordu.", "verb_smile", "Haberi duyunca neşeyle gül ve rahatla."),
    ("el", Lang::Tr, "human_hand", "Usta sol el ile küçük vidayı sabit tuttu.", "stranger", "Bu köyde ona kimse el gözüyle bakmadı."),
    ("düş", Lang::Tr, "dream_noun", "Gece garip bir düş görüp erken uyandı.", "verb_fall", "Kaygan taşlarda yürürken yere düş dikkat et."),
    ("bin", Lang::Tr, "number_thousand", "Arşivde bin eski belge sırayla incelendi.", "verb_board", "İstasyondaki ilk trene hızlıca bin."),
];

fn build_polysemy_group(
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    // Optionally draw a multi-sense entry from Kaikki when a rich pack is attached
    let pack_pair = pack.zip(index).and_then(|(p, idx)| {
        let entries = p.kaikki_entries();
        let senses = p.kaikki_senses();
        let _ = idx;
        if entries.is_empty() || senses.len() < 2 {
            return None;
        }
        let start = rng.gen_range_usize(entries.len());
        for off in 0..entries.len().min(64) {
            let e = &entries[(start + off) % entries.len()];
            let es = p.kaikki_entry_senses(e);
            if es.len() >= 2 && (e.morph_flags & (KAIKKI_ACTION_TRANSITIVE | KAIKKI_COUNTABLE)) != 0
            {
                let w = p.str_at(e.word);
                let g1 = p.str_at(es[0].gloss);
                let g2 = p.str_at(es[1].gloss);
                if !w.is_empty() && !g1.is_empty() && !g2.is_empty() && g1 != g2 {
                    return Some((
                        w.to_owned(),
                        Lang::En,
                        "kaikki_sense_0".to_owned(),
                        format!("Context A ({w}): {g1}."),
                        "kaikki_sense_1".to_owned(),
                        format!("Context B ({w}): {g2}."),
                    ));
                }
            }
        }
        None
    });

    let (word, lang, s1_tag, s1_text, s2_tag, s2_text) = if let Some(pp) = pack_pair {
        pp
    } else {
        let &(w, l, t1, x1, t2, x2) =
            &POLYSEMY_CURATED[rng.gen_range_usize(POLYSEMY_CURATED.len())];
        (
            w.to_owned(),
            l,
            t1.to_owned(),
            x1.to_owned(),
            t2.to_owned(),
            x2.to_owned(),
        )
    };

    let sib_id = base_ep_id.wrapping_add(1);
    let make_ep = |ep_id: u64, other_id: u64, sense_tag: &str, text: &str, sense_idx: u32| {
        let ent = EntityNode {
            id: 0,
            kind: "lexeme_sense".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: word.clone(),
            aliases: Vec::new(),
            external_ref: Some(format!("sense:{}:{sense_tag}", lang.as_str())),
        };
        let fact = FactRec {
            id: 1,
            predicate: "has_sense".to_owned(),
            subject: 0,
            args: vec![
                ("sense".to_owned(), SemanticValue::Str(sense_tag.to_owned())),
                ("surface_form".to_owned(), SemanticValue::Str(word.clone())),
            ],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Timeless,
            evidentiality: Evidentiality::Unspecified,
            epistemic: EpistemicStatus::SourceSupportedClaim,
            source_reliability: SourceReliability::VerifiedReference,
            source_id: Some("lexq:polysemy".to_owned()),
            bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
        };
        let mut spans = Vec::new();
        if let Some(sp) = span_for(text, &word, SpanTarget::Entity(0), MentionKind::Canonical) {
            spans.push(sp);
        }
        let mut contrasts = Vec::new();
        if include_contrasts {
            contrasts.push(ContrastLink {
                target_episode_id: other_id,
                kind: ContrastKind::PolysemyHomonym,
                changed_axes: vec!["sense".to_owned(), "context".to_owned()],
                preserves_meaning: false,
            });
        }
        WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: ep_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::PolysemyContrast.domain_id().to_owned(),
            compound_tags: vec![
                "polysemy".to_owned(),
                lang.as_str().to_owned(),
                format!("sense_{sense_idx}"),
            ],
            entities: vec![ent],
            facts: vec![fact.clone()],
            events: Vec::new(),
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![SurfaceRealization {
                surface_id: format!("s_{}_{sense_idx}", lang.as_str()),
                lang,
                text: text.to_owned(),
                style_tags: vec!["polysemy".to_owned()],
                spans,
            }],
            queries: vec![EpisodeQuery {
                query_id: "q_sense".to_owned(),
                kind: QueryKind::ExactFact,
                question_en: format!("Which sense does '{word}' carry in this context?"),
                question_tr: Some(format!("'{word}' bu bağlamda hangi anlamı taşır?")),
                expected_facts: vec![fact],
                expected_answer: Some(sense_tag.to_owned()),
                expected_best_query_id: None,
            }],
            contrasts,
            descriptive_hints: DescriptiveHints {
                structure_hint: Some("lexical_polysemy".to_owned()),
                ambiguity_tags: vec!["homonym".to_owned()],
                notes: vec!["Same surface lemma maps to distinct semantic senses".to_owned()],
            },
            domain_ext: None,
        }
    };

    let mut out = vec![make_ep(base_ep_id, sib_id, &s1_tag, &s1_text, 0)];
    if include_contrasts {
        out.push(make_ep(sib_id, base_ep_id, &s2_tag, &s2_text, 1));
    }
    out
}

// -----------------------------------------------------------------------------
// Family 6: Wiki Source Epistemic (SourceSupportedClaim ≠ SyntheticWorldTruth)
// -----------------------------------------------------------------------------

const WIKI_FALLBACK_CLAIMS: &[(&str, &str, &str, &str, &str)] = &[
    ("Ankara", "capital_of", "Turkey", "Ankara is the capital city of Turkey.", "Istanbul is the capital city of Turkey."),
    ("Paris", "river", "Seine", "Paris lies along the Seine river in northern France.", "Paris lies along the Danube river in northern France."),
    ("Tokyo", "country", "Japan", "Tokyo serves as the capital metropolis of Japan.", "Tokyo serves as the capital metropolis of China."),
    ("Cairo", "river", "Nile", "Cairo sits near the Nile delta in Egypt.", "Cairo sits near the Rhine valley in Egypt."),
    ("Vienna", "river", "Danube", "Vienna is located on the Danube river in Austria.", "Vienna is located on the Thames river in Austria."),
    ("Lisbon", "country", "Portugal", "Lisbon is the largest city and capital of Portugal.", "Lisbon is the largest city and capital of Spain."),
    ("Oslo", "country", "Norway", "Oslo is the capital and economic center of Norway.", "Oslo is the capital and economic center of Sweden."),
    ("Rome", "river", "Tiber", "Rome developed historically along the Tiber river.", "Rome developed historically along the Volga river."),
    ("Prague", "river", "Vltava", "Prague spans both banks of the Vltava river.", "Prague spans both banks of the Seine river."),
    ("Athens", "country", "Greece", "Athens is the historic capital city of Greece.", "Athens is the historic capital city of Italy."),
    ("Dublin", "river", "Liffey", "Dublin is divided by the Liffey river.", "Dublin is divided by the Loire river."),
    ("Warsaw", "river", "Vistula", "Warsaw stands along the Vistula river in Poland.", "Warsaw stands along the Elbe river in Poland."),
];

fn build_wiki_epistemic_group(
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    let pack_claim = pack.zip(index).and_then(|(p, idx)| {
        let docs = p.wiki_docs();
        let ents = p.entities();
        if docs.is_empty() || ents.is_empty() {
            return None;
        }
        let doc_i = if !idx.wiki_lead_docs.is_empty() {
            idx.wiki_lead_docs[rng.gen_range_usize(idx.wiki_lead_docs.len())] as usize
        } else {
            rng.gen_range_usize(docs.len())
        };
        let doc = &docs[doc_i];
        let sents = p.doc_sents(doc);
        let first_sent = sents.first()?;
        let sent_text = p.str_at(first_sent.text).trim();
        let title = p.str_at(doc.title).trim();
        if sent_text.is_empty() || title.is_empty() {
            return None;
        }
        let ent = ents.get(doc.entity_idx as usize)?;
        let claims = p.entity_claims(ent);
        let claim = claims.iter().find(|c| c.val_kind == VAL_KIND_STR)?;
        let obj_val = p.str_at(lexq_core::PackedStr(claim.val_a as u64)).trim();
        if obj_val.is_empty() || !sent_text.contains(obj_val) {
            return None;
        }
        let mut_text = sent_text.replacen(obj_val, "UNKNOWN_REGION", 1);
        Some((
            title.to_owned(),
            format!("P{}", claim.prop_pid),
            obj_val.to_owned(),
            sent_text.to_owned(),
            mut_text,
            format!("wiki:page:{}", doc.page_id),
        ))
    });

    let (subj, pred, obj, src_text, mut_text, src_id) = if let Some(pc) = pack_claim {
        pc
    } else {
        let &(s, p, o, t, m) =
            &WIKI_FALLBACK_CLAIMS[rng.gen_range_usize(WIKI_FALLBACK_CLAIMS.len())];
        (
            s.to_owned(),
            p.to_owned(),
            o.to_owned(),
            t.to_owned(),
            m.to_owned(),
            "wiki:demo_source_a".to_owned(),
        )
    };

    let mut_ep_id = base_ep_id.wrapping_add(1);
    let entities = vec![
        EntityNode {
            id: 0,
            kind: "entity".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: subj.clone(),
            aliases: Vec::new(),
            external_ref: Some(format!("wiki:{subj}")),
        },
        EntityNode {
            id: 1,
            kind: "value".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: obj.clone(),
            aliases: Vec::new(),
            external_ref: None,
        },
    ];

    let supported_fact = FactRec {
        id: 1,
        predicate: pred.clone(),
        subject: 0,
        args: vec![("value".to_owned(), SemanticValue::Entity(1))],
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        tense: Tense::Present,
        evidentiality: Evidentiality::Reported,
        // STRICTLY SourceSupportedClaim — NEVER SyntheticWorldTruth!
        epistemic: EpistemicStatus::SourceSupportedClaim,
        source_reliability: SourceReliability::VerifiedReference,
        source_id: Some(src_id.clone()),
        bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
    };

    let mut spans = Vec::new();
    if let Some(sp) = span_for(&src_text, &obj, SpanTarget::SourceEvidence(1), MentionKind::Verbatim) {
        spans.push(sp);
    }

    let mut contrasts = Vec::new();
    if include_contrasts {
        contrasts.push(ContrastLink {
            target_episode_id: mut_ep_id,
            kind: ContrastKind::SpanMutation,
            changed_axes: vec!["source_span".to_owned(), "epistemic_status".to_owned()],
            preserves_meaning: false,
        });
    }

    let wiki_claim_tag = match pred.as_str() {
        "capital_of" => "capital",
        "river" => "location",
        _ => "attribute",
    };
    let wiki_conflict_tag = if include_contrasts {
        "two_source_conflict"
    } else {
        "single_source"
    };
    let mut out = vec![WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: base_ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: EpisodeFamily::WikiSourceEpistemic.domain_id().to_owned(),
        compound_tags: vec![
            "wiki".to_owned(),
            wiki_claim_tag.to_owned(),
            wiki_conflict_tag.to_owned(),
        ],
        entities: entities.clone(),
        facts: vec![supported_fact.clone()],
        events: Vec::new(),
        observations: Vec::new(),
        beliefs: Vec::new(),
        info_trace: Vec::new(),
        surfaces: vec![SurfaceRealization {
            surface_id: "s_wiki_a".to_owned(),
            lang: Lang::En,
            text: src_text,
            style_tags: vec!["encyclopedic".to_owned()],
            spans,
        }],
        queries: vec![EpisodeQuery {
            query_id: "q_epistemic".to_owned(),
            kind: QueryKind::EpistemicStatus,
            question_en: format!("According to source '{src_id}', what is '{pred}' of {subj}?"),
            question_tr: None,
            expected_facts: vec![supported_fact],
            expected_answer: Some(format!("SourceSupportedClaim: {obj}")),
            expected_best_query_id: None,
        }],
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("source_backed_claim".to_owned()),
            ambiguity_tags: vec!["not_absolute_truth".to_owned()],
            notes: vec!["Source-supported claims are never labeled SyntheticWorldTruth".to_owned()],
        },
        domain_ext: None,
    }];

    if include_contrasts {
        let conflict_fact = FactRec {
            id: 2,
            predicate: pred,
            subject: 0,
            args: vec![("value".to_owned(), SemanticValue::Str(mut_text.clone()))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Present,
            evidentiality: Evidentiality::Reported,
            epistemic: EpistemicStatus::ConflictingClaims,
            source_reliability: SourceReliability::Conflicting,
            source_id: Some("wiki:mutated_source_b".to_owned()),
            bitemporal: BitemporalSpan::unbounded(RevisionKind::Correction),
        };
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: mut_ep_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::WikiSourceEpistemic.domain_id().to_owned(),
            compound_tags: vec!["wiki".to_owned(), "conflicting_claims".to_owned(), "span_mutation".to_owned()],
            entities,
            facts: vec![conflict_fact.clone()],
            events: Vec::new(),
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![SurfaceRealization {
                surface_id: "s_wiki_mutated".to_owned(),
                lang: Lang::En,
                text: mut_text,
                style_tags: vec!["mutated".to_owned()],
                spans: Vec::new(),
            }],
            queries: vec![EpisodeQuery {
                query_id: "q_epistemic".to_owned(),
                kind: QueryKind::EpistemicStatus,
                question_en: "How does this mutated source compare to Source A?".to_owned(),
                question_tr: None,
                expected_facts: vec![conflict_fact],
                expected_answer: Some("ConflictingClaims".to_owned()),
                expected_best_query_id: None,
            }],
            contrasts: vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ContrastKind::SpanMutation,
                changed_axes: vec!["source_span".to_owned(), "epistemic_status".to_owned()],
                preserves_meaning: false,
            }],
            descriptive_hints: DescriptiveHints::default(),
            domain_ext: None,
        });
    }

    out
}

// -----------------------------------------------------------------------------
// Public batch & streaming entrypoints
// -----------------------------------------------------------------------------

fn build_group_for_family(
    family: EpisodeFamily,
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    match family {
        EpisodeFamily::CspInfoGain => {
            build_csp_info_gain_group(group_id, base_ep_id, include_contrasts, rng)
        }
        EpisodeFamily::StateTransferCounterfactual => {
            build_state_transfer_group(group_id, base_ep_id, include_contrasts, rng)
        }
        EpisodeFamily::BitemporalRevision => build_bitemporal_group(group_id, base_ep_id, rng),
        EpisodeFamily::MultiAgentObserver => {
            build_multi_agent_observer_group(group_id, base_ep_id, rng)
        }
        EpisodeFamily::PolysemyContrast => {
            build_polysemy_group(group_id, base_ep_id, include_contrasts, pack, pack_index, rng)
        }
        EpisodeFamily::WikiSourceEpistemic => {
            build_wiki_epistemic_group(group_id, base_ep_id, include_contrasts, pack, pack_index, rng)
        }
    }
}

/// Generates a deterministic, audited batch of [`WorldEpisode`] records.
/// Split filtering (`PackSplit` × `EpisodeSplitMode`) runs on the entire group BEFORE emitting
/// so sibling variants sharing an `episode_group_id` never leak across train/eval splits.
pub fn generate_episode_batch(
    cfg: &EpisodeGenConfig,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
) -> Vec<WorldEpisode> {
    let active_fams: &[EpisodeFamily] = if cfg.families.is_empty() {
        &EpisodeFamily::ALL
    } else {
        &cfg.families
    };
    let mut out = Vec::with_capacity(cfg.count);
    let max_attempts = (cfg.count.max(1) as u64).saturating_mul(24).max(128);
    let mut slot = 0u64;
    let mut next_ep_id = (cfg.shard_id as u64)
        .wrapping_mul(1_000_000)
        .wrapping_add(1);

    while out.len() < cfg.count && slot < max_attempts {
        let fam = active_fams[(slot as usize) % active_fams.len()];
        let group_id = non_zero_group_id(cfg.seed, cfg.shard_id, slot);
        let mut rng = SplitMix64::from_coords(cfg.seed, cfg.shard_id, slot, 1);
        let group = build_group_for_family(
            fam,
            group_id,
            next_ep_id,
            cfg.include_contrasts,
            pack,
            pack_index,
            &mut rng,
        );
        slot += 1;
        if group.is_empty() {
            continue;
        }
        let compound_sig = group[0].compound_signature();
        if !allows_episode_split(cfg.split, group_id, compound_sig, cfg.split_mode) {
            continue;
        }
        let all_valid = group.iter().all(|ep| audit_world_episode(ep).ok);
        debug_assert!(all_valid, "generated episode failed internal audit");
        if !all_valid {
            continue;
        }
        next_ep_id = next_ep_id.wrapping_add(group.len() as u64 + 1);
        for ep in group {
            out.push(ep.masked_view(cfg.view_mask));
            if out.len() >= cfg.count {
                break;
            }
        }
    }
    out
}

#[cfg(feature = "native")]
#[derive(Debug, Clone, Default)]
pub struct EpisodeManifest {
    pub out_dir: String,
    pub total_episodes: u64,
    pub unique_groups: u64,
    pub split: &'static str,
    pub split_mode: &'static str,
    pub jsonl_path: Option<String>,
    pub lxep_path: Option<String>,
    pub by_domain: BTreeMap<String, u64>,
}

#[cfg(feature = "native")]
impl EpisodeManifest {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\n  \"out_dir\": ");
        write_json_str(&mut out, &self.out_dir);
        let _ = write!(
            out,
            ",\n  \"total_episodes\": {},\n  \"unique_groups\": {},\n  \"split\": ",
            self.total_episodes, self.unique_groups
        );
        write_json_str(&mut out, self.split);
        out.push_str(",\n  \"split_mode\": ");
        write_json_str(&mut out, self.split_mode);
        out.push_str(",\n  \"jsonl_path\": ");
        match &self.jsonl_path {
            Some(p) => write_json_str(&mut out, p),
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"lxep_path\": ");
        match &self.lxep_path {
            Some(p) => write_json_str(&mut out, p),
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"by_domain\": {");
        for (i, (k, v)) in self.by_domain.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, k);
            let _ = write!(out, ": {v}");
        }
        out.push_str("}\n}\n");
        out
    }
}

#[cfg(feature = "native")]
pub fn generate_episode_stream(
    cfg: &EpisodeGenConfig,
    out_dir: &std::path::Path,
    emit_jsonl: bool,
    emit_lxep: bool,
    compress: Compression,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
) -> Result<EpisodeManifest, PackError> {
    fs::create_dir_all(out_dir)?;
    let episodes = generate_episode_batch(cfg, pack, pack_index);

    let mut groups = std::collections::BTreeSet::new();
    let mut by_domain: BTreeMap<String, u64> = BTreeMap::new();
    for ep in &episodes {
        groups.insert(ep.episode_group_id);
        *by_domain.entry(ep.domain_id.clone()).or_default() += 1;
    }

    let jsonl_path = if emit_jsonl {
        let ext = match compress {
            Compression::Zstd => "jsonl.zst",
            Compression::None => "jsonl",
        };
        let p: PathBuf = out_dir.join(format!("episodes_shard_{:04}.{ext}", cfg.shard_id));
        let f = File::create(&p)?;
        let bw = BufWriter::with_capacity(128 * 1024, f);
        match compress {
            Compression::Zstd => {
                let mut enc = zstd::stream::write::Encoder::new(bw, 3)?;
                for ep in &episodes {
                    enc.write_all(ep.to_jsonl_line().as_bytes())?;
                    enc.write_all(b"\n")?;
                }
                enc.finish()?.flush()?;
            }
            Compression::None => {
                let mut bw = bw;
                for ep in &episodes {
                    bw.write_all(ep.to_jsonl_line().as_bytes())?;
                    bw.write_all(b"\n")?;
                }
                bw.flush()?;
            }
        }
        Some(p.to_string_lossy().into_owned())
    } else {
        None
    };

    let lxep_path = if emit_lxep {
        let p: PathBuf = out_dir.join(format!("episodes_shard_{:04}.lxep", cfg.shard_id));
        write_lxep_file(&p, &episodes)
            .map_err(|e| PackError::Io(e.to_string()))?;
        Some(p.to_string_lossy().into_owned())
    } else {
        None
    };

    let manifest = EpisodeManifest {
        out_dir: out_dir.to_string_lossy().into_owned(),
        total_episodes: episodes.len() as u64,
        unique_groups: groups.len() as u64,
        split: cfg.split.as_str(),
        split_mode: match cfg.split_mode {
            EpisodeSplitMode::GroupRandom => "group",
            EpisodeSplitMode::CompoundOod => "compound_ood",
        },
        jsonl_path,
        lxep_path,
        by_domain,
    };
    fs::write(out_dir.join("episode_manifest.json"), manifest.to_json_string())?;
    Ok(manifest)
}

/// Loads [`WorldEpisode`] records from `.lxep`, `.jsonl.zst`, or `.jsonl` files.
#[cfg(feature = "native")]
pub fn read_episodes_file(path: &std::path::Path) -> Result<Vec<WorldEpisode>, String> {
    use std::io::Read as _;
    use lexq_core::episode_bin::{LXEP_MAGIC, LxepShard};
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "lxep" || bytes.starts_with(&LXEP_MAGIC) {
        let shard = LxepShard::from_bytes(bytes).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(shard.len());
        for i in 0..shard.len() {
            out.push(shard.get(i).map_err(|e| e.to_string())?);
        }
        return Ok(out);
    }
    let text = if ext == "zst" {
        let mut dec =
            zstd::stream::read::Decoder::new(bytes.as_slice()).map_err(|e| e.to_string())?;
        let mut buf = String::new();
        dec.read_to_string(&mut buf).map_err(|e| e.to_string())?;
        buf
    } else {
        String::from_utf8(bytes).map_err(|e| e.to_string())?
    };
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        out.push(
            WorldEpisode::from_jsonl_line(t)
                .map_err(|e| format!("line {}: {e}", idx + 1))?,
        );
    }
    Ok(out)
}

/// Writes episodes to a JSONL or Zstd-compressed JSONL file, returning bytes written.
#[cfg(feature = "native")]
pub fn write_episodes_jsonl_file(
    path: &std::path::Path,
    episodes: &[WorldEpisode],
    compress: Compression,
) -> Result<u64, PackError> {
    let f = File::create(path)?;
    let bw = BufWriter::with_capacity(256 * 1024, f);
    match compress {
        Compression::Zstd => {
            let mut enc = zstd::stream::write::Encoder::new(bw, 3)?;
            for ep in episodes {
                enc.write_all(ep.to_jsonl_line().as_bytes())?;
                enc.write_all(b"\n")?;
            }
            enc.finish()?.flush()?;
        }
        Compression::None => {
            let mut bw = bw;
            for ep in episodes {
                bw.write_all(ep.to_jsonl_line().as_bytes())?;
                bw.write_all(b"\n")?;
            }
            bw.flush()?;
        }
    }
    Ok(fs::metadata(path)?.len())
}

/// Summary report proving zero group overlap, zero compound-signature overlap, and full atomic
/// tag coverage between `train` and `eval_ood`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompoundOodReport {
    pub train_episodes: usize,
    pub eval_episodes: usize,
    pub train_groups: usize,
    pub eval_groups: usize,
    pub train_compound_sigs: usize,
    pub eval_compound_sigs: usize,
    pub atomic_tags_in_eval: usize,
    pub atomic_tags_covered_in_train: usize,
    pub group_overlap: usize,
    pub compound_overlap: usize,
}

/// Generates a genuine compositional OOD split (MCD-style):
/// - Every `episode_group_id` appears exclusively in either `train` or `eval_ood`.
/// - Every root `compound_signature` appears exclusively in either `train` or `eval_ood`.
/// - Every atomic tag appearing in any `eval_ood` root episode is guaranteed to appear in `train`.
pub fn generate_compound_ood_split(
    seed: u64,
    train_count: usize,
    eval_count: usize,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
) -> (Vec<WorldEpisode>, Vec<WorldEpisode>, CompoundOodReport) {
    use std::collections::BTreeSet;

    let mut groups: Vec<(u64, Vec<WorldEpisode>)> = Vec::new();
    let pool_target = (train_count + eval_count).saturating_mul(2).max(240);
    let mut slot = 0u64;
    let mut next_ep_id = 1u64;
    let mut sig_counts: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();

    while groups.len() < pool_target && slot < (pool_target as u64).saturating_mul(4) {
        let fam = EpisodeFamily::ALL[(slot as usize) % EpisodeFamily::ALL.len()];
        let group_id = non_zero_group_id(seed ^ 0xC00D_0001, 0, slot);
        let mut rng = SplitMix64::from_coords(seed ^ 0xC00D_0002, 0, slot, 1);
        let group = build_group_for_family(
            fam,
            group_id,
            next_ep_id,
            true,
            pack,
            pack_index,
            &mut rng,
        );
        slot += 1;
        if group.is_empty() || !group.iter().all(|ep| audit_world_episode(ep).ok) {
            continue;
        }
        let sig = group[0].compound_signature();
        *sig_counts.entry(sig).or_default() += 1;
        next_ep_id = next_ep_id.wrapping_add(group.len() as u64 + 1);
        groups.push((sig, group));
    }

    // Track which atomic tags appear in at least 2 distinct compound signatures
    let mut tag_to_sigs: std::collections::BTreeMap<String, BTreeSet<u64>> =
        std::collections::BTreeMap::new();
    for (sig, grp) in &groups {
        for tag in &grp[0].compound_tags {
            tag_to_sigs.entry(tag.clone()).or_default().insert(*sig);
        }
    }

    // Pick held-out compound signatures deterministically (approx ~20-25% of distinct sigs)
    // ONLY when every atomic tag of that signature remains covered by at least one train sig!
    let mut eval_sigs: BTreeSet<u64> = BTreeSet::new();
    let mut all_sigs: Vec<u64> = sig_counts.keys().copied().collect();
    let mut picker = SplitMix64::from_coords(seed ^ 0xC00D_0003, 0, 0, 0);
    picker.shuffle(&mut all_sigs);

    for sig in all_sigs {
        let Some((_, rep_grp)) = groups.iter().find(|(s, _)| *s == sig) else {
            continue;
        };
        let can_hold_out = rep_grp[0].compound_tags.iter().all(|tag| {
            tag_to_sigs
                .get(tag)
                .is_some_and(|set| set.iter().any(|&other| other != sig && !eval_sigs.contains(&other)))
        });
        if can_hold_out && (eval_sigs.len() * 4 < sig_counts.len()) {
            eval_sigs.insert(sig);
        }
    }

    let mut train_eps = Vec::new();
    let mut eval_eps = Vec::new();
    let mut train_groups = BTreeSet::new();
    let mut eval_groups = BTreeSet::new();
    let mut train_sig_set = BTreeSet::new();
    let mut eval_sig_set = BTreeSet::new();
    let mut train_tags = BTreeSet::new();
    let mut eval_tags = BTreeSet::new();

    for (sig, grp) in groups {
        if eval_sigs.contains(&sig) {
            if eval_eps.len() < eval_count {
                eval_groups.insert(grp[0].episode_group_id);
                eval_sig_set.insert(sig);
                for t in &grp[0].compound_tags {
                    eval_tags.insert(t.clone());
                }
                for ep in grp {
                    eval_eps.push(ep);
                    if eval_eps.len() >= eval_count {
                        break;
                    }
                }
            }
        } else if train_eps.len() < train_count {
            train_groups.insert(grp[0].episode_group_id);
            train_sig_set.insert(sig);
            for t in &grp[0].compound_tags {
                train_tags.insert(t.clone());
            }
            for ep in grp {
                train_eps.push(ep);
                if train_eps.len() >= train_count {
                    break;
                }
            }
        }
    }

    // Safety pass: ensure every eval tag appears in train_tags even when train_count truncated early
    let missing_tags: Vec<String> = eval_tags.difference(&train_tags).cloned().collect();
    if !missing_tags.is_empty() {
        let mut s = 0u64;
        while eval_tags.iter().any(|t| !train_tags.contains(t)) && s < 2000 {
            let fam = EpisodeFamily::ALL[(s as usize) % EpisodeFamily::ALL.len()];
            let gid = non_zero_group_id(seed ^ 0xC00D_0099, 1, s);
            let mut rng = SplitMix64::from_coords(seed ^ 0xC00D_009A, 1, s, 1);
            let grp = build_group_for_family(fam, gid, next_ep_id, true, pack, pack_index, &mut rng);
            s += 1;
            if grp.is_empty() {
                continue;
            }
            let sig = grp[0].compound_signature();
            if eval_sig_set.contains(&sig) {
                continue;
            }
            if grp[0].compound_tags.iter().any(|t| eval_tags.contains(t) && !train_tags.contains(t)) {
                train_groups.insert(gid);
                train_sig_set.insert(sig);
                for t in &grp[0].compound_tags {
                    train_tags.insert(t.clone());
                }
                next_ep_id = next_ep_id.wrapping_add(grp.len() as u64 + 1);
                train_eps.extend(grp);
            }
        }
    }

    let covered = eval_tags.iter().filter(|t| train_tags.contains(*t)).count();
    let group_overlap = train_groups.intersection(&eval_groups).count();
    let compound_overlap = train_sig_set.intersection(&eval_sig_set).count();

    let report = CompoundOodReport {
        train_episodes: train_eps.len(),
        eval_episodes: eval_eps.len(),
        train_groups: train_groups.len(),
        eval_groups: eval_groups.len(),
        train_compound_sigs: train_sig_set.len(),
        eval_compound_sigs: eval_sig_set.len(),
        atomic_tags_in_eval: eval_tags.len(),
        atomic_tags_covered_in_train: covered,
        group_overlap,
        compound_overlap,
    };
    (train_eps, eval_eps, report)
}

/// High-throughput Rayon-parallel episode generator for 100K–1M+ scale benchmarks and shard builds.
#[cfg(feature = "native")]
pub fn generate_episode_batch_parallel(
    cfg: &EpisodeGenConfig,
    verify: bool,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
) -> Vec<WorldEpisode> {
    use rayon::prelude::*;
    if cfg.count == 0 {
        return Vec::new();
    }
    let active_fams: &[EpisodeFamily] = if cfg.families.is_empty() {
        &EpisodeFamily::ALL
    } else {
        &cfg.families
    };
    // Oversample slots slightly when split filtering is active
    let slot_count = match cfg.split {
        PackSplit::All => cfg.count,
        PackSplit::Train => (cfg.count * 3) / 2 + 64,
        PackSplit::Eval => cfg.count * 12 + 256,
    };
    let shard_base = (cfg.shard_id as u64).wrapping_mul(10_000_000).wrapping_add(1);
    let groups: Vec<Vec<WorldEpisode>> = (0..slot_count as u64)
        .into_par_iter()
        .filter_map(|slot| {
            let fam = active_fams[(slot as usize) % active_fams.len()];
            let group_id = non_zero_group_id(cfg.seed, cfg.shard_id, slot);
            let mut rng = SplitMix64::from_coords(cfg.seed, cfg.shard_id, slot, 1);
            let base_ep_id = shard_base.wrapping_add(slot.wrapping_mul(8));
            let group = build_group_for_family(
                fam,
                group_id,
                base_ep_id,
                cfg.include_contrasts,
                pack,
                pack_index,
                &mut rng,
            );
            if group.is_empty() {
                return None;
            }
            let sig = group[0].compound_signature();
            if !allows_episode_split(cfg.split, group_id, sig, cfg.split_mode) {
                return None;
            }
            if verify && !group.iter().all(|ep| audit_world_episode(ep).ok) {
                return None;
            }
            Some(group)
        })
        .collect();

    let mut out = Vec::with_capacity(cfg.count);
    for grp in groups {
        for ep in grp {
            out.push(ep.masked_view(cfg.view_mask));
            if out.len() >= cfg.count {
                return out;
            }
        }
    }
    out
}
