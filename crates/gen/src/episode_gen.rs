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
use lexq_core::pack::schema::{FLAG_LANG_TR, KAIKKI_ACTION_TRANSITIVE, KAIKKI_COUNTABLE};
#[cfg(feature = "native")]
use lexq_core::types::{Compression, PackError};
use lexq_core::types::{Lang, PackSplit};
use lexq_core::tr_morph::{tr_ablative, tr_accusative, tr_dative, tr_genitive, tr_locative};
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
    CompositionalWorld,
}

impl EpisodeFamily {
    pub const ALL: [EpisodeFamily; 7] = [
        EpisodeFamily::CspInfoGain,
        EpisodeFamily::StateTransferCounterfactual,
        EpisodeFamily::BitemporalRevision,
        EpisodeFamily::MultiAgentObserver,
        EpisodeFamily::PolysemyContrast,
        EpisodeFamily::WikiSourceEpistemic,
        EpisodeFamily::CompositionalWorld,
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
            EpisodeFamily::CompositionalWorld => "compositional_world",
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
            EpisodeFamily::CompositionalWorld => "lexq.world.compositional",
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
            "compositional_world" | "compositional" | "comp_world" => {
                Some(EpisodeFamily::CompositionalWorld)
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
    pub min_steps: Option<usize>,
    pub max_steps: Option<usize>,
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
            min_steps: None,
            max_steps: None,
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

fn push_comp_sent(
    sents: &mut Vec<String>,
    byte_offset: &mut usize,
    spans: &mut Vec<TextSpan>,
    sent: String,
    event_id: Option<u32>,
    extras: &[(&str, SpanTarget, MentionKind)],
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
    for (needle, target, mk) in extras {
        if let Some(sp) = find_word_span_in_sentence(&sent, base, needle, target.clone(), *mk) {
            spans.push(sp);
        }
    }
    sents.push(sent);
}

fn prune_dangling_contrasts(group: &mut [WorldEpisode]) {
    let retained: std::collections::BTreeSet<u64> = group.iter().map(|e| e.episode_id).collect();
    for ep in group.iter_mut() {
        ep.contrasts
            .retain(|c| retained.contains(&c.target_episode_id));
    }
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
        format!("{} {} önce gelir.", names[a], tr_ablative(names[b], true)),
        format!("{} {} önce gelir.", names[c], tr_ablative(names[d], true)),
        format!("{} {} önce gelir.", names[b], tr_ablative(names[c], true)),
        format!("{} {} önce gelir.", names[a], tr_ablative(names[d], true)),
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
        let bad_en_sent = format!("{} arrives before {}.", names[d], names[a]);
        let bad_tr_sent = format!("{} {} önce gelir.", names[d], tr_ablative(names[a], true));
        let c_en = format!("{text_en} {bad_en_sent}");
        let c_tr = format!("{text_tr} {bad_tr_sent}");
        let mut c_spans_en = Vec::new();
        let mut c_spans_tr = Vec::new();
        for (i, nm) in names.iter().enumerate() {
            if let Some(sp) = span_for(&c_en, nm, SpanTarget::Entity(i as u32), MentionKind::Canonical) {
                c_spans_en.push(sp);
            }
            if let Some(sp) = span_for(&c_tr, nm, SpanTarget::Entity(i as u32), MentionKind::Canonical) {
                c_spans_tr.push(sp);
            }
        }
        for (i, ev_line) in clue_en.iter().enumerate() {
            if let Some(sp) = span_for(&c_en, ev_line, SpanTarget::Event((i + 1) as u32), MentionKind::Verbatim) {
                c_spans_en.push(sp);
            }
        }
        for (i, ev_line) in clue_tr.iter().enumerate() {
            if let Some(sp) = span_for(&c_tr, ev_line, SpanTarget::Event((i + 1) as u32), MentionKind::Verbatim) {
                c_spans_tr.push(sp);
            }
        }
        if let Some(sp) = span_for(&c_en, &bad_en_sent, SpanTarget::Event(5), MentionKind::Verbatim) {
            c_spans_en.push(sp);
        }
        if let Some(sp) = span_for(&c_tr, &bad_tr_sent, SpanTarget::Event(5), MentionKind::Verbatim) {
            c_spans_tr.push(sp);
        }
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
                csp_style_tag.to_owned(),
                csp_cost_tag.to_owned(),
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
                    spans: c_spans_en,
                },
                SurfaceRealization {
                    surface_id: "s_tr".to_owned(),
                    lang: Lang::Tr,
                    text: c_tr,
                    style_tags: vec!["contradiction".to_owned()],
                    spans: c_spans_tr,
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

    let obj_tr_acc = tr_accusative(obj_tr, false);
    let b_tr_dat = tr_dative(b_tr, true);
    let c_tr_dat = tr_dative(c_tr, true);
    let non_commit_mode = rng.gen_range_usize(3);
    let (ev2_pol, ev2_mod, ev2_en, ev2_tr, mod_tag) = match non_commit_mode {
        0 => (
            Polarity::Negative,
            Modality::Actual,
            format!("{b_en} did not give the {obj_en} to {c_en}."),
            format!("{b_tr} {obj_tr_acc} {c_tr_dat} vermedi."),
            "negated",
        ),
        1 => (
            Polarity::Positive,
            Modality::Planned,
            format!("{b_en} planned to give the {obj_en} to {c_en}."),
            format!("{b_tr} {obj_tr_acc} {c_tr_dat} vermeyi planladı."),
            "planned",
        ),
        _ => (
            Polarity::Positive,
            Modality::Hypothetical,
            format!("{b_en} might give the {obj_en} to {c_en}."),
            format!("{b_tr} {obj_tr_acc} {c_tr_dat} verebilir."),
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
    let ev1_en_conv = format!("{b_en} received the {obj_en} from {a_en}.");
    let text_en_converse = format!("{ev1_en_conv} {ev2_en}");
    let ev1_en_coref = format!("{a_en} held the {obj_en} and handed it to {b_en}.");
    let text_en_coref = format!("{ev1_en_coref} {ev2_en}");
    let ev1_tr_sent = format!("{a_tr} {obj_tr_acc} {b_tr_dat} verdi.");
    let text_tr_sov = format!("{ev1_tr_sent} {ev2_tr}");
    let ev1_tr_conv = format!("{b_tr} {obj_tr_acc} {} aldı.", tr_ablative(a_tr, true));
    let ev1_tr_coref = format!("{a_tr} {obj_tr_acc} aldı ve onu {b_tr_dat} verdi.");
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
    for (needle, eid) in [(a_en, 0u32), (b_en, 1), (c_en, 2), (obj_en, 3)] {
        if let Some(sp) = span_for(&text_en_coref, needle, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_coref.push(sp);
        }
    }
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
    if let Some(sp) = span_for(&text_en_coref, &ev2_en, SpanTarget::Event(11), MentionKind::Verbatim) {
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
    for (needle, eid, mk) in [
        (a_tr, 0u32, MentionKind::Canonical),
        (b_tr, 1, MentionKind::Inflected),
        (c_tr, 2, MentionKind::Inflected),
        (obj_tr, 3, MentionKind::Inflected),
    ] {
        if let Some(sp) = span_for(&text_tr_coref, needle, SpanTarget::Entity(eid), mk) {
            spans_tr_coref.push(sp);
        }
    }
    if let Some(sp) = span_for(&text_tr_coref, "onu", SpanTarget::Entity(3), MentionKind::Pronoun) {
        spans_tr_coref.push(sp);
    }
    if let Some(sp) = span_for(&text_tr_coref, &ev1_tr_coref, SpanTarget::Event(10), MentionKind::Verbatim) {
        spans_tr_coref.push(sp);
    }
    if let Some(sp) = span_for(&text_tr_coref, &ev2_tr, SpanTarget::Event(11), MentionKind::Verbatim) {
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
        let text_tr_converse = format!("{ev1_tr_conv} {ev2_tr}");
        let mut p_spans_en = Vec::new();
        for (needle, eid) in [(a_en, 0u32), (b_en, 1), (c_en, 2), (obj_en, 3)] {
            if let Some(sp) = span_for(&text_en_converse, needle, SpanTarget::Entity(eid), MentionKind::Canonical) {
                p_spans_en.push(sp);
            }
        }
        if let Some(sp) = span_for(&text_en_converse, &ev1_en_conv, SpanTarget::Event(10), MentionKind::Verbatim) {
            p_spans_en.push(sp);
        }
        if let Some(sp) = span_for(&text_en_converse, &ev2_en, SpanTarget::Event(11), MentionKind::Verbatim) {
            p_spans_en.push(sp);
        }
        for (needle, role) in [(a_en, "agent"), (b_en, "recipient"), (obj_en, "theme")] {
            if let Some(sp) = span_for(&text_en_converse, needle, SpanTarget::Role { event_id: 10, role: role.to_owned() }, MentionKind::Canonical) {
                p_spans_en.push(sp);
            }
        }
        let mut p_spans_tr = Vec::new();
        for (needle, eid, mk) in [
            (a_tr, 0u32, MentionKind::Inflected),
            (b_tr, 1, MentionKind::Canonical),
            (c_tr, 2, MentionKind::Inflected),
            (obj_tr, 3, MentionKind::Inflected),
        ] {
            if let Some(sp) = span_for(&text_tr_converse, needle, SpanTarget::Entity(eid), mk) {
                p_spans_tr.push(sp);
            }
        }
        if let Some(sp) = span_for(&text_tr_converse, &ev1_tr_conv, SpanTarget::Event(10), MentionKind::Verbatim) {
            p_spans_tr.push(sp);
        }
        if let Some(sp) = span_for(&text_tr_converse, &ev2_tr, SpanTarget::Event(11), MentionKind::Verbatim) {
            p_spans_tr.push(sp);
        }
        for (needle, role, mk) in [
            (a_tr, "agent", MentionKind::Inflected),
            (b_tr, "recipient", MentionKind::Canonical),
            (obj_tr, "theme", MentionKind::Inflected),
        ] {
            if let Some(sp) = span_for(&text_tr_converse, needle, SpanTarget::Role { event_id: 10, role: role.to_owned() }, mk) {
                p_spans_tr.push(sp);
            }
        }
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: para_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
            compound_tags: vec![
                "transfer".to_owned(),
                "converse".to_owned(),
                mod_tag.to_owned(),
                rel_tag.to_owned(),
                evid_tag.to_owned(),
            ],
            entities: entities.clone(),
            facts: vec![f0.clone(), f1],
            events: vec![ev1.clone(), ev2.clone()],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![
                SurfaceRealization {
                    surface_id: "s_en_converse".to_owned(),
                    lang: Lang::En,
                    text: text_en_converse,
                    style_tags: vec!["converse".to_owned()],
                    spans: p_spans_en,
                },
                SurfaceRealization {
                    surface_id: "s_tr_converse".to_owned(),
                    lang: Lang::Tr,
                    text: text_tr_converse,
                    style_tags: vec!["converse".to_owned()],
                    spans: p_spans_tr,
                },
            ],
            queries: vec![EpisodeQuery {
                query_id: "q_final_owner".to_owned(),
                kind: QueryKind::FinalState,
                question_en: format!("Who owns the {obj_en} at the end?"),
                question_tr: Some(format!("Sonunda {obj_tr} kimin elindedir?")),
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
        let swap_en = format!("{a_en} gave the {obj_en} to {c_en}.");
        let swap_tr = format!("{a_tr} {obj_tr_acc} {c_tr_dat} verdi.");
        let mut s_spans_en = Vec::new();
        for (needle, eid) in [(a_en, 0u32), (c_en, 2), (obj_en, 3)] {
            if let Some(sp) = span_for(&swap_en, needle, SpanTarget::Entity(eid), MentionKind::Canonical) {
                s_spans_en.push(sp);
            }
        }
        if let Some(sp) = span_for(&swap_en, &swap_en, SpanTarget::Event(10), MentionKind::Verbatim) {
            s_spans_en.push(sp);
        }
        for (needle, role) in [(a_en, "agent"), (c_en, "recipient"), (obj_en, "theme")] {
            if let Some(sp) = span_for(&swap_en, needle, SpanTarget::Role { event_id: 10, role: role.to_owned() }, MentionKind::Canonical) {
                s_spans_en.push(sp);
            }
        }
        let mut s_spans_tr = Vec::new();
        for (needle, eid, mk) in [
            (a_tr, 0u32, MentionKind::Canonical),
            (c_tr, 2, MentionKind::Inflected),
            (obj_tr, 3, MentionKind::Inflected),
        ] {
            if let Some(sp) = span_for(&swap_tr, needle, SpanTarget::Entity(eid), mk) {
                s_spans_tr.push(sp);
            }
        }
        if let Some(sp) = span_for(&swap_tr, &swap_tr, SpanTarget::Event(10), MentionKind::Verbatim) {
            s_spans_tr.push(sp);
        }
        for (needle, role, mk) in [
            (a_tr, "agent", MentionKind::Canonical),
            (c_tr, "recipient", MentionKind::Inflected),
            (obj_tr, "theme", MentionKind::Inflected),
        ] {
            if let Some(sp) = span_for(&swap_tr, needle, SpanTarget::Role { event_id: 10, role: role.to_owned() }, mk) {
                s_spans_tr.push(sp);
            }
        }
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: swap_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
            compound_tags: vec![
                "transfer".to_owned(),
                "role_swap".to_owned(),
                mod_tag.to_owned(),
                rel_tag.to_owned(),
                evid_tag.to_owned(),
            ],
            entities: entities.clone(),
            facts: vec![f0.clone(), f_swap.clone()],
            events: vec![ev1_swap],
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![
                SurfaceRealization {
                    surface_id: "s_en_swap".to_owned(),
                    lang: Lang::En,
                    text: swap_en,
                    style_tags: vec!["role_swap".to_owned()],
                    spans: s_spans_en,
                },
                SurfaceRealization {
                    surface_id: "s_tr_swap".to_owned(),
                    lang: Lang::Tr,
                    text: swap_tr,
                    style_tags: vec!["role_swap".to_owned()],
                    spans: s_spans_tr,
                },
            ],
            queries: vec![EpisodeQuery {
                query_id: "q_final_owner".to_owned(),
                kind: QueryKind::FinalState,
                question_en: format!("Who owns the {obj_en} at the end?"),
                question_tr: Some(format!("Sonunda {obj_tr} kimin elindedir?")),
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
        let neg_en = format!("{a_en} did not give the {obj_en} to {b_en}.");
        let neg_tr = format!("{a_tr} {obj_tr_acc} {b_tr_dat} vermedi.");
        let mut n_spans_en = Vec::new();
        for (needle, eid) in [(a_en, 0u32), (b_en, 1), (obj_en, 3)] {
            if let Some(sp) = span_for(&neg_en, needle, SpanTarget::Entity(eid), MentionKind::Canonical) {
                n_spans_en.push(sp);
            }
        }
        if let Some(sp) = span_for(&neg_en, &neg_en, SpanTarget::Event(10), MentionKind::Verbatim) {
            n_spans_en.push(sp);
        }
        for (needle, role) in [(a_en, "agent"), (b_en, "recipient"), (obj_en, "theme")] {
            if let Some(sp) = span_for(&neg_en, needle, SpanTarget::Role { event_id: 10, role: role.to_owned() }, MentionKind::Canonical) {
                n_spans_en.push(sp);
            }
        }
        let mut n_spans_tr = Vec::new();
        for (needle, eid, mk) in [
            (a_tr, 0u32, MentionKind::Canonical),
            (b_tr, 1, MentionKind::Inflected),
            (obj_tr, 3, MentionKind::Inflected),
        ] {
            if let Some(sp) = span_for(&neg_tr, needle, SpanTarget::Entity(eid), mk) {
                n_spans_tr.push(sp);
            }
        }
        if let Some(sp) = span_for(&neg_tr, &neg_tr, SpanTarget::Event(10), MentionKind::Verbatim) {
            n_spans_tr.push(sp);
        }
        for (needle, role, mk) in [
            (a_tr, "agent", MentionKind::Canonical),
            (b_tr, "recipient", MentionKind::Inflected),
            (obj_tr, "theme", MentionKind::Inflected),
        ] {
            if let Some(sp) = span_for(&neg_tr, needle, SpanTarget::Role { event_id: 10, role: role.to_owned() }, mk) {
                n_spans_tr.push(sp);
            }
        }
        out.push(WorldEpisode {
            schema_version: WORLD_EPISODE_SCHEMA_VERSION,
            episode_id: pol_id,
            episode_group_id: group_id,
            producer: "lexq".to_owned(),
            domain_id: EpisodeFamily::StateTransferCounterfactual.domain_id().to_owned(),
            compound_tags: {
                let mut t = vec![
                    "transfer".to_owned(),
                    "negated".to_owned(),
                    "polarity_flip".to_owned(),
                    rel_tag.to_owned(),
                    evid_tag.to_owned(),
                ];
                if mod_tag != "negated" {
                    t.push(mod_tag.to_owned());
                }
                t
            },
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
            surfaces: vec![
                SurfaceRealization {
                    surface_id: "s_en_neg".to_owned(),
                    lang: Lang::En,
                    text: neg_en,
                    style_tags: vec!["negated".to_owned()],
                    spans: n_spans_en,
                },
                SurfaceRealization {
                    surface_id: "s_tr_neg".to_owned(),
                    lang: Lang::Tr,
                    text: neg_tr,
                    style_tags: vec!["negated".to_owned()],
                    spans: n_spans_tr,
                },
            ],
            queries: vec![EpisodeQuery {
                query_id: "q_final_owner".to_owned(),
                kind: QueryKind::FinalState,
                question_en: format!("Who owns the {obj_en} at the end?"),
                question_tr: Some(format!("Sonunda {obj_tr} kimin elindedir?")),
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

    let obj_tr_acc = tr_accusative(obj_tr, false);
    let obj_tr_gen = tr_genitive(obj_tr, false);
    let l1_tr_loc = tr_locative(l1_tr, false);
    let l2_tr_dat = tr_dative(l2_tr, false);
    let init_en = format!("At step 0 both {a} and {b} saw the {obj_en} in the {l1_en}.");
    let init_tr = format!("0. adımda hem {a} hem {b} {obj_tr_acc} {l1_tr_loc} gördü.");
    let ev_move_en = format!("After {a} left, {b} moved the {obj_en} to the {l2_en}.");
    let ev_move_tr = format!("{a} ayrıldıktan sonra {b} {obj_tr_acc} {l2_tr_dat} taşıdı.");
    let text_en = format!("{init_en} {ev_move_en}");
    let text_tr = format!("{init_tr} {ev_move_tr}");
    let mut spans_en = Vec::new();
    for (nm, eid) in [(a, 0u32), (b, 1), (obj_en, 2), (l1_en, 3), (l2_en, 4)] {
        if let Some(sp) = span_for(&text_en, nm, SpanTarget::Entity(eid), MentionKind::Canonical) {
            spans_en.push(sp);
        }
    }
    if let Some(sp) = span_for(&text_en, &init_en, SpanTarget::Fact(1), MentionKind::Verbatim) {
        spans_en.push(sp);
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
    if let Some(sp) = span_for(&text_tr, &init_tr, SpanTarget::Fact(1), MentionKind::Verbatim) {
        spans_tr.push(sp);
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
                question_tr: Some(format!("1. adımdan sonra {a} {obj_tr_gen} nerede olduğuna inanır?")),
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
                question_tr: Some(format!("1. adımdan sonra {b} {obj_tr_gen} nerede olduğuna inanır?")),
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
        let pack_lang = if (p.header().flags & FLAG_LANG_TR) != 0 {
            Lang::Tr
        } else {
            Lang::En
        };
        let start = rng.gen_range_usize(entries.len());
        for off in 0..entries.len().min(96) {
            let e = &entries[(start + off) % entries.len()];
            let es = p.kaikki_entry_senses(e);
            if es.len() >= 2
                && (pack_lang == Lang::Tr
                    || (e.morph_flags & (KAIKKI_ACTION_TRANSITIVE | KAIKKI_COUNTABLE)) != 0
                    || es.len() >= 3)
            {
                let w = p.str_at(e.word).trim();
                let g1 = p.str_at(es[0].gloss).trim();
                let g2 = p.str_at(es[1].gloss).trim();
                if !w.is_empty() && !g1.is_empty() && !g2.is_empty() && !g1.eq_ignore_ascii_case(g2)
                {
                    let (ctx_a, ctx_b) = match pack_lang {
                        Lang::Tr => (
                            format!("Bağlam A ({w}): {g1}."),
                            format!("Bağlam B ({w}): {g2}."),
                        ),
                        Lang::En => (
                            format!("Context A ({w}): {g1}."),
                            format!("Context B ({w}): {g2}."),
                        ),
                    };
                    return Some((
                        w.to_owned(),
                        pack_lang,
                        "kaikki_sense_0".to_owned(),
                        ctx_a,
                        "kaikki_sense_1".to_owned(),
                        ctx_b,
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
            surfaces: {
                let alt_lang = if lang == Lang::En { Lang::Tr } else { Lang::En };
                let alt_text = if lang == Lang::En {
                    format!("İngilizce '{word}' sözcüğünün bu bağlamdaki anlamı: {sense_tag}.")
                } else {
                    format!("The meaning of Turkish '{word}' in this context is: {sense_tag}.")
                };
                vec![
                    SurfaceRealization {
                        surface_id: format!("s_{}_{sense_idx}", lang.as_str()),
                        lang,
                        text: text.to_owned(),
                        style_tags: vec!["polysemy".to_owned()],
                        spans,
                    },
                    SurfaceRealization {
                        surface_id: format!("s_{}_{sense_idx}_gloss", alt_lang.as_str()),
                        lang: alt_lang,
                        text: alt_text,
                        style_tags: vec!["polysemy_gloss".to_owned()],
                        spans: Vec::new(),
                    },
                ]
            },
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

const WIKI_FALLBACK_CLAIMS: &[(&str, &str, &str, &str, &str, &str, &str)] = &[
    ("Ankara", "capital_of", "Turkey", "Ankara is the capital city of Turkey.", "Istanbul is the capital city of Turkey.", "Ankara, Türkiye'nin başkentidir.", "İstanbul, Türkiye'nin başkentidir."),
    ("Paris", "river", "Seine", "Paris lies along the Seine river in northern France.", "Paris lies along the Danube river in northern France.", "Paris, kuzey Fransa'da Seine Nehri kıyısında yer alır.", "Paris, kuzey Fransa'da Tuna Nehri kıyısında yer alır."),
    ("Tokyo", "country", "Japan", "Tokyo serves as the capital metropolis of Japan.", "Tokyo serves as the capital metropolis of China.", "Tokyo, Japonya'nın başkent metropolüdür.", "Tokyo, Çin'in başkent metropolüdür."),
    ("Cairo", "river", "Nile", "Cairo sits near the Nile delta in Egypt.", "Cairo sits near the Rhine valley in Egypt.", "Kahire, Mısır'da Nil deltası yakınında yer alır.", "Kahire, Mısır'da Ren vadisi yakınında yer alır."),
    ("Vienna", "river", "Danube", "Vienna is located on the Danube river in Austria.", "Vienna is located on the Thames river in Austria.", "Viyana, Avusturya'da Tuna Nehri üzerinde bulunur.", "Viyana, Avusturya'da Thames Nehri üzerinde bulunur."),
    ("Lisbon", "country", "Portugal", "Lisbon is the largest city and capital of Portugal.", "Lisbon is the largest city and capital of Spain.", "Lizbon, Portekiz'in en büyük şehri ve başkentidir.", "Lizbon, İspanya'nın en büyük şehri ve başkentidir."),
    ("Oslo", "country", "Norway", "Oslo is the capital and economic center of Norway.", "Oslo is the capital and economic center of Sweden.", "Oslo, Norveç'in başkenti ve ekonomik merkezidir.", "Oslo, İsveç'in başkenti ve ekonomik merkezidir."),
    ("Rome", "river", "Tiber", "Rome developed historically along the Tiber river.", "Rome developed historically along the Volga river.", "Roma tarihsel olarak Tiber Nehri boyunca gelişmiştir.", "Roma tarihsel olarak Volga Nehri boyunca gelişmiştir."),
    ("Prague", "river", "Vltava", "Prague spans both banks of the Vltava river.", "Prague spans both banks of the Seine river.", "Prag, Vltava Nehri'nin iki yakasına yayılır.", "Prag, Seine Nehri'nin iki yakasına yayılır."),
    ("Athens", "country", "Greece", "Athens is the historic capital city of Greece.", "Athens is the historic capital city of Italy.", "Atina, Yunanistan'ın tarihi başkentidir.", "Atina, İtalya'nın tarihi başkentidir."),
    ("Dublin", "river", "Liffey", "Dublin is divided by the Liffey river.", "Dublin is divided by the Loire river.", "Dublin, Liffey Nehri tarafından ikiye ayrılır.", "Dublin, Loire Nehri tarafından ikiye ayrılır."),
    ("Warsaw", "river", "Vistula", "Warsaw stands along the Vistula river in Poland.", "Warsaw stands along the Elbe river in Poland.", "Varşova, Polonya'da Vistül Nehri kıyısında bulunur.", "Varşova, Polonya'da Elbe Nehri kıyısında bulunur."),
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
        let (claim, obj_val) = claims.iter().find_map(|c| {
            let (val_s, _) = crate::p3::format_claim_value(p, c)?;
            let trimmed = val_s.trim().to_owned();
            (!trimmed.is_empty() && sent_text.contains(&trimmed)).then_some((c, trimmed))
        })?;
        let mut_text = sent_text.replacen(&obj_val, "UNKNOWN_REGION", 1);
        Some((
            title.to_owned(),
            format!("P{}", claim.prop_pid),
            obj_val,
            sent_text.to_owned(),
            mut_text,
            format!("wiki:page:{}", doc.page_id),
            format!("Kaynak '{title}' (P{}) iddiası: {sent_text}", claim.prop_pid),
            format!("Değiştirilmiş kaynak '{title}' (P{}) iddiası: UNKNOWN_REGION", claim.prop_pid),
        ))
    });

    let (subj, pred, obj, src_text, mut_text, src_id, tr_text, tr_mut_text) =
        if let Some(pc) = pack_claim {
            pc
        } else {
            let &(s, p, o, t, m, tt, tm) =
                &WIKI_FALLBACK_CLAIMS[rng.gen_range_usize(WIKI_FALLBACK_CLAIMS.len())];
            (
                s.to_owned(),
                p.to_owned(),
                o.to_owned(),
                t.to_owned(),
                m.to_owned(),
                "wiki:demo_source_a".to_owned(),
                tt.to_owned(),
                tm.to_owned(),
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
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_wiki_a".to_owned(),
                lang: Lang::En,
                text: src_text,
                style_tags: vec!["encyclopedic".to_owned()],
                spans,
            },
            SurfaceRealization {
                surface_id: "s_wiki_a_tr".to_owned(),
                lang: Lang::Tr,
                text: tr_text,
                style_tags: vec!["encyclopedic".to_owned()],
                spans: Vec::new(),
            },
        ],
        queries: vec![EpisodeQuery {
            query_id: "q_epistemic".to_owned(),
            kind: QueryKind::EpistemicStatus,
            question_en: format!("According to source '{src_id}', what is '{pred}' of {subj}?"),
            question_tr: Some(format!("'{src_id}' kaynağına göre {subj} için '{pred}' değeri nedir?")),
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
            compound_tags: vec![
                "wiki".to_owned(),
                "conflicting_claims".to_owned(),
                "span_mutation".to_owned(),
                wiki_claim_tag.to_owned(),
                wiki_conflict_tag.to_owned(),
            ],
            entities,
            facts: vec![conflict_fact.clone()],
            events: Vec::new(),
            observations: Vec::new(),
            beliefs: Vec::new(),
            info_trace: Vec::new(),
            surfaces: vec![
                SurfaceRealization {
                    surface_id: "s_wiki_mutated".to_owned(),
                    lang: Lang::En,
                    text: mut_text,
                    style_tags: vec!["mutated".to_owned()],
                    spans: Vec::new(),
                },
                SurfaceRealization {
                    surface_id: "s_wiki_mutated_tr".to_owned(),
                    lang: Lang::Tr,
                    text: tr_mut_text,
                    style_tags: vec!["mutated".to_owned()],
                    spans: Vec::new(),
                },
            ],
            queries: vec![EpisodeQuery {
                query_id: "q_epistemic".to_owned(),
                kind: QueryKind::EpistemicStatus,
                question_en: "How does this mutated source compare to Source A?".to_owned(),
                question_tr: Some("Bu değiştirilmiş kaynak Kaynak A ile nasıl karşılaştırılır?".to_owned()),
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
// Family 7: Compositional Multi-Phenomenon World Composer
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum CompStepKind {
    Transfer {
        agent: u32,
        recipient: u32,
        obj: u32,
        pol: Polarity,
        modality: Modality,
        evid: Evidentiality,
    },
    Move {
        agent: u32,
        obj: u32,
        to_loc: u32,
        asymmetric: bool,
        nested_belief: bool,
    },
    BitemporalCorrection {
        obj: u32,
        wrong_val: i64,
        right_val: i64,
    },
    BitemporalRetraction {
        agent: u32,
    },
    SourceClaim {
        obj: u32,
        conflicting: bool,
    },
}

#[allow(clippy::too_many_arguments)]
fn simulate_compositional_episode(
    ep_id: u64,
    group_id: u64,
    n_agents: usize,
    n_objects: usize,
    n_locs: usize,
    actor_idxs: &[usize],
    obj_tuples: &[(usize, String, String)],
    loc_idxs: &[usize],
    init_owners: &[u32],
    init_locs: &[u32],
    plan: &[CompStepKind],
    contrasts: Vec<ContrastLink>,
) -> WorldEpisode {
    let mut entities: Vec<EntityNode> = Vec::with_capacity(n_agents + n_objects + n_locs);
    let mut agent_ids = Vec::with_capacity(n_agents);
    for (i, &ai) in actor_idxs.iter().enumerate() {
        let id = i as u32;
        agent_ids.push(id);
        entities.push(EntityNode {
            id,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: ACTORS_EN[ai].to_owned(),
            aliases: vec![ACTORS_TR[ai].to_owned()],
            external_ref: Some(format!("agent:{ai}")),
        });
    }
    let obj_base = n_agents as u32;
    let mut obj_ids = Vec::with_capacity(n_objects);
    for (i, (oidx, oe, ot)) in obj_tuples.iter().enumerate() {
        let id = obj_base + i as u32;
        obj_ids.push(id);
        entities.push(EntityNode {
            id,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: oe.clone(),
            aliases: vec![ot.clone()],
            external_ref: Some(format!("obj:{oidx}")),
        });
    }
    let loc_base = obj_base + n_objects as u32;
    let mut loc_ids = Vec::with_capacity(n_locs);
    for (i, &li) in loc_idxs.iter().enumerate() {
        let id = loc_base + i as u32;
        loc_ids.push(id);
        entities.push(EntityNode {
            id,
            kind: "location".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: LOCATIONS_BILINGUAL[li].0.to_owned(),
            aliases: vec![LOCATIONS_BILINGUAL[li].1.to_owned()],
            external_ref: Some(format!("loc:{li}")),
        });
    }

    let mut facts: Vec<FactRec> = Vec::new();
    let mut events: Vec<EventRec> = Vec::new();
    let mut observations: Vec<ObservationRec> = Vec::new();
    let mut beliefs: Vec<BeliefRec> = Vec::new();
    let mut next_fact_id = 1u32;
    let mut next_ev_id = 1u32;
    let mut next_obs_id = 1u32;
    let mut next_belief_id = 1u32;

    let mut cur_owner_fact: Vec<u32> = Vec::with_capacity(n_objects);
    let mut cur_owner_ent: Vec<u32> = init_owners.to_vec();
    let mut cur_loc_fact: Vec<u32> = Vec::with_capacity(n_objects);
    let mut cur_loc_ent: Vec<u32> = init_locs.to_vec();
    let mut agent_belief_loc_fact: Vec<Vec<u32>> = vec![vec![0u32; n_objects]; n_agents];
    let mut agent_belief_loc_id: Vec<Vec<u32>> = vec![vec![0u32; n_objects]; n_agents];

    let mut sents_en: Vec<String> = Vec::new();
    let mut sents_tr: Vec<String> = Vec::new();
    let mut off_en = 0usize;
    let mut off_tr = 0usize;
    let mut spans_en: Vec<TextSpan> = Vec::new();
    let mut spans_tr: Vec<TextSpan> = Vec::new();

    // Initial state at step 0
    for oi in 0..n_objects {
        let oid = obj_ids[oi];
        let own = agent_ids[cur_owner_ent[oi] as usize];
        let loc = loc_ids[cur_loc_ent[oi] as usize];
        let fo_id = next_fact_id;
        next_fact_id += 1;
        facts.push(synthetic_fact(
            fo_id,
            "owner",
            oid,
            vec![("holder".to_owned(), SemanticValue::Entity(own))],
            BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        ));
        cur_owner_fact.push(fo_id);

        let fl_id = next_fact_id;
        next_fact_id += 1;
        facts.push(synthetic_fact(
            fl_id,
            "at_location",
            oid,
            vec![("place".to_owned(), SemanticValue::Entity(loc))],
            BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        ));
        cur_loc_fact.push(fl_id);

        for ai in 0..n_agents {
            observations.push(ObservationRec {
                id: next_obs_id,
                step: 0,
                observer_entity_id: agent_ids[ai],
                target_event_id: None,
                target_fact_id: Some(fl_id),
                observed_at: TimePoint::Step(0),
                mode: ObservationMode::Direct,
            });
            next_obs_id += 1;
            let bid = next_belief_id;
            next_belief_id += 1;
            beliefs.push(BeliefRec {
                id: bid,
                holder_entity_id: agent_ids[ai],
                about_holder_entity_id: None,
                about_belief_id: None,
                fact_id: fl_id,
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
            agent_belief_loc_fact[ai][oi] = fl_id;
            agent_belief_loc_id[ai][oi] = bid;
        }

        let ae = &entities[own as usize].canonical;
        let at = &entities[own as usize].aliases[0];
        let oe = &entities[oid as usize].canonical;
        let ot = &entities[oid as usize].aliases[0];
        let le = &entities[loc as usize].canonical;
        let lt = &entities[loc as usize].aliases[0];
        let (init_en, init_tr) = match (ep_id as usize + oi) % 4 {
            0 => (
                format!("{ae} initially held the {oe} in the {le}."),
                format!("Başlangıçta {at} {} {} tutuyordu.", tr_accusative(ot, false), tr_locative(lt, false)),
            ),
            1 => (
                format!("The {oe} was initially kept by {ae} in the {le}."),
                format!("Başlangıçta {ot} {} {} elindeydi.", tr_locative(lt, false), tr_genitive(at, true)),
            ),
            2 => (
                format!("At the start, {ae} carried the {oe} at the {le}."),
                format!("Açılışta {at} {} {} taşıyordu.", tr_accusative(ot, false), tr_locative(lt, false)),
            ),
            _ => (
                format!("Starting out, the {oe} lay with {ae} in the {le}."),
                format!("İlk durumda {ot} {} {} sorumluluğundaydı.", tr_locative(lt, false), tr_genitive(at, true)),
            ),
        };
        let init_en_base = if sents_en.is_empty() { 0 } else { off_en + 1 };
        let init_tr_base = if sents_tr.is_empty() { 0 } else { off_tr + 1 };
        let init_en_len = init_en.len();
        let init_tr_len = init_tr.len();
        push_comp_sent(
            &mut sents_en,
            &mut off_en,
            &mut spans_en,
            init_en,
            None,
            &[
                (ae.as_str(), SpanTarget::Entity(own), MentionKind::Canonical),
                (oe.as_str(), SpanTarget::Entity(oid), MentionKind::Canonical),
                (le.as_str(), SpanTarget::Entity(loc), MentionKind::Canonical),
            ],
        );
        spans_en.push(TextSpan {
            byte_start: init_en_base,
            byte_end: init_en_base + init_en_len,
            target: SpanTarget::Fact(fo_id),
            mention_kind: MentionKind::Verbatim,
        });
        spans_en.push(TextSpan {
            byte_start: init_en_base,
            byte_end: init_en_base + init_en_len,
            target: SpanTarget::Fact(fl_id),
            mention_kind: MentionKind::Verbatim,
        });
        push_comp_sent(
            &mut sents_tr,
            &mut off_tr,
            &mut spans_tr,
            init_tr,
            None,
            &[
                (at.as_str(), SpanTarget::Entity(own), MentionKind::Canonical),
                (ot.as_str(), SpanTarget::Entity(oid), MentionKind::Canonical),
                (lt.as_str(), SpanTarget::Entity(loc), MentionKind::Canonical),
            ],
        );
        spans_tr.push(TextSpan {
            byte_start: init_tr_base,
            byte_end: init_tr_base + init_tr_len,
            target: SpanTarget::Fact(fo_id),
            mention_kind: MentionKind::Verbatim,
        });
        spans_tr.push(TextSpan {
            byte_start: init_tr_base,
            byte_end: init_tr_base + init_tr_len,
            target: SpanTarget::Fact(fl_id),
            mention_kind: MentionKind::Verbatim,
        });
    }

    let mut tags: Vec<String> = vec![
        "comp_world".to_owned(),
        format!("steps_{}", plan.len()),
        format!("agents_{n_agents}"),
    ];
    let mut has_bitemporal = false;
    let mut has_observer = false;
    let mut has_coref = false;
    let mut last_bitemp_step = 0i64;
    let mut last_obs_agent: Option<(u32, usize)> = None;
    let mut moved_obj_indices: Vec<usize> = Vec::new();
    let mut source_claim_fids: Vec<u32> = Vec::new();

    for (s_idx, &act) in plan.iter().enumerate() {
        let step_num = (s_idx + 1) as i64;
        match act {
            CompStepKind::Transfer {
                agent,
                recipient,
                obj,
                pol,
                modality,
                evid,
            } => {
                let oi = obj as usize;
                let oid = obj_ids[oi];
                let a_id = agent_ids[agent as usize];
                let r_id = agent_ids[recipient as usize];
                let ev_id = next_ev_id;
                next_ev_id += 1;
                let commits = pol == Polarity::Positive && modality == Modality::Actual;
                let mut added = Vec::new();
                let mut closed = Vec::new();
                let mut unchanged = Vec::new();
                for &aid in agent_ids.iter().take(n_agents) {
                    if !commits || (aid != a_id && aid != r_id) {
                        unchanged.push(aid);
                    }
                }
                if commits {
                    let old_fid = cur_owner_fact[oi];
                    if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_fid) {
                        old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                    }
                    closed.push(old_fid);
                    let new_fid = next_fact_id;
                    next_fact_id += 1;
                    facts.push(synthetic_fact(
                        new_fid,
                        "owner",
                        oid,
                        vec![("holder".to_owned(), SemanticValue::Entity(r_id))],
                        BitemporalSpan {
                            valid_from: Some(TimePoint::Step(step_num)),
                            valid_until: None,
                            recorded_from: Some(TimePoint::Step(step_num)),
                            recorded_until: None,
                            supersedes_fact_id: Some(old_fid),
                            revision_kind: RevisionKind::WorldUpdate,
                        },
                    ));
                    cur_owner_fact[oi] = new_fid;
                    cur_owner_ent[oi] = recipient;
                    added.push(new_fid);
                    tags.push("act_transfer".to_owned());
                } else {
                    let m_tag = match (pol, modality) {
                        (Polarity::Negative, _) => "non_commit_negated",
                        (_, Modality::Planned) => "non_commit_planned",
                        (_, Modality::Hypothetical) => "non_commit_hypothetical",
                        _ => "non_commit_possible",
                    };
                    tags.push(m_tag.to_owned());
                }
                if evid == Evidentiality::Reported {
                    tags.push("evid_reported".to_owned());
                }

                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "transfer".to_owned(),
                    roles: vec![
                        ("agent".to_owned(), SemanticValue::Entity(a_id)),
                        ("recipient".to_owned(), SemanticValue::Entity(r_id)),
                        ("theme".to_owned(), SemanticValue::Entity(oid)),
                    ],
                    polarity: pol,
                    modality,
                    tense: Tense::Past,
                    evidentiality: evid,
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: commits,
                    added_fact_ids: added,
                    closed_fact_ids: closed,
                    unchanged_entity_ids: unchanged,
                });

                let ae = &entities[a_id as usize].canonical;
                let re = &entities[r_id as usize].canonical;
                let at = &entities[a_id as usize].aliases[0];
                let rt = &entities[r_id as usize].aliases[0];
                let oe = &entities[oid as usize].canonical;
                let ot = &entities[oid as usize].aliases[0];
                let use_coref = s_idx % 2 == 1;
                let rt_dat = tr_dative(rt, true);
                let ot_acc = tr_accusative(ot, false);
                let mut en_extras: Vec<(&str, SpanTarget, MentionKind)> = Vec::new();
                let mut tr_extras: Vec<(&str, SpanTarget, MentionKind)> = Vec::new();
                let (en_sent, tr_sent) = if use_coref {
                    has_coref = true;
                    tags.push("coref_pronoun".to_owned());
                    let en = match (pol, modality) {
                        (Polarity::Negative, _) => format!("At step {step_num}, {ae} did not pass it to {re}."),
                        (_, Modality::Planned) => format!("At step {step_num}, {ae} planned to pass it to {re}."),
                        (_, Modality::Hypothetical) => format!("At step {step_num}, {ae} might pass it to {re}."),
                        (_, Modality::Possible) => format!("At step {step_num}, {ae} could possibly pass it to {re}."),
                        _ => format!("At step {step_num}, {ae} handed it to {re}."),
                    };
                    let tr = match (pol, modality) {
                        (Polarity::Negative, _) => format!("{step_num}. adımda {at} onu {rt_dat} vermedi."),
                        (_, Modality::Planned) => format!("{step_num}. adımda {at} onu {rt_dat} vermeyi planladı."),
                        (_, Modality::Hypothetical) => format!("{step_num}. adımda {at} onu {rt_dat} verebilir."),
                        (_, Modality::Possible) => format!("{step_num}. adımda {at} onu muhtemelen {rt_dat} devredebilir."),
                        _ => format!("{step_num}. adımda {at} onu {rt_dat} verdi."),
                    };
                    en_extras.push(("it", SpanTarget::Entity(oid), MentionKind::Pronoun));
                    tr_extras.push(("onu", SpanTarget::Entity(oid), MentionKind::Pronoun));
                    (en, tr)
                } else {
                    let en = match (pol, modality) {
                        (Polarity::Negative, _) => format!("At step {step_num}, {ae} did not give the {oe} to {re}."),
                        (_, Modality::Planned) => format!("At step {step_num}, {ae} planned to give the {oe} to {re}."),
                        (_, Modality::Hypothetical) => format!("At step {step_num}, {ae} might give the {oe} to {re}."),
                        (_, Modality::Possible) => format!("At step {step_num}, {ae} possibly gave the {oe} to {re}."),
                        _ => format!("At step {step_num}, {ae} gave the {oe} to {re}."),
                    };
                    let tr = match (pol, modality) {
                        (Polarity::Negative, _) => format!("{step_num}. adımda {at} {ot_acc} {rt_dat} vermedi."),
                        (_, Modality::Planned) => format!("{step_num}. adımda {at} {ot_acc} {rt_dat} vermeyi planladı."),
                        (_, Modality::Hypothetical) => format!("{step_num}. adımda {at} {ot_acc} {rt_dat} verebilir."),
                        (_, Modality::Possible) => format!("{step_num}. adımda {at} {ot_acc} {rt_dat} vermiş olabilir."),
                        _ => format!("{step_num}. adımda {at} {ot_acc} {rt_dat} verdi."),
                    };
                    en_extras.push((
                        oe.as_str(),
                        SpanTarget::Role {
                            event_id: ev_id,
                            role: "theme".to_owned(),
                        },
                        MentionKind::Canonical,
                    ));
                    (en, tr)
                };
                en_extras.push((
                    ae.as_str(),
                    SpanTarget::Role {
                        event_id: ev_id,
                        role: "agent".to_owned(),
                    },
                    MentionKind::Canonical,
                ));
                push_comp_sent(&mut sents_en, &mut off_en, &mut spans_en, en_sent, Some(ev_id), &en_extras);
                push_comp_sent(&mut sents_tr, &mut off_tr, &mut spans_tr, tr_sent, Some(ev_id), &tr_extras);
            }
            CompStepKind::Move {
                agent,
                obj,
                to_loc,
                asymmetric,
                nested_belief,
            } => {
                let oi = obj as usize;
                let oid = obj_ids[oi];
                let a_id = agent_ids[agent as usize];
                let from_loc_id = loc_ids[cur_loc_ent[oi] as usize];
                let to_loc_id = loc_ids[to_loc as usize];
                let old_fid = cur_loc_fact[oi];
                if let Some(old_f) = facts.iter_mut().find(|f| f.id == old_fid) {
                    old_f.bitemporal.valid_until = Some(TimePoint::Step(step_num));
                }
                let new_fid = next_fact_id;
                next_fact_id += 1;
                facts.push(synthetic_fact(
                    new_fid,
                    "at_location",
                    oid,
                    vec![("place".to_owned(), SemanticValue::Entity(to_loc_id))],
                    BitemporalSpan {
                        valid_from: Some(TimePoint::Step(step_num)),
                        valid_until: None,
                        recorded_from: Some(TimePoint::Step(step_num)),
                        recorded_until: None,
                        supersedes_fact_id: Some(old_fid),
                        revision_kind: RevisionKind::WorldUpdate,
                    },
                ));
                cur_loc_fact[oi] = new_fid;
                cur_loc_ent[oi] = to_loc;
                if !moved_obj_indices.contains(&oi) {
                    moved_obj_indices.push(oi);
                }

                let ev_id = next_ev_id;
                next_ev_id += 1;
                let vis = if asymmetric {
                    has_observer = true;
                    tags.push("asymmetric_observer".to_owned());
                    VisibilitySpec::Agents(vec![a_id])
                } else {
                    tags.push("global_move".to_owned());
                    VisibilitySpec::Global
                };
                let unchanged: Vec<u32> = agent_ids.iter().copied().filter(|&id| id != a_id).collect();
                events.push(EventRec {
                    id: ev_id,
                    step: step_num,
                    relation: "move".to_owned(),
                    roles: vec![
                        ("agent".to_owned(), SemanticValue::Entity(a_id)),
                        ("theme".to_owned(), SemanticValue::Entity(oid)),
                        ("from".to_owned(), SemanticValue::Entity(from_loc_id)),
                        ("to".to_owned(), SemanticValue::Entity(to_loc_id)),
                    ],
                    polarity: Polarity::Positive,
                    modality: Modality::Actual,
                    tense: Tense::Past,
                    evidentiality: Evidentiality::Direct,
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: vis,
                    commits_world_state: true,
                    added_fact_ids: vec![new_fid],
                    closed_fact_ids: vec![old_fid],
                    unchanged_entity_ids: unchanged,
                });

                for ai in 0..n_agents {
                    let observes = !asymmetric || ai as u32 == agent;
                    if observes {
                        observations.push(ObservationRec {
                            id: next_obs_id,
                            step: step_num,
                            observer_entity_id: agent_ids[ai],
                            target_event_id: Some(ev_id),
                            target_fact_id: Some(new_fid),
                            observed_at: TimePoint::Step(step_num),
                            mode: ObservationMode::Direct,
                        });
                        next_obs_id += 1;
                        let bid = next_belief_id;
                        next_belief_id += 1;
                        beliefs.push(BeliefRec {
                            id: bid,
                            holder_entity_id: agent_ids[ai],
                            about_holder_entity_id: None,
                            about_belief_id: None,
                            fact_id: new_fid,
                            epistemic: EpistemicStatus::AgentBelief,
                            source_reliability: SourceReliability::VerifiedReference,
                            bitemporal: BitemporalSpan {
                                valid_from: Some(TimePoint::Step(step_num)),
                                valid_until: None,
                                recorded_from: Some(TimePoint::Step(step_num)),
                                recorded_until: None,
                                supersedes_fact_id: None,
                                revision_kind: RevisionKind::WorldUpdate,
                            },
                        });
                        agent_belief_loc_fact[ai][oi] = new_fid;
                        agent_belief_loc_id[ai][oi] = bid;
                    } else {
                        last_obs_agent = Some((agent_ids[ai], oi));
                        if nested_belief {
                            tags.push("nested_belief".to_owned());
                            let nbid = next_belief_id;
                            next_belief_id += 1;
                            beliefs.push(BeliefRec {
                                id: nbid,
                                holder_entity_id: a_id,
                                about_holder_entity_id: Some(agent_ids[ai]),
                                about_belief_id: Some(agent_belief_loc_id[ai][oi]),
                                fact_id: agent_belief_loc_fact[ai][oi],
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
                }

                let ae = &entities[a_id as usize].canonical;
                let at = &entities[a_id as usize].aliases[0];
                let oe = &entities[oid as usize].canonical;
                let ot = &entities[oid as usize].aliases[0];
                let le = &entities[to_loc_id as usize].canonical;
                let lt = &entities[to_loc_id as usize].aliases[0];
                let (en_sent, tr_sent) = if asymmetric {
                    (
                        format!("At step {step_num}, only {ae} saw the {oe} moved to the {le}."),
                        format!(
                            "{step_num}. adımda {} {} taşındığını yalnızca {at} gördü.",
                            tr_genitive(ot, false),
                            tr_dative(lt, false)
                        ),
                    )
                } else {
                    (
                        format!("At step {step_num}, {ae} moved the {oe} to the {le}."),
                        format!(
                            "{step_num}. adımda {at} {} {} taşıdı.",
                            tr_accusative(ot, false),
                            tr_dative(lt, false)
                        ),
                    )
                };
                push_comp_sent(&mut sents_en, &mut off_en, &mut spans_en, en_sent, Some(ev_id), &[]);
                push_comp_sent(&mut sents_tr, &mut off_tr, &mut spans_tr, tr_sent, Some(ev_id), &[]);
            }
            CompStepKind::BitemporalCorrection {
                obj,
                wrong_val,
                right_val,
            } => {
                has_bitemporal = true;
                last_bitemp_step = step_num;
                tags.push("bitemporal_correction".to_owned());
                let oid = obj_ids[obj as usize];
                let f_err = next_fact_id;
                next_fact_id += 1;
                facts.push(FactRec {
                    id: f_err,
                    predicate: "reading_val".to_owned(),
                    subject: oid,
                    args: vec![("val".to_owned(), SemanticValue::Int(wrong_val))],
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
                    args: vec![("val".to_owned(), SemanticValue::Int(right_val))],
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
                let bt_en = format!("At step {step_num}, the logged reading for the {oe} was corrected from {wrong_val} to {right_val}.");
                let bt_tr = format!("{step_num}. adımda {ot} ölçüm kaydı {wrong_val} değerinden {right_val} değerine düzeltildi.");
                let b_en = if sents_en.is_empty() { 0 } else { off_en + 1 };
                let b_tr = if sents_tr.is_empty() { 0 } else { off_tr + 1 };
                let l_en = bt_en.len();
                let l_tr = bt_tr.len();
                push_comp_sent(&mut sents_en, &mut off_en, &mut spans_en, bt_en, None, &[]);
                spans_en.push(TextSpan { byte_start: b_en, byte_end: b_en + l_en, target: SpanTarget::Fact(f_corr), mention_kind: MentionKind::Verbatim });
                push_comp_sent(&mut sents_tr, &mut off_tr, &mut spans_tr, bt_tr, None, &[]);
                spans_tr.push(TextSpan { byte_start: b_tr, byte_end: b_tr + l_tr, target: SpanTarget::Fact(f_corr), mention_kind: MentionKind::Verbatim });
            }
            CompStepKind::BitemporalRetraction { agent } => {
                has_bitemporal = true;
                last_bitemp_step = step_num;
                tags.push("bitemporal_retraction".to_owned());
                let a_id = agent_ids[agent as usize];
                let fid = next_fact_id;
                next_fact_id += 1;
                facts.push(FactRec {
                    id: fid,
                    predicate: "tentative_alert".to_owned(),
                    subject: a_id,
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
                let ae = &entities[a_id as usize].canonical;
                let at = &entities[a_id as usize].aliases[0];
                let rt_en = format!("At step {step_num}, an earlier alert about {ae} was retracted.");
                let rt_tr = format!("{step_num}. adımda {at} hakkındaki önceki uyarı geri çekildi.");
                let b_en = if sents_en.is_empty() { 0 } else { off_en + 1 };
                let b_tr = if sents_tr.is_empty() { 0 } else { off_tr + 1 };
                let l_en = rt_en.len();
                let l_tr = rt_tr.len();
                push_comp_sent(&mut sents_en, &mut off_en, &mut spans_en, rt_en, None, &[]);
                spans_en.push(TextSpan { byte_start: b_en, byte_end: b_en + l_en, target: SpanTarget::Fact(fid), mention_kind: MentionKind::Verbatim });
                push_comp_sent(&mut sents_tr, &mut off_tr, &mut spans_tr, rt_tr, None, &[]);
                spans_tr.push(TextSpan { byte_start: b_tr, byte_end: b_tr + l_tr, target: SpanTarget::Fact(fid), mention_kind: MentionKind::Verbatim });
            }
            CompStepKind::SourceClaim { obj, conflicting } => {
                let oid = obj_ids[obj as usize];
                let fid = next_fact_id;
                next_fact_id += 1;
                let (ep_status, rel, src_tag) = if conflicting {
                    tags.push("source_conflict".to_owned());
                    (
                        EpistemicStatus::ConflictingClaims,
                        SourceReliability::Conflicting,
                        "source:conflict",
                    )
                } else {
                    tags.push("source_claim".to_owned());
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
                    args: vec![("label".to_owned(), SemanticValue::Str(src_tag.to_owned()))],
                    polarity: Polarity::Positive,
                    modality: Modality::Actual,
                    tense: Tense::Present,
                    evidentiality: Evidentiality::Reported,
                    epistemic: ep_status,
                    source_reliability: rel,
                    source_id: Some(src_tag.to_owned()),
                    bitemporal: BitemporalSpan::unbounded(RevisionKind::Initial),
                });
                source_claim_fids.push(fid);
                let oe = &entities[oid as usize].canonical;
                let ot = &entities[oid as usize].aliases[0];
                let en_s = if conflicting {
                    format!("Two external reports conflicted on the {oe}.")
                } else {
                    format!("An external report annotated the {oe}.")
                };
                let tr_s = if conflicting {
                    format!("İki dış rapor {ot} hakkında çelişti.")
                } else {
                    format!("Bir dış rapor {ot} hakkında kayıt düştü.")
                };
                let b_en = if sents_en.is_empty() { 0 } else { off_en + 1 };
                let b_tr = if sents_tr.is_empty() { 0 } else { off_tr + 1 };
                let l_en = en_s.len();
                let l_tr = tr_s.len();
                push_comp_sent(
                    &mut sents_en,
                    &mut off_en,
                    &mut spans_en,
                    en_s,
                    None,
                    &[(oe.as_str(), SpanTarget::SourceEvidence(fid), MentionKind::Verbatim)],
                );
                spans_en.push(TextSpan { byte_start: b_en, byte_end: b_en + l_en, target: SpanTarget::Fact(fid), mention_kind: MentionKind::Verbatim });
                push_comp_sent(
                    &mut sents_tr,
                    &mut off_tr,
                    &mut spans_tr,
                    tr_s,
                    None,
                    &[(ot.as_str(), SpanTarget::SourceEvidence(fid), MentionKind::Verbatim)],
                );
                spans_tr.push(TextSpan { byte_start: b_tr, byte_end: b_tr + l_tr, target: SpanTarget::Fact(fid), mention_kind: MentionKind::Verbatim });
            }
        }
    }

    let text_en = sents_en.join(" ");
    let text_tr = sents_tr.join(" ");

    let final_owner_facts: Vec<FactRec> = cur_owner_fact
        .iter()
        .filter_map(|fid| facts.iter().find(|f| f.id == *fid).cloned())
        .collect();
    let final_owner_summary = cur_owner_ent
        .iter()
        .enumerate()
        .map(|(oi, &ai)| format!("{}={}", entities[obj_ids[oi] as usize].canonical, entities[agent_ids[ai as usize] as usize].canonical))
        .collect::<Vec<_>>()
        .join(", ");

    let mut queries = vec![EpisodeQuery {
        query_id: "q_final_state".to_owned(),
        kind: QueryKind::FinalState,
        question_en: "Who owns each object at the end of the scenario?".to_owned(),
        question_tr: Some("Senaryo sonunda her nesne kimin elindedir?".to_owned()),
        expected_facts: final_owner_facts,
        expected_answer: Some(final_owner_summary),
        expected_best_query_id: None,
    }];

    let mut ep = WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: EpisodeFamily::CompositionalWorld.domain_id().to_owned(),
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
                style_tags: vec!["compositional".to_owned(), "narrative".to_owned()],
                spans: spans_en,
            },
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: text_tr,
                style_tags: vec!["compositional".to_owned(), "narrative".to_owned()],
                spans: spans_tr,
            },
        ],
        queries: Vec::new(),
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("compositional_multi_phenomenon".to_owned()),
            ambiguity_tags: {
                let mut at = Vec::new();
                if has_bitemporal {
                    at.push("bitemporal".to_owned());
                }
                if has_observer {
                    at.push("asymmetric_observer".to_owned());
                }
                if has_coref {
                    at.push("coreference".to_owned());
                }
                at
            },
            notes: vec!["Procedurally composed world with simulator-verified gold".to_owned()],
        },
        domain_ext: None,
    };

    if has_bitemporal {
        let bt_facts: Vec<FactRec> = ep
            .facts_as_of(&TimePoint::Step(0), &TimePoint::Step(last_bitemp_step))
            .into_iter()
            .cloned()
            .collect();
        queries.push(EpisodeQuery {
            query_id: "q_bitemporal".to_owned(),
            kind: QueryKind::BitemporalAsOf {
                valid_at: TimePoint::Step(0),
                recorded_at: TimePoint::Step(last_bitemp_step),
            },
            question_en: format!("Which facts were active for valid=0 as recorded at step {last_bitemp_step}?"),
            question_tr: Some(format!("{last_bitemp_step}. adımdaki kayda göre valid=0 için hangi olgular geçerliydi?")),
            expected_facts: bt_facts,
            expected_answer: None,
            expected_best_query_id: None,
        });
    }
    if !moved_obj_indices.is_empty() {
        let moved_loc_facts: Vec<FactRec> = moved_obj_indices
            .iter()
            .filter_map(|&oi| ep.facts.iter().find(|f| f.id == cur_loc_fact[oi]).cloned())
            .collect();
        if !moved_loc_facts.is_empty() {
            let loc_summary = moved_obj_indices
                .iter()
                .map(|&oi| {
                    format!(
                        "{}={}",
                        ep.entities[obj_ids[oi] as usize].canonical,
                        ep.entities[loc_ids[cur_loc_ent[oi] as usize] as usize].canonical
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            queries.push(EpisodeQuery {
                query_id: "q_final_location".to_owned(),
                kind: QueryKind::FinalState,
                question_en: "Where is each moved object located at the end of the scenario?".to_owned(),
                question_tr: Some("Senaryo sonunda taşınan her nesne nerededir?".to_owned()),
                expected_facts: moved_loc_facts,
                expected_answer: Some(loc_summary),
                expected_best_query_id: None,
            });
        }
    }
    if !source_claim_fids.is_empty() {
        let claim_facts: Vec<FactRec> = source_claim_fids
            .iter()
            .filter_map(|&fid| ep.facts.iter().find(|f| f.id == fid).cloned())
            .collect();
        if !claim_facts.is_empty() {
            queries.push(EpisodeQuery {
                query_id: "q_source_epistemic".to_owned(),
                kind: QueryKind::EpistemicStatus,
                question_en: "What is the epistemic status of the external reports in this scenario?".to_owned(),
                question_tr: Some("Bu senaryodaki dış raporların epistemik durumu nedir?".to_owned()),
                expected_facts: claim_facts,
                expected_answer: None,
                expected_best_query_id: None,
            });
        }
    }
    if let Some((aid, oi)) = last_obs_agent {
        let fid = agent_belief_loc_fact[aid as usize][oi];
        if let Some(bf) = ep.facts.iter().find(|f| f.id == fid).cloned() {
            let believed_loc_name = bf
                .args
                .iter()
                .find(|(k, _)| k == "place")
                .and_then(|(_, v)| match v {
                    SemanticValue::Entity(lid) => ep.entities.get(*lid as usize).map(|e| e.canonical.clone()),
                    _ => None,
                });
            queries.push(EpisodeQuery {
                query_id: "q_agent_belief".to_owned(),
                kind: QueryKind::AgentBelief {
                    holder_entity_id: aid,
                    valid_at: TimePoint::Step(plan.len() as i64),
                    recorded_at: TimePoint::Step(plan.len() as i64),
                },
                question_en: format!(
                    "Where does {} believe the {} is?",
                    ep.entities[aid as usize].canonical,
                    ep.entities[obj_ids[oi] as usize].canonical
                ),
                question_tr: Some(format!(
                    "{} {} nerede olduğuna inanıyor?",
                    ep.entities[aid as usize].aliases[0],
                    tr_genitive(&ep.entities[obj_ids[oi] as usize].aliases[0], false)
                )),
                expected_facts: vec![bf],
                expected_answer: believed_loc_name,
                expected_best_query_id: None,
            });
        }
    }
    ep.queries = queries;
    ep
}

fn build_compositional_world_group(
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    min_steps: Option<usize>,
    max_steps: Option<usize>,
    rng: &mut SplitMix64,
) -> Vec<WorldEpisode> {
    let n_agents = 2 + rng.gen_range_usize(4); // 2..=5
    let n_objects = 1 + rng.gen_range_usize(3); // 1..=3
    let n_locs = 2 + rng.gen_range_usize(3); // 2..=4
    let lo = min_steps.unwrap_or(2).clamp(1, 64);
    let hi = max_steps.unwrap_or(6).clamp(lo, 64);
    let n_steps = lo + rng.gen_range_usize(hi - lo + 1);

    let actor_idxs = pick_distinct_indices(ACTORS_TR.len(), n_agents, rng);
    let obj_tuples: Vec<(usize, String, String)> =
        (0..n_objects).map(|_| pick_object_bilingual(rng)).collect();
    let loc_idxs = pick_distinct_indices(LOCATIONS_BILINGUAL.len(), n_locs, rng);
    let init_owners: Vec<u32> = (0..n_objects)
        .map(|_| rng.gen_range_usize(n_agents) as u32)
        .collect();
    let init_locs: Vec<u32> = (0..n_objects)
        .map(|_| rng.gen_range_usize(n_locs) as u32)
        .collect();

    let mut cur_owners = init_owners.clone();
    let mut cur_locs = init_locs.clone();
    let mut plan: Vec<CompStepKind> = Vec::with_capacity(n_steps);
    let mut first_commit_transfer: Option<usize> = None;

    for s_idx in 0..n_steps {
        let kind_roll = rng.gen_range_usize(5);
        match kind_roll {
            0 | 1 => {
                let obj = rng.gen_range_usize(n_objects) as u32;
                let agent = cur_owners[obj as usize];
                let mut recipient = rng.gen_range_usize(n_agents - 1) as u32;
                if recipient >= agent {
                    recipient += 1;
                }
                let (pol, modality) = match rng.gen_range_usize(5) {
                    0 => (Polarity::Negative, Modality::Actual),
                    1 => (Polarity::Positive, Modality::Planned),
                    2 => (Polarity::Positive, Modality::Hypothetical),
                    _ => (Polarity::Positive, Modality::Actual),
                };
                let evid = if rng.gen_bool() {
                    Evidentiality::Direct
                } else {
                    Evidentiality::Reported
                };
                if pol == Polarity::Positive && modality == Modality::Actual {
                    cur_owners[obj as usize] = recipient;
                    if first_commit_transfer.is_none() {
                        first_commit_transfer = Some(s_idx);
                    }
                }
                plan.push(CompStepKind::Transfer {
                    agent,
                    recipient,
                    obj,
                    pol,
                    modality,
                    evid,
                });
            }
            2 => {
                let obj = rng.gen_range_usize(n_objects) as u32;
                let agent = rng.gen_range_usize(n_agents) as u32;
                let mut to_loc = rng.gen_range_usize(n_locs - 1) as u32;
                if to_loc >= cur_locs[obj as usize] {
                    to_loc += 1;
                }
                let asymmetric = rng.gen_bool();
                let nested_belief = asymmetric && rng.gen_bool();
                cur_locs[obj as usize] = to_loc;
                plan.push(CompStepKind::Move {
                    agent,
                    obj,
                    to_loc,
                    asymmetric,
                    nested_belief,
                });
            }
            3 => {
                let obj = rng.gen_range_usize(n_objects) as u32;
                let wrong_val = 10 + rng.gen_range_usize(20) as i64;
                let right_val = wrong_val + 1 + rng.gen_range_usize(10) as i64;
                plan.push(CompStepKind::BitemporalCorrection {
                    obj,
                    wrong_val,
                    right_val,
                });
            }
            _ => {
                if rng.gen_bool() {
                    let agent = rng.gen_range_usize(n_agents) as u32;
                    plan.push(CompStepKind::BitemporalRetraction { agent });
                } else {
                    let obj = rng.gen_range_usize(n_objects) as u32;
                    let conflicting = rng.gen_bool();
                    plan.push(CompStepKind::SourceClaim { obj, conflicting });
                }
            }
        }
    }

    let cf_id = base_ep_id.wrapping_add(1);
    let mut root_contrasts = Vec::new();
    let cf_plan = if include_contrasts && let Some(t_idx) = first_commit_transfer {
        let mut p2 = plan.clone();
        let (ck, axis) = match &mut p2[t_idx] {
            CompStepKind::Transfer {
                agent,
                recipient,
                pol,
                modality,
                ..
            } => match rng.gen_range_usize(3) {
                0 => {
                    *pol = Polarity::Negative;
                    (ContrastKind::PolarityFlip, "polarity")
                }
                1 => {
                    *modality = Modality::Planned;
                    (ContrastKind::ModalityFlip, "modality")
                }
                _ if n_agents >= 3 => {
                    let alt = (0..n_agents as u32)
                        .find(|&id| id != *agent && id != *recipient)
                        .unwrap();
                    *recipient = alt;
                    (ContrastKind::RoleSwap, "recipient")
                }
                _ => {
                    *pol = Polarity::Negative;
                    (ContrastKind::PolarityFlip, "polarity")
                }
            },
            _ => unreachable!(),
        };
        root_contrasts.push(ContrastLink {
            target_episode_id: cf_id,
            kind: ck,
            changed_axes: vec![axis.to_owned()],
            preserves_meaning: false,
        });
        Some((p2, ck, axis))
    } else {
        None
    };

    let root = simulate_compositional_episode(
        base_ep_id,
        group_id,
        n_agents,
        n_objects,
        n_locs,
        &actor_idxs,
        &obj_tuples,
        &loc_idxs,
        &init_owners,
        &init_locs,
        &plan,
        root_contrasts,
    );

    let mut out = vec![root];
    if let Some((p2, ck, axis)) = cf_plan {
        let cf_ep = simulate_compositional_episode(
            cf_id,
            group_id,
            n_agents,
            n_objects,
            n_locs,
            &actor_idxs,
            &obj_tuples,
            &loc_idxs,
            &init_owners,
            &init_locs,
            &p2,
            vec![ContrastLink {
                target_episode_id: base_ep_id,
                kind: ck,
                changed_axes: vec![axis.to_owned()],
                preserves_meaning: false,
            }],
        );
        out.push(cf_ep);
    }
    out
}

// -----------------------------------------------------------------------------
// Public batch & streaming entrypoints
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_group_for_family(
    family: EpisodeFamily,
    group_id: u64,
    base_ep_id: u64,
    include_contrasts: bool,
    min_steps: Option<usize>,
    max_steps: Option<usize>,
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
        EpisodeFamily::CompositionalWorld => build_compositional_world_group(
            group_id,
            base_ep_id,
            include_contrasts,
            min_steps,
            max_steps,
            rng,
        ),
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
            cfg.min_steps,
            cfg.max_steps,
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
        let remaining = cfg.count - out.len();
        let mut group = group;
        if group.len() > remaining {
            group.truncate(remaining);
            prune_dangling_contrasts(&mut group);
        }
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
            None,
            None,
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
    let mut train_all_sigs = BTreeSet::new();
    let mut eval_all_sigs = BTreeSet::new();
    let mut train_tags = BTreeSet::new();
    let mut eval_tags = BTreeSet::new();

    for (sig, mut grp) in groups {
        let grp_sigs: BTreeSet<u64> = grp.iter().map(WorldEpisode::compound_signature).collect();
        if eval_sigs.contains(&sig) {
            if eval_eps.len() < eval_count && grp_sigs.is_disjoint(&train_all_sigs) {
                let remaining = eval_count - eval_eps.len();
                if grp.len() > remaining {
                    grp.truncate(remaining);
                    prune_dangling_contrasts(&mut grp);
                }
                eval_groups.insert(grp[0].episode_group_id);
                eval_sig_set.insert(sig);
                for ep in &grp {
                    eval_all_sigs.insert(ep.compound_signature());
                }
                for t in &grp[0].compound_tags {
                    eval_tags.insert(t.clone());
                }
                eval_eps.extend(grp);
            }
        } else if train_eps.len() < train_count && grp_sigs.is_disjoint(&eval_all_sigs) {
            let remaining = train_count - train_eps.len();
            if grp.len() > remaining {
                grp.truncate(remaining);
                prune_dangling_contrasts(&mut grp);
            }
            train_groups.insert(grp[0].episode_group_id);
            train_sig_set.insert(sig);
            for ep in &grp {
                train_all_sigs.insert(ep.compound_signature());
            }
            for t in &grp[0].compound_tags {
                train_tags.insert(t.clone());
            }
            train_eps.extend(grp);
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
            let grp = build_group_for_family(
                fam,
                gid,
                next_ep_id,
                true,
                None,
                None,
                pack,
                pack_index,
                &mut rng,
            );
            s += 1;
            if grp.is_empty() {
                continue;
            }
            let sig = grp[0].compound_signature();
            let grp_sigs: BTreeSet<u64> = grp.iter().map(WorldEpisode::compound_signature).collect();
            if eval_sig_set.contains(&sig) || !grp_sigs.is_disjoint(&eval_all_sigs) {
                continue;
            }
            if grp[0].compound_tags.iter().any(|t| eval_tags.contains(t) && !train_tags.contains(t)) {
                train_groups.insert(gid);
                train_sig_set.insert(sig);
                for ep in &grp {
                    train_all_sigs.insert(ep.compound_signature());
                }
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
                cfg.min_steps,
                cfg.max_steps,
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
    for mut grp in groups {
        let remaining = cfg.count - out.len();
        if grp.len() > remaining {
            grp.truncate(remaining);
            prune_dangling_contrasts(&mut grp);
        }
        for ep in grp {
            out.push(ep.masked_view(cfg.view_mask));
            if out.len() >= cfg.count {
                return out;
            }
        }
    }
    out
}
