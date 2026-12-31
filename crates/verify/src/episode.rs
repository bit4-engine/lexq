//! Structural audit, anchored alpha-equivalence semantic verification, and strict Twin Probe
//! scoring for [`WorldEpisode`] records.

use std::collections::{BTreeMap, BTreeSet};

use lexq_core::episode::{
    AnchorMode, BeliefRec, BitemporalSpan, ContrastKind, CountPrecision, DescriptiveHints,
    EntityNode, EpistemicStatus, EventRec, Evidentiality, FactRec, InfoStepRole, Modality,
    Polarity, RevisionKind, SemanticValue, SourceReliability, SpanTarget, Tense, TimePoint,
    VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION, WorldEpisode, compute_eig_per_cost,
    entropy_bits_from_uniform_count, info_gain_bits_from_counts,
};

// -----------------------------------------------------------------------------
// 1. Episode Audit
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeAuditResult {
    pub ok: bool,
    pub errors: Vec<String>,
}

fn check_unique_ids(label: &str, ids: impl Iterator<Item = u32>, errors: &mut Vec<String>) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for id in ids {
        if !set.insert(id) {
            errors.push(format!("duplicate {label} id: {id}"));
        }
    }
    set
}

fn check_value_entities(
    context: &str,
    val: &SemanticValue,
    entity_ids: &BTreeSet<u32>,
    errors: &mut Vec<String>,
) {
    if let SemanticValue::Entity(eid) = val
        && !entity_ids.contains(eid)
    {
        errors.push(format!("{context} references unknown entity id {eid}"));
    }
}

/// Validates internal structural, referential, epistemic, bitemporal, UTF-8 span, and
/// information-gain invariants of a [`WorldEpisode`].
pub fn audit_world_episode(ep: &WorldEpisode) -> EpisodeAuditResult {
    let mut errors = Vec::new();

    if ep.schema_version != WORLD_EPISODE_SCHEMA_VERSION {
        errors.push(format!(
            "unsupported schema_version {} (expected {WORLD_EPISODE_SCHEMA_VERSION})",
            ep.schema_version
        ));
    }
    if ep.producer.trim().is_empty() {
        errors.push("producer must be non-empty".to_owned());
    }
    if ep.domain_id.trim().is_empty() {
        errors.push("domain_id must be non-empty".to_owned());
    }
    if ep.episode_group_id == 0 {
        errors.push("episode_group_id must be non-zero".to_owned());
    }

    let entity_ids = check_unique_ids("entity", ep.entities.iter().map(|e| e.id), &mut errors);
    let fact_ids = check_unique_ids("fact", ep.facts.iter().map(|f| f.id), &mut errors);
    let event_ids = check_unique_ids("event", ep.events.iter().map(|e| e.id), &mut errors);
    let _obs_ids = check_unique_ids(
        "observation",
        ep.observations.iter().map(|o| o.id),
        &mut errors,
    );
    let belief_ids = check_unique_ids("belief", ep.beliefs.iter().map(|b| b.id), &mut errors);

    // Facts
    for f in &ep.facts {
        if !entity_ids.contains(&f.subject) {
            errors.push(format!(
                "fact {} subject references unknown entity id {}",
                f.id, f.subject
            ));
        }
        for (k, v) in &f.args {
            check_value_entities(&format!("fact {} arg '{k}'", f.id), v, &entity_ids, &mut errors);
            if let SemanticValue::Rational { den, .. } = v
                && *den == 0
            {
                errors.push(format!("fact {} arg '{k}' has zero rational denominator", f.id));
            }
        }
        if !f.bitemporal.bounds_well_formed() {
            errors.push(format!("fact {} has ill-formed bitemporal bounds", f.id));
        }
        if let Some(sup_id) = f.bitemporal.supersedes_fact_id
            && !fact_ids.contains(&sup_id)
        {
            errors.push(format!(
                "fact {} supersedes unknown fact id {sup_id}",
                f.id
            ));
        }
    }

    // Events + orthogonal world-mutation invariant
    let mut event_role_names: BTreeMap<u32, BTreeSet<&str>> = BTreeMap::new();
    for ev in &ep.events {
        let mut roles_set = BTreeSet::new();
        for (r, v) in &ev.roles {
            roles_set.insert(r.as_str());
            check_value_entities(
                &format!("event {} role '{r}'", ev.id),
                v,
                &entity_ids,
                &mut errors,
            );
            if let SemanticValue::Rational { den, .. } = v
                && *den == 0
            {
                errors.push(format!(
                    "event {} role '{r}' has zero rational denominator",
                    ev.id
                ));
            }
        }
        event_role_names.insert(ev.id, roles_set);

        if ev.commits_world_state
            && (ev.polarity != Polarity::Positive
                || ev.modality != Modality::Actual
                || ev.epistemic != EpistemicStatus::SyntheticWorldTruth)
        {
            errors.push(format!(
                "event {} commits_world_state=true violates orthogonal polarity/modality/epistemic invariant",
                ev.id
            ));
        }

        if let VisibilitySpec::Agents(ids) = &ev.visibility {
            for &aid in ids {
                if !entity_ids.contains(&aid) {
                    errors.push(format!(
                        "event {} visibility references unknown entity id {aid}",
                        ev.id
                    ));
                }
            }
        }
        for &fid in &ev.added_fact_ids {
            if !fact_ids.contains(&fid) {
                errors.push(format!(
                    "event {} added_fact_ids references unknown fact id {fid}",
                    ev.id
                ));
            }
        }
        for &fid in &ev.closed_fact_ids {
            if !fact_ids.contains(&fid) {
                errors.push(format!(
                    "event {} closed_fact_ids references unknown fact id {fid}",
                    ev.id
                ));
            }
        }
        for &eid in &ev.unchanged_entity_ids {
            if !entity_ids.contains(&eid) {
                errors.push(format!(
                    "event {} unchanged_entity_ids references unknown entity id {eid}",
                    ev.id
                ));
            }
        }
    }

    // Observations
    for o in &ep.observations {
        if !entity_ids.contains(&o.observer_entity_id) {
            errors.push(format!(
                "observation {} references unknown observer entity id {}",
                o.id, o.observer_entity_id
            ));
        }
        if let Some(eid) = o.target_event_id
            && !event_ids.contains(&eid)
        {
            errors.push(format!(
                "observation {} references unknown target_event_id {eid}",
                o.id
            ));
        }
        if let Some(fid) = o.target_fact_id
            && !fact_ids.contains(&fid)
        {
            errors.push(format!(
                "observation {} references unknown target_fact_id {fid}",
                o.id
            ));
        }
    }

    // Beliefs
    for b in &ep.beliefs {
        if !entity_ids.contains(&b.holder_entity_id) {
            errors.push(format!(
                "belief {} references unknown holder_entity_id {}",
                b.id, b.holder_entity_id
            ));
        }
        if !fact_ids.contains(&b.fact_id) {
            errors.push(format!(
                "belief {} references unknown fact_id {}",
                b.id, b.fact_id
            ));
        }
        if let Some(ah) = b.about_holder_entity_id
            && !entity_ids.contains(&ah)
        {
            errors.push(format!(
                "belief {} references unknown about_holder_entity_id {ah}",
                b.id
            ));
        }
        if let Some(ab) = b.about_belief_id
            && !belief_ids.contains(&ab)
        {
            errors.push(format!(
                "belief {} references unknown about_belief_id {ab}",
                b.id
            ));
        }
        if !b.bitemporal.bounds_well_formed() {
            errors.push(format!("belief {} has ill-formed bitemporal bounds", b.id));
        }
    }

    // Surfaces & UTF-8 char-boundary span safety
    for s in &ep.surfaces {
        let len = s.text.len();
        for (idx, sp) in s.spans.iter().enumerate() {
            if sp.byte_start >= sp.byte_end || sp.byte_end > len {
                errors.push(format!(
                    "surface '{}' span[{idx}] has out-of-bounds range [{}..{}) for len {len}",
                    s.surface_id, sp.byte_start, sp.byte_end
                ));
            } else if !s.text.is_char_boundary(sp.byte_start)
                || !s.text.is_char_boundary(sp.byte_end)
            {
                errors.push(format!(
                    "surface '{}' span[{idx}] splits UTF-8 codepoint at [{}..{})",
                    s.surface_id, sp.byte_start, sp.byte_end
                ));
            }
            match &sp.target {
                SpanTarget::Entity(id) => {
                    if !ep.entities.is_empty() && !entity_ids.contains(id) {
                        errors.push(format!(
                            "surface '{}' span[{idx}] references unknown entity id {id}",
                            s.surface_id
                        ));
                    }
                }
                SpanTarget::Event(id) => {
                    if !ep.events.is_empty() && !event_ids.contains(id) {
                        errors.push(format!(
                            "surface '{}' span[{idx}] references unknown event id {id}",
                            s.surface_id
                        ));
                    }
                }
                SpanTarget::Fact(id) => {
                    if !ep.facts.is_empty() && !fact_ids.contains(id) {
                        errors.push(format!(
                            "surface '{}' span[{idx}] references unknown fact id {id}",
                            s.surface_id
                        ));
                    }
                }
                SpanTarget::Role { event_id, role } => {
                    if !ep.events.is_empty() {
                        match event_role_names.get(event_id) {
                            None => errors.push(format!(
                                "surface '{}' span[{idx}] references unknown role event_id {event_id}",
                                s.surface_id
                            )),
                            Some(rs) if !rs.contains(role.as_str()) => errors.push(format!(
                                "surface '{}' span[{idx}] references unknown role '{role}' on event {event_id}",
                                s.surface_id
                            )),
                            Some(_) => {}
                        }
                    }
                }
                SpanTarget::SourceEvidence(id) => {
                    if (!ep.entities.is_empty() || !ep.facts.is_empty())
                        && !entity_ids.contains(id)
                        && !fact_ids.contains(id)
                    {
                        errors.push(format!(
                            "surface '{}' span[{idx}] source_evidence id {id} matches neither entity nor fact",
                            s.surface_id
                        ));
                    }
                }
            }
        }
    }

    // InfoGainTrace consistency
    for info in &ep.info_trace {
        if let Some(eid) = info.event_id
            && !event_ids.contains(&eid)
        {
            errors.push(format!(
                "info_trace step {} references unknown event_id {eid}",
                info.step
            ));
        }
        if !info.observation_cost.is_finite() || info.observation_cost <= 0.0 {
            errors.push(format!(
                "info_trace step {} observation_cost must be finite and > 0.0",
                info.step
            ));
        }
        if info.world_count_after == 0 {
            if info.role != InfoStepRole::Contradiction {
                errors.push(format!(
                    "info_trace step {} has world_count_after=0 but role is {:?} (expected Contradiction)",
                    info.step, info.role
                ));
            }
            if info.world_entropy_after_bits.is_some() {
                errors.push(format!(
                    "info_trace step {} has world_count_after=0 but world_entropy_after_bits is Some",
                    info.step
                ));
            }
        } else if info.precision == CountPrecision::Exact {
            if let (Some(hb), Some(ha), Some(ig)) = (
                info.world_entropy_before_bits,
                info.world_entropy_after_bits,
                info.world_ig_bits,
            ) {
                let expected_ig = hb - ha;
                if (ig - expected_ig).abs() > 1e-5 {
                    errors.push(format!(
                        "info_trace step {} world_ig_bits {ig} != H_before - H_after ({expected_ig})",
                        info.step
                    ));
                }
                if info.role == InfoStepRole::Redundant && ig.abs() >= 1e-9 {
                    errors.push(format!(
                        "info_trace step {} marked Redundant but world_ig_bits={ig}",
                        info.step
                    ));
                }
                if info.role == InfoStepRole::Informative && ig.abs() < 1e-9 {
                    errors.push(format!(
                        "info_trace step {} marked Informative but world_ig_bits={ig}",
                        info.step
                    ));
                }
            }
            if info.world_count_before > 0
                && let Some(expected_hb) = entropy_bits_from_uniform_count(info.world_count_before)
                && let Some(hb) = info.world_entropy_before_bits
                && (hb - expected_hb).abs() > 1e-5
            {
                errors.push(format!(
                    "info_trace step {} exact world_entropy_before_bits {hb} != log2({}) ({expected_hb})",
                    info.step, info.world_count_before
                ));
            }
            if let Some(expected_ha) = entropy_bits_from_uniform_count(info.world_count_after)
                && let Some(ha) = info.world_entropy_after_bits
                && (ha - expected_ha).abs() > 1e-5
            {
                errors.push(format!(
                    "info_trace step {} exact world_entropy_after_bits {ha} != log2({}) ({expected_ha})",
                    info.step, info.world_count_after
                ));
            }
            if info.world_count_before > 0
                && let Some(expected_ig) =
                    info_gain_bits_from_counts(info.world_count_before, info.world_count_after)
                && let Some(ig) = info.world_ig_bits
                && (ig - expected_ig).abs() > 1e-5
            {
                errors.push(format!(
                    "info_trace step {} exact world_ig_bits {ig} != log2({}) - log2({}) ({expected_ig})",
                    info.step, info.world_count_before, info.world_count_after
                ));
            }
        }
        for q in &info.optimal_next_queries {
            if !q.query_cost.is_finite() || q.query_cost <= 0.0 {
                errors.push(format!(
                    "info_trace step {} query '{}' query_cost must be finite and > 0.0",
                    info.step, q.query_id
                ));
            } else {
                let eff_eig = q.target_eig_bits.unwrap_or(q.world_eig_bits);
                let expected_epc = compute_eig_per_cost(eff_eig, q.query_cost);
                if (q.eig_per_cost - expected_epc).abs() > 1e-5 {
                    errors.push(format!(
                        "info_trace step {} query '{}' eig_per_cost {} != expected {expected_epc}",
                        info.step, q.query_id, q.eig_per_cost
                    ));
                }
            }
        }
    }

    EpisodeAuditResult {
        ok: errors.is_empty(),
        errors,
    }
}

// -----------------------------------------------------------------------------
// 2. Anchored Alpha-Equivalence Semantic State Verifier
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticIsoOptions {
    pub check_bitemporal: bool,
    pub check_source_reliability: bool,
    pub check_evidentiality: bool,
    pub max_backtrack_steps: usize,
}

impl Default for SemanticIsoOptions {
    fn default() -> Self {
        Self {
            check_bitemporal: true,
            check_source_reliability: true,
            check_evidentiality: true,
            max_backtrack_steps: 50_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticIsoResult {
    pub matched: bool,
    /// Mapping pairs `(pred_entity_id, gold_entity_id)`.
    pub entity_mapping: Vec<(u32, u32)>,
    pub anchored_mismatches: Vec<String>,
    pub missing_gold_fact_ids: Vec<u32>,
    pub extra_pred_fact_ids: Vec<u32>,
    pub epistemic_mismatches: usize,
    pub reason: Option<String>,
}

fn norm_label(s: &str) -> String {
    s.trim().to_lowercase()
}

fn anchored_entities_match(pred: &EntityNode, gold: &EntityNode) -> bool {
    if let (Some(pr), Some(gr)) = (pred.external_ref.as_deref(), gold.external_ref.as_deref()) {
        return pr.trim() == gr.trim();
    }
    let p_canon = norm_label(&pred.canonical);
    let g_canon = norm_label(&gold.canonical);
    if !p_canon.is_empty() && p_canon == g_canon {
        return true;
    }
    if !p_canon.is_empty()
        && gold
            .aliases
            .iter()
            .any(|a| norm_label(a) == p_canon)
    {
        return true;
    }
    if !g_canon.is_empty()
        && pred
            .aliases
            .iter()
            .any(|a| norm_label(a) == g_canon)
    {
        return true;
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct FactSignature {
    predicate: String,
    polarity: u8,
    modality: u8,
    tense: u8,
    epistemic: u8,
    evidentiality: Option<u8>,
    source_reliability: Option<u8>,
}

fn fact_signature(f: &FactRec, opts: SemanticIsoOptions) -> FactSignature {
    FactSignature {
        predicate: f.predicate.clone(),
        polarity: match f.polarity {
            Polarity::Positive => 0,
            Polarity::Negative => 1,
        },
        modality: match f.modality {
            Modality::Actual => 0,
            Modality::Hypothetical => 1,
            Modality::Planned => 2,
            Modality::Possible => 3,
            Modality::Obligatory => 4,
            Modality::Counterfactual => 5,
        },
        tense: match f.tense {
            Tense::Past => 0,
            Tense::Present => 1,
            Tense::Future => 2,
            Tense::Timeless => 3,
        },
        epistemic: match f.epistemic {
            EpistemicStatus::SyntheticWorldTruth => 0,
            EpistemicStatus::SourceSupportedClaim => 1,
            EpistemicStatus::AgentBelief => 2,
            EpistemicStatus::ConflictingClaims => 3,
            EpistemicStatus::Unknown => 4,
        },
        evidentiality: opts.check_evidentiality.then_some(match f.evidentiality {
            Evidentiality::Direct => 0,
            Evidentiality::Reported => 1,
            Evidentiality::Inferred => 2,
            Evidentiality::Unspecified => 3,
        }),
        source_reliability: opts
            .check_source_reliability
            .then_some(match f.source_reliability {
                SourceReliability::SyntheticOracle => 0,
                SourceReliability::VerifiedReference => 1,
                SourceReliability::UnverifiedReport => 2,
                SourceReliability::Conflicting => 3,
                SourceReliability::Adversarial => 4,
                SourceReliability::Unknown => 5,
            }),
    }
}

fn bitemporal_matches_eq(a: &BitemporalSpan, b: &BitemporalSpan) -> bool {
    a.valid_from == b.valid_from
        && a.valid_until == b.valid_until
        && a.recorded_from == b.recorded_from
        && a.recorded_until == b.recorded_until
        && a.revision_kind == b.revision_kind
}

fn mapped_value_matches(
    pred_val: &SemanticValue,
    gold_val: &SemanticValue,
    mapping: &BTreeMap<u32, u32>,
) -> Option<bool> {
    match (pred_val, gold_val) {
        (SemanticValue::Entity(pe), SemanticValue::Entity(ge)) => {
            mapping.get(pe).map(|mapped| mapped == ge)
        }
        (a, b) => Some(a == b),
    }
}

/// Checks whether a pred fact is compatible with a gold fact under the current partial mapping.
/// Returns `Some(true)` if fully bound and matching, `Some(false)` if definitively incompatible,
/// or `None` if compatible so far but at least one involved entity is not yet mapped.
fn fact_compatible_under_mapping(
    pf: &FactRec,
    gf: &FactRec,
    mapping: &BTreeMap<u32, u32>,
    opts: SemanticIsoOptions,
) -> Option<bool> {
    if pf.predicate != gf.predicate
        || pf.polarity != gf.polarity
        || pf.modality != gf.modality
        || pf.tense != gf.tense
        || pf.epistemic != gf.epistemic
    {
        return Some(false);
    }
    if opts.check_evidentiality && pf.evidentiality != gf.evidentiality {
        return Some(false);
    }
    if opts.check_source_reliability && pf.source_reliability != gf.source_reliability {
        return Some(false);
    }
    if opts.check_bitemporal && !bitemporal_matches_eq(&pf.bitemporal, &gf.bitemporal) {
        return Some(false);
    }
    if pf.args.len() != gf.args.len() {
        return Some(false);
    }

    let mut all_bound = true;
    match mapping.get(&pf.subject) {
        Some(&mapped_s) if mapped_s != gf.subject => return Some(false),
        Some(_) => {}
        None => all_bound = false,
    }

    let mut p_args: Vec<(&str, &SemanticValue)> =
        pf.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut g_args: Vec<(&str, &SemanticValue)> =
        gf.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
    p_args.sort_by_key(|(k, _)| *k);
    g_args.sort_by_key(|(k, _)| *k);

    for ((pk, pv), (gk, gv)) in p_args.iter().zip(g_args.iter()) {
        if pk != gk {
            return Some(false);
        }
        match mapped_value_matches(pv, gv, mapping) {
            Some(true) => {}
            Some(false) => return Some(false),
            None => all_bound = false,
        }
    }
    if all_bound { Some(true) } else { None }
}

/// Verifies that `(pred_entities, pred_facts)` is semantically isomorphic to
/// `(gold_entities, gold_facts)` while strictly pinning `AnchorMode::Anchored` entities
/// (ReCOGS / RDF anchored graph isomorphism).
pub fn verify_semantic_state_isomorphic(
    gold_entities: &[EntityNode],
    gold_facts: &[FactRec],
    pred_entities: &[EntityNode],
    pred_facts: &[FactRec],
    opts: SemanticIsoOptions,
) -> SemanticIsoResult {
    verify_episode_state_isomorphic(
        gold_entities,
        gold_facts,
        &[],
        pred_entities,
        pred_facts,
        &[],
        opts,
    )
}

#[allow(clippy::too_many_arguments)]
fn belief_struct_matches(
    pb: &BeliefRec,
    gb: &BeliefRec,
    pred_fact_map: &BTreeMap<u32, &FactRec>,
    gold_fact_map: &BTreeMap<u32, &FactRec>,
    pred_belief_map: &BTreeMap<u32, &BeliefRec>,
    gold_belief_map: &BTreeMap<u32, &BeliefRec>,
    mapping: &BTreeMap<u32, u32>,
    opts: SemanticIsoOptions,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    if mapping.get(&pb.holder_entity_id) != Some(&gb.holder_entity_id) {
        return false;
    }
    let mapped_about_holder = match pb.about_holder_entity_id {
        Some(eid) => match mapping.get(&eid) {
            Some(&m) => Some(m),
            None => return false,
        },
        None => None,
    };
    if mapped_about_holder != gb.about_holder_entity_id {
        return false;
    }
    if pb.epistemic != gb.epistemic {
        return false;
    }
    if opts.check_source_reliability && pb.source_reliability != gb.source_reliability {
        return false;
    }
    if opts.check_bitemporal && !bitemporal_matches_eq(&pb.bitemporal, &gb.bitemporal) {
        return false;
    }
    let (Some(&pf), Some(&gf)) = (pred_fact_map.get(&pb.fact_id), gold_fact_map.get(&gb.fact_id))
    else {
        return false;
    };
    if fact_compatible_under_mapping(pf, gf, mapping, opts) != Some(true) {
        return false;
    }
    match (pb.about_belief_id, gb.about_belief_id) {
        (None, None) => true,
        (Some(pab), Some(gab)) => {
            let (Some(&p_inner), Some(&g_inner)) =
                (pred_belief_map.get(&pab), gold_belief_map.get(&gab))
            else {
                return false;
            };
            belief_struct_matches(
                p_inner,
                g_inner,
                pred_fact_map,
                gold_fact_map,
                pred_belief_map,
                gold_belief_map,
                mapping,
                opts,
                depth + 1,
            )
        }
        _ => false,
    }
}

fn verify_beliefs_bijection(
    pred_beliefs: &[BeliefRec],
    gold_beliefs: &[BeliefRec],
    pred_facts: &[FactRec],
    gold_facts: &[FactRec],
    mapping: &BTreeMap<u32, u32>,
    opts: SemanticIsoOptions,
) -> bool {
    if pred_beliefs.len() != gold_beliefs.len() {
        return false;
    }
    if pred_beliefs.is_empty() {
        return true;
    }
    let pred_fact_map: BTreeMap<u32, &FactRec> = pred_facts.iter().map(|f| (f.id, f)).collect();
    let gold_fact_map: BTreeMap<u32, &FactRec> = gold_facts.iter().map(|f| (f.id, f)).collect();
    let pred_belief_map: BTreeMap<u32, &BeliefRec> =
        pred_beliefs.iter().map(|b| (b.id, b)).collect();
    let gold_belief_map: BTreeMap<u32, &BeliefRec> =
        gold_beliefs.iter().map(|b| (b.id, b)).collect();

    #[allow(clippy::too_many_arguments)]
    fn bt_beliefs(
        idx: usize,
        pred_beliefs: &[BeliefRec],
        gold_beliefs: &[BeliefRec],
        used_gold: &mut [bool],
        pred_fact_map: &BTreeMap<u32, &FactRec>,
        gold_fact_map: &BTreeMap<u32, &FactRec>,
        pred_belief_map: &BTreeMap<u32, &BeliefRec>,
        gold_belief_map: &BTreeMap<u32, &BeliefRec>,
        mapping: &BTreeMap<u32, u32>,
        opts: SemanticIsoOptions,
    ) -> bool {
        if idx == pred_beliefs.len() {
            return true;
        }
        let pb = &pred_beliefs[idx];
        for (gi, gb) in gold_beliefs.iter().enumerate() {
            if used_gold[gi] {
                continue;
            }
            if belief_struct_matches(
                pb,
                gb,
                pred_fact_map,
                gold_fact_map,
                pred_belief_map,
                gold_belief_map,
                mapping,
                opts,
                0,
            ) {
                used_gold[gi] = true;
                if bt_beliefs(
                    idx + 1,
                    pred_beliefs,
                    gold_beliefs,
                    used_gold,
                    pred_fact_map,
                    gold_fact_map,
                    pred_belief_map,
                    gold_belief_map,
                    mapping,
                    opts,
                ) {
                    return true;
                }
                used_gold[gi] = false;
            }
        }
        false
    }

    let mut used_gold = vec![false; gold_beliefs.len()];
    bt_beliefs(
        0,
        pred_beliefs,
        gold_beliefs,
        &mut used_gold,
        &pred_fact_map,
        &gold_fact_map,
        &pred_belief_map,
        &gold_belief_map,
        mapping,
        opts,
    )
}

/// Belief-aware anchored alpha-equivalence verifier: checks `FactRec`s AND nested `BeliefRec`s
/// under the exact same anchored-preserving entity bijection.
pub fn verify_episode_state_isomorphic(
    gold_entities: &[EntityNode],
    gold_facts: &[FactRec],
    gold_beliefs: &[BeliefRec],
    pred_entities: &[EntityNode],
    pred_facts: &[FactRec],
    pred_beliefs: &[BeliefRec],
    opts: SemanticIsoOptions,
) -> SemanticIsoResult {
    let mut anchored_mismatches = Vec::new();
    let mut mapping: BTreeMap<u32, u32> = BTreeMap::new();
    let mut used_gold: BTreeSet<u32> = BTreeSet::new();

    // Collect only entities referenced or declared for anchored matching
    let gold_anchored: Vec<&EntityNode> = gold_entities
        .iter()
        .filter(|e| e.anchor == AnchorMode::Anchored)
        .collect();
    let pred_anchored: Vec<&EntityNode> = pred_entities
        .iter()
        .filter(|e| e.anchor == AnchorMode::Anchored)
        .collect();
    let gold_anon: Vec<&EntityNode> = gold_entities
        .iter()
        .filter(|e| e.anchor == AnchorMode::Anonymous)
        .collect();
    let pred_anon: Vec<&EntityNode> = pred_entities
        .iter()
        .filter(|e| e.anchor == AnchorMode::Anonymous)
        .collect();

    // Step A: Pin anchored entities strictly (no cross-swap, no mapping to anonymous)
    for pe in &pred_anchored {
        let mut matches: Vec<&EntityNode> = gold_anchored
            .iter()
            .copied()
            .filter(|ge| !used_gold.contains(&ge.id) && anchored_entities_match(pe, ge))
            .collect();
        if matches.len() == 1 {
            let ge = matches.pop().unwrap();
            mapping.insert(pe.id, ge.id);
            used_gold.insert(ge.id);
        } else if matches.is_empty() {
            anchored_mismatches.push(format!(
                "anchored pred entity {} ('{}') has no matching unused anchored gold entity",
                pe.id, pe.canonical
            ));
        } else {
            anchored_mismatches.push(format!(
                "anchored pred entity {} ('{}') ambiguously matches {} gold entities",
                pe.id,
                pe.canonical,
                matches.len()
            ));
        }
    }
    for ge in &gold_anchored {
        if !used_gold.contains(&ge.id) {
            anchored_mismatches.push(format!(
                "anchored gold entity {} ('{}') unmatched in prediction",
                ge.id, ge.canonical
            ));
        }
    }
    if !anchored_mismatches.is_empty() {
        return SemanticIsoResult {
            matched: false,
            entity_mapping: mapping.into_iter().collect(),
            anchored_mismatches,
            missing_gold_fact_ids: gold_facts.iter().map(|f| f.id).collect(),
            extra_pred_fact_ids: pred_facts.iter().map(|f| f.id).collect(),
            epistemic_mismatches: 0,
            reason: Some("anchored entity mismatch".to_owned()),
        };
    }

    // Step B: Fast multiset signature pre-filter + epistemic mismatch diagnostics
    let mut gold_sig_counts: BTreeMap<FactSignature, usize> = BTreeMap::new();
    let mut pred_sig_counts: BTreeMap<FactSignature, usize> = BTreeMap::new();
    let mut gold_pred_epistemic: BTreeMap<&str, BTreeMap<EpistemicStatus, usize>> = BTreeMap::new();
    let mut pred_pred_epistemic: BTreeMap<&str, BTreeMap<EpistemicStatus, usize>> = BTreeMap::new();

    for gf in gold_facts {
        *gold_sig_counts.entry(fact_signature(gf, opts)).or_default() += 1;
        *gold_pred_epistemic
            .entry(gf.predicate.as_str())
            .or_default()
            .entry(gf.epistemic)
            .or_default() += 1;
    }
    for pf in pred_facts {
        *pred_sig_counts.entry(fact_signature(pf, opts)).or_default() += 1;
        *pred_pred_epistemic
            .entry(pf.predicate.as_str())
            .or_default()
            .entry(pf.epistemic)
            .or_default() += 1;
    }

    let mut epistemic_mismatches = 0usize;
    let all_preds: BTreeSet<&str> = gold_pred_epistemic
        .keys()
        .chain(pred_pred_epistemic.keys())
        .copied()
        .collect();
    for pred_name in all_preds {
        let gm = gold_pred_epistemic.get(pred_name);
        let pm = pred_pred_epistemic.get(pred_name);
        let g_total: usize = gm.map_or(0, |m| m.values().sum());
        let p_total: usize = pm.map_or(0, |m| m.values().sum());
        let mut overlap = 0usize;
        if let (Some(gm), Some(pm)) = (gm, pm) {
            for (ep, &gc) in gm {
                if let Some(&pc) = pm.get(ep) {
                    overlap += gc.min(pc);
                }
            }
        }
        epistemic_mismatches += g_total.min(p_total).saturating_sub(overlap);
    }

    if gold_sig_counts != pred_sig_counts {
        // Compute approximate unmatched sets for diagnostics under current anchored mapping
        let mut matched_gold = vec![false; gold_facts.len()];
        let mut extra_pred_fact_ids = Vec::new();
        for pf in pred_facts {
            if let Some((gi, _)) = gold_facts
                .iter()
                .enumerate()
                .find(|(gi, gf)| {
                    !matched_gold[*gi]
                        && fact_compatible_under_mapping(pf, gf, &mapping, opts) != Some(false)
                })
            {
                matched_gold[gi] = true;
            } else {
                extra_pred_fact_ids.push(pf.id);
            }
        }
        let missing_gold_fact_ids = gold_facts
            .iter()
            .enumerate()
            .filter_map(|(gi, gf)| (!matched_gold[gi]).then_some(gf.id))
            .collect();
        return SemanticIsoResult {
            matched: false,
            entity_mapping: mapping.into_iter().collect(),
            anchored_mismatches,
            missing_gold_fact_ids,
            extra_pred_fact_ids,
            epistemic_mismatches,
            reason: Some("fact signature mismatch".to_owned()),
        };
    }

    // Step C: Backtracking bijection over anonymous entities
    if pred_anon.len() != gold_anon.len() {
        return SemanticIsoResult {
            matched: false,
            entity_mapping: mapping.into_iter().collect(),
            anchored_mismatches,
            missing_gold_fact_ids: gold_facts.iter().map(|f| f.id).collect(),
            extra_pred_fact_ids: pred_facts.iter().map(|f| f.id).collect(),
            epistemic_mismatches,
            reason: Some(format!(
                "anonymous entity count mismatch: pred={} vs gold={}",
                pred_anon.len(),
                gold_anon.len()
            )),
        };
    }

    struct SearchState<'a> {
        gold_facts: &'a [FactRec],
        pred_facts: &'a [FactRec],
        gold_beliefs: &'a [BeliefRec],
        pred_beliefs: &'a [BeliefRec],
        pred_anon: &'a [&'a EntityNode],
        gold_anon: &'a [&'a EntityNode],
        opts: SemanticIsoOptions,
        steps: usize,
        aborted: bool,
    }

    fn verify_all_bound_facts(
        state: &SearchState<'_>,
        mapping: &BTreeMap<u32, u32>,
    ) -> bool {
        // Sound pruning: each pred fact must retain at least one compatible gold fact,
        // and any fully-bound facts must never exceed the count of compatible gold facts.
        for pf in state.pred_facts {
            let mut any_ok = false;
            for gf in state.gold_facts {
                if fact_compatible_under_mapping(pf, gf, mapping, state.opts) != Some(false) {
                    any_ok = true;
                    break;
                }
            }
            if !any_ok {
                return false;
            }
        }
        true
    }

    fn verify_complete_bijection(
        state: &SearchState<'_>,
        mapping: &BTreeMap<u32, u32>,
    ) -> bool {
        let mut used = vec![false; state.gold_facts.len()];
        for pf in state.pred_facts {
            let Some((gi, _)) = state.gold_facts.iter().enumerate().find(|(gi, gf)| {
                !used[*gi]
                    && fact_compatible_under_mapping(pf, gf, mapping, state.opts) == Some(true)
            }) else {
                return false;
            };
            used[gi] = true;
        }
        used.into_iter().all(|u| u)
    }

    fn backtrack(
        idx: usize,
        state: &mut SearchState<'_>,
        mapping: &mut BTreeMap<u32, u32>,
        used_gold_anon: &mut BTreeSet<u32>,
    ) -> bool {
        state.steps += 1;
        if state.steps > state.opts.max_backtrack_steps {
            state.aborted = true;
            return false;
        }
        if idx == state.pred_anon.len() {
            return verify_complete_bijection(state, mapping)
                && verify_beliefs_bijection(
                    state.pred_beliefs,
                    state.gold_beliefs,
                    state.pred_facts,
                    state.gold_facts,
                    mapping,
                    state.opts,
                );
        }
        let pe = state.pred_anon[idx];
        for ge in state.gold_anon {
            if used_gold_anon.contains(&ge.id) || ge.kind != pe.kind {
                continue;
            }
            mapping.insert(pe.id, ge.id);
            used_gold_anon.insert(ge.id);
            if verify_all_bound_facts(state, mapping)
                && backtrack(idx + 1, state, mapping, used_gold_anon)
            {
                return true;
            }
            used_gold_anon.remove(&ge.id);
            mapping.remove(&pe.id);
            if state.aborted {
                return false;
            }
        }
        false
    }

    let mut state = SearchState {
        gold_facts,
        pred_facts,
        gold_beliefs,
        pred_beliefs,
        pred_anon: &pred_anon,
        gold_anon: &gold_anon,
        opts,
        steps: 0,
        aborted: false,
    };
    let mut used_gold_anon = BTreeSet::new();

    if backtrack(0, &mut state, &mut mapping, &mut used_gold_anon) {
        SemanticIsoResult {
            matched: true,
            entity_mapping: mapping.into_iter().collect(),
            anchored_mismatches,
            missing_gold_fact_ids: Vec::new(),
            extra_pred_fact_ids: Vec::new(),
            epistemic_mismatches: 0,
            reason: None,
        }
    } else {
        let reason = if state.aborted {
            "max_backtrack_steps exceeded during anonymous isomorphism search".to_owned()
        } else {
            "no valid anchored-preserving bijection matches all facts".to_owned()
        };
        let mut matched_gold = vec![false; gold_facts.len()];
        let mut extra_pred_fact_ids = Vec::new();
        for pf in pred_facts {
            if let Some((gi, _)) = gold_facts.iter().enumerate().find(|(gi, gf)| {
                !matched_gold[*gi]
                    && fact_compatible_under_mapping(pf, gf, &mapping, opts) == Some(true)
            }) {
                matched_gold[gi] = true;
            } else {
                extra_pred_fact_ids.push(pf.id);
            }
        }
        let missing_gold_fact_ids = gold_facts
            .iter()
            .enumerate()
            .filter_map(|(gi, gf)| (!matched_gold[gi]).then_some(gf.id))
            .collect();
        SemanticIsoResult {
            matched: false,
            entity_mapping: mapping.into_iter().collect(),
            anchored_mismatches,
            missing_gold_fact_ids,
            extra_pred_fact_ids,
            epistemic_mismatches,
            reason: Some(reason),
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Strict Twin Probe Scorer
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantEval {
    pub episode_id: u64,
    pub kind: ContrastKind,
    pub matched_own_gold: bool,
    pub matched_orig_gold: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwinProbeScore {
    pub orig_ok: bool,
    pub paraphrase_passed: usize,
    pub paraphrase_total: usize,
    pub counterfactual_passed: usize,
    pub counterfactual_total: usize,
    pub counterfactual_frozen_on_orig: usize,
    pub strict_twin_pass: bool,
}

/// Scores a root episode together with its paraphrase/translation and counterfactual variants.
/// Every variant MUST match its own ground-truth gold; merely differing from `orig` never passes.
pub fn score_twin_probe(orig_ok: bool, variants: &[VariantEval]) -> TwinProbeScore {
    let mut paraphrase_passed = 0usize;
    let mut paraphrase_total = 0usize;
    let mut counterfactual_passed = 0usize;
    let mut counterfactual_total = 0usize;
    let mut counterfactual_frozen_on_orig = 0usize;

    for v in variants {
        match v.kind {
            ContrastKind::Paraphrase | ContrastKind::CrossLingual => {
                paraphrase_total += 1;
                if v.matched_own_gold {
                    paraphrase_passed += 1;
                }
            }
            _ => {
                counterfactual_total += 1;
                if v.matched_own_gold {
                    counterfactual_passed += 1;
                } else if v.matched_orig_gold {
                    counterfactual_frozen_on_orig += 1;
                }
            }
        }
    }

    let strict_twin_pass = orig_ok
        && paraphrase_passed == paraphrase_total
        && counterfactual_passed == counterfactual_total;

    TwinProbeScore {
        orig_ok,
        paraphrase_passed,
        paraphrase_total,
        counterfactual_passed,
        counterfactual_total,
        counterfactual_frozen_on_orig,
        strict_twin_pass,
    }
}

// -----------------------------------------------------------------------------
// 4. Adversarial Verifier Confusion Matrix (False Accept / False Reject)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdversarialCategoryStats {
    pub category: &'static str,
    pub is_positive: bool,
    pub total: usize,
    pub accepted: usize,
    pub rejected: usize,
}

fn adv_base_fixture(idx: usize) -> (Vec<EntityNode>, Vec<FactRec>, Vec<BeliefRec>) {
    let t0 = (idx % 7) as i64;
    let t1 = t0 + 3;
    let entities = vec![
        EntityNode {
            id: 0,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: format!("AgentA_{}", idx % 11),
            aliases: vec![format!("A{}_alias", idx % 11)],
            external_ref: Some(format!("agent:a:{}", idx % 11)),
        },
        EntityNode {
            id: 1,
            kind: "person".to_owned(),
            anchor: AnchorMode::Anchored,
            canonical: format!("AgentB_{}", idx % 13),
            aliases: vec![],
            external_ref: Some(format!("agent:b:{}", idx % 13)),
        },
        EntityNode {
            id: 10,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anonymous,
            canonical: "obj_1".to_owned(),
            aliases: vec![],
            external_ref: None,
        },
        EntityNode {
            id: 11,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anonymous,
            canonical: "obj_2".to_owned(),
            aliases: vec![],
            external_ref: None,
        },
    ];
    let facts = vec![
        FactRec {
            id: 1,
            predicate: "owner".to_owned(),
            subject: 10,
            args: vec![
                ("holder".to_owned(), SemanticValue::Entity(0)),
                ("color".to_owned(), SemanticValue::Str("red".to_owned())),
            ],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(t0)),
                valid_until: Some(TimePoint::Step(t1)),
                recorded_from: Some(TimePoint::Step(t0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
        FactRec {
            id: 2,
            predicate: "owner".to_owned(),
            subject: 11,
            args: vec![
                ("holder".to_owned(), SemanticValue::Entity(1)),
                ("color".to_owned(), SemanticValue::Str("blue".to_owned())),
            ],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Reported,
            epistemic: EpistemicStatus::SourceSupportedClaim,
            source_reliability: SourceReliability::VerifiedReference,
            source_id: Some("wiki:src".to_owned()),
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(t0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(t0 + 1)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
    ];
    let beliefs = vec![
        BeliefRec {
            id: 100,
            holder_entity_id: 0,
            about_holder_entity_id: None,
            about_belief_id: None,
            fact_id: 1,
            epistemic: EpistemicStatus::AgentBelief,
            source_reliability: SourceReliability::VerifiedReference,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(t0)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(t0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
        BeliefRec {
            id: 101,
            holder_entity_id: 1,
            about_holder_entity_id: Some(0),
            about_belief_id: Some(100),
            fact_id: 1,
            epistemic: EpistemicStatus::AgentBelief,
            source_reliability: SourceReliability::VerifiedReference,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(t0 + 1)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(t0 + 1)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
    ];
    (entities, facts, beliefs)
}

/// Runs a deterministic adversarial suite measuring False Rejects on valid semantic equivalences
/// and False Accepts across 7 targeted corruption categories.
pub fn run_adversarial_verifier_matrix(
    iterations_per_category: usize,
) -> Vec<AdversarialCategoryStats> {
    let opts = SemanticIsoOptions::default();
    let n = iterations_per_category.max(1);
    let mut stats = Vec::with_capacity(8);

    // 1. Positive: exact match, anonymous renumbering, arg/fact reorder, belief ID renumbering, alias match
    let mut pos_acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let mut pe = ge.clone();
        let mut pf = gf.clone();
        let mut pb = gb.clone();
        match i % 4 {
            0 => {
                pe[2].id = 900 + i as u32;
                pe[3].id = 700 + i as u32;
                pf[0].subject = pe[2].id;
                pf[1].subject = pe[3].id;
            }
            1 => {
                pf.swap(0, 1);
                pf[0].args.reverse();
                pf[1].args.reverse();
            }
            2 => {
                pb[0].id = 500;
                pb[1].id = 501;
                pb[1].about_belief_id = Some(500);
                pb.reverse();
            }
            _ => {
                pe[0].external_ref = None;
                let mut ge_alias = ge.clone();
                ge_alias[0].external_ref = None;
                pe[0].canonical = ge[0].aliases[0].clone();
                let ok = verify_episode_state_isomorphic(&ge_alias, &gf, &gb, &pe, &pf, &pb, opts)
                    .matched;
                if ok {
                    pos_acc += 1;
                }
                continue;
            }
        }
        if verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched {
            pos_acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "positive_clean_and_alpha_renaming",
        is_positive: true,
        total: n,
        accepted: pos_acc,
        rejected: n - pos_acc,
    });

    // 2. Entity binding corruption
    let mut acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let mut pe = ge.clone();
        let mut pf = gf.clone();
        let pb = gb.clone();
        match i % 3 {
            0 => {
                // Swap anchored AgentA <-> AgentB in facts
                pf[0].args[0].1 = SemanticValue::Entity(1);
                pf[1].args[0].1 = SemanticValue::Entity(0);
            }
            1 => {
                // Unknown anchored external_ref
                pe[0].external_ref = Some("agent:impostor".to_owned());
            }
            _ => {
                // Anchored entity downgraded to Anonymous
                pe[0].anchor = AnchorMode::Anonymous;
            }
        }
        if verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_entity_binding",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    // 3. Temporal interval corruption
    let mut acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let pe = ge.clone();
        let mut pf = gf.clone();
        let pb = gb.clone();
        let ok = match i % 5 {
            0 => {
                pf[0].bitemporal.valid_from = Some(TimePoint::Step(99));
                verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched
            }
            1 => {
                pf[0].bitemporal.valid_until = Some(TimePoint::Step(99));
                verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched
            }
            2 => {
                pf[1].bitemporal.recorded_from = Some(TimePoint::Step(77));
                verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched
            }
            3 => {
                pf[0].bitemporal.revision_kind = RevisionKind::Correction;
                verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched
            }
            _ => {
                // Inverted bounds caught by audit_world_episode
                pf[0].bitemporal.valid_from = Some(TimePoint::Step(10));
                pf[0].bitemporal.valid_until = Some(TimePoint::Step(1));
                let ep = WorldEpisode {
                    schema_version: WORLD_EPISODE_SCHEMA_VERSION,
                    episode_id: 1,
                    episode_group_id: 1,
                    producer: "adv".to_owned(),
                    domain_id: "adv.temporal".to_owned(),
                    compound_tags: vec![],
                    entities: pe,
                    facts: pf,
                    events: vec![],
                    observations: vec![],
                    beliefs: vec![],
                    info_trace: vec![],
                    surfaces: vec![],
                    queries: vec![],
                    contrasts: vec![],
                    descriptive_hints: DescriptiveHints::default(),
                    domain_ext: None,
                };
                audit_world_episode(&ep).ok
            }
        };
        if ok {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_temporal_interval",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    // 4. Role corruption
    let mut acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let pe = ge.clone();
        let mut pf = gf.clone();
        let pb = gb.clone();
        match i % 3 {
            0 => pf[0].args[0].0 = "recipient".to_owned(),
            1 => pf[0].args[0].1 = SemanticValue::Entity(1),
            _ => {
                pf[0].args.pop();
            }
        }
        if verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_role_corruption",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    // 5. Belief & epistemic corruption
    let mut acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let pe = ge.clone();
        let mut pf = gf.clone();
        let mut pb = gb.clone();
        match i % 5 {
            0 => pb[0].holder_entity_id = 1,
            1 => pb[1].about_holder_entity_id = Some(1),
            2 => pb[1].about_belief_id = None,
            3 => pb[0].epistemic = EpistemicStatus::SyntheticWorldTruth,
            _ => pf[1].epistemic = EpistemicStatus::SyntheticWorldTruth,
        }
        if verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_belief_corruption",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    // 6. Polarity flip
    let mut acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let pe = ge.clone();
        let mut pf = gf.clone();
        let pb = gb.clone();
        let ok = if i % 2 == 0 {
            pf[0].polarity = Polarity::Negative;
            verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched
        } else {
            let ep = WorldEpisode {
                schema_version: WORLD_EPISODE_SCHEMA_VERSION,
                episode_id: 1,
                episode_group_id: 1,
                producer: "adv".to_owned(),
                domain_id: "adv.pol".to_owned(),
                compound_tags: vec![],
                entities: pe,
                facts: pf,
                events: vec![EventRec {
                    id: 1,
                    step: 1,
                    relation: "transfer".to_owned(),
                    roles: vec![("agent".to_owned(), SemanticValue::Entity(0))],
                    polarity: Polarity::Negative,
                    modality: Modality::Actual,
                    tense: Tense::Past,
                    evidentiality: Evidentiality::Direct,
                    epistemic: EpistemicStatus::SyntheticWorldTruth,
                    source_reliability: SourceReliability::SyntheticOracle,
                    visibility: VisibilitySpec::Global,
                    commits_world_state: true,
                    added_fact_ids: vec![],
                    closed_fact_ids: vec![],
                    unchanged_entity_ids: vec![],
                }],
                observations: vec![],
                beliefs: vec![],
                info_trace: vec![],
                surfaces: vec![],
                queries: vec![],
                contrasts: vec![],
                descriptive_hints: DescriptiveHints::default(),
                domain_ext: None,
            };
            audit_world_episode(&ep).ok
        };
        if ok {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_polarity_flip",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    // 7. Modality / tense / evidentiality flip
    let mut acc = 0usize;
    for i in 0..n {
        let (ge, gf, gb) = adv_base_fixture(i);
        let pe = ge.clone();
        let mut pf = gf.clone();
        let pb = gb.clone();
        match i % 6 {
            0 => pf[0].modality = Modality::Hypothetical,
            1 => pf[0].modality = Modality::Planned,
            2 => pf[0].modality = Modality::Possible,
            3 => pf[0].modality = Modality::Counterfactual,
            4 => pf[0].tense = Tense::Future,
            _ => pf[0].evidentiality = Evidentiality::Inferred,
        }
        if verify_episode_state_isomorphic(&ge, &gf, &gb, &pe, &pf, &pb, opts).matched {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_modality_flip",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    // 8. Counterfactual Twin Probe strict rejections
    let mut acc = 0usize;
    for i in 0..n {
        let variants = match i % 3 {
            0 => vec![
                VariantEval {
                    episode_id: 2,
                    kind: ContrastKind::Paraphrase,
                    matched_own_gold: true,
                    matched_orig_gold: true,
                },
                VariantEval {
                    episode_id: 3,
                    kind: ContrastKind::RoleSwap,
                    matched_own_gold: false,
                    matched_orig_gold: true,
                },
            ],
            1 => vec![VariantEval {
                episode_id: 4,
                kind: ContrastKind::PolarityFlip,
                matched_own_gold: false,
                matched_orig_gold: false,
            }],
            _ => vec![
                VariantEval {
                    episode_id: 5,
                    kind: ContrastKind::CrossLingual,
                    matched_own_gold: false,
                    matched_orig_gold: false,
                },
                VariantEval {
                    episode_id: 6,
                    kind: ContrastKind::RoleSwap,
                    matched_own_gold: true,
                    matched_orig_gold: false,
                },
            ],
        };
        if score_twin_probe(true, &variants).strict_twin_pass {
            acc += 1;
        }
    }
    stats.push(AdversarialCategoryStats {
        category: "neg_counterfactual_twin_probe",
        is_positive: false,
        total: n,
        accepted: acc,
        rejected: n - acc,
    });

    stats
}
