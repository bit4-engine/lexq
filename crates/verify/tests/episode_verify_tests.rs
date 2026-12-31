use lexq_core::episode::{
    AnchorMode, BitemporalSpan, CandidateQuery, ContrastKind, CountPrecision, DescriptiveHints,
    EntityNode, EpistemicStatus, EventRec, Evidentiality, FactRec, InfoStepRec, InfoStepRole,
    MentionKind, Modality, Polarity, RevisionKind, SemanticValue, SourceReliability, SpanTarget,
    SurfaceRealization, Tense, TextSpan, TimePoint, VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION,
    WorldEpisode, compute_eig_per_cost, entropy_bits_from_uniform_count,
    info_gain_bits_from_counts,
};
use lexq_core::types::Lang;
use lexq_verify::episode::{
    SemanticIsoOptions, VariantEval, audit_world_episode, run_adversarial_verifier_matrix,
    score_twin_probe, verify_semantic_state_isomorphic,
};

fn make_base_episode() -> WorldEpisode {
    let text = "İstanbul'da Ahmet kırmızı kitabı Mehmet'e verdi.";
    let h24 = entropy_bits_from_uniform_count(24).unwrap();
    let h6 = entropy_bits_from_uniform_count(6).unwrap();
    let ig = info_gain_bits_from_counts(24, 6).unwrap();
    WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: 1,
        episode_group_id: 100,
        producer: "lexq".to_owned(),
        domain_id: "lexq.drt.state".to_owned(),
        compound_tags: vec!["transfer".to_owned(), "tr".to_owned()],
        entities: vec![
            EntityNode {
                id: 0,
                kind: "person".to_owned(),
                anchor: AnchorMode::Anchored,
                canonical: "Ahmet".to_owned(),
                aliases: vec![],
                external_ref: Some("p:ahmet".to_owned()),
            },
            EntityNode {
                id: 1,
                kind: "person".to_owned(),
                anchor: AnchorMode::Anchored,
                canonical: "Mehmet".to_owned(),
                aliases: vec![],
                external_ref: Some("p:mehmet".to_owned()),
            },
            EntityNode {
                id: 2,
                kind: "object".to_owned(),
                anchor: AnchorMode::Anonymous,
                canonical: "kitap".to_owned(),
                aliases: vec![],
                external_ref: None,
            },
        ],
        facts: vec![FactRec {
            id: 10,
            predicate: "owner".to_owned(),
            subject: 2,
            args: vec![("holder".to_owned(), SemanticValue::Entity(1))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(1)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(1)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        }],
        events: vec![EventRec {
            id: 20,
            step: 1,
            relation: "transfer".to_owned(),
            roles: vec![
                ("agent".to_owned(), SemanticValue::Entity(0)),
                ("recipient".to_owned(), SemanticValue::Entity(1)),
                ("theme".to_owned(), SemanticValue::Entity(2)),
            ],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            visibility: VisibilitySpec::Global,
            commits_world_state: true,
            added_fact_ids: vec![10],
            closed_fact_ids: vec![],
            unchanged_entity_ids: vec![],
        }],
        observations: vec![],
        beliefs: vec![],
        info_trace: vec![InfoStepRec {
            step: 1,
            event_id: Some(20),
            world_count_before: 24,
            world_count_after: 6,
            precision: CountPrecision::Exact,
            world_entropy_before_bits: Some(h24),
            world_entropy_after_bits: Some(h6),
            world_ig_bits: Some(ig),
            target_variable: None,
            target_entropy_before_bits: None,
            target_entropy_after_bits: None,
            target_ig_bits: None,
            observation_cost: 1.0,
            role: InfoStepRole::Informative,
            unsat_core_steps: vec![],
            unresolved_vars: vec![],
            optimal_next_queries: vec![CandidateQuery {
                query_id: "q1".to_owned(),
                prompt_hint: "Check holder".to_owned(),
                target_variable: None,
                world_eig_bits: 1.0,
                target_eig_bits: None,
                query_cost: 0.5,
                eig_per_cost: compute_eig_per_cost(1.0, 0.5),
                precision: CountPrecision::Exact,
            }],
        }],
        surfaces: vec![SurfaceRealization {
            surface_id: "s0".to_owned(),
            lang: Lang::Tr,
            text: text.to_owned(),
            style_tags: vec!["sov".to_owned()],
            spans: vec![TextSpan {
                byte_start: 0,
                byte_end: "İstanbul".len(),
                target: SpanTarget::Entity(0),
                mention_kind: MentionKind::Canonical,
            }],
        }],
        queries: vec![],
        contrasts: vec![],
        descriptive_hints: DescriptiveHints::default(),
        domain_ext: None,
    }
}

#[test]
fn audit_accepts_valid_and_rejects_violations() {
    let ep = make_base_episode();
    let res = audit_world_episode(&ep);
    assert!(res.ok, "expected valid episode, got errors: {:?}", res.errors);

    // 1. Invalid UTF-8 char boundary inside 'İ' (2 bytes at index 0..2)
    let mut bad_utf8 = ep.clone();
    bad_utf8.surfaces[0].spans[0].byte_start = 1;
    let r = audit_world_episode(&bad_utf8);
    assert!(!r.ok);
    assert!(r.errors.iter().any(|e| e.contains("UTF-8")));

    // 2. Negative event committing world state
    let mut bad_neg = ep.clone();
    bad_neg.events[0].polarity = Polarity::Negative;
    let r = audit_world_episode(&bad_neg);
    assert!(!r.ok);
    assert!(r.errors.iter().any(|e| e.contains("commits_world_state")));

    // 3. Hypothetical event committing world state
    let mut bad_hyp = ep.clone();
    bad_hyp.events[0].modality = Modality::Hypothetical;
    assert!(!audit_world_episode(&bad_hyp).ok);

    // 4. SourceSupportedClaim event committing world state
    let mut bad_src = ep.clone();
    bad_src.events[0].epistemic = EpistemicStatus::SourceSupportedClaim;
    assert!(!audit_world_episode(&bad_src).ok);

    // 5. Inverted bitemporal bounds (valid_from > valid_until & recorded_from > recorded_until)
    let mut bad_bt_v = ep.clone();
    bad_bt_v.facts[0].bitemporal.valid_from = Some(TimePoint::Step(10));
    bad_bt_v.facts[0].bitemporal.valid_until = Some(TimePoint::Step(5));
    assert!(!audit_world_episode(&bad_bt_v).ok);

    let mut bad_bt_r = ep.clone();
    bad_bt_r.facts[0].bitemporal.recorded_from = Some(TimePoint::Step(8));
    bad_bt_r.facts[0].bitemporal.recorded_until = Some(TimePoint::Step(2));
    assert!(!audit_world_episode(&bad_bt_r).ok);

    // 6. Inconsistent InfoStepRec (wrong world_ig_bits)
    let mut bad_ig = ep.clone();
    bad_ig.info_trace[0].world_ig_bits = Some(9.99);
    let r = audit_world_episode(&bad_ig);
    assert!(!r.ok);
    assert!(r.errors.iter().any(|e| e.contains("world_ig_bits")));

    // 7. Contradiction with wrong role
    let mut bad_unsat = ep.clone();
    bad_unsat.info_trace[0].world_count_after = 0;
    bad_unsat.info_trace[0].world_entropy_after_bits = None;
    bad_unsat.info_trace[0].role = InfoStepRole::Informative;
    assert!(!audit_world_episode(&bad_unsat).ok);

    // 8. Masked view SURFACES_AND_SPANS MUST preserve all spans AND pass audit_world_episode
    let mut ep_with_fact_ev_spans = ep.clone();
    ep_with_fact_ev_spans.surfaces[0].spans.push(TextSpan {
        byte_start: 0,
        byte_end: ep.surfaces[0].text.len(),
        target: SpanTarget::Event(20),
        mention_kind: MentionKind::Verbatim,
    });
    ep_with_fact_ev_spans.surfaces[0].spans.push(TextSpan {
        byte_start: 0,
        byte_end: ep.surfaces[0].text.len(),
        target: SpanTarget::Fact(10),
        mention_kind: MentionKind::Verbatim,
    });
    let masked = ep_with_fact_ev_spans.masked_view(lexq_core::episode::EpisodeViewMask::SURFACES_AND_SPANS);
    assert!(masked.facts.is_empty() && masked.events.is_empty());
    assert_eq!(masked.surfaces[0].spans.len(), ep_with_fact_ev_spans.surfaces[0].spans.len());
    let mr = audit_world_episode(&masked);
    assert!(mr.ok, "masked SURFACES_AND_SPANS must pass audit preserving spans: {:?}", mr.errors);

    // Full episode with unknown Fact/Event span ID MUST still fail audit
    let mut bad_full_span = ep_with_fact_ev_spans;
    bad_full_span.surfaces[0].spans.push(TextSpan {
        byte_start: 0,
        byte_end: 4,
        target: SpanTarget::Fact(999),
        mention_kind: MentionKind::Verbatim,
    });
    assert!(!audit_world_episode(&bad_full_span).ok);
}

#[test]
fn anchored_alpha_equivalence_verifier() {
    let ep = make_base_episode();
    let opts = SemanticIsoOptions::default();

    // Gold has anchored 0=Ahmet, 1=Mehmet, and two anonymous objects 10, 11
    let mut gold_entities = vec![
        ep.entities[0].clone(),
        ep.entities[1].clone(),
        EntityNode {
            id: 10,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anonymous,
            canonical: "book_a".to_owned(),
            aliases: vec![],
            external_ref: None,
        },
        EntityNode {
            id: 11,
            kind: "object".to_owned(),
            anchor: AnchorMode::Anonymous,
            canonical: "book_b".to_owned(),
            aliases: vec![],
            external_ref: None,
        },
    ];
    let gold_facts = vec![
        FactRec {
            id: 1,
            predicate: "owner".to_owned(),
            subject: 10,
            args: vec![("holder".to_owned(), SemanticValue::Entity(0))],
            ..ep.facts[0].clone()
        },
        FactRec {
            id: 2,
            predicate: "owner".to_owned(),
            subject: 11,
            args: vec![("holder".to_owned(), SemanticValue::Entity(1))],
            ..ep.facts[0].clone()
        },
    ];

    // 1. Renumber anonymous entities 10->99, 11->42 -> MUST PASS with exact bijection
    let mut pred_entities = gold_entities.clone();
    pred_entities[2].id = 99;
    pred_entities[3].id = 42;
    let pred_facts = vec![
        FactRec {
            id: 201,
            subject: 99,
            ..gold_facts[0].clone()
        },
        FactRec {
            id: 202,
            subject: 42,
            ..gold_facts[1].clone()
        },
    ];
    let ok = verify_semantic_state_isomorphic(
        &gold_entities,
        &gold_facts,
        &pred_entities,
        &pred_facts,
        opts,
    );
    assert!(ok.matched, "expected bijection match, got {:?}", ok.reason);
    assert!(ok.entity_mapping.contains(&(99, 10)));
    assert!(ok.entity_mapping.contains(&(42, 11)));

    // 2. Indistinguishable anonymous objects: swapping 99/42 owners IS mathematically isomorphic
    let mut iso_swapped = pred_facts.clone();
    iso_swapped[0].args = vec![("holder".to_owned(), SemanticValue::Entity(1))];
    iso_swapped[1].args = vec![("holder".to_owned(), SemanticValue::Entity(0))];
    let sym_ok = verify_semantic_state_isomorphic(
        &gold_entities,
        &gold_facts,
        &pred_entities,
        &iso_swapped,
        opts,
    );
    assert!(sym_ok.matched, "symmetric anonymous swap must stay isomorphic");
    assert!(sym_ok.entity_mapping.contains(&(99, 11)));
    assert!(sym_ok.entity_mapping.contains(&(42, 10)));

    // 2a. Distinguishable facts (anchored Ahmet vs Mehmet swapped!) -> MUST FAIL!
    let mut dist_gold_facts = gold_facts.clone();
    dist_gold_facts[0]
        .args
        .push(("color".to_owned(), SemanticValue::Str("red".to_owned())));
    dist_gold_facts[1]
        .args
        .push(("color".to_owned(), SemanticValue::Str("blue".to_owned())));
    let mut dist_swapped_pred = pred_facts.clone();
    dist_swapped_pred[0].args = vec![
        ("holder".to_owned(), SemanticValue::Entity(1)), // Mehmet wrongly gets red!
        ("color".to_owned(), SemanticValue::Str("red".to_owned())),
    ];
    dist_swapped_pred[1].args = vec![
        ("holder".to_owned(), SemanticValue::Entity(0)), // Ahmet wrongly gets blue!
        ("color".to_owned(), SemanticValue::Str("blue".to_owned())),
    ];
    let bad_swap = verify_semantic_state_isomorphic(
        &gold_entities,
        &dist_gold_facts,
        &pred_entities,
        &dist_swapped_pred,
        opts,
    );
    assert!(!bad_swap.matched, "swapping anchored Ahmet <-> Mehmet MUST fail");

    // 2b. Missing/renamed anchored entity -> reports anchored_mismatches
    let mut renamed_ent = pred_entities.clone();
    renamed_ent[0].external_ref = Some("p:zeynep".to_owned());
    renamed_ent[0].canonical = "Zeynep".to_owned();
    let bad_anchor = verify_semantic_state_isomorphic(
        &gold_entities,
        &gold_facts,
        &renamed_ent,
        &pred_facts,
        opts,
    );
    assert!(!bad_anchor.matched);
    assert!(!bad_anchor.anchored_mismatches.is_empty());

    // 3. Conflating SourceSupportedClaim with SyntheticWorldTruth -> MUST FAIL
    let mut bad_epistemic = pred_facts.clone();
    bad_epistemic[0].epistemic = EpistemicStatus::SourceSupportedClaim;
    let r_ep = verify_semantic_state_isomorphic(
        &gold_entities,
        &gold_facts,
        &pred_entities,
        &bad_epistemic,
        opts,
    );
    assert!(!r_ep.matched);
    assert!(r_ep.epistemic_mismatches >= 1);

    // 4. Polarity or Modality flip -> MUST FAIL
    let mut bad_pol = pred_facts.clone();
    bad_pol[0].polarity = Polarity::Negative;
    assert!(
        !verify_semantic_state_isomorphic(&gold_entities, &gold_facts, &pred_entities, &bad_pol, opts)
            .matched
    );
    let mut bad_mod = pred_facts.clone();
    bad_mod[0].modality = Modality::Hypothetical;
    assert!(
        !verify_semantic_state_isomorphic(&gold_entities, &gold_facts, &pred_entities, &bad_mod, opts)
            .matched
    );

    // 5. Bitemporal mismatch fails when check_bitemporal=true, passes when false
    let mut diff_bt = pred_facts.clone();
    diff_bt[0].bitemporal.valid_until = Some(TimePoint::Step(9));
    assert!(
        !verify_semantic_state_isomorphic(&gold_entities, &gold_facts, &pred_entities, &diff_bt, opts)
            .matched
    );
    let relaxed = SemanticIsoOptions {
        check_bitemporal: false,
        ..opts
    };
    assert!(
        verify_semantic_state_isomorphic(&gold_entities, &gold_facts, &pred_entities, &diff_bt, relaxed)
            .matched
    );

    // Keep compiler happy if gold_entities mutability wasn't needed
    let _ = &mut gold_entities;
}

#[test]
fn strict_twin_probe_scoring() {
    // Counterfactual changed away from orig, but WRONG answer -> MUST FAIL
    let wrong_cf = vec![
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
            matched_orig_gold: false,
        },
    ];
    let s1 = score_twin_probe(true, &wrong_cf);
    assert!(!s1.strict_twin_pass);
    assert_eq!(s1.counterfactual_passed, 0);
    assert_eq!(s1.counterfactual_frozen_on_orig, 0);

    // Counterfactual frozen on orig -> increments frozen counter & fails
    let frozen_cf = vec![VariantEval {
        episode_id: 4,
        kind: ContrastKind::PolarityFlip,
        matched_own_gold: false,
        matched_orig_gold: true,
    }];
    let s2 = score_twin_probe(true, &frozen_cf);
    assert!(!s2.strict_twin_pass);
    assert_eq!(s2.counterfactual_frozen_on_orig, 1);

    // Everything hits its own gold -> PASS
    let perfect = vec![
        VariantEval {
            episode_id: 5,
            kind: ContrastKind::Paraphrase,
            matched_own_gold: true,
            matched_orig_gold: true,
        },
        VariantEval {
            episode_id: 6,
            kind: ContrastKind::CrossLingual,
            matched_own_gold: true,
            matched_orig_gold: true,
        },
        VariantEval {
            episode_id: 7,
            kind: ContrastKind::RoleSwap,
            matched_own_gold: true,
            matched_orig_gold: false,
        },
    ];
    let s3 = score_twin_probe(true, &perfect);
    assert!(s3.strict_twin_pass);
    assert_eq!(s3.paraphrase_passed, 2);
    assert_eq!(s3.counterfactual_passed, 1);
}

#[test]
fn adversarial_verifier_confusion_matrix_zero_fa_zero_fr() {
    let rows = run_adversarial_verifier_matrix(100);
    assert_eq!(rows.len(), 8);
    for r in &rows {
        if r.is_positive {
            assert_eq!(
                r.rejected, 0,
                "false rejects in {}: {}/{}",
                r.category, r.rejected, r.total
            );
        } else {
            assert_eq!(
                r.accepted, 0,
                "false accepts in {}: {}/{}",
                r.category, r.accepted, r.total
            );
        }
    }
}
