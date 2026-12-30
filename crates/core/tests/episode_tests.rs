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
use lexq_core::json::JsonVal;
use lexq_core::types::{Lang, PackSplit};

fn sample_rich_episode() -> WorldEpisode {
    let tr_text = "Ahmet kırmızı kitabı İstanbul'da Mehmet'e verdi.";
    let ahmet_start = tr_text.find("Ahmet").unwrap();
    let ahmet_end = ahmet_start + "Ahmet".len();
    let kitap_start = tr_text.find("kırmızı kitabı").unwrap();
    let kitap_end = kitap_start + "kırmızı kitabı".len();

    let h24 = entropy_bits_from_uniform_count(24).unwrap();
    let h6 = entropy_bits_from_uniform_count(6).unwrap();
    let ig0 = info_gain_bits_from_counts(24, 6).unwrap();

    let world_eig = expected_info_gain_world(&[3, 3]);
    let target_eig = expected_info_gain_target(&[vec![2, 0], vec![0, 2]]);
    let epc = compute_eig_per_cost(target_eig, 0.5);

    WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        // > i64::MAX to verify lossless u64 decimal-string JSON round-trip
        episode_id: 18_000_000_000_000_000_001u64,
        episode_group_id: 18_446_744_073_709_551_610u64,
        producer: "lexq".to_owned(),
        domain_id: "lexq.bitemporal.epistemic".to_owned(),
        compound_tags: vec![
            "tr".to_owned(),
            "transfer".to_owned(),
            "bitemporal".to_owned(),
            "transfer".to_owned(),
        ],
        entities: vec![
            EntityNode {
                id: 0,
                kind: "person".to_owned(),
                anchor: AnchorMode::Anchored,
                canonical: "Ahmet".to_owned(),
                aliases: vec!["Ahmet Bey".to_owned()],
                external_ref: Some("entity:ahmet".to_owned()),
            },
            EntityNode {
                id: 1,
                kind: "person".to_owned(),
                anchor: AnchorMode::Anchored,
                canonical: "Mehmet".to_owned(),
                aliases: vec![],
                external_ref: None,
            },
            EntityNode {
                id: 2,
                kind: "object".to_owned(),
                anchor: AnchorMode::Anonymous,
                canonical: "kırmızı kitap".to_owned(),
                aliases: vec!["kitap".to_owned()],
                external_ref: None,
            },
        ],
        facts: vec![
            FactRec {
                id: 10,
                predicate: "owner".to_owned(),
                subject: 2,
                args: vec![
                    ("holder".to_owned(), SemanticValue::Entity(0)),
                    (
                        "mass".to_owned(),
                        SemanticValue::Rational {
                            num: -170_141_183_460_469_231_731_687_303_715_884_105_728i128 / 2,
                            den: 1000u128,
                            unit: Some("g".to_owned()),
                        },
                    ),
                    ("verified".to_owned(), SemanticValue::Bool(true)),
                    (
                        "stamp".to_owned(),
                        SemanticValue::Time(TimePoint::IsoDate("-0440-03-15".to_owned())),
                    ),
                    ("note".to_owned(), SemanticValue::Str("initial".to_owned())),
                    ("count".to_owned(), SemanticValue::Int(1)),
                    ("extra".to_owned(), SemanticValue::Unknown),
                ],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Direct,
                epistemic: EpistemicStatus::SyntheticWorldTruth,
                source_reliability: SourceReliability::SyntheticOracle,
                source_id: None,
                bitemporal: BitemporalSpan {
                    valid_from: Some(TimePoint::Step(0)),
                    valid_until: Some(TimePoint::Step(2)),
                    recorded_from: Some(TimePoint::Step(0)),
                    recorded_until: None,
                    supersedes_fact_id: None,
                    revision_kind: RevisionKind::Initial,
                },
            },
            FactRec {
                id: 11,
                predicate: "owner".to_owned(),
                subject: 2,
                args: vec![("holder".to_owned(), SemanticValue::Entity(1))],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                tense: Tense::Past,
                evidentiality: Evidentiality::Reported,
                epistemic: EpistemicStatus::SourceSupportedClaim,
                source_reliability: SourceReliability::VerifiedReference,
                source_id: Some("wiki:doc42".to_owned()),
                bitemporal: BitemporalSpan {
                    valid_from: Some(TimePoint::Step(2)),
                    valid_until: None,
                    recorded_from: Some(TimePoint::Step(3)),
                    recorded_until: Some(TimePoint::Step(5)),
                    supersedes_fact_id: Some(10),
                    revision_kind: RevisionKind::Correction,
                },
            },
            FactRec {
                id: 12,
                predicate: "owner".to_owned(),
                subject: 2,
                args: vec![("holder".to_owned(), SemanticValue::Entity(1))],
                polarity: Polarity::Negative,
                modality: Modality::Hypothetical,
                tense: Tense::Future,
                evidentiality: Evidentiality::Inferred,
                epistemic: EpistemicStatus::AgentBelief,
                source_reliability: SourceReliability::UnverifiedReport,
                source_id: Some("agent:1".to_owned()),
                bitemporal: BitemporalSpan {
                    valid_from: Some(TimePoint::Step(5)),
                    valid_until: None,
                    recorded_from: Some(TimePoint::Step(5)),
                    recorded_until: None,
                    supersedes_fact_id: Some(11),
                    revision_kind: RevisionKind::Retraction,
                },
            },
        ],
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
            visibility: VisibilitySpec::Agents(vec![0, 1]),
            commits_world_state: true,
            added_fact_ids: vec![11],
            closed_fact_ids: vec![10],
            unchanged_entity_ids: vec![],
        }],
        observations: vec![ObservationRec {
            id: 30,
            step: 1,
            observer_entity_id: 1,
            target_event_id: Some(20),
            target_fact_id: Some(10),
            observed_at: TimePoint::Step(1),
            mode: ObservationMode::Direct,
        }],
        beliefs: vec![
            BeliefRec {
                id: 40,
                holder_entity_id: 1,
                about_holder_entity_id: None,
                about_belief_id: None,
                fact_id: 10,
                epistemic: EpistemicStatus::AgentBelief,
                source_reliability: SourceReliability::VerifiedReference,
                bitemporal: BitemporalSpan {
                    valid_from: Some(TimePoint::Step(0)),
                    valid_until: Some(TimePoint::Step(10)),
                    recorded_from: Some(TimePoint::Step(1)),
                    recorded_until: None,
                    supersedes_fact_id: None,
                    revision_kind: RevisionKind::Initial,
                },
            },
            // 2nd-order nested belief: Ahmet believes that Mehmet believes fact 10 (belief 40)
            BeliefRec {
                id: 41,
                holder_entity_id: 0,
                about_holder_entity_id: Some(1),
                about_belief_id: Some(40),
                fact_id: 10,
                epistemic: EpistemicStatus::AgentBelief,
                source_reliability: SourceReliability::UnverifiedReport,
                bitemporal: BitemporalSpan {
                    valid_from: Some(TimePoint::Step(1)),
                    valid_until: None,
                    recorded_from: Some(TimePoint::Step(2)),
                    recorded_until: None,
                    supersedes_fact_id: None,
                    revision_kind: RevisionKind::Initial,
                },
            },
        ],
        info_trace: vec![
            InfoStepRec {
                step: 1,
                event_id: Some(20),
                world_count_before: 24,
                world_count_after: 6,
                precision: CountPrecision::Exact,
                world_entropy_before_bits: Some(h24),
                world_entropy_after_bits: Some(h6),
                world_ig_bits: Some(ig0),
                target_variable: Some("owner[book]".to_owned()),
                target_entropy_before_bits: Some(1.0),
                target_entropy_after_bits: Some(1.0),
                target_ig_bits: Some(0.0),
                observation_cost: 1.0,
                role: InfoStepRole::Informative,
                unsat_core_steps: vec![],
                unresolved_vars: vec![VarEntropy {
                    variable: "owner[book]".to_owned(),
                    candidate_values: 2,
                    entropy_bits: 1.0,
                    precision: CountPrecision::Exact,
                }],
                optimal_next_queries: vec![CandidateQuery {
                    query_id: "q_ask_mehmet".to_owned(),
                    prompt_hint: "Ask who holds the book".to_owned(),
                    target_variable: Some("owner[book]".to_owned()),
                    world_eig_bits: world_eig,
                    target_eig_bits: Some(target_eig),
                    query_cost: 0.5,
                    eig_per_cost: epc,
                    precision: CountPrecision::Exact,
                }],
            },
            InfoStepRec {
                step: 2,
                event_id: None,
                world_count_before: 6,
                world_count_after: 2,
                precision: CountPrecision::LowerBound,
                world_entropy_before_bits: None,
                world_entropy_after_bits: None,
                world_ig_bits: None,
                target_variable: None,
                target_entropy_before_bits: None,
                target_entropy_after_bits: None,
                target_ig_bits: None,
                observation_cost: 2.0,
                role: InfoStepRole::Informative,
                unsat_core_steps: vec![],
                unresolved_vars: vec![],
                optimal_next_queries: vec![],
            },
            InfoStepRec {
                step: 3,
                event_id: None,
                world_count_before: 2,
                world_count_after: 0,
                precision: CountPrecision::Estimated,
                world_entropy_before_bits: Some(1.0),
                world_entropy_after_bits: None,
                world_ig_bits: None,
                target_variable: None,
                target_entropy_before_bits: None,
                target_entropy_after_bits: None,
                target_ig_bits: None,
                observation_cost: 1.0,
                role: InfoStepRole::Contradiction,
                unsat_core_steps: vec![1, 3],
                unresolved_vars: vec![],
                optimal_next_queries: vec![],
            },
        ],
        surfaces: vec![
            SurfaceRealization {
                surface_id: "s_tr".to_owned(),
                lang: Lang::Tr,
                text: tr_text.to_owned(),
                style_tags: vec!["sov".to_owned(), "past".to_owned()],
                spans: vec![
                    TextSpan {
                        byte_start: ahmet_start,
                        byte_end: ahmet_end,
                        target: SpanTarget::Entity(0),
                        mention_kind: MentionKind::Canonical,
                    },
                    TextSpan {
                        byte_start: kitap_start,
                        byte_end: kitap_end,
                        target: SpanTarget::Role {
                            event_id: 20,
                            role: "theme".to_owned(),
                        },
                        mention_kind: MentionKind::Inflected,
                    },
                ],
            },
            SurfaceRealization {
                surface_id: "s_en".to_owned(),
                lang: Lang::En,
                text: "Ahmet gave the red book to Mehmet in Istanbul.".to_owned(),
                style_tags: vec!["active".to_owned(), "past".to_owned()],
                spans: vec![TextSpan {
                    byte_start: 0,
                    byte_end: 5,
                    target: SpanTarget::SourceEvidence(11),
                    mention_kind: MentionKind::Verbatim,
                }],
            },
        ],
        queries: vec![
            EpisodeQuery {
                query_id: "q_bitemp".to_owned(),
                kind: QueryKind::BitemporalAsOf {
                    valid_at: TimePoint::Step(1),
                    recorded_at: TimePoint::Step(2),
                },
                question_en: "Who owned the book at t=1 as recorded at r=2?".to_owned(),
                question_tr: Some("r=2 kaydına göre t=1 anında kitabın sahibi kimdi?".to_owned()),
                expected_facts: vec![],
                expected_answer: Some("Ahmet".to_owned()),
                expected_best_query_id: None,
            },
            EpisodeQuery {
                query_id: "q_belief".to_owned(),
                kind: QueryKind::AgentBelief {
                    holder_entity_id: 1,
                    valid_at: TimePoint::Step(1),
                    recorded_at: TimePoint::Step(2),
                },
                question_en: "What did Mehmet believe at t=1?".to_owned(),
                question_tr: None,
                expected_facts: vec![],
                expected_answer: Some("Ahmet".to_owned()),
                expected_best_query_id: Some("q_ask_mehmet".to_owned()),
            },
        ],
        contrasts: vec![ContrastLink {
            target_episode_id: 18_000_000_000_000_000_099u64,
            kind: ContrastKind::RoleSwap,
            changed_axes: vec!["roles".to_owned()],
            preserves_meaning: false,
        }],
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("closed_state".to_owned()),
            ambiguity_tags: vec!["nested_belief".to_owned()],
            notes: vec!["non-binding analysis hint".to_owned()],
        },
        // Simulated external sibling producer extension slot (e.g. qedx)
        domain_ext: Some(JsonVal::Object(vec![
            ("ext_producer".to_owned(), JsonVal::Str("qedx".to_owned())),
            ("ode_order".to_owned(), JsonVal::Int(2)),
            ("exact".to_owned(), JsonVal::Bool(true)),
            ("scale".to_owned(), JsonVal::Float(0.25)),
            ("extra".to_owned(), JsonVal::Null),
            (
                "vars".to_owned(),
                JsonVal::Array(vec![JsonVal::Str("x".to_owned()), JsonVal::Str("t".to_owned())]),
            ),
        ])),
    }
}

#[test]
fn world_episode_jsonl_full_round_trip() {
    let ep = sample_rich_episode();
    let line = ep.to_jsonl_line();
    assert!(!line.contains('\n'), "JSONL line must not contain raw newlines");
    // Ensure large u64 IDs are serialized as quoted decimal strings
    assert!(line.contains("\"18446744073709551610\""));

    let decoded = WorldEpisode::from_jsonl_line(&line).expect("JSONL parse must succeed");
    assert_eq!(decoded, ep);
}

#[test]
fn bitemporal_world_update_correction_and_retraction() {
    let mut ep = sample_rich_episode();
    ep.facts = vec![
        // World update: Mayor A held office in [0, 2), Mayor B took office in [2, inf)
        FactRec {
            id: 1,
            predicate: "mayor".to_owned(),
            subject: 0,
            args: vec![("city".to_owned(), SemanticValue::Str("X".to_owned()))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: Some(TimePoint::Step(2)),
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
        FactRec {
            id: 2,
            predicate: "mayor".to_owned(),
            subject: 1,
            args: vec![("city".to_owned(), SemanticValue::Str("X".to_owned()))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Present,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            source_id: None,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(2)),
                valid_until: None,
                recorded_from: Some(TimePoint::Step(2)),
                recorded_until: None,
                supersedes_fact_id: Some(1),
                revision_kind: RevisionKind::WorldUpdate,
            },
        },
        // Correction: erroneous belief for valid [0, 10) recorded at [0, 4), replaced at 4
        FactRec {
            id: 3,
            predicate: "temp_c".to_owned(),
            subject: 2,
            args: vec![("val".to_owned(), SemanticValue::Int(20))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Reported,
            epistemic: EpistemicStatus::SourceSupportedClaim,
            source_reliability: SourceReliability::UnverifiedReport,
            source_id: Some("sensor:old".to_owned()),
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: Some(TimePoint::Step(10)),
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: Some(TimePoint::Step(4)),
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        },
        FactRec {
            id: 4,
            predicate: "temp_c".to_owned(),
            subject: 2,
            args: vec![("val".to_owned(), SemanticValue::Int(25))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SourceSupportedClaim,
            source_reliability: SourceReliability::VerifiedReference,
            source_id: Some("sensor:cal".to_owned()),
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: Some(TimePoint::Step(10)),
                recorded_from: Some(TimePoint::Step(4)),
                recorded_until: None,
                supersedes_fact_id: Some(3),
                revision_kind: RevisionKind::Correction,
            },
        },
        // Retraction: recorded at [1, 3), then retracted at 3
        FactRec {
            id: 5,
            predicate: "rumor".to_owned(),
            subject: 0,
            args: vec![],
            polarity: Polarity::Positive,
            modality: Modality::Possible,
            tense: Tense::Past,
            evidentiality: Evidentiality::Reported,
            epistemic: EpistemicStatus::AgentBelief,
            source_reliability: SourceReliability::UnverifiedReport,
            source_id: None,
            bitemporal: BitemporalSpan {
                valid_from: Some(TimePoint::Step(0)),
                valid_until: Some(TimePoint::Step(10)),
                recorded_from: Some(TimePoint::Step(1)),
                recorded_until: Some(TimePoint::Step(3)),
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Retraction,
            },
        },
    ];

    let mayor_at_1: Vec<u32> = ep
        .facts_as_of(&TimePoint::Step(1), &TimePoint::Step(5))
        .into_iter()
        .filter(|f| f.predicate == "mayor")
        .map(|f| f.id)
        .collect();
    assert_eq!(mayor_at_1, vec![1]);

    let mayor_at_3: Vec<u32> = ep
        .facts_as_of(&TimePoint::Step(3), &TimePoint::Step(5))
        .into_iter()
        .filter(|f| f.predicate == "mayor")
        .map(|f| f.id)
        .collect();
    assert_eq!(mayor_at_3, vec![2]);

    let temp_before_corr: Vec<u32> = ep
        .facts_as_of(&TimePoint::Step(2), &TimePoint::Step(2))
        .into_iter()
        .filter(|f| f.predicate == "temp_c")
        .map(|f| f.id)
        .collect();
    assert_eq!(temp_before_corr, vec![3]);

    let temp_after_corr: Vec<u32> = ep
        .facts_as_of(&TimePoint::Step(2), &TimePoint::Step(5))
        .into_iter()
        .filter(|f| f.predicate == "temp_c")
        .map(|f| f.id)
        .collect();
    assert_eq!(temp_after_corr, vec![4]);

    let rumor_before: Vec<u32> = ep
        .facts_as_of(&TimePoint::Step(2), &TimePoint::Step(2))
        .into_iter()
        .filter(|f| f.predicate == "rumor")
        .map(|f| f.id)
        .collect();
    assert_eq!(rumor_before, vec![5]);

    let rumor_after: Vec<u32> = ep
        .facts_as_of(&TimePoint::Step(2), &TimePoint::Step(3))
        .into_iter()
        .filter(|f| f.predicate == "rumor")
        .map(|f| f.id)
        .collect();
    assert!(rumor_after.is_empty());

    // Belief as-of check
    assert_eq!(
        ep.beliefs_as_of(1, &TimePoint::Step(1), &TimePoint::Step(1))
            .len(),
        1
    );
    assert!(
        ep.beliefs_as_of(1, &TimePoint::Step(1), &TimePoint::Step(0))
            .is_empty()
    );

    // BCE vs CE ISO date ordering check
    let bce = TimePoint::IsoDate("-0440".to_owned());
    let ce = TimePoint::IsoDate("1984-05-01".to_owned());
    assert_eq!(
        bce.cmp_same_kind(&ce),
        Some(core::cmp::Ordering::Less)
    );
}

#[test]
fn exact_information_gain_target_eig_and_cost() {
    let eps = 1e-12;
    let h24 = entropy_bits_from_uniform_count(24).unwrap();
    let h6 = entropy_bits_from_uniform_count(6).unwrap();
    let h2 = entropy_bits_from_uniform_count(2).unwrap();
    let h1 = entropy_bits_from_uniform_count(1).unwrap();

    assert!((h24 - 24.0f64.log2()).abs() < eps);
    assert!((h6 - 6.0f64.log2()).abs() < eps);
    assert!((h2 - 1.0).abs() < eps);
    assert!(h1.abs() < eps);
    assert_eq!(entropy_bits_from_uniform_count(0), None);

    assert!((info_gain_bits_from_counts(24, 6).unwrap() - 2.0).abs() < eps);
    assert!((info_gain_bits_from_counts(6, 2).unwrap() - 3.0f64.log2()).abs() < eps);
    assert!((info_gain_bits_from_counts(2, 1).unwrap() - 1.0).abs() < eps);
    // Redundant step
    assert!(info_gain_bits_from_counts(6, 6).unwrap().abs() < eps);
    // Contradiction
    assert_eq!(info_gain_bits_from_counts(2, 0), None);

    // Discrete entropy
    assert!((entropy_bits_from_counts(&[4, 4]).unwrap() - 1.0).abs() < eps);
    assert!(entropy_bits_from_counts(&[8, 0]).unwrap().abs() < eps);
    assert_eq!(entropy_bits_from_counts(&[]), None);

    // Query A splits 4 worlds 2/2 irrelevant to target variable -> world_eig=1.0, target_eig=0.0
    let world_eig_a = expected_info_gain_world(&[2, 2]);
    let target_eig_a = expected_info_gain_target(&[vec![1, 1], vec![1, 1]]);
    assert!((world_eig_a - 1.0).abs() < eps);
    assert!(target_eig_a.abs() < eps);

    // Query B splits 4 worlds 2/2 perfectly resolving target -> world_eig=1.0, target_eig=1.0
    let target_eig_b = expected_info_gain_target(&[vec![2, 0], vec![0, 2]]);
    assert!((target_eig_b - 1.0).abs() < eps);

    // Cost trade-off: cheaper query with 0.8 bits at cost 0.25 beats 1.0 bit at cost 2.0
    let cheap = compute_eig_per_cost(0.8, 0.25);
    let expensive = compute_eig_per_cost(1.0, 2.0);
    assert!(cheap > expensive);
    assert_eq!(compute_eig_per_cost(1.0, 0.0), 0.0);
}

#[test]
fn episode_view_mask_redaction() {
    let ep = sample_rich_episode();

    let surfaces_only = ep.masked_view(EpisodeViewMask::SURFACES_ONLY);
    assert_eq!(surfaces_only.surfaces.len(), 2);
    assert!(surfaces_only.surfaces.iter().all(|s| s.spans.is_empty()));
    assert!(surfaces_only.entities.is_empty());
    assert!(surfaces_only.facts.is_empty());
    assert!(surfaces_only.events.is_empty());
    assert!(surfaces_only.observations.is_empty());
    assert!(surfaces_only.beliefs.is_empty());
    assert!(surfaces_only.info_trace.is_empty());
    assert!(surfaces_only.queries.is_empty());
    assert!(surfaces_only.contrasts.is_empty());
    assert_eq!(surfaces_only.descriptive_hints, DescriptiveHints::default());

    let outcomes = ep.masked_view(EpisodeViewMask::SURFACES_AND_OUTCOMES);
    assert!(outcomes.facts.is_empty());
    assert!(outcomes.events.is_empty());
    assert_eq!(outcomes.queries.len(), 2);
    assert_eq!(outcomes.queries[0].expected_answer.as_deref(), Some("Ahmet"));

    let hide_events = ep.masked_view(EpisodeViewMask::SURFACES_AND_STATES_HIDE_EVENTS);
    assert!(!hide_events.entities.is_empty());
    assert!(!hide_events.facts.is_empty());
    assert!(hide_events.events.is_empty());

    // Original remains intact
    assert!(!ep.events.is_empty());
    assert!(!ep.surfaces[0].spans.is_empty());
}

#[test]
fn episode_split_no_leakage_and_compound_ood() {
    let ep1 = sample_rich_episode();
    let mut ep2 = ep1.clone();
    ep2.episode_id += 1;
    // Different compound tags, SAME episode_group_id
    ep2.compound_tags = vec!["en".to_owned(), "passive".to_owned()];

    let sig1 = ep1.compound_signature();
    let sig2 = ep2.compound_signature();
    assert_ne!(sig1, sig2);

    // Order/duplicate invariance of compound_signature
    let mut ep1_reordered = ep1.clone();
    ep1_reordered.compound_tags.reverse();
    assert_eq!(ep1.compound_signature(), ep1_reordered.compound_signature());

    // GroupRandom routes both variants identically across Train/Eval
    for split in [PackSplit::Train, PackSplit::Eval] {
        assert_eq!(
            allows_episode_split(split, ep1.episode_group_id, sig1, EpisodeSplitMode::GroupRandom),
            allows_episode_split(split, ep2.episode_group_id, sig2, EpisodeSplitMode::GroupRandom)
        );
    }

    // CompoundOod partitions deterministically and covers both Train and Eval across many signatures
    let (mut tr, mut ev) = (0usize, 0usize);
    for sig in 1u64..=1000 {
        let in_tr = allows_episode_split(PackSplit::Train, sig, sig, EpisodeSplitMode::CompoundOod);
        let in_ev = allows_episode_split(PackSplit::Eval, sig, sig, EpisodeSplitMode::CompoundOod);
        assert_eq!((in_tr as u8) + (in_ev as u8), 1);
        tr += in_tr as usize;
        ev += in_ev as usize;
    }
    assert!(tr > 800 && ev > 50);
}

#[test]
fn structural_fingerprints_lexical_invariant_and_structure_sensitive() {
    let ep = sample_rich_episode();
    let base_fp = ep.structural_fingerprints();

    // Reskin names, surface texts, aliases, external_refs, and shift entity/episode IDs
    let mut reskinned = ep.clone();
    reskinned.episode_id = 999_999;
    reskinned.episode_group_id = 888_888;
    for e in &mut reskinned.entities {
        e.id += 100;
        e.canonical = format!("Renamed_{}", e.id);
        e.aliases = vec![];
        e.external_ref = None;
    }
    for f in &mut reskinned.facts {
        f.id += 200;
        f.subject += 100;
        for (_, v) in &mut f.args {
            if let SemanticValue::Entity(id) = v {
                *id += 100;
            } else if let SemanticValue::Str(s) = v {
                *s = "totally different literal".to_owned();
            }
        }
        if let Some(sup) = &mut f.bitemporal.supersedes_fact_id {
            *sup += 200;
        }
    }
    for ev in &mut reskinned.events {
        ev.id += 300;
        for (_, v) in &mut ev.roles {
            if let SemanticValue::Entity(id) = v {
                *id += 100;
            }
        }
        for id in &mut ev.added_fact_ids {
            *id += 200;
        }
        for id in &mut ev.closed_fact_ids {
            *id += 200;
        }
        for id in &mut ev.unchanged_entity_ids {
            *id += 100;
        }
    }
    for o in &mut reskinned.observations {
        o.observer_entity_id += 100;
    }
    for b in &mut reskinned.beliefs {
        b.holder_entity_id += 100;
        if let Some(ah) = &mut b.about_holder_entity_id {
            *ah += 100;
        }
        b.fact_id += 200;
    }
    reskinned.surfaces[0].text = "Completely different surface text.".to_owned();
    assert_eq!(reskinned.structural_fingerprints(), base_fp);

    // Changing polarity changes event_graph, state_transition, epistemic_config & full hash
    let mut pol_flipped = ep.clone();
    pol_flipped.events[0].polarity = Polarity::Negative;
    let fp_pol = pol_flipped.structural_fingerprints();
    assert_ne!(fp_pol.event_graph_hash, base_fp.event_graph_hash);
    assert_ne!(fp_pol.epistemic_config_hash, base_fp.epistemic_config_hash);
    assert_ne!(fp_pol.full_structural_hash, base_fp.full_structural_hash);

    // Changing visibility changes event_graph_hash
    let mut vis_changed = ep.clone();
    vis_changed.events[0].visibility = VisibilitySpec::Hidden;
    assert_ne!(
        vis_changed.structural_fingerprints().event_graph_hash,
        base_fp.event_graph_hash
    );

    // Adding a second event changes event_graph_hash & causal_chain_hash
    let mut added_ev = ep;
    let mut ev2 = added_ev.events[0].clone();
    ev2.id = 21;
    ev2.step = 2;
    added_ev.events.push(ev2);
    let fp_ev = added_ev.structural_fingerprints();
    assert_ne!(fp_ev.event_graph_hash, base_fp.event_graph_hash);
    assert_ne!(fp_ev.causal_chain_hash, base_fp.causal_chain_hash);
    assert_ne!(fp_ev.full_structural_hash, base_fp.full_structural_hash);
}
