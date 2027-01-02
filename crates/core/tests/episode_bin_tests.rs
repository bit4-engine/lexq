use lexq_core::episode::{
    AnchorMode, BeliefRec, BitemporalSpan, CandidateQuery, ContrastKind, ContrastLink,
    CountPrecision, DescriptiveHints, EntityNode, EpistemicStatus, EpisodeQuery, EpisodeViewMask,
    EventRec, Evidentiality, FactRec, InfoStepRec, InfoStepRole, MentionKind, Modality,
    ObservationMode, ObservationRec, Polarity, QueryKind, RevisionKind, SemanticValue,
    SourceReliability, SpanTarget, SurfaceRealization, Tense, TextSpan, TimePoint, VarEntropy,
    VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION, WorldEpisode, compute_eig_per_cost,
    entropy_bits_from_uniform_count, info_gain_bits_from_counts,
};
use lexq_core::episode_bin::{
    LXEP_ENDIAN_BOM, LXEP_FORMAT_VERSION, LXEP_HEADER_LEN, LXEP_INDEX_ENTRY_LEN, LXEP_MAGIC,
    LxepError, LxepShard, LxepShardRef, decode_episode_bin, encode_episode_bin,
    try_encode_episode_bin, try_write_lxep_shard, write_lxep_file, write_lxep_shard,
};
use lexq_core::json::JsonVal;
use lexq_core::types::Lang;

fn sample_episode(ep_id: u64, group_id: u64, text: &str) -> WorldEpisode {
    let h24 = entropy_bits_from_uniform_count(24).unwrap();
    let h6 = entropy_bits_from_uniform_count(6).unwrap();
    let ig = info_gain_bits_from_counts(24, 6).unwrap();
    let span_end = text.chars().next().map_or(0, char::len_utf8);
    WorldEpisode {
        schema_version: WORLD_EPISODE_SCHEMA_VERSION,
        episode_id: ep_id,
        episode_group_id: group_id,
        producer: "lexq".to_owned(),
        domain_id: "lexq.test.lxep".to_owned(),
        compound_tags: vec!["tr".to_owned(), "transfer".to_owned(), "bitemporal".to_owned()],
        entities: vec![
            EntityNode {
                id: 0,
                kind: "person".to_owned(),
                anchor: AnchorMode::Anchored,
                canonical: "Ahmet".to_owned(),
                aliases: vec!["A.".to_owned()],
                external_ref: Some("p:0".to_owned()),
            },
            EntityNode {
                id: 1,
                kind: "object".to_owned(),
                anchor: AnchorMode::Anonymous,
                canonical: "kırmızı kitap".to_owned(),
                aliases: vec![],
                external_ref: None,
            },
        ],
        facts: vec![FactRec {
            id: 10,
            predicate: "owner".to_owned(),
            subject: 1,
            args: vec![
                ("holder".to_owned(), SemanticValue::Entity(0)),
                (
                    "ratio".to_owned(),
                    SemanticValue::Rational {
                        num: -9_999_999_999_999_999_999i128,
                        den: 1_000_000_000_000u128,
                        unit: Some("kg".to_owned()),
                    },
                ),
                ("note".to_owned(), SemanticValue::Str("İstanbul".to_owned())),
                ("flag".to_owned(), SemanticValue::Bool(false)),
                ("n".to_owned(), SemanticValue::Int(-7)),
                (
                    "when".to_owned(),
                    SemanticValue::Time(TimePoint::IsoDate("-0440-05-12".to_owned())),
                ),
                ("unk".to_owned(), SemanticValue::Unknown),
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
                valid_until: Some(TimePoint::Step(5)),
                recorded_from: Some(TimePoint::Step(0)),
                recorded_until: None,
                supersedes_fact_id: None,
                revision_kind: RevisionKind::Initial,
            },
        }],
        events: vec![EventRec {
            id: 20,
            step: 1,
            relation: "transfer".to_owned(),
            roles: vec![("agent".to_owned(), SemanticValue::Entity(0))],
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            tense: Tense::Past,
            evidentiality: Evidentiality::Direct,
            epistemic: EpistemicStatus::SyntheticWorldTruth,
            source_reliability: SourceReliability::SyntheticOracle,
            visibility: VisibilitySpec::Agents(vec![0]),
            commits_world_state: true,
            added_fact_ids: vec![10],
            closed_fact_ids: vec![],
            unchanged_entity_ids: vec![],
        }],
        observations: vec![ObservationRec {
            id: 30,
            step: 1,
            observer_entity_id: 0,
            target_event_id: Some(20),
            target_fact_id: Some(10),
            observed_at: TimePoint::Step(1),
            mode: ObservationMode::Direct,
        }],
        beliefs: vec![BeliefRec {
            id: 40,
            holder_entity_id: 0,
            about_holder_entity_id: Some(0),
            about_belief_id: None,
            fact_id: 10,
            epistemic: EpistemicStatus::AgentBelief,
            source_reliability: SourceReliability::VerifiedReference,
            bitemporal: BitemporalSpan::unbounded(RevisionKind::Correction),
        }],
        info_trace: vec![InfoStepRec {
            step: 1,
            event_id: Some(20),
            world_count_before: 24,
            world_count_after: 6,
            precision: CountPrecision::Exact,
            world_entropy_before_bits: Some(h24),
            world_entropy_after_bits: Some(h6),
            world_ig_bits: Some(ig),
            target_variable: Some("owner[1]".to_owned()),
            target_entropy_before_bits: Some(1.0),
            target_entropy_after_bits: Some(0.0),
            target_ig_bits: Some(1.0),
            observation_cost: 1.0,
            role: InfoStepRole::Informative,
            unsat_core_steps: vec![],
            unresolved_vars: vec![VarEntropy {
                variable: "x".to_owned(),
                candidate_values: 2,
                entropy_bits: 1.0,
                precision: CountPrecision::LowerBound,
            }],
            optimal_next_queries: vec![CandidateQuery {
                query_id: "q1".to_owned(),
                prompt_hint: "ask".to_owned(),
                target_variable: Some("owner[1]".to_owned()),
                world_eig_bits: 1.0,
                target_eig_bits: Some(1.0),
                query_cost: 0.5,
                eig_per_cost: compute_eig_per_cost(1.0, 0.5),
                precision: CountPrecision::Estimated,
            }],
        }],
        surfaces: vec![SurfaceRealization {
            surface_id: "s_tr".to_owned(),
            lang: Lang::Tr,
            text: text.to_owned(),
            style_tags: vec!["sov".to_owned()],
            spans: vec![TextSpan {
                byte_start: 0,
                byte_end: span_end,
                target: SpanTarget::Entity(0),
                mention_kind: MentionKind::Canonical,
            }],
        }],
        queries: vec![EpisodeQuery {
            query_id: "q_bt".to_owned(),
            kind: QueryKind::BitemporalAsOf {
                valid_at: TimePoint::Step(2),
                recorded_at: TimePoint::Step(3),
            },
            question_en: "Who owns it?".to_owned(),
            question_tr: Some("Kim sahip?".to_owned()),
            expected_facts: vec![],
            expected_answer: Some("Ahmet".to_owned()),
            expected_best_query_id: Some("q1".to_owned()),
        }],
        contrasts: vec![ContrastLink {
            target_episode_id: ep_id.wrapping_add(1),
            kind: ContrastKind::PolarityFlip,
            changed_axes: vec!["polarity".to_owned()],
            preserves_meaning: false,
        }],
        descriptive_hints: DescriptiveHints {
            structure_hint: Some("closed_state".to_owned()),
            ambiguity_tags: vec!["nested".to_owned()],
            notes: vec!["note".to_owned()],
        },
        domain_ext: Some(JsonVal::Object(vec![
            ("producer".to_owned(), JsonVal::Str("qedx".to_owned())),
            ("k".to_owned(), JsonVal::Int(42)),
            ("f".to_owned(), JsonVal::Float(0.125)),
            ("b".to_owned(), JsonVal::Bool(true)),
            ("n".to_owned(), JsonVal::Null),
            ("a".to_owned(), JsonVal::Array(vec![JsonVal::Int(1)])),
        ])),
    }
}

#[test]
fn lxep_binary_matches_jsonl_and_original() {
    let ep = sample_episode(
        18_000_000_000_000_000_001u64,
        18_446_744_073_709_551_610u64,
        "İstanbul'da Ahmet kırmızı kitabı aldı.",
    );
    let jsonl = ep.to_jsonl_line();
    let from_jsonl = WorldEpisode::from_jsonl_line(&jsonl).unwrap();

    let bin = encode_episode_bin(&ep);
    let from_bin = decode_episode_bin(&bin).unwrap();
    assert_eq!(from_bin, ep);
    assert_eq!(from_bin, from_jsonl);
}

#[test]
fn lxep_multi_episode_shard_index_and_mask() {
    let eps = vec![
        sample_episode(101, 500, "Ahmet kitabı aldı."),
        sample_episode(102, 500, "Şahin gökyüzünde uçtu."),
        sample_episode(103, 501, "Özgürlük anıtı."),
    ];
    let shard_bytes = write_lxep_shard(&eps);
    let shard = LxepShard::from_bytes(shard_bytes).unwrap();
    let h = shard.header();
    assert_eq!(h.magic, LXEP_MAGIC);
    assert_eq!(h.format_version, LXEP_FORMAT_VERSION);
    assert_eq!(h.endian_bom, LXEP_ENDIAN_BOM);
    assert_eq!(h.episode_count, 3);
    assert_eq!(h.index_offset, LXEP_HEADER_LEN as u64);
    assert_eq!(
        h.payload_offset,
        (LXEP_HEADER_LEN + 3 * LXEP_INDEX_ENTRY_LEN) as u64
    );
    assert_eq!(shard.len(), 3);
    assert!(!shard.is_empty());

    for (i, orig) in eps.iter().enumerate() {
        let entry = shard.index_entry(i).unwrap();
        assert_eq!(entry.episode_id, orig.episode_id);
        assert_eq!(entry.episode_group_id, orig.episode_group_id);
        assert_eq!(entry.compound_sig, orig.compound_signature());
        assert_eq!(entry.surface_count, orig.surfaces.len() as u16);
        assert_eq!(entry.entity_count, orig.entities.len() as u16);
        assert_eq!(&shard.get(i).unwrap(), orig);
        let masked = shard.get_masked(i, EpisodeViewMask::SURFACES_ONLY).unwrap();
        assert!(masked.facts.is_empty());
        assert!(masked.events.is_empty());
        assert!(masked.surfaces[0].spans.is_empty());
    }
    assert!(shard.index_entry(3).is_none());
    assert!(shard.raw_record(3).is_none());
}

#[test]
fn lxep_corruption_matrix_zero_panics() {
    let ep = sample_episode(1, 2, "İstanbul");
    let shard = write_lxep_shard(std::slice::from_ref(&ep));

    // Truncated buffer
    assert_eq!(
        LxepShardRef::from_slice(&shard[..10]).unwrap_err(),
        LxepError::TooSmall
    );

    // Bad magic
    let mut bad_magic = shard.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        LxepShardRef::from_slice(&bad_magic).unwrap_err(),
        LxepError::BadMagic
    );

    // Wrong endian BOM
    let mut bad_bom = shard.clone();
    bad_bom[12..16].copy_from_slice(&0x0403_0201u32.to_le_bytes());
    assert_eq!(
        LxepShardRef::from_slice(&bad_bom).unwrap_err(),
        LxepError::UnsupportedEndianness
    );

    // Flipped payload byte -> checksum mismatch
    let mut bad_ck = shard.clone();
    let last = bad_ck.len() - 1;
    bad_ck[last] ^= 0xFF;
    assert_eq!(
        LxepShardRef::from_slice(&bad_ck).unwrap_err(),
        LxepError::ChecksumMismatch
    );

    // Out-of-bounds record_len (with recomputed checksum so bounds check fires)
    let mut bad_len = shard.clone();
    let len_off = LXEP_HEADER_LEN + 32;
    bad_len[len_off..len_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let new_ck = xxhash_rust::xxh3::xxh3_64(&bad_len[LXEP_HEADER_LEN..]);
    bad_len[48..56].copy_from_slice(&new_ck.to_le_bytes());
    assert_eq!(
        LxepShardRef::from_slice(&bad_len).unwrap_err(),
        LxepError::OutOfBounds
    );

    // Trailing bytes on single record decode
    let mut rec = encode_episode_bin(&ep);
    rec.push(0xAB);
    assert_eq!(decode_episode_bin(&rec).unwrap_err(), LxepError::TrailingBytes);

    // Invalid UTF-8 in producer string
    let mut bad_utf8 = encode_episode_bin(&ep);
    // schema_version (2) + episode_id (8) + episode_group_id (8) + str_len (4) = 22
    bad_utf8[22] = 0xFF;
    assert_eq!(
        decode_episode_bin(&bad_utf8).unwrap_err(),
        LxepError::InvalidUtf8
    );
}

#[test]
fn lxep_rejects_non_finite_floats_and_zero_denominator_and_try_apis_roundtrip() {
    let base = sample_episode(77, 88, "Ankara");

    // 1. try_encode_episode_bin / try_write_lxep_shard / write_lxep_file roundtrip
    let rec = try_encode_episode_bin(&base).unwrap();
    assert_eq!(decode_episode_bin(&rec).unwrap(), base);
    let shard_bytes = try_write_lxep_shard(std::slice::from_ref(&base)).unwrap();
    assert_eq!(LxepShard::from_bytes(shard_bytes).unwrap().get(0).unwrap(), base);

    let tmp_path = std::env::temp_dir().join(format!(
        "lexq_test_write_lxep_file_{}.lxep",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_path);
    write_lxep_file(&tmp_path, std::slice::from_ref(&base)).unwrap();
    let opened = LxepShard::open(&tmp_path).unwrap();
    assert_eq!(opened.get(0).unwrap(), base);
    let _ = std::fs::remove_file(&tmp_path);

    // 2. Reject NaN, +Inf, -Inf in info_trace and JsonVal::Float (matching .jsonl parity)
    for bad_f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_cost = base.clone();
        bad_cost.info_trace[0].observation_cost = bad_f;
        let rec_cost = try_encode_episode_bin(&bad_cost).unwrap();
        assert_eq!(
            decode_episode_bin(&rec_cost).unwrap_err(),
            LxepError::NonFiniteFloat
        );

        let mut bad_json = base.clone();
        bad_json.domain_ext = Some(JsonVal::Float(bad_f));
        let rec_json = try_encode_episode_bin(&bad_json).unwrap();
        assert_eq!(
            decode_episode_bin(&rec_json).unwrap_err(),
            LxepError::NonFiniteFloat
        );
    }

    // 3. Reject Rational { den: 0 }
    let mut bad_rat = base.clone();
    bad_rat.facts[0].args[1] = (
        "ratio".to_owned(),
        SemanticValue::Rational {
            num: 5,
            den: 0,
            unit: Some("kg".to_owned()),
        },
    );
    let rec_rat = try_encode_episode_bin(&bad_rat).unwrap();
    assert_eq!(
        decode_episode_bin(&rec_rat).unwrap_err(),
        LxepError::ZeroDenominator
    );
}
