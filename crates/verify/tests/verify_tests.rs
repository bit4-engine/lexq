use std::collections::BTreeMap;

use lexq_core::count_words_bytes;
use lexq_verify::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, LexqErrorKind, NliLabel, TutorRewardConfig,
    VerifierSpec, VerifyScratch, coach::MAX_COACH_WORDS, compute_drill_step_reward,
    compute_episode_reward, compute_grpo_reward, compute_grpo_reward_for_spec, diagnose_and_coach,
    extract_rlvr_answer, per_drill_fail_penalty, per_drill_pass_bonus, score_lexq_steps,
    tutor_fix_reward_for_round, verify_response, verify_with_steps,
};

#[test]
fn test_negation_safe_rlvr_extraction() {
    assert_eq!(extract_rlvr_answer("not Paris, it is Lyon", false).unwrap(), "Lyon");
    assert_eq!(
        extract_rlvr_answer("Therefore, it is Lyon, not Paris.", false).unwrap(),
        "Lyon"
    );
    assert_eq!(
        extract_rlvr_answer("not Paris; rather, Lyon", false).unwrap(),
        "Lyon"
    );
    assert_eq!(
        extract_rlvr_answer("Step 1: check clues\nFinal answer: Lyon", false).unwrap(),
        "Lyon"
    );
    assert_eq!(
        extract_rlvr_answer("Therefore, the answer is not Paris.", false),
        Err(LexqErrorKind::ExactMismatch)
    );
    assert_eq!(
        extract_rlvr_answer("Paris or Lyon", false),
        Err(LexqErrorKind::ExactMismatch)
    );
    assert_eq!(
        extract_rlvr_answer("Therefore, the relation is Entails.", false).unwrap(),
        "Entails"
    );
    assert_eq!(
        extract_rlvr_answer("Therefore, Germany has the greater area.", false).unwrap(),
        "Germany"
    );
    assert_eq!(
        extract_rlvr_answer("Based on the passage, Marie Curie's birthplace is Warsaw.", false)
            .unwrap(),
        "Warsaw"
    );
    assert_eq!(
        extract_rlvr_answer(
            "Based on verified records, Germany has area=357588 km^2, population=84000000.",
            true
        )
        .unwrap(),
        "area=357588 km^2, population=84000000"
    );
    assert_eq!(
        extract_rlvr_answer(
            "Therefore, technician assembled compass (Action=assemble, Agent=technician, Patient=compass).",
            true
        )
        .unwrap(),
        "Action=assemble, Agent=technician, Patient=compass"
    );
    assert_eq!(
        extract_rlvr_answer("Therefore, the relation is not Entails.", false),
        Err(LexqErrorKind::ExactMismatch)
    );
    assert_eq!(
        extract_rlvr_answer("Therefore, the answer is definitely not Paris.", false),
        Err(LexqErrorKind::ExactMismatch)
    );
}

#[test]
fn test_forbidden_tags_and_non_en() {
    let spec = VerifierSpec::ExactLabel {
        expected: "Lyon".to_owned(),
        allowed_labels: vec!["Paris".to_owned(), "Lyon".to_owned()],
        case_sensitive: false,
    };

    let r1 = verify_response("<think>thinking</think>\nFinal answer: Lyon", &spec);
    assert!(!r1.format_ok);
    assert_eq!(r1.error_kind, LexqErrorKind::ForbiddenTag);
    assert_eq!(compute_grpo_reward(&r1, &["a", "b"], &[], 1.0), 0.0);

    let r2 = verify_response("Final answer: \\boxed{Lyon}", &spec);
    assert!(!r2.format_ok);
    assert_eq!(r2.error_kind, LexqErrorKind::ForbiddenTag);

    let r3 = verify_response("Final answer: Lyon 😀", &spec);
    assert!(!r3.format_ok);
    assert_eq!(r3.error_kind, LexqErrorKind::NonEnglishText);
}

#[test]
fn test_nli_with_span_anti_hack_and_leak() {
    // Short passage (< 160 chars) bypasses max_passage_ratio and enforces <= 1 sentence
    let short_passage = "Marie Curie won the Nobel Prize in Physics in 1903. She later won in Chemistry.";
    let spec_short = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: short_passage.to_owned(),
        gold_spans: vec!["Marie Curie won the Nobel Prize in Physics in 1903.".to_owned()],
        max_span_chars: 220,
        max_passage_ratio: 0.45,
        forbidden_leak_terms: vec![],
    };
    let ok_short = verify_response(
        "Verdict: Supported\nSpan: \"Marie Curie won the Nobel Prize in Physics in 1903.\"",
        &spec_short,
    );
    assert!(ok_short.outcome_ok);

    let two_sents = verify_response(
        "Verdict: Supported\nSpan: \"Marie Curie won the Nobel Prize in Physics in 1903. She later won in Chemistry.\"",
        &spec_short,
    );
    assert!(!two_sents.outcome_ok);
    assert_eq!(two_sents.error_kind, LexqErrorKind::SpanTooLong);

    // Long passage (>= 160 chars) enforces <= 0.45 ratio
    let long_passage = "Ada Lovelace was an English mathematician and writer, chiefly known for her work on Charles Babbage's proposed mechanical general-purpose computer, the Analytical Engine. She wrote the first published algorithm intended to be carried out by such a machine.";
    let spec_long = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: long_passage.to_owned(),
        gold_spans: vec!["Ada Lovelace was an English mathematician and writer".to_owned()],
        max_span_chars: 220,
        max_passage_ratio: 0.45,
        forbidden_leak_terms: vec![],
    };
    let copy_all = verify_response(&format!("Verdict: Supported\nSpan: \"{long_passage}\""), &spec_long);
    assert_eq!(copy_all.error_kind, LexqErrorKind::SpanTooLong);

    // Token overlap >= 0.80 passes; fabricated span fails
    let overlap_ok = verify_response(
        "Verdict: Supported\nSpan: \"Ada Lovelace was an English mathematician and writer,\"",
        &spec_long,
    );
    assert!(overlap_ok.outcome_ok);

    let bad_span = verify_response(
        "Verdict: Supported\nSpan: \"Ada Lovelace invented the steam engine in Paris.\"",
        &spec_long,
    );
    assert_eq!(bad_span.error_kind, LexqErrorKind::SpanNotGrounded);

    // NotMentioned full-response leak scan
    let spec_nm = VerifierSpec::NliWithSpan {
        label: NliLabel::NotMentioned,
        passage: long_passage.to_owned(),
        gold_spans: vec![],
        max_span_chars: 220,
        max_passage_ratio: 0.45,
        forbidden_leak_terms: vec!["1815".to_owned(), "London".to_owned()],
    };
    let leak = verify_response(
        "Check: Born in London.\nVerdict: Not Mentioned\nSpan: NONE",
        &spec_nm,
    );
    assert_eq!(leak.error_kind, LexqErrorKind::ParametricLeak);

    let nm_with_span = verify_response(
        "Verdict: Not Mentioned\nSpan: \"Ada Lovelace was an English mathematician\"",
        &spec_nm,
    );
    assert_eq!(nm_with_span.error_kind, LexqErrorKind::ParametricLeak);

    let nm_ok = verify_response("Verdict: Not Mentioned\nSpan: NONE", &spec_nm);
    assert!(nm_ok.outcome_ok);
}

#[test]
fn test_strict_json_and_constraint_bundle_adversarial() {
    let mut exact = BTreeMap::new();
    exact.insert("active".to_owned(), JsonExpectedVal::Bool(true));
    let json_spec = VerifierSpec::StrictJsonSchema {
        required_keys: vec![
            JsonFieldSpec {
                name: "active".to_owned(),
                ty: JsonFieldType::Bool,
                min: None,
                max: None,
                enum_vals: None,
            },
            JsonFieldSpec {
                name: "count".to_owned(),
                ty: JsonFieldType::Int,
                min: Some(1),
                max: Some(5),
                enum_vals: None,
            },
        ],
        allow_extra_keys: false,
        exact_values: Some(exact),
        require_sorted_keys: false,
    };

    assert!(verify_response("{\"active\":true,\"count\":3}", &json_spec).outcome_ok);
    assert_eq!(
        verify_response("```json\n{\"active\":true,\"count\":3}\n```", &json_spec).error_kind,
        LexqErrorKind::FormatViolation
    );
    assert_eq!(
        verify_response("{\"active\":true,\"count\":9}", &json_spec).error_kind,
        LexqErrorKind::SchemaViolation
    );

    let list_spec = VerifierSpec::ConstraintBundle {
        min_words: Some(2),
        max_words: Some(4),
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: Some(3),
        must_include: vec!["oak".to_owned()],
        must_exclude: vec!["error".to_owned()],
        require_acrostic: Some("ABC".to_owned()),
        require_sorted: true,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };

    assert!(verify_response("1. Amber oak leaf\n2. Bright sky\n3. Calm sea", &list_spec).outcome_ok);
    // Missing "1. " prefix fails
    assert_eq!(
        verify_response("Amber oak leaf\n2. Bright sky\n3. Calm sea", &list_spec).error_kind,
        LexqErrorKind::ConstraintViolation
    );
}

#[test]
fn test_prm_guards_and_grpo_reward() {
    let spec = VerifierSpec::OrderedList {
        expected: vec!["A".to_owned(), "B".to_owned(), "C".to_owned()],
        allow_alias_per_slot: vec![vec![], vec![], vec![]],
        require_strict_order: true,
    };

    // < 2 steps gets prm = 0.0
    let p1 = score_lexq_steps(&["State: order A < B < C"], Some(&spec));
    assert_eq!(p1.overall_score, 0.0);
    let v_ok = verify_response("Final answer: A, B, C", &spec);
    assert_eq!(
        compute_grpo_reward(&v_ok, &["State: order A < B < C"], &p1.steps, p1.overall_score),
        0.70
    );

    // NoProgress duplicate steps gets prm = 0.0
    let p_noprog = score_lexq_steps(
        &["State: A < B.", "State: A < B."],
        Some(&spec),
    );
    assert_eq!(p_noprog.overall_score, 0.0);
    assert_eq!(p_noprog.steps[0].error_kind, LexqErrorKind::NoProgress);
    assert_eq!(
        compute_grpo_reward(&v_ok, &["State: A < B.", "State: A < B."], &p_noprog.steps, p_noprog.overall_score),
        0.70
    );

    // Valid multi-step progress gets full 1.0 reward when outcome is ok
    let good_steps = [
        "Constraint: A precedes B -> Order: A < B.",
        "Constraint: B precedes C -> Order: A < B < C.",
        "State: unique order A -> B -> C confirmed.",
    ];
    let p_good = score_lexq_steps(&good_steps, Some(&spec));
    assert!((p_good.overall_score - 1.0).abs() < 1e-9);
    assert!((compute_grpo_reward(&v_ok, &good_steps, &p_good.steps, p_good.overall_score) - 1.0).abs() < 1e-9);

    // Wrong outcome capped at 0.02
    let v_bad = verify_response("Final answer: C, B, A", &spec);
    let r_bad = compute_grpo_reward(&v_bad, &good_steps, &p_good.steps, p_good.overall_score);
    assert!(r_bad <= 0.02 + 1e-9);
}

#[test]
fn test_spec_json_roundtrip_all_variants() {
    let mut kv = BTreeMap::new();
    kv.insert("Alice".to_owned(), "compass".to_owned());

    let specs = vec![
        VerifierSpec::ExactLabel {
            expected: "Contradiction".to_owned(),
            allowed_labels: vec!["Contradiction".to_owned(), "Cannot be determined".to_owned()],
            case_sensitive: false,
        },
        VerifierSpec::ExactIntOrYear {
            expected: -44,
            allow_year_suffix: true,
            min_val: Some(-5000),
            max_val: Some(2100),
        },
        VerifierSpec::ExactEntityAlias {
            canonical: "Marie Curie".to_owned(),
            aliases: vec!["Madame Curie".to_owned()],
            case_sensitive: false,
        },
        VerifierSpec::OrderedList {
            expected: vec!["A".to_owned(), "B".to_owned()],
            allow_alias_per_slot: vec![vec![], vec![]],
            require_strict_order: true,
        },
        VerifierSpec::KeyValueMap {
            expected: kv,
            aliases: BTreeMap::new(),
            require_all_keys: true,
        },
        VerifierSpec::ExactQty {
            expected_num: 1000,
            expected_den: 1,
            unit: "m".to_owned(),
            rel_tol_num: 1,
            rel_tol_den: 1000,
            abs_tol_num: 0,
            abs_tol_den: 1,
            allow_equivalent_units: true,
        },
        VerifierSpec::ConflictPairCheck {
            claim_a: "1920".to_owned(),
            claim_b: "1925".to_owned(),
            conflict_attr: "year".to_owned(),
            doc_a: "Opened in 1920.".to_owned(),
            doc_b: "Opened in 1925.".to_owned(),
            allow_aliases_a: vec![],
            allow_aliases_b: vec![],
        },
    ];

    for s in specs {
        let j = s.to_json_string();
        let parsed = VerifierSpec::from_json_bytes(j.as_bytes()).unwrap();
        assert_eq!(s, parsed);
    }

    // Verify ExactQty rational cross-unit match ("1 km" == 1000 m)
    let qty_spec = VerifierSpec::ExactQty {
        expected_num: 1000,
        expected_den: 1,
        unit: "m".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 0,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    assert!(verify_response("Final answer: 1 km", &qty_spec).outcome_ok);
    assert_eq!(
        verify_response("Final answer: 1 kg", &qty_spec).error_kind,
        LexqErrorKind::UnitMismatch
    );
}

#[test]
fn test_deep_prm_semantic_soundness() {
    // 1. OrderedList: inverted intermediate order triggers StateViolation + prefix credit
    let ord_spec = VerifierSpec::OrderedList {
        expected: vec!["A".to_owned(), "B".to_owned(), "C".to_owned()],
        allow_alias_per_slot: vec![vec![], vec![], vec![]],
        require_strict_order: true,
    };
    let bad_ord_steps = [
        "Constraint: A precedes B -> Order: A < B.",
        "Constraint: B precedes C -> Order: A < B < C.",
        "Constraint: C precedes A -> Order: C < A < B.",
    ];
    let p_ord = score_lexq_steps(&bad_ord_steps, Some(&ord_spec));
    assert_eq!(p_ord.steps.len(), 2);
    assert_eq!(p_ord.first_error_step, Some(1));
    assert_eq!(p_ord.steps[0].error_kind, LexqErrorKind::None);
    assert!((p_ord.steps[0].soundness - 1.0).abs() < 1e-9);
    assert_eq!(p_ord.steps[1].error_kind, LexqErrorKind::StateViolation);
    assert!((p_ord.steps[1].soundness - 0.0).abs() < 1e-9);
    assert!((p_ord.overall_score - 0.5).abs() < 1e-9);

    // 2. KeyValueMap: bogus Assign, unknown key, and final state mismatch
    let mut kv = BTreeMap::new();
    kv.insert("Alice".to_owned(), "Mon|Lead".to_owned());
    kv.insert("Bob".to_owned(), "Tue|Audit".to_owned());
    let kv_spec = VerifierSpec::KeyValueMap {
        expected: kv,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };
    let kv_steps = [
        "Assign: Alice -> Mon (Lead).",
        "Assign: Bob -> Tue (Audit).",
        "Assign: Bob -> Wed (Lead).",                 // wrong assignment
        "Turn 3: Bob hands item; Fake=bad.",          // hallucinated key
        "State: final Alice=Tue|Audit, Bob=Tue|Audit.", // mismatch in final state
    ];
    let p_kv = score_lexq_steps(&kv_steps, Some(&kv_spec));
    assert_eq!(p_kv.steps.len(), 4);
    assert_eq!(p_kv.first_error_step, Some(1));
    assert_eq!(p_kv.steps[0].error_kind, LexqErrorKind::None);
    assert_eq!(p_kv.steps[1].error_kind, LexqErrorKind::StateViolation);
    assert_eq!(p_kv.steps[2].error_kind, LexqErrorKind::StateViolation);
    assert_eq!(p_kv.steps[3].error_kind, LexqErrorKind::StateViolation);

    // 3. ExactIntOrYear: arithmetic check on Date delta
    let int_spec = VerifierSpec::ExactIntOrYear {
        expected: 100,
        allow_year_suffix: false,
        min_val: None,
        max_val: None,
    };
    let int_steps = [
        "Start: anchor years 1800 and 1900.",
        "Date delta: (1900 - 1800) = 100.",
        "Date delta: (1900 - 1800) = 50.",
    ];
    let p_int = score_lexq_steps(&int_steps, Some(&int_spec));
    assert_eq!(p_int.steps.len(), 2);
    assert_eq!(p_int.steps[0].error_kind, LexqErrorKind::None);
    assert_eq!(p_int.steps[1].error_kind, LexqErrorKind::StateViolation);

    // 4. ExactQty: Unit: step dimension check
    let qty_spec = VerifierSpec::ExactQty {
        expected_num: 5000,
        expected_den: 1,
        unit: "m".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 0,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    let qty_steps = ["Start: convert distance to meters.", "Unit: 5 km", "Unit: 5 kg"];
    let p_qty = score_lexq_steps(&qty_steps, Some(&qty_spec));
    assert_eq!(p_qty.steps.len(), 2);
    assert_eq!(p_qty.steps[0].error_kind, LexqErrorKind::None);
    assert_eq!(p_qty.steps[1].error_kind, LexqErrorKind::UnitMismatch);

    // 5. AbstentionCheck: intermediate step parametric leak
    let abs_spec = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec!["not mentioned".to_owned()],
        passage: "The Eiffel Tower is in Paris.".to_owned(),
        forbidden_leak_terms: vec!["1889".to_owned()],
    };
    let abs_steps = [
        "Check: read passage carefully.",
        "Check: passage discusses Eiffel Tower.",
        "Recall: completed in 1889.",
    ];
    let p_abs = score_lexq_steps(&abs_steps, Some(&abs_spec));
    assert_eq!(p_abs.steps.len(), 2);
    assert_eq!(p_abs.steps[0].error_kind, LexqErrorKind::None);
    assert_eq!(p_abs.steps[1].error_kind, LexqErrorKind::ParametricLeak);
}

#[test]
fn test_diagnose_and_coach_all_specs_zero_leak_and_reward_bounds() {
    let mut kv_expected = BTreeMap::new();
    kv_expected.insert("capital".to_owned(), "Ottawa".to_owned());

    let mut json_exact = BTreeMap::new();
    json_exact.insert("city".to_owned(), JsonExpectedVal::Str("Vienna".to_owned()));

    type CoachCase<'a> = (&'a str, Option<Vec<&'a str>>, VerifierSpec, Vec<&'a str>);
    let cases: Vec<CoachCase<'_>> = vec![
        (
            "maybe neutral",
            None,
            VerifierSpec::ExactLabel {
                expected: "entailed".to_owned(),
                allowed_labels: vec!["entailed".to_owned(), "contradicted".to_owned()],
                case_sensitive: false,
            },
            vec!["entailed"],
        ),
        (
            "1999",
            None,
            VerifierSpec::ExactIntOrYear {
                expected: 1969,
                allow_year_suffix: true,
                min_val: Some(1900),
                max_val: Some(2000),
            },
            vec!["1969"],
        ),
        (
            "New York City",
            None,
            VerifierSpec::ExactEntityAlias {
                canonical: "Reykjavik".to_owned(),
                aliases: vec!["Reykjavík".to_owned()],
                case_sensitive: false,
            },
            vec!["reykjavik"],
        ),
        (
            "Beta, Alpha",
            None,
            VerifierSpec::OrderedList {
                expected: vec!["Alpha".to_owned(), "Beta".to_owned()],
                allow_alias_per_slot: vec![],
                require_strict_order: true,
            },
            vec!["alpha, beta"],
        ),
        (
            "capital: Toronto",
            None,
            VerifierSpec::KeyValueMap {
                expected: kv_expected,
                aliases: BTreeMap::new(),
                require_all_keys: true,
            },
            vec!["ottawa"],
        ),
        (
            "Supported | Span: The Nile flows south.",
            None,
            VerifierSpec::NliWithSpan {
                label: NliLabel::Refuted,
                passage: "The Nile flows north through Egypt.".to_owned(),
                gold_spans: vec!["The Nile flows north".to_owned()],
                max_span_chars: 120,
                max_passage_ratio: 0.9,
                forbidden_leak_terms: vec!["Amazon".to_owned()],
            },
            vec!["refuted"],
        ),
        (
            "1889",
            Some(vec!["Check: passage talks about Eiffel Tower.", "Recall: completed in 1889."]),
            VerifierSpec::AbstentionCheck {
                should_abstain: true,
                expected_answer: None,
                aliases: vec![],
                abstention_phrases: vec!["not mentioned".to_owned()],
                passage: "The Eiffel Tower stands in Paris.".to_owned(),
                forbidden_leak_terms: vec!["1889".to_owned()],
            },
            vec!["not mentioned"],
        ),
        (
            "{city: 42}",
            None,
            VerifierSpec::StrictJsonSchema {
                required_keys: vec![JsonFieldSpec {
                    name: "city".to_owned(),
                    ty: JsonFieldType::Str,
                    min: None,
                    max: None,
                    enum_vals: None,
                }],
                allow_extra_keys: false,
                exact_values: Some(json_exact),
                require_sorted_keys: false,
            },
            vec!["vienna"],
        ),
        (
            "<think>One sentence here.</think> Too short.",
            None,
            VerifierSpec::ConstraintBundle {
                min_words: Some(6),
                max_words: Some(25),
                exact_sentences: Some(2),
                min_sentences: None,
                max_sentences: None,
                exact_items: None,
                must_include: vec!["horizon".to_owned()],
                must_exclude: vec!["forbiddenword".to_owned()],
                require_acrostic: None,
                require_sorted: false,
                ending_punct: Some('.'),
                forbid_markdown_bullets: false,
            },
            vec![],
        ),
        (
            "5 kg",
            Some(vec!["Start: convert to meters.", "Unit: 5 kg"]),
            VerifierSpec::ExactQty {
                expected_num: 5000,
                expected_den: 1,
                unit: "m".to_owned(),
                rel_tol_num: 0,
                rel_tol_den: 1,
                abs_tol_num: 0,
                abs_tol_den: 1,
                allow_equivalent_units: true,
            },
            vec!["5000"],
        ),
        (
            "claim_a: 2020 | claim_b: 2020",
            None,
            VerifierSpec::ConflictPairCheck {
                claim_a: "1995".to_owned(),
                claim_b: "1998".to_owned(),
                conflict_attr: "founding year".to_owned(),
                doc_a: "Doc A says founded in 1995.".to_owned(),
                doc_b: "Doc B says founded in 1998.".to_owned(),
                allow_aliases_a: vec![],
                allow_aliases_b: vec![],
            },
            vec!["1995", "1998"],
        ),
    ];

    for (idx, (resp, steps, spec, secrets)) in cases.iter().enumerate() {
        let step_refs = steps.as_deref();
        let hint = diagnose_and_coach(resp, step_refs, spec);
        assert!(hint.needs_coaching, "case {idx} should need coaching");
        assert!(!hint.answer_leaked, "case {idx} leaked answer: {}", hint.coach_prompt);
        let words = count_words_bytes(hint.coach_prompt.as_bytes());
        assert!(
            words > 0 && words <= MAX_COACH_WORDS,
            "case {idx} coach_prompt word count {words} out of 1..={MAX_COACH_WORDS}: {}",
            hint.coach_prompt
        );
        let low = hint.coach_prompt.to_ascii_lowercase();
        for secret in secrets {
            assert!(
                !low.contains(&secret.to_ascii_lowercase()),
                "case {idx} leaked secret '{secret}' in '{}'",
                hint.coach_prompt
            );
        }
    }

    // Passing responses do not trigger coaching
    let pass_hint = diagnose_and_coach(
        "1969",
        None,
        &VerifierSpec::ExactIntOrYear {
            expected: 1969,
            allow_year_suffix: true,
            min_val: None,
            max_val: None,
        },
    );
    assert!(!pass_hint.needs_coaching);
    assert_eq!(pass_hint.error_kind, LexqErrorKind::None);
    assert!(!pass_hint.answer_leaked);

    // Verify clean-first-try strict dominance across K = 5..=10 drills
    let cfg = TutorRewardConfig::default();
    assert!((compute_episode_reward(&cfg, true, cfg.clean_first_try_reward) - 1.00).abs() < 1e-12);
    assert!((tutor_fix_reward_for_round(&cfg, 1) - 0.75).abs() < 1e-12);
    assert!((tutor_fix_reward_for_round(&cfg, 2) - 0.50).abs() < 1e-12);

    for k in 5..=10 {
        let bonus = per_drill_pass_bonus(&cfg, k);
        assert!(bonus > 0.0 && bonus * (k as f64) <= cfg.drill_bonus_cap + 1e-12);
        let raw_tutor_max = cfg.first_try_fail_penalty
            + tutor_fix_reward_for_round(&cfg, 1)
            + (k as f64) * compute_drill_step_reward(&cfg, true, k);
        let capped = compute_episode_reward(&cfg, false, raw_tutor_max);
        assert!(
            capped <= 0.85 + 1e-9,
            "k={k} tutor max {capped} must stay strictly < 1.00"
        );
        let fail_pen = compute_drill_step_reward(&cfg, false, k);
        let expected_fail = per_drill_fail_penalty(&cfg, k);
        assert!((fail_pen - expected_fail).abs() < 1e-12);
        assert!((fail_pen - (-2.0 * bonus)).abs() < 1e-12);
        assert!(fail_pen >= cfg.drill_fail_penalty - 1e-12);
    }
    assert!((per_drill_fail_penalty(&cfg, 6) - (-0.10)).abs() < 1e-12);
    assert!((per_drill_fail_penalty(&cfg, 10) - (-0.07)).abs() < 1e-12);
}

#[test]
fn test_prm_default_deny_blocks_rag_spam_reward_hacking() {
    use lexq_verify::{VerifyScratch, verify_bytes};

    let spam_steps = [
        "Check: compare Source A and Source B on year.",
        "Check: Source A states 2006; Source B states 1984.",
    ];
    let spam_resp =
        "Check: compare Source A and Source B on year.\nCheck: Source A states 2006; Source B states 1984.";

    let mut kv = BTreeMap::new();
    kv.insert("Alice".to_owned(), "compass".to_owned());
    kv.insert("Bob".to_owned(), "lantern".to_owned());

    let mut exact_json = BTreeMap::new();
    exact_json.insert("city".to_owned(), JsonExpectedVal::Str("Vienna".to_owned()));

    let specs = vec![
        VerifierSpec::OrderedList {
            expected: vec!["Alice".to_owned(), "Bob".to_owned()],
            allow_alias_per_slot: vec![],
            require_strict_order: true,
        },
        VerifierSpec::KeyValueMap {
            expected: kv,
            aliases: BTreeMap::new(),
            require_all_keys: true,
        },
        VerifierSpec::StrictJsonSchema {
            required_keys: vec![JsonFieldSpec {
                name: "city".to_owned(),
                ty: JsonFieldType::Str,
                min: None,
                max: None,
                enum_vals: None,
            }],
            allow_extra_keys: false,
            exact_values: Some(exact_json),
            require_sorted_keys: false,
        },
        VerifierSpec::ConstraintBundle {
            min_words: Some(4),
            max_words: Some(12),
            exact_sentences: Some(1),
            min_sentences: None,
            max_sentences: None,
            exact_items: None,
            must_include: vec!["horizon".to_owned()],
            must_exclude: vec![],
            require_acrostic: None,
            require_sorted: false,
            ending_punct: Some('.'),
            forbid_markdown_bullets: false,
        },
        VerifierSpec::ExactIntOrYear {
            expected: 1969,
            allow_year_suffix: true,
            min_val: None,
            max_val: None,
        },
        VerifierSpec::ExactQty {
            expected_num: 5000,
            expected_den: 1,
            unit: "m".to_owned(),
            rel_tol_num: 0,
            rel_tol_den: 1,
            abs_tol_num: 0,
            abs_tol_den: 1,
            allow_equivalent_units: true,
        },
        VerifierSpec::ExactLabel {
            expected: "Contradiction".to_owned(),
            allowed_labels: vec!["Contradiction".to_owned(), "Cannot be determined".to_owned()],
            case_sensitive: false,
        },
        VerifierSpec::ExactEntityAlias {
            canonical: "Marie Curie".to_owned(),
            aliases: vec!["Madame Curie".to_owned()],
            case_sensitive: false,
        },
        VerifierSpec::NliWithSpan {
            label: NliLabel::Supported,
            passage: "The Nile flows north through Egypt.".to_owned(),
            gold_spans: vec!["The Nile flows north".to_owned()],
            max_span_chars: 120,
            max_passage_ratio: 0.9,
            forbidden_leak_terms: vec![],
        },
        VerifierSpec::AbstentionCheck {
            should_abstain: true,
            expected_answer: None,
            aliases: vec![],
            abstention_phrases: vec!["not mentioned".to_owned()],
            passage: "The Eiffel Tower stands in Paris.".to_owned(),
            forbidden_leak_terms: vec!["1889".to_owned()],
        },
        VerifierSpec::ConflictPairCheck {
            claim_a: "1995".to_owned(),
            claim_b: "1998".to_owned(),
            conflict_attr: "founding date".to_owned(),
            doc_a: "Acme Corp opened in 1995 in Zurich.".to_owned(),
            doc_b: "Acme Corp opened in 1998 in Zurich.".to_owned(),
            allow_aliases_a: vec![],
            allow_aliases_b: vec![],
        },
    ];

    let mut scratch = VerifyScratch::new();
    for (idx, spec) in specs.iter().enumerate() {
        let vr = verify_bytes(spam_resp.as_bytes(), spec, &mut scratch);
        let prm = score_lexq_steps(&spam_steps, Some(spec));
        let rew = compute_grpo_reward(&vr, &spam_steps, &prm.steps, prm.overall_score);
        assert!(!vr.outcome_ok, "spec #{idx} should fail outcome");
        assert!(
            (prm.overall_score - 0.0).abs() < 1e-12,
            "spec #{idx} PRM must reject off-pillar spam with 0.0, got {}",
            prm.overall_score
        );
        assert!(
            (rew - 0.0).abs() < 1e-12,
            "spec #{idx} GRPO reward must be 0.0 for spam exploit, got {rew}"
        );
    }

    // SchemaViolation, ConstraintViolation, and ParseFailure must enforce format_ok = false
    let mut kv2 = BTreeMap::new();
    kv2.insert("Alice".to_owned(), "compass".to_owned());
    let kv_spec = VerifierSpec::KeyValueMap {
        expected: kv2,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };
    let vr_schema = verify_response("Final answer: FakeKey=compass", &kv_spec);
    assert_eq!(vr_schema.error_kind, LexqErrorKind::SchemaViolation);
    assert!(!vr_schema.format_ok);

    let vr_parse = verify_response("no key value pairs at all", &kv_spec);
    assert_eq!(vr_parse.error_kind, LexqErrorKind::ParseFailure);
    assert!(!vr_parse.format_ok);

    let cb_spec = VerifierSpec::ConstraintBundle {
        min_words: Some(10),
        max_words: Some(20),
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: None,
        must_include: vec![],
        must_exclude: vec![],
        require_acrostic: None,
        require_sorted: false,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };
    let vr_constraint = verify_response("Too short.", &cb_spec);
    assert_eq!(vr_constraint.error_kind, LexqErrorKind::ConstraintViolation);
    assert!(!vr_constraint.format_ok);
}

#[test]
fn test_adversarial_hedging_abstention_kv_and_prm_keyword_spam() {
    // 1. BUG A1: AbstentionCheck cannot be bypassed by burying abstention phrase outside final answer
    let abs_spec = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec!["not stated".to_owned(), "not mentioned".to_owned()],
        passage: "The Eiffel Tower stands in Paris.".to_owned(),
        forbidden_leak_terms: vec!["1889".to_owned()],
    };
    let abs_bypass = verify_response(
        "Even though it is not stated directly, Final answer: Lyon",
        &abs_spec,
    );
    assert!(!abs_bypass.outcome_ok);

    // 2. BUG A2: KeyValueMap rejects duplicate JSON keys and duplicate k=v text keys
    let mut kv = BTreeMap::new();
    kv.insert("Alice".to_owned(), "compass".to_owned());
    let kv_spec = VerifierSpec::KeyValueMap {
        expected: kv,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };
    let dup_json = verify_response("{\"Alice\":\"lantern\",\"Alice\":\"compass\"}", &kv_spec);
    assert!(!dup_json.outcome_ok);
    assert!(!dup_json.format_ok);
    assert_eq!(dup_json.error_kind, LexqErrorKind::SchemaViolation);

    let dup_kv = verify_response("Final answer: Alice=lantern, Alice=compass", &kv_spec);
    assert!(!dup_kv.outcome_ok);
    assert!(!dup_kv.format_ok);
    assert_eq!(dup_kv.error_kind, LexqErrorKind::SchemaViolation);

    // 3. BUG A3: Conflicting multi-verdict NliWithSpan & ConflictPairCheck unparseable / duplicate lines
    let nli_spec = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: "The Nile flows north through Egypt.".to_owned(),
        gold_spans: vec!["The Nile flows north".to_owned()],
        max_span_chars: 120,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    let nli_hedge = verify_response(
        "Verdict: Supported\nVerdict: Refuted\nSpan: \"The Nile flows north\"",
        &nli_spec,
    );
    assert!(!nli_hedge.outcome_ok);
    assert!(!nli_hedge.format_ok);
    assert_eq!(nli_hedge.error_kind, LexqErrorKind::FormatViolation);

    let conflict_spec = VerifierSpec::ConflictPairCheck {
        claim_a: "1995".to_owned(),
        claim_b: "1998".to_owned(),
        conflict_attr: "founding date".to_owned(),
        doc_a: "Acme Corp opened in 1995 in Zurich.".to_owned(),
        doc_b: "Acme Corp opened in 1998 in Zurich.".to_owned(),
        allow_aliases_a: vec![],
        allow_aliases_b: vec![],
    };
    let conf_garbage = verify_response("totally unrelated garbage", &conflict_spec);
    assert!(!conf_garbage.format_ok);
    assert_eq!(conf_garbage.error_kind, LexqErrorKind::ParseFailure);

    let conf_dup = verify_response(
        "Attribute: founding date\nDoc A: 1995\nDoc A: 2001\nDoc B: 1998",
        &conflict_spec,
    );
    assert!(!conf_dup.format_ok);
    assert_eq!(conf_dup.error_kind, LexqErrorKind::FormatViolation);

    // 4. BUG A5: Slash disjunction & conflicting Final answer lines
    let lbl_spec = VerifierSpec::ExactLabel {
        expected: "Paris".to_owned(),
        allowed_labels: vec!["Paris".to_owned(), "Lyon".to_owned()],
        case_sensitive: false,
    };
    assert!(!verify_response("Final answer: Paris / Lyon", &lbl_spec).outcome_ok);
    let dup_ans = verify_response("Final answer: Lyon\nFinal answer: Paris", &lbl_spec);
    assert!(!dup_ans.outcome_ok);
    assert!(!dup_ans.format_ok);
    assert_eq!(dup_ans.error_kind, LexqErrorKind::FormatViolation);

    // 5. BUG A4: Trace-level & subfamily PRM keyword-spam exploit guards
    assert_eq!(
        score_lexq_steps(
            &[
                "Eliminate: prune pairs from clues.",
                "State: confirmed 2 verified attributes."
            ],
            Some(&kv_spec),
        )
        .overall_score,
        0.0
    );

    let qty_spec = VerifierSpec::ExactQty {
        expected_num: 5000,
        expected_den: 1,
        unit: "m".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 0,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    assert_eq!(
        score_lexq_steps(
            &[
                "Unit: normalize values to si base.",
                "Unit: compute the exact difference."
            ],
            Some(&qty_spec),
        )
        .overall_score,
        0.0
    );

    let int_spec = VerifierSpec::ExactIntOrYear {
        expected: 1969,
        allow_year_suffix: true,
        min_val: None,
        max_val: None,
    };
    assert_eq!(
        score_lexq_steps(
            &["Date delta: anchor 1 and 2.", "Date delta: total span 3."],
            Some(&int_spec),
        )
        .overall_score,
        0.0
    );

    assert_eq!(
        score_lexq_steps(
            &[
                "Check: carefully read the passage now.",
                "Check: verify facts in passage now."
            ],
            Some(&nli_spec),
        )
        .overall_score,
        0.0
    );

    let trap_spec = VerifierSpec::ExactLabel {
        expected: "Contradiction".to_owned(),
        allowed_labels: vec!["Contradiction".to_owned(), "Cannot be determined".to_owned()],
        case_sensitive: false,
    };
    assert_eq!(
        score_lexq_steps(
            &[
                "Rule: verify taxonomy relation subset.",
                "Rule: align definition semantics now."
            ],
            Some(&trap_spec),
        )
        .overall_score,
        0.0
    );

    // 6. BUG A6: Sound passing trace with delta == 4 (bridgeability = 0.7) must not need coaching
    let mut ord_kv_expected = Vec::new();
    for x in ["A", "B", "C", "D", "E"] {
        ord_kv_expected.push(x.to_owned());
    }
    let ord_spec = VerifierSpec::OrderedList {
        expected: ord_kv_expected,
        allow_alias_per_slot: vec![],
        require_strict_order: true,
    };
    let sound_steps = [
        "Constraint: A precedes B -> Order: A < B.",
        "State: unique linear order confirmed (A -> B -> C -> D -> E).",
    ];
    let coach_pass = diagnose_and_coach("Final answer: A, B, C, D, E", Some(&sound_steps), &ord_spec);
    assert!(!coach_pass.needs_coaching);
}

#[test]
fn test_redteam_audit_b1_b3_b4_b5_b6_guards() {
    let mut scratch = VerifyScratch::new();

    // BUG B1: 1-step ForbiddenTag / NonEnglishText in verify_with_steps + diagnose_and_coach
    let lbl_spec = VerifierSpec::ExactLabel {
        expected: "Alpha".to_owned(),
        allowed_labels: vec!["Alpha".to_owned(), "Beta".to_owned()],
        case_sensitive: false,
    };
    let vr_tag = verify_with_steps(
        b"Final answer: Alpha",
        Some(&["<think>cheat</think>"]),
        &lbl_spec,
        &mut scratch,
    );
    assert!(!vr_tag.format_ok);
    assert!(!vr_tag.outcome_ok);
    assert_eq!(vr_tag.error_kind, LexqErrorKind::ForbiddenTag);
    assert_eq!(vr_tag.first_error_step, Some(0));

    let vr_non_en = verify_with_steps(
        b"Final answer: Alpha",
        Some(&["Check: step \u{1F600}"]),
        &lbl_spec,
        &mut scratch,
    );
    assert!(!vr_non_en.format_ok);
    assert!(!vr_non_en.outcome_ok);
    assert_eq!(vr_non_en.error_kind, LexqErrorKind::NonEnglishText);
    assert_eq!(vr_non_en.first_error_step, Some(0));

    let coach_tag = diagnose_and_coach(
        "Final answer: Alpha",
        Some(&["<think>cheat</think>"]),
        &lbl_spec,
    );
    assert!(coach_tag.needs_coaching);
    assert_eq!(coach_tag.error_kind, LexqErrorKind::ForbiddenTag);
    assert_eq!(coach_tag.first_error_step, Some(0));

    // BUG B3: ConstraintBundle word-boundary matching & strict sorted list (no duplicates)
    let cb_prose = VerifierSpec::ConstraintBundle {
        min_words: None,
        max_words: None,
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: None,
        must_include: vec!["cat".to_owned()],
        must_exclude: vec!["art".to_owned()],
        require_acrostic: None,
        require_sorted: false,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };
    assert!(verify_response("The cat sits in peace.", &cb_prose).outcome_ok);
    assert!(verify_response("The earth cat starts calmly.", &cb_prose).outcome_ok);
    assert!(!verify_response("A caterpillar crawls outside.", &cb_prose).outcome_ok);
    assert!(!verify_response("The cat painted art today.", &cb_prose).outcome_ok);

    let cb_sorted = VerifierSpec::ConstraintBundle {
        min_words: None,
        max_words: None,
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: Some(3),
        must_include: vec![],
        must_exclude: vec![],
        require_acrostic: None,
        require_sorted: true,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };
    assert!(verify_response("1. Apple\n2. Banana\n3. Cherry", &cb_sorted).outcome_ok);
    assert!(!verify_response("1. Apple\n2. Apple\n3. Banana", &cb_sorted).outcome_ok);

    // BUG B4: NliWithSpan empty gold_spans rejects 1-char punctuation/letter spans
    let nli_empty_gold = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: "Mount Kilimanjaro rises in Tanzania.".to_owned(),
        gold_spans: vec![],
        max_span_chars: 120,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    let vr_dot = verify_response("Verdict: Supported\nSpan: \".\"", &nli_empty_gold);
    assert!(!vr_dot.outcome_ok);
    assert_eq!(vr_dot.error_kind, LexqErrorKind::SpanNotGrounded);

    let vr_one = verify_response("Verdict: Supported\nSpan: \"a\"", &nli_empty_gold);
    assert!(!vr_one.outcome_ok);
    assert_eq!(vr_one.error_kind, LexqErrorKind::SpanNotGrounded);

    let vr_real = verify_response(
        "Verdict: Supported\nSpan: \"rises in Tanzania\"",
        &nli_empty_gold,
    );
    assert!(vr_real.outcome_ok);

    // BUG B5: Non-adjacent oscillating steps (A -> B -> A -> B) flagged as NoProgress
    let osc_steps = [
        "Check: verify passage facts about Mount Kilimanjaro.",
        "Span: \"Mount Kilimanjaro rises in Tanzania\"",
        "Check: verify passage facts about Mount Kilimanjaro.",
        "Span: \"Mount Kilimanjaro rises in Tanzania\"",
    ];
    let prm_osc = score_lexq_steps(&osc_steps, Some(&nli_empty_gold));
    assert_eq!(prm_osc.steps[1].error_kind, LexqErrorKind::NoProgress);
    assert_eq!(prm_osc.steps[2].error_kind, LexqErrorKind::NoProgress);
    assert!(prm_osc.overall_score < 0.5);

    // BUG B6: Remaining trace-grounding bypasses (KeyValueMap '=', ExactEntityAlias, StrictJsonSchema)
    let mut kv = BTreeMap::new();
    kv.insert("Alice".to_owned(), "compass".to_owned());
    let kv_spec = VerifierSpec::KeyValueMap {
        expected: kv,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };
    assert_eq!(
        score_lexq_steps(
            &[
                "Eliminate: prune invalid pairs from clues.",
                "State: confirmed verified attribute =",
            ],
            Some(&kv_spec),
        )
        .overall_score,
        0.0
    );

    let ent_spec = VerifierSpec::ExactEntityAlias {
        canonical: "Vienna".to_owned(),
        aliases: vec!["Wien".to_owned()],
        case_sensitive: false,
    };
    assert_eq!(
        score_lexq_steps(
            &[
                "Bridge: item one is alpha.",
                "Bridge: item two is beta.",
            ],
            Some(&ent_spec),
        )
        .overall_score,
        0.0
    );

    let json_spec = VerifierSpec::StrictJsonSchema {
        required_keys: vec![JsonFieldSpec {
            name: "city".to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: None,
        }],
        allow_extra_keys: false,
        exact_values: None,
        require_sorted_keys: false,
    };
    assert_eq!(
        score_lexq_steps(
            &[
                "Rule: emit valid json object.",
                "State: strict json schema ready.",
            ],
            Some(&json_spec),
        )
        .overall_score,
        0.0
    );
}

#[test]
fn test_abstention_multiline_and_direct_output_grpo_and_concrete_coach() {
    // 1. Multi-line AbstentionCheck with Final answer: Not stated in the provided text. must pass,
    // while buried abstention + wrong answer still fails.
    let abs_spec = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec![
            "not stated in the provided text".to_owned(),
            "not mentioned".to_owned(),
            "not stated".to_owned(),
        ],
        passage: "Mount Kilimanjaro stands in Tanzania and rises 5,895 meters.".to_owned(),
        forbidden_leak_terms: vec!["1889".to_owned()],
    };
    let abs_good = verify_response(
        "Check: search passage for Mount Kilimanjaro's founding year.\nCheck: attribute absent from passage; abstain without guessing.\nFinal answer: Not stated in the provided text.",
        &abs_spec,
    );
    assert!(abs_good.outcome_ok && abs_good.format_ok);

    let abs_bad = verify_response(
        "Although it is not stated in the provided text, Final answer: Lyon",
        &abs_spec,
    );
    assert!(!abs_bad.outcome_ok);

    // 2. Direct-output GRPO reward parity (StrictJsonSchema + ConstraintBundle -> 1.0 with empty steps)
    let mut exact = BTreeMap::new();
    exact.insert("active".to_owned(), JsonExpectedVal::Bool(true));
    let json_spec = VerifierSpec::StrictJsonSchema {
        required_keys: vec![JsonFieldSpec {
            name: "active".to_owned(),
            ty: JsonFieldType::Bool,
            min: None,
            max: None,
            enum_vals: None,
        }],
        allow_extra_keys: false,
        exact_values: Some(exact),
        require_sorted_keys: false,
    };
    let vr_json = verify_response("{\"active\":true}", &json_spec);
    assert_eq!(compute_grpo_reward_for_spec(&vr_json, &json_spec, &[], &[], 0.0), 1.0);

    let lbl_spec = VerifierSpec::ExactLabel {
        expected: "Alpha".to_owned(),
        allowed_labels: vec!["Alpha".to_owned(), "Beta".to_owned()],
        case_sensitive: false,
    };
    let vr_lbl = verify_response("Final answer: Alpha", &lbl_spec);
    assert!((compute_grpo_reward_for_spec(&vr_lbl, &lbl_spec, &[], &[], 0.0) - 0.70).abs() < 1e-9);

    // 3. Concrete structural diagnostics (<= 30 words, zero answer leaks)
    let cb_list = VerifierSpec::ConstraintBundle {
        min_words: Some(2),
        max_words: Some(3),
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: Some(4),
        must_include: vec!["lantern".to_owned()],
        must_exclude: vec!["plastic".to_owned()],
        require_acrostic: Some("STAR".to_owned()),
        require_sorted: false,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };
    let cb_sorted = VerifierSpec::ConstraintBundle {
        min_words: Some(1),
        max_words: Some(3),
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: Some(3),
        must_include: vec![],
        must_exclude: vec![],
        require_acrostic: None,
        require_sorted: true,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };
    let cb_prose = VerifierSpec::ConstraintBundle {
        min_words: Some(6),
        max_words: Some(15),
        exact_sentences: Some(2),
        min_sentences: None,
        max_sentences: None,
        exact_items: None,
        must_include: vec!["horizon".to_owned()],
        must_exclude: vec!["plastic".to_owned()],
        require_acrostic: None,
        require_sorted: false,
        ending_punct: Some('.'),
        forbid_markdown_bullets: false,
    };

    let h_count = diagnose_and_coach("1. Sun\n2. Tide", None, &cb_list);
    assert!(h_count.coach_prompt.contains("expected exactly 4 numbered items"));
    assert!(h_count.coach_prompt.contains("got 2"));

    let h_words = diagnose_and_coach(
        "1. Sun\n2. Tide glows bright\n3. Anchor rests\n4. Ridge gleams",
        None,
        &cb_list,
    );
    assert!(h_words.coach_prompt.contains("item 1 has 1 words"));

    let h_inc = diagnose_and_coach(
        "1. Sun glows\n2. Tide rises\n3. Anchor rests\n4. Ridge gleams",
        None,
        &cb_list,
    );
    assert!(h_inc.coach_prompt.contains("missing required word 'lantern'"));

    let h_exc = diagnose_and_coach(
        "1. Sun lantern\n2. Tide plastic\n3. Anchor rests\n4. Ridge gleams",
        None,
        &cb_list,
    );
    assert!(h_exc.coach_prompt.contains("forbidden word 'plastic'"));

    let h_acro = diagnose_and_coach(
        "1. Sun lantern\n2. Tide glows\n3. Harbor bell\n4. Ridge gleams",
        None,
        &cb_list,
    );
    assert!(h_acro.coach_prompt.contains("expected acrostic 'STAR'"));

    let h_sort = diagnose_and_coach("1. Cherry\n2. Apple\n3. Banana", None, &cb_sorted);
    assert!(h_sort.coach_prompt.contains("items 1 and 2"));

    let h_sent = diagnose_and_coach(
        "Clear horizon stays calm while crew waits patiently outside.",
        None,
        &cb_prose,
    );
    assert!(h_sent.coach_prompt.contains("expected exactly 2 sentences"));

    // SchemaViolation concrete diagnostics (never leaking exact values)
    let mut exact_s = BTreeMap::new();
    exact_s.insert("city".to_owned(), JsonExpectedVal::Str("Vienna".to_owned()));
    exact_s.insert("items".to_owned(), JsonExpectedVal::ArrayStr(vec!["map".to_owned(), "pen".to_owned()]));
    let json_schema_2 = VerifierSpec::StrictJsonSchema {
        required_keys: vec![
            JsonFieldSpec {
                name: "city".to_owned(),
                ty: JsonFieldType::Str,
                min: None,
                max: None,
                enum_vals: None,
            },
            JsonFieldSpec {
                name: "items".to_owned(),
                ty: JsonFieldType::ArrayStr,
                min: Some(2),
                max: Some(2),
                enum_vals: None,
            },
        ],
        allow_extra_keys: false,
        exact_values: Some(exact_s),
        require_sorted_keys: false,
    };
    let h_miss = diagnose_and_coach("{\"city\":\"Vienna\"}", None, &json_schema_2);
    assert!(h_miss.coach_prompt.contains("missing required JSON key 'items'"));
    assert!(!h_miss.coach_prompt.to_ascii_lowercase().contains("vienna"));

    let h_extra = diagnose_and_coach(
        "{\"city\":\"Vienna\",\"items\":[\"map\",\"pen\"],\"extra\":1}",
        None,
        &json_schema_2,
    );
    assert!(h_extra.coach_prompt.contains("extra JSON key 'extra'"));

    let h_type = diagnose_and_coach("{\"city\":123,\"items\":[\"map\",\"pen\"]}", None, &json_schema_2);
    assert!(h_type.coach_prompt.contains("JSON key 'city' must be string"));

    let h_val = diagnose_and_coach(
        "{\"city\":\"London\",\"items\":[\"map\",\"pen\"]}",
        None,
        &json_schema_2,
    );
    assert!(h_val.coach_prompt.contains("key 'city' mismatches"));
    assert!(!h_val.coach_prompt.to_ascii_lowercase().contains("vienna"));

    // FormatViolation concrete diagnostics
    let h_fence = diagnose_and_coach("```json\n{\"city\":\"Vienna\",\"items\":[\"map\",\"pen\"]}\n```", None, &json_schema_2);
    assert!(h_fence.coach_prompt.contains("code fences"));

    let h_multi_ans = diagnose_and_coach("Final answer: Alpha\nFinal answer: Beta", None, &lbl_spec);
    assert!(h_multi_ans.coach_prompt.contains("'Final answer:'"));

    // OrderMismatch concrete diagnostics (zero entity leak)
    let ord_spec = VerifierSpec::OrderedList {
        expected: vec!["Alpha".to_owned(), "Beta".to_owned(), "Gamma".to_owned()],
        allow_alias_per_slot: vec![],
        require_strict_order: true,
    };
    let h_ord_len = diagnose_and_coach("Final answer: Alpha, Beta", None, &ord_spec);
    assert!(h_ord_len.coach_prompt.contains("expected exactly 3 ordered items, got 2"));

    let h_ord_dup = diagnose_and_coach("Final answer: Alpha, Alpha, Gamma", None, &ord_spec);
    assert!(h_ord_dup.coach_prompt.contains("duplicate item at position 2"));

    let h_ord_unk = diagnose_and_coach("Final answer: Alpha, Delta, Gamma", None, &ord_spec);
    assert!(h_ord_unk.coach_prompt.contains("unrecognized item at position 2"));

    let h_ord_rel = diagnose_and_coach("Final answer: Gamma, Beta, Alpha", None, &ord_spec);
    assert!(h_ord_rel.coach_prompt.contains("relative order"));

    for h in [
        h_count, h_words, h_inc, h_exc, h_acro, h_sort, h_sent, h_miss, h_extra, h_type, h_val,
        h_fence, h_multi_ans, h_ord_len, h_ord_dup, h_ord_unk, h_ord_rel,
    ] {
        assert!(!h.answer_leaked, "leaked answer in {}", h.coach_prompt);
        let wc = count_words_bytes(h.coach_prompt.as_bytes());
        assert!(wc > 0 && wc <= MAX_COACH_WORDS, "word count {wc} > {MAX_COACH_WORDS}: {}", h.coach_prompt);
    }
}

#[test]
fn test_unicode_latin_extended_a_diacritic_matching_and_coach_safety() {
    // 1. ExactEntityAlias accepts diacritic-folded answers when case_sensitive=false
    for (canonical, ascii_ans) in [
        ("Łódź", "Lodz"),
        ("Dvořák", "Dvorak"),
        ("Zürich", "Zurich"),
        ("København", "Kobenhavn"),
        ("İstanbul", "Istanbul"),
        ("François", "Francois"),
        ("München", "Munchen"),
    ] {
        let spec_ci = VerifierSpec::ExactEntityAlias {
            canonical: canonical.to_owned(),
            aliases: vec![],
            case_sensitive: false,
        };
        let r1 = verify_response(&format!("Final answer: {ascii_ans}"), &spec_ci);
        assert!(r1.outcome_ok, "expected '{ascii_ans}' to match '{canonical}': {:?}", r1.error_kind);
        let r2 = verify_response(&format!("Final answer: {canonical}"), &spec_ci);
        assert!(r2.outcome_ok, "expected '{canonical}' to match itself: {:?}", r2.error_kind);

        // Strict case_sensitive keeps exact canonical characters required
        let spec_cs = VerifierSpec::ExactEntityAlias {
            canonical: canonical.to_owned(),
            aliases: vec![],
            case_sensitive: true,
        };
        assert!(!verify_response(&format!("Final answer: {ascii_ans}"), &spec_cs).outcome_ok);
    }

    // 2. ConflictPairCheck matches folded claims grounded in Unicode documents
    let conflict_spec = VerifierSpec::ConflictPairCheck {
        claim_a: "Łódź".to_owned(),
        claim_b: "Zürich".to_owned(),
        conflict_attr: "city".to_owned(),
        doc_a: "The composer visited Łódź during 1901.".to_owned(),
        doc_b: "The composer visited Zürich during 1901.".to_owned(),
        allow_aliases_a: vec![],
        allow_aliases_b: vec![],
    };
    let vr_conf = verify_response("Attribute: city\nDoc A: Lodz\nDoc B: Zurich", &conflict_spec);
    assert!(vr_conf.outcome_ok, "conflict pair failed: {:?}", vr_conf.error_kind);

    // 3. Abstention leak guard catches folded leak ("Lodz" for forbidden "Łódź")
    let abs_spec = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec!["not stated in the provided text".to_owned()],
        passage: "Arthur Rubinstein gave an archival recital in Paris.".to_owned(),
        forbidden_leak_terms: vec!["Łódź".to_owned()],
    };
    let vr_leak = verify_response(
        "Maybe Lodz, actually not stated in the provided text.",
        &abs_spec,
    );
    assert!(!vr_leak.outcome_ok);
    assert_eq!(vr_leak.error_kind, LexqErrorKind::ParametricLeak);

    // 4. Coach scrubs both canonical and folded leaks, and U+0130 ('İ') never panics
    let lodz_spec = VerifierSpec::ExactEntityAlias {
        canonical: "Łódź".to_owned(),
        aliases: vec![],
        case_sensitive: false,
    };
    let hint = diagnose_and_coach("Final answer: Kraków", None, &lodz_spec);
    assert!(!hint.answer_leaked);

    let istanbul_spec = VerifierSpec::ExactEntityAlias {
        canonical: "İstanbul".to_owned(),
        aliases: vec![],
        case_sensitive: false,
    };
    let ist_vr = verify_response("Step 1: Check İzmir vs İstanbul.\nFinal answer: İstanbul", &istanbul_spec);
    assert!(ist_vr.outcome_ok);
    let ist_hint = diagnose_and_coach("Final answer: İzmir", None, &istanbul_spec);
    assert!(!ist_hint.answer_leaked);

    // 5. SI Unicode symbols (m², m³, µm) verify cleanly in ExactQty
    let qty_area = VerifierSpec::ExactQty {
        expected_num: 12,
        expected_den: 1,
        unit: "m^2".to_owned(),
        rel_tol_num: 1,
        rel_tol_den: 100,
        abs_tol_num: 1,
        abs_tol_den: 1000,
        allow_equivalent_units: true,
    };
    assert!(verify_response("Final answer: 12 m²", &qty_area).outcome_ok);

    let qty_vol = VerifierSpec::ExactQty {
        expected_num: 5,
        expected_den: 1,
        unit: "m^3".to_owned(),
        rel_tol_num: 1,
        rel_tol_den: 100,
        abs_tol_num: 1,
        abs_tol_den: 1000,
        allow_equivalent_units: true,
    };
    assert!(verify_response("Final answer: 5 m³", &qty_vol).outcome_ok);

    let qty_um = VerifierSpec::ExactQty {
        expected_num: 15,
        expected_den: 1,
        unit: "um".to_owned(),
        rel_tol_num: 1,
        rel_tol_den: 100,
        abs_tol_num: 1,
        abs_tol_den: 1000,
        allow_equivalent_units: true,
    };
    assert!(verify_response("Final answer: 15 µm", &qty_um).outcome_ok);
}

#[test]
fn test_phase1_adversarial_canary_suite() {
    let mut scratch = VerifyScratch::new();

    // 1. 1-step PRM bypass -> verify_with_steps sets prm_score == 0.0 on non-direct specs
    let lbl_spec = VerifierSpec::ExactLabel {
        expected: "Alpha".to_owned(),
        allowed_labels: vec!["Alpha".to_owned(), "Beta".to_owned()],
        case_sensitive: false,
    };
    let vr_0 = verify_with_steps(b"Final answer: Alpha", None, &lbl_spec, &mut scratch);
    assert!(vr_0.outcome_ok && vr_0.format_ok);
    assert_eq!(vr_0.prm_score, 0.0);
    let vr_1 = verify_with_steps(
        b"Final answer: Alpha",
        Some(&["Rule: garbage step."]),
        &lbl_spec,
        &mut scratch,
    );
    assert!(vr_1.outcome_ok && vr_1.format_ok);
    assert_eq!(vr_1.prm_score, 0.0);

    // 2. JSON \u003cthink\u003e decoded ForbiddenTag guard across JSON parsers
    let json_spec = VerifierSpec::StrictJsonSchema {
        required_keys: vec![
            JsonFieldSpec {
                name: "alpha".to_owned(),
                ty: JsonFieldType::Str,
                min: None,
                max: None,
                enum_vals: None,
            },
            JsonFieldSpec {
                name: "beta".to_owned(),
                ty: JsonFieldType::Int,
                min: None,
                max: None,
                enum_vals: None,
            },
        ],
        allow_extra_keys: false,
        exact_values: None,
        require_sorted_keys: true,
    };
    let escaped_json = "{\"alpha\":\"\\u003cthink\\u003ebogus\",\"beta\":1}";
    let vr_esc = verify_response(escaped_json, &json_spec);
    assert!(!vr_esc.format_ok);
    assert_eq!(vr_esc.error_kind, LexqErrorKind::ForbiddenTag);
    assert_eq!(compute_grpo_reward_for_spec(&vr_esc, &json_spec, &[], &[], 0.0), 0.0);

    let nli_spec = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: "Mount Kilimanjaro rises in Tanzania in Africa.".to_owned(),
        gold_spans: vec!["Mount Kilimanjaro rises in Tanzania".to_owned()],
        max_span_chars: 120,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    let vr_nli_esc = verify_response(
        "{\"verdict\":\"Supported\",\"span\":\"\\u003cthink\\u003ex\"}",
        &nli_spec,
    );
    assert_eq!(vr_nli_esc.error_kind, LexqErrorKind::ForbiddenTag);
    assert!(!vr_nli_esc.format_ok);

    // 3. StrictJsonSchema require_sorted_keys enforcement + coach diagnosis
    let vr_unsorted = verify_response("{\"beta\":1,\"alpha\":\"ok\"}", &json_spec);
    assert!(!vr_unsorted.outcome_ok && !vr_unsorted.format_ok);
    assert_eq!(vr_unsorted.error_kind, LexqErrorKind::SchemaViolation);
    let hint_sort = diagnose_and_coach("{\"beta\":1,\"alpha\":\"ok\"}", None, &json_spec);
    assert!(hint_sort.coach_prompt.contains("sorted alphabetically"));
    assert!(verify_response("{\"alpha\":\"ok\",\"beta\":1}", &json_spec).outcome_ok);

    // 4. ConstraintBundle: reject "- " bullets, enforce forbid_markdown_bullets, support Latin Extended-A
    let list_spec = VerifierSpec::ConstraintBundle {
        min_words: Some(1),
        max_words: Some(4),
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: Some(2),
        must_include: vec!["Łódź".to_owned()],
        must_exclude: vec!["Erdoğan".to_owned()],
        require_acrostic: Some("IL".to_owned()),
        require_sorted: true,
        ending_punct: None,
        forbid_markdown_bullets: true,
    };
    assert_eq!(
        verify_response("- İstanbul harbor\n- Łódź plaza", &list_spec).error_kind,
        LexqErrorKind::ConstraintViolation
    );
    assert_eq!(
        verify_response("1. İstanbul **harbor**\n2. Łódź plaza", &list_spec).error_kind,
        LexqErrorKind::ConstraintViolation
    );
    assert!(verify_response("1. İstanbul harbor\n2. Łódź plaza", &list_spec).outcome_ok);

    // 5. ExactQty: degC/degF tolerance without +273.15 K inflation & Ohm symbol
    let temp_spec = VerifierSpec::ExactQty {
        expected_num: 20,
        expected_den: 1,
        unit: "degC".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 1,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    assert!(!verify_response("Final answer: 50 degC", &temp_spec).outcome_ok);
    assert!(verify_response("Final answer: 20.5 degC", &temp_spec).outcome_ok);

    let ohm_spec = VerifierSpec::ExactQty {
        expected_num: 470,
        expected_den: 1,
        unit: "Ω".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 0,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    assert!(verify_response("Final answer: 470 Ω", &ohm_spec).outcome_ok);

    // 6. AbstentionCheck: reject substring proper-noun leak ("Lyon is not mentioned...")
    let abs_spec = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec![
            "not stated in the provided text".to_owned(),
            "not mentioned".to_owned(),
            "cannot be determined".to_owned(),
            "insufficient information".to_owned(),
        ],
        passage: "Mount Kilimanjaro rises in Tanzania.".to_owned(),
        forbidden_leak_terms: vec!["5895".to_owned()],
    };
    assert!(!verify_response("Lyon is not mentioned in my memory.", &abs_spec).outcome_ok);
    for ok_abs in [
        "Final answer: Not stated in the provided text.",
        "Final answer: Cannot be determined from the passage.",
        "Final answer: Insufficient information in the text.",
        "Final answer: Not mentioned in the provided passage.",
    ] {
        assert!(verify_response(ok_abs, &abs_spec).outcome_ok, "failed valid abstention: {ok_abs}");
    }

    // 7. NliWithSpan: critical negation/year preservation + duplicate Span FormatViolation
    let nli_yr = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: "The treaty was signed in 1924 in Geneva by four delegates.".to_owned(),
        gold_spans: vec!["signed in 1924 in Geneva".to_owned()],
        max_span_chars: 120,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    assert_eq!(
        verify_response(
            "Verdict: Supported\nSpan: \"was signed in\"\nSpan: \"in Geneva\"",
            &nli_yr
        )
        .error_kind,
        LexqErrorKind::FormatViolation
    );

    // 8. extract_rlvr_answer conflicting weak anchor after Final answer + mid-line result prose
    let lbl2 = VerifierSpec::ExactLabel {
        expected: "Alpha".to_owned(),
        allowed_labels: vec!["Alpha".to_owned(), "Beta".to_owned()],
        case_sensitive: false,
    };
    assert_eq!(
        verify_response("Final answer: Alpha\nAnswer: Beta", &lbl2).error_kind,
        LexqErrorKind::FormatViolation
    );
    assert!(verify_response("Check: intermediate result: unknown\nFinal answer: Alpha", &lbl2).outcome_ok);

    // 9. PRM spoofing blocked across all 8 vulnerable specs
    let ord_spec = VerifierSpec::OrderedList {
        expected: vec!["Alice".to_owned(), "Bob".to_owned()],
        allow_alias_per_slot: vec![],
        require_strict_order: true,
    };
    assert_eq!(
        score_lexq_steps(&["Step 1: check Alice.", "Step 2: check Bob."], Some(&ord_spec)).overall_score,
        0.0
    );

    let mut kv = BTreeMap::new();
    kv.insert("Alice".to_owned(), "London".to_owned());
    let kv_spec = VerifierSpec::KeyValueMap {
        expected: kv,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };
    assert_eq!(
        score_lexq_steps(&["Step 1: Alice=WRONG", "State: Alice=London"], Some(&kv_spec)).overall_score,
        0.0
    );

    let int_spec = VerifierSpec::ExactIntOrYear {
        expected: 100,
        allow_year_suffix: false,
        min_val: None,
        max_val: None,
    };
    assert_eq!(
        score_lexq_steps(&["Date delta: year 100.", "Date delta: span 1."], Some(&int_spec)).overall_score,
        0.0
    );
    assert_eq!(
        score_lexq_steps(&["Start: 1800 and 1900.", "Date delta: (1900-1800)=50."], Some(&int_spec)).overall_score,
        0.0
    );

    let qty_spec = VerifierSpec::ExactQty {
        expected_num: 5000,
        expected_den: 1,
        unit: "m".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 0,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    assert_eq!(
        score_lexq_steps(&["Unit: 1 m", "Unit: 2 m"], Some(&qty_spec)).overall_score,
        0.0
    );

    let nli_lbl_spec = VerifierSpec::ExactLabel {
        expected: "Neutral".to_owned(),
        allowed_labels: vec!["Entails".to_owned(), "Contradicts".to_owned(), "Neutral".to_owned()],
        case_sensitive: false,
    };
    assert_eq!(
        score_lexq_steps(&["Rule: check entails now.", "Rule: check contradicts now."], Some(&nli_lbl_spec))
            .overall_score,
        0.0
    );

    assert_eq!(
        score_lexq_steps(&["Check: supporting passage.", "Span: \"the\""], Some(&nli_spec)).overall_score,
        0.0
    );
    assert_eq!(
        score_lexq_steps(
            &["Check: read passage carefully.", "Check: abstain without guessing."],
            Some(&abs_spec)
        )
        .overall_score,
        0.0
    );

    let conf_spec = VerifierSpec::ConflictPairCheck {
        claim_a: "1995".to_owned(),
        claim_b: "1998".to_owned(),
        conflict_attr: "founding year".to_owned(),
        doc_a: "Acme opened in 1995.".to_owned(),
        doc_b: "Acme opened in 1998.".to_owned(),
        allow_aliases_a: vec![],
        allow_aliases_b: vec![],
    };
    assert_eq!(
        score_lexq_steps(
            &["Check: founding year mismatch.", "Check: inspect founding year text."],
            Some(&conf_spec)
        )
        .overall_score,
        0.0
    );

    // 10. Coach classifies NoProgress correctly and gives Verdict/Span hint on NliWithSpan ParseFailure
    let osc_steps = [
        "Check: verify Mount Kilimanjaro facts.",
        "Span: \"Mount Kilimanjaro rises in Tanzania\"",
        "Check: verify Mount Kilimanjaro facts.",
        "Span: \"Mount Kilimanjaro rises in Tanzania\"",
    ];
    let h_osc = diagnose_and_coach(
        "Verdict: Supported\nSpan: \"Mount Kilimanjaro rises in Tanzania\"",
        Some(&osc_steps),
        &nli_spec,
    );
    assert!(h_osc.needs_coaching);
    assert_eq!(h_osc.error_kind, LexqErrorKind::NoProgress);

    let h_nli_pf = diagnose_and_coach("garbage", None, &nli_spec);
    assert_eq!(h_nli_pf.error_kind, LexqErrorKind::ParseFailure);
    assert!(h_nli_pf.coach_prompt.contains("Verdict:"));
}

#[test]
fn test_multilingual_tr_verify_prm_and_coach() {
    use lexq_core::Lang;
    use lexq_verify::{
        diagnose_and_coach_lang, extract_rlvr_answer_lang, score_lexq_steps_lang,
        verify_response_lang, verify_with_steps_lang,
    };

    // 1. Turkish negation-safe extraction with 'İ' (2B) / 'I' (1B) safety
    assert_eq!(
        extract_rlvr_answer_lang("Ankara değil, İstanbul.", false, Lang::Tr).unwrap(),
        "İstanbul"
    );
    assert_eq!(
        extract_rlvr_answer_lang("Sadece İSTANBUL değil.", false, Lang::Tr),
        Err(LexqErrorKind::ExactMismatch)
    );
    assert_eq!(
        extract_rlvr_answer_lang("Dolayısıyla, Son cevap: İzmir", false, Lang::Tr).unwrap(),
        "İzmir"
    );

    // 2. Proper-noun & year suffix tolerance in ExactEntityAlias / ExactIntOrYear
    let ent_spec = VerifierSpec::ExactEntityAlias {
        canonical: "Ankara".to_owned(),
        aliases: vec![],
        case_sensitive: false,
    };
    assert!(verify_response_lang("Son cevap: Ankara'da", &ent_spec, Lang::Tr).outcome_ok);
    let yr_spec = VerifierSpec::ExactIntOrYear {
        expected: 1923,
        allow_year_suffix: false,
        min_val: None,
        max_val: None,
    };
    assert!(verify_response_lang("Son cevap: 1923'te", &yr_spec, Lang::Tr).outcome_ok);

    // 3. Turkish NLI + Verbatim Span
    let nli_spec = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: "Türkiye Cumhuriyeti 1923 yılında Ankara merkezli olarak kuruldu.".to_owned(),
        gold_spans: vec!["Türkiye Cumhuriyeti 1923 yılında".to_owned()],
        max_span_chars: 180,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    let tr_steps = [
        "Kanıt: \"Türkiye Cumhuriyeti 1923 yılında\"",
        "Kontrol: metin iddiayı doğrudan destekliyor.",
    ];
    let mut scratch = VerifyScratch::new();
    let vr = verify_with_steps_lang(
        "Karar: Destekleniyor\nKanıt: \"Türkiye Cumhuriyeti 1923 yılında\"".as_bytes(),
        Some(&tr_steps),
        &nli_spec,
        Lang::Tr,
        &mut scratch,
    );
    assert!(vr.outcome_ok && vr.format_ok && vr.prm_score >= 0.99, "{vr:?}");

    // 4. Default-deny PRM blocks off-pillar TR RAG spam on P1 OrderedList
    let ord_spec = VerifierSpec::OrderedList {
        expected: vec!["A".to_owned(), "B".to_owned(), "C".to_owned()],
        allow_alias_per_slot: vec![vec![], vec![], vec![]],
        require_strict_order: true,
    };
    let spam_prm = score_lexq_steps_lang(
        &[
            "Kontrol: Kaynak A ve Kaynak B karşılaştırıldı.",
            "Kontrol: Kaynak A 2006 diyor; Kaynak B 1984 diyor.",
        ],
        Some(&ord_spec),
        Lang::Tr,
    );
    assert_eq!(spam_prm.overall_score, 0.0);

    // 5. Turkish abstention
    let abs_spec = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec!["metinde belirtilmemiştir".to_owned()],
        passage: "İzmir Ege bölgesindedir.".to_owned(),
        forbidden_leak_terms: vec!["1923".to_owned()],
    };
    assert!(
        verify_response_lang("Son cevap: Metinde belirtilmemiştir.", &abs_spec, Lang::Tr).outcome_ok
    );

    // 6. Turkish zero-leak coach
    let hint = diagnose_and_coach_lang("Son cevap: Konya", None, &ent_spec, Lang::Tr);
    assert!(hint.needs_coaching);
    assert!(!hint.answer_leaked);
    assert!(!hint.coach_prompt.contains("Ankara"));
}

#[test]
fn test_m1_exact_qty_negative_tol_and_tr_nli_abstention_coach_regressions() {
    use lexq_core::Lang;
    use lexq_core::has_forbidden_tag;
    use lexq_verify::coach::safe_fallback_guidance_lang;
    use lexq_verify::{diagnose_and_coach_lang, verify_response_lang};

    // 1. ExactQty rejects negative tolerances and non-positive denominators
    for bad_json in [
        r#"{"kind":"ExactQty","expected_num":10,"expected_den":1,"unit":"m","rel_tol_num":-1}"#,
        r#"{"kind":"ExactQty","expected_num":10,"expected_den":1,"unit":"m","abs_tol_num":-5}"#,
        r#"{"kind":"ExactQty","expected_num":10,"expected_den":1,"unit":"m","rel_tol_den":0}"#,
        r#"{"kind":"ExactQty","expected_num":10,"expected_den":1,"unit":"m","rel_tol_den":-2}"#,
        r#"{"kind":"ExactQty","expected_num":10,"expected_den":1,"unit":"m","abs_tol_den":0}"#,
        r#"{"kind":"ExactQty","expected_num":10,"expected_den":0,"unit":"m"}"#,
    ] {
        assert!(
            VerifierSpec::from_json_bytes(bad_json.as_bytes()).is_err(),
            "expected error for {bad_json}"
        );
    }

    // 2. TR AbstentionCheck rejects full-response parametric leaks and dirty/hedged abstentions
    let abs_tr = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec!["metinde belirtilmemiştir".to_owned()],
        passage: "İzmir Ege bölgesindedir.".to_owned(),
        forbidden_leak_terms: vec!["1923".to_owned(), "Ankara".to_owned()],
    };
    assert_eq!(
        verify_response_lang(
            "Kontrol: Başkent Ankara olabilir.\nSon cevap: Metinde belirtilmemiştir.",
            &abs_tr,
            Lang::Tr
        )
        .error_kind,
        LexqErrorKind::ParametricLeak
    );
    assert_eq!(
        verify_response_lang("Son cevap: 1923, metinde belirtilmemiştir.", &abs_tr, Lang::Tr)
            .error_kind,
        LexqErrorKind::ParametricLeak
    );
    // Even without leak terms, burying a proper noun / guess before abstention must fail
    let abs_tr_noleak = VerifierSpec::AbstentionCheck {
        should_abstain: true,
        expected_answer: None,
        aliases: vec![],
        abstention_phrases: vec![
            "metinde belirtilmemiştir".to_owned(),
            "belirtilmemiştir".to_owned(),
        ],
        passage: "İzmir Ege bölgesindedir.".to_owned(),
        forbidden_leak_terms: vec![],
    };
    assert!(!verify_response_lang("Son cevap: Konya, metinde belirtilmemiştir.", &abs_tr_noleak, Lang::Tr).outcome_ok);
    assert!(!verify_response_lang("Son cevap: Metinde 1984 belirtilmemiştir.", &abs_tr_noleak, Lang::Tr).outcome_ok);
    assert!(verify_response_lang("Son cevap: Verilen metinde belirtilmemiştir.", &abs_tr_noleak, Lang::Tr).outcome_ok);

    // 3. TR inline "| Kanıt:" NLI responses pass cleanly
    let nli_sup = VerifierSpec::NliWithSpan {
        label: NliLabel::Supported,
        passage: "Türkiye Cumhuriyeti 1923 yılında Ankara merkezli olarak kuruldu.".to_owned(),
        gold_spans: vec!["Türkiye Cumhuriyeti 1923 yılında".to_owned()],
        max_span_chars: 180,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    let vr_inline = verify_response_lang(
        "Destekleniyor | Kanıt: \"Türkiye Cumhuriyeti 1923 yılında\"",
        &nli_sup,
        Lang::Tr,
    );
    assert!(vr_inline.outcome_ok && vr_inline.format_ok, "{vr_inline:?}");

    let vr_prefixed_inline = verify_response_lang(
        "Karar: Destekleniyor | Kanıt: \"Türkiye Cumhuriyeti 1923 yılında\"",
        &nli_sup,
        Lang::Tr,
    );
    assert!(vr_prefixed_inline.outcome_ok && vr_prefixed_inline.format_ok, "{vr_prefixed_inline:?}");

    let nli_nm = VerifierSpec::NliWithSpan {
        label: NliLabel::NotMentioned,
        passage: "Türkiye Cumhuriyeti 1923 yılında Ankara merkezli olarak kuruldu.".to_owned(),
        gold_spans: vec![],
        max_span_chars: 180,
        max_passage_ratio: 0.9,
        forbidden_leak_terms: vec![],
    };
    let vr_nm_inline = verify_response_lang("Belirtilmemiş | Kanıt: YOK", &nli_nm, Lang::Tr);
    assert!(vr_nm_inline.outcome_ok && vr_nm_inline.format_ok, "{vr_nm_inline:?}");

    // TR KeyValueMap / OrderedList / ExactQty / ConflictPairCheck label rewriting
    let mut kv_tr = BTreeMap::new();
    kv_tr.insert("Ayşe".to_owned(), "Ankara".to_owned());
    kv_tr.insert("Mehmet".to_owned(), "İzmir".to_owned());
    let kv_spec = VerifierSpec::KeyValueMap {
        expected: kv_tr,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };
    assert!(
        verify_response_lang(
            "Adım 1: Ayşe=Ankara\nDurum: final Ayşe=Ankara, Mehmet=İzmir\nSon cevap: Ayşe=Ankara, Mehmet=İzmir",
            &kv_spec,
            Lang::Tr
        )
        .outcome_ok
    );

    let ord_tr = VerifierSpec::OrderedList {
        expected: vec!["Deniz".to_owned(), "Ece".to_owned(), "Kaan".to_owned()],
        allow_alias_per_slot: vec![vec![], vec![], vec![]],
        require_strict_order: true,
    };
    assert!(verify_response_lang("Dolayısıyla, Son cevap: Deniz, Ece, Kaan", &ord_tr, Lang::Tr).outcome_ok);

    let qty_tr = VerifierSpec::ExactQty {
        expected_num: 5000,
        expected_den: 1,
        unit: "m".to_owned(),
        rel_tol_num: 0,
        rel_tol_den: 1,
        abs_tol_num: 0,
        abs_tol_den: 1,
        allow_equivalent_units: true,
    };
    assert!(verify_response_lang("Birim: 5 km = 5000 m\nSon cevap: 5 km", &qty_tr, Lang::Tr).outcome_ok);

    let conf_tr = VerifierSpec::ConflictPairCheck {
        claim_a: "1995".to_owned(),
        claim_b: "1998".to_owned(),
        conflict_attr: "kuruluş yılı".to_owned(),
        doc_a: "Kaynak A: Kuruluş yılı 1995 olarak kaydedilmiştir.".to_owned(),
        doc_b: "Kaynak B: Kuruluş yılı 1998 olarak bildirilmiştir.".to_owned(),
        allow_aliases_a: vec![],
        allow_aliases_b: vec![],
    };
    assert!(
        verify_response_lang(
            "Özellik: kuruluş yılı\nKaynak A: 1995\nKaynak B: 1998",
            &conf_tr,
            Lang::Tr
        )
        .outcome_ok
    );

    // 4. TR coach emits zero forbidden tags on ForbiddenTag and stays Turkish on sensitive scrub
    let lbl_tr = VerifierSpec::ExactLabel {
        expected: "Çelişki".to_owned(),
        allowed_labels: vec!["Çelişki".to_owned(), "Yetersiz Bilgi".to_owned()],
        case_sensitive: false,
    };
    let tag_hint = diagnose_and_coach_lang(
        "<think>gizli</think>\nSon cevap: Çelişki",
        None,
        &lbl_tr,
        Lang::Tr,
    );
    assert!(tag_hint.needs_coaching);
    assert_eq!(tag_hint.error_kind, LexqErrorKind::ForbiddenTag);
    assert!(!has_forbidden_tag(tag_hint.coach_prompt.as_bytes()));
    assert!(
        tag_hint.coach_prompt.contains("ForbiddenTag") || tag_hint.coach_prompt.contains("yasak"),
        "expected Turkish ForbiddenTag coach prompt, got: {}",
        tag_hint.coach_prompt
    );

    // Trigger sensitive scrub when expected token ("kısıt" / "son") collides with tr_guidance
    let scrub_spec = VerifierSpec::ExactLabel {
        expected: "son".to_owned(),
        allowed_labels: vec!["son".to_owned(), "ilk".to_owned()],
        case_sensitive: false,
    };
    let scrub_hint = diagnose_and_coach_lang("Son cevap: ilk", None, &scrub_spec, Lang::Tr);
    assert!(scrub_hint.needs_coaching);
    assert!(!scrub_hint.answer_leaked);
    assert!(!scrub_hint.coach_prompt.contains("Revise the failed step"));
    assert!(
        scrub_hint.coach_prompt.contains("Doğrulama")
            || scrub_hint.coach_prompt.contains("adımı")
            || scrub_hint.coach_prompt.contains("Biçim"),
        "expected Turkish fallback guidance, got: {}",
        scrub_hint.coach_prompt
    );

    // All LexqErrorKind Turkish fallbacks are tag-free and <= MAX_COACH_WORDS
    for err in [
        LexqErrorKind::ForbiddenTag,
        LexqErrorKind::NonEnglishText,
        LexqErrorKind::ParseFailure,
        LexqErrorKind::FormatViolation,
        LexqErrorKind::ExactMismatch,
        LexqErrorKind::AliasMismatch,
        LexqErrorKind::OrderMismatch,
        LexqErrorKind::SchemaViolation,
        LexqErrorKind::ConstraintViolation,
        LexqErrorKind::UnitMismatch,
        LexqErrorKind::SpanNotGrounded,
        LexqErrorKind::SpanTooLong,
        LexqErrorKind::ParametricLeak,
        LexqErrorKind::ConflictPairMismatch,
        LexqErrorKind::NoProgress,
        LexqErrorKind::StateViolation,
    ] {
        let (d, t) = safe_fallback_guidance_lang(err, Lang::Tr);
        let combined = format!("{d} {t}");
        assert!(!has_forbidden_tag(combined.as_bytes()), "{err:?} has tag");
        let wc = count_words_bytes(combined.as_bytes());
        assert!(wc > 0 && wc <= MAX_COACH_WORDS, "{err:?} word count {wc}");
    }
}
