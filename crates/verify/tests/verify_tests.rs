use std::collections::BTreeMap;

use lexq_verify::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, LexqErrorKind, NliLabel, VerifierSpec,
    compute_grpo_reward, extract_rlvr_answer, score_lexq_steps, verify_response,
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

    // Wrong outcome capped at 0.15
    let v_bad = verify_response("Final answer: C, B, A", &spec);
    let r_bad = compute_grpo_reward(&v_bad, &good_steps, &p_good.steps, p_good.overall_score);
    assert!(r_bad <= 0.15 + 1e-9);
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
