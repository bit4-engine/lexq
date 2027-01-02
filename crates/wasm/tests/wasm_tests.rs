use std::sync::Mutex;

use lexq_core::write_json_val;
use lexq_verify::parse_json_bytes;
use lexq_wasm::{
    wasm_bench_verify, wasm_diagnose_and_coach, wasm_diagnose_and_coach_lang,
    wasm_generate_drill, wasm_generate_drill_lang, wasm_load_pack_bytes, wasm_pack_info,
    wasm_prompt_fingerprint, wasm_reset_demo_pack, wasm_tutor_reward_summary,
    wasm_verify_response, wasm_verify_response_lang, wasm_version,
};

static DEMO_PACK_BYTES: &[u8] = include_bytes!("../assets/demo_pack.lexqpack");
static PACK_LOCK: Mutex<()> = Mutex::new(());

fn json_to_string(v: &lexq_core::JsonVal) -> String {
    let mut out = String::new();
    write_json_val(&mut out, v);
    out
}

#[test]
fn test_wasm_pack_info_and_load_pack_bytes() {
    let _guard = PACK_LOCK.lock().unwrap();
    let reset = wasm_reset_demo_pack();
    let reset_v = parse_json_bytes(reset.as_bytes()).expect("reset json");
    assert_eq!(reset_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(reset_v.get("is_custom").and_then(|v| v.as_bool()), Some(false));

    assert_eq!(wasm_version(), 1);
    assert_eq!(
        wasm_prompt_fingerprint("Hello world"),
        wasm_prompt_fingerprint("  Hello   world\t\n ")
    );
    assert_ne!(
        wasm_prompt_fingerprint("Hello world"),
        wasm_prompt_fingerprint("hello world")
    );

    let info = wasm_pack_info();
    let info_v = parse_json_bytes(info.as_bytes()).expect("pack_info json");
    assert_eq!(info_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        info_v.get("entity_count").and_then(|v| v.as_i64()),
        Some(25)
    );
    let families = info_v
        .get("families")
        .and_then(|v| v.as_array())
        .expect("families array");
    assert_eq!(families.len(), 18);

    let custom = wasm_load_pack_bytes(DEMO_PACK_BYTES);
    let custom_v = parse_json_bytes(custom.as_bytes()).expect("custom pack json");
    assert_eq!(custom_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        custom_v.get("is_custom").and_then(|v| v.as_bool()),
        Some(true)
    );

    let bad = wasm_load_pack_bytes(b"NOT_A_PACK");
    let bad_v = parse_json_bytes(bad.as_bytes()).expect("bad pack json");
    assert_eq!(bad_v.get("ok").and_then(|v| v.as_bool()), Some(false));
    assert!(
        bad_v
            .get("error")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
    );

    let restored = wasm_reset_demo_pack();
    let restored_v = parse_json_bytes(restored.as_bytes()).expect("restored json");
    assert_eq!(
        restored_v.get("is_custom").and_then(|v| v.as_bool()),
        Some(false)
    );
}

#[test]
fn test_wasm_generate_verify_coach_and_rewards() {
    let _guard = PACK_LOCK.lock().unwrap();
    let _ = wasm_reset_demo_pack();

    let drill = wasm_generate_drill("drt_entity_state", 3, 2, 2026, 0, "rlvr", "");
    let drill_v = parse_json_bytes(drill.as_bytes()).expect("drill json");
    assert_eq!(drill_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    let samples = drill_v
        .get("samples")
        .and_then(|v| v.as_array())
        .expect("samples array");
    assert_eq!(samples.len(), 2);
    let sample = &samples[0];
    assert_eq!(
        sample.get("verified").and_then(|v| v.as_bool()),
        Some(true)
    );

    let resp = sample
        .get("response")
        .and_then(|v| v.as_str())
        .expect("response");
    let steps: Vec<&str> = sample
        .get("steps")
        .and_then(|v| v.as_array())
        .expect("steps")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    let spec_json = json_to_string(sample.get("verifier_spec").expect("verifier_spec"));

    let ver = wasm_verify_response(resp, &steps.join("||"), &spec_json);
    let ver_v = parse_json_bytes(ver.as_bytes()).expect("verify json");
    assert_eq!(ver_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(ver_v.get("outcome_ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(ver_v.get("format_ok").and_then(|v| v.as_bool()), Some(true));
    assert!(
        ver_v
            .get("prm_score")
            .and_then(|v| v.as_f64())
            .is_some_and(|s| s >= 0.90)
    );

    let coach_pass = wasm_diagnose_and_coach(resp, &steps.join("||"), &spec_json);
    let coach_pass_v = parse_json_bytes(coach_pass.as_bytes()).expect("coach pass json");
    assert_eq!(
        coach_pass_v
            .get("hint")
            .and_then(|h| h.get("needs_coaching"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );

    let eq_spec = r#"{"kind":"ExactQty","expected_num":5000,"expected_den":1,"unit":"m","rel_tol_num":0,"rel_tol_den":1,"abs_tol_num":0,"abs_tol_den":1,"allow_equivalent_units":true}"#;
    let ver_fail = wasm_verify_response("5 kg", "Start: convert.||Unit: 5 kg", eq_spec);
    let ver_fail_v = parse_json_bytes(ver_fail.as_bytes()).expect("verify fail json");
    assert_eq!(
        ver_fail_v.get("outcome_ok").and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        ver_fail_v.get("error_kind").and_then(|v| v.as_str()),
        Some("UnitMismatch")
    );

    let coach_fail = wasm_diagnose_and_coach("5 kg", "Start: convert.||Unit: 5 kg", eq_spec);
    let coach_fail_v = parse_json_bytes(coach_fail.as_bytes()).expect("coach fail json");
    let hint = coach_fail_v.get("hint").expect("hint");
    assert_eq!(
        hint.get("needs_coaching").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        hint.get("answer_leaked").and_then(|v| v.as_bool()),
        Some(false)
    );

    let rew = wasm_tutor_reward_summary(false, 0.80, 6);
    let rew_v = parse_json_bytes(rew.as_bytes()).expect("reward summary json");
    assert_eq!(rew_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        rew_v.get("clean_first_try_reward").and_then(|v| v.as_f64()),
        Some(1.0)
    );
    assert_eq!(
        rew_v.get("episode_reward").and_then(|v| v.as_f64()),
        Some(0.80)
    );

    let bench = wasm_bench_verify(50);
    let bench_v = parse_json_bytes(bench.as_bytes()).expect("bench json");
    assert_eq!(bench_v.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(bench_v.get("passed").and_then(|v| v.as_i64()), Some(50));
}

#[test]
fn test_wasm_lang_exports_en_tr_and_invalid() {
    let _guard = PACK_LOCK.lock().unwrap();
    let _ = wasm_reset_demo_pack();

    for lang in ["en", "tr"] {
        for fam in [
            "drt_entity_state",
            "syntax_isomorphism",
            "world_quant_compare",
            "rag_claim_verify",
        ] {
            let drill = wasm_generate_drill_lang(fam, 3, 2, 2026, 0, "rlvr", "", lang);
            let drill_v = parse_json_bytes(drill.as_bytes()).expect("drill lang json");
            assert_eq!(
                drill_v.get("ok").and_then(|v| v.as_bool()),
                Some(true),
                "failed lang={lang} fam={fam}: {drill}"
            );
            let samples = drill_v
                .get("samples")
                .and_then(|v| v.as_array())
                .expect("samples");
            assert!(!samples.is_empty(), "empty samples for lang={lang} fam={fam}");

            let sample = &samples[0];
            let resp = sample
                .get("response")
                .and_then(|v| v.as_str())
                .expect("response");
            let steps: Vec<&str> = sample
                .get("steps")
                .and_then(|v| v.as_array())
                .expect("steps")
                .iter()
                .filter_map(|v| v.as_str())
                .collect();
            let spec_json = json_to_string(sample.get("verifier_spec").expect("verifier_spec"));

            let ver = wasm_verify_response_lang(resp, &steps.join("||"), &spec_json, lang);
            let ver_v = parse_json_bytes(ver.as_bytes()).expect("verify lang json");
            assert_eq!(
                ver_v.get("outcome_ok").and_then(|v| v.as_bool()),
                Some(true),
                "verify failed lang={lang} fam={fam}: {ver}"
            );
            assert_eq!(
                ver_v.get("format_ok").and_then(|v| v.as_bool()),
                Some(true),
                "format failed lang={lang} fam={fam}: {ver}"
            );

            let coach = wasm_diagnose_and_coach_lang(resp, &steps.join("||"), &spec_json, lang);
            let coach_v = parse_json_bytes(coach.as_bytes()).expect("coach lang json");
            assert_eq!(
                coach_v
                    .get("hint")
                    .and_then(|h| h.get("needs_coaching"))
                    .and_then(|v| v.as_bool()),
                Some(false),
                "unexpected coaching lang={lang} fam={fam}: {coach}"
            );
        }
    }

    // Turkish coaching check: forbidden tag & answer leak prevention + clean Turkish guidance
    let tr_spec = r#"{"kind":"ExactLabel","expected":"Ankara","allowed_labels":["Ankara","İzmir"],"case_sensitive":false}"#;
    let tr_coach = wasm_diagnose_and_coach_lang(
        "<think>tahmin</think>\nSon cevap: İzmir",
        "",
        tr_spec,
        "tr",
    );
    let tr_coach_v = parse_json_bytes(tr_coach.as_bytes()).expect("tr coach json");
    let tr_hint = tr_coach_v.get("hint").expect("hint");
    assert_eq!(
        tr_hint.get("needs_coaching").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        tr_hint.get("error_kind").and_then(|v| v.as_str()),
        Some("ForbiddenTag")
    );
    assert_eq!(
        tr_hint.get("answer_leaked").and_then(|v| v.as_bool()),
        Some(false)
    );
    let coach_prompt = tr_hint
        .get("coach_prompt")
        .and_then(|v| v.as_str())
        .expect("coach_prompt");
    assert!(!coach_prompt.contains("<think>"));
    assert!(!coach_prompt.contains("\\boxed{}"));

    // Invalid lang returns clean JSON error across all *_lang exports
    for bad_res in [
        wasm_generate_drill_lang("drt_entity_state", 3, 1, 2026, 0, "rlvr", "", "fr"),
        wasm_generate_drill_lang("drt_entity_state", 3, 1, 2026, 0, "rlvr", "", ""),
        wasm_verify_response_lang("Final answer: Ankara", "", tr_spec, "de"),
        wasm_diagnose_and_coach_lang("Final answer: Ankara", "", tr_spec, "xx"),
    ] {
        let v = parse_json_bytes(bad_res.as_bytes()).expect("error json");
        assert_eq!(v.get("ok").and_then(|b| b.as_bool()), Some(false));
        assert!(
            v.get("error")
                .and_then(|e| e.as_str())
                .is_some_and(|s| s.contains("invalid lang")),
            "unexpected error payload: {bad_res}"
        );
    }
}
