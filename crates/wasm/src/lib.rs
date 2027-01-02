use core::fmt::Write as _;
use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock};

use lexq_core::{
    DifficultyTier, FamilyId, GenMode, KnowledgePack, Lang, approx_tokens, prompt_fingerprint,
};
use lexq_gen::miner::generate_drill_with_index_lang;
use lexq_gen::{DrillConfig, PackGenIndex};
use lexq_verify::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, TutorRewardConfig, VerifierSpec, VerifyScratch,
    compute_episode_reward, compute_grpo_reward_for_spec, diagnose_and_coach_lang,
    per_drill_fail_penalty, per_drill_pass_bonus, score_lexq_steps_lang,
    tutor_fix_reward_for_round, verify_with_steps_lang, write_json_str,
};
use wasm_bindgen::prelude::*;

static DEMO_PACK_BYTES: &[u8] = include_bytes!("../assets/demo_pack.lexqpack");
static DEMO_CACHE: OnceLock<Result<(KnowledgePack, PackGenIndex), String>> = OnceLock::new();
static CUSTOM_PACK: RwLock<Option<(KnowledgePack, PackGenIndex, usize)>> = RwLock::new(None);

fn demo_pack() -> Result<&'static (KnowledgePack, PackGenIndex), &'static str> {
    let entry = DEMO_CACHE.get_or_init(|| {
        let pack = KnowledgePack::from_bytes(DEMO_PACK_BYTES)
            .map_err(|e| format!("failed to load embedded demo pack: {e}"))?;
        let index = PackGenIndex::build(&pack);
        Ok((pack, index))
    });
    entry.as_ref().map_err(String::as_str)
}

fn with_active_pack<R>(
    f: impl FnOnce(&KnowledgePack, &PackGenIndex, usize, bool) -> R,
) -> Result<R, &'static str> {
    if let Ok(guard) = CUSTOM_PACK.read()
        && let Some((ref pack, ref index, byte_len)) = *guard
    {
        return Ok(f(pack, index, byte_len, true));
    }
    let (pack, index) = demo_pack()?;
    Ok(f(pack, index, DEMO_PACK_BYTES.len(), false))
}

fn err_json(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 32);
    out.push_str("{\"ok\":false,\"error\":");
    write_json_str(&mut out, msg);
    out.push('}');
    out
}

fn parse_gen_mode(raw: &str) -> GenMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pretrain" => GenMode::Pretrain,
        _ => GenMode::Rlvr,
    }
}

#[wasm_bindgen]
pub fn wasm_version() -> u32 {
    1
}

#[wasm_bindgen]
pub fn wasm_prompt_fingerprint(prompt: &str) -> String {
    prompt_fingerprint(prompt).to_string()
}

#[wasm_bindgen]
pub fn wasm_pack_info() -> String {
    let res = with_active_pack(|pack, _, pack_bytes, is_custom| {
        let h = pack.header();
        let mut out = String::with_capacity(1024);
        let _ = write!(
            out,
            "{{\"ok\":true,\"is_custom\":{},\"pack_bytes\":{},\"format_version\":{},\"flags\":{},\"payload_xxh3_64\":\"{:016x}\",\"entity_count\":{},\"alias_count\":{},\"claim_count\":{},\"wiki_doc_count\":{},\"wiki_sent_count\":{},\"wn_synset_count\":{},\"kaikki_entry_count\":{},\"cn_edge_count\":{},\"string_arena_bytes\":{},\"families\":[",
            is_custom,
            pack_bytes,
            h.format_version,
            h.flags,
            h.payload_xxh3_64,
            h.entity_count,
            pack.aliases().len(),
            h.claim_count,
            h.wiki_doc_count,
            pack.wiki_sents().len(),
            h.wn_synset_count,
            h.kaikki_entry_count,
            h.cn_edge_count,
            h.string_arena_bytes,
        );
        for (i, fam) in FamilyId::ALL.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            write_json_str(&mut out, fam.as_str());
            out.push_str(",\"pillar\":");
            write_json_str(&mut out, fam.pillar().as_wire());
            out.push_str(",\"domain\":");
            write_json_str(&mut out, fam.domain().as_str());
            let _ = write!(out, ",\"milestone\":{}}}", fam.required_milestone());
        }
        out.push_str("]}");
        out
    });
    match res {
        Ok(s) => s,
        Err(e) => err_json(e),
    }
}

#[wasm_bindgen]
pub fn wasm_load_pack_bytes(bytes: &[u8]) -> String {
    let pack = match KnowledgePack::from_bytes(bytes) {
        Ok(p) => p,
        Err(e) => return err_json(&format!("invalid KnowledgePack binary: {e}")),
    };
    let index = PackGenIndex::build(&pack);
    match CUSTOM_PACK.write() {
        Ok(mut guard) => {
            *guard = Some((pack, index, bytes.len()));
        }
        Err(_) => return err_json("pack lock poisoned"),
    }
    wasm_pack_info()
}

#[wasm_bindgen]
pub fn wasm_reset_demo_pack() -> String {
    match CUSTOM_PACK.write() {
        Ok(mut guard) => {
            *guard = None;
        }
        Err(_) => return err_json("pack lock poisoned"),
    }
    wasm_pack_info()
}

fn parse_lang(raw: &str) -> Result<Lang, String> {
    Lang::parse(raw).ok_or_else(|| format!("invalid lang '{raw}'; expected 'en' or 'tr'"))
}

#[allow(clippy::too_many_arguments)]
fn generate_drill_inner(
    family: &str,
    tier: u8,
    count: usize,
    seed: u32,
    shard_id: u32,
    mode: &str,
    exclude_fps_csv: &str,
    lang: Lang,
) -> String {
    let Some(fam) = FamilyId::parse(family) else {
        return err_json(&format!("unknown family: {family}"));
    };
    let Some(diff_tier) = DifficultyTier::from_u8(tier) else {
        return err_json(&format!("invalid tier {tier}; expected 1..=5"));
    };

    let exclude_prompt_fps: Vec<u64> = exclude_fps_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u64>().ok())
        .collect();

    let cfg = DrillConfig {
        family: fam,
        tier: diff_tier,
        count: count.min(32),
        seed: seed as u64,
        shard_id,
        mode: parse_gen_mode(mode),
        exclude_prompt_fps,
        pack_path: None,
    };

    let gen_res = with_active_pack(|pack, index, _, _| {
        generate_drill_with_index_lang(&cfg, Some(pack), Some(index), lang)
    });
    let samples = match gen_res {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return err_json(&format!("drill generation failed: {e}")),
        Err(e) => return err_json(e),
    };

    let mut out = String::with_capacity(samples.len() * 768 + 64);
    out.push_str("{\"ok\":true,\"samples\":[");
    for (i, s) in samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let fp = prompt_fingerprint(&s.prompt);
        let _ = write!(out, "{{\"id\":{},\"pillar\":", s.id);
        write_json_str(&mut out, s.pillar.as_wire());
        out.push_str(",\"domain\":");
        write_json_str(&mut out, s.domain.as_str());
        out.push_str(",\"family\":");
        write_json_str(&mut out, s.family.as_str());
        let _ = write!(out, ",\"difficulty_tier\":{},\"style\":", s.difficulty_tier.as_u8());
        write_json_str(&mut out, s.style.as_str());
        let _ = write!(out, ",\"approx_tokens\":{},\"prompt\":", s.approx_tokens);
        write_json_str(&mut out, &s.prompt);
        out.push_str(",\"response\":");
        write_json_str(&mut out, &s.response);
        out.push_str(",\"steps\":[");
        for (j, st) in s.steps.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            write_json_str(&mut out, st);
        }
        out.push_str("],\"final_answer\":");
        write_json_str(&mut out, &s.final_answer);
        out.push_str(",\"prompt_fingerprint\":");
        write_json_str(&mut out, &fp.to_string());
        out.push_str(",\"verifier_spec\":");
        s.verifier_spec.write_json(&mut out);
        let _ = write!(out, ",\"verified\":{}}}", s.verified);
    }
    out.push_str("]}");
    out
}

#[wasm_bindgen]
pub fn wasm_generate_drill(
    family: &str,
    tier: u8,
    count: usize,
    seed: u32,
    shard_id: u32,
    mode: &str,
    exclude_fps_csv: &str,
) -> String {
    generate_drill_inner(
        family,
        tier,
        count,
        seed,
        shard_id,
        mode,
        exclude_fps_csv,
        Lang::En,
    )
}

#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn wasm_generate_drill_lang(
    family: &str,
    tier: u8,
    count: usize,
    seed: u32,
    shard_id: u32,
    mode: &str,
    exclude_fps_csv: &str,
    lang: &str,
) -> String {
    let lg = match parse_lang(lang) {
        Ok(l) => l,
        Err(e) => return err_json(&e),
    };
    generate_drill_inner(
        family,
        tier,
        count,
        seed,
        shard_id,
        mode,
        exclude_fps_csv,
        lg,
    )
}

fn verify_response_inner(
    response: &str,
    steps_joined: &str,
    spec_json: &str,
    lang: Lang,
) -> String {
    let spec = match VerifierSpec::from_json_bytes(spec_json.as_bytes()) {
        Ok(s) => s,
        Err(e) => return err_json(e),
    };
    let steps: Vec<&str> = steps_joined
        .split("||")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let step_opt = if steps.is_empty() {
        None
    } else {
        Some(steps.as_slice())
    };

    let mut scratch = VerifyScratch::new();
    let vr = verify_with_steps_lang(response.as_bytes(), step_opt, &spec, lang, &mut scratch);
    let prm = if steps.is_empty() {
        None
    } else {
        Some(score_lexq_steps_lang(&steps, Some(&spec), lang))
    };
    let (effective_prm, grpo) = if let Some(ref p) = prm {
        let rew = compute_grpo_reward_for_spec(&vr, &spec, &steps, &p.steps, p.overall_score);
        let eff = if steps.len() >= 2 && vr.format_ok {
            vr.prm_score
        } else {
            0.0
        };
        (eff, rew)
    } else {
        let rew = compute_grpo_reward_for_spec(&vr, &spec, &steps, &[], 0.0);
        let eff = if spec.is_direct_output() && vr.outcome_ok && vr.format_ok && steps.is_empty() {
            1.0
        } else {
            0.0
        };
        (eff, rew)
    };

    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        "{{\"ok\":true,\"outcome_ok\":{},\"format_ok\":{},\"prm_score\":{:.4},\"grpo_reward\":{:.4},\"error_kind\":",
        vr.outcome_ok, vr.format_ok, effective_prm, grpo
    );
    write_json_str(&mut out, vr.error_kind.as_str());
    out.push_str(",\"first_error_step\":");
    match vr.first_error_step {
        Some(idx) => {
            let _ = write!(out, "{idx}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"steps\":[");
    if let Some(p) = prm {
        for (i, st) in p.steps.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"step_index\":{},\"soundness\":{:.3},\"progress\":{:.3},\"bridgeability\":{:.3},\"error_kind\":",
                st.step_index, st.soundness, st.progress, st.bridgeability
            );
            write_json_str(&mut out, st.error_kind.as_str());
            out.push('}');
        }
    }
    out.push_str("]}");
    out
}

#[wasm_bindgen]
pub fn wasm_verify_response(response: &str, steps_joined: &str, spec_json: &str) -> String {
    verify_response_inner(response, steps_joined, spec_json, Lang::En)
}

#[wasm_bindgen]
pub fn wasm_verify_response_lang(
    response: &str,
    steps_joined: &str,
    spec_json: &str,
    lang: &str,
) -> String {
    let lg = match parse_lang(lang) {
        Ok(l) => l,
        Err(e) => return err_json(&e),
    };
    verify_response_inner(response, steps_joined, spec_json, lg)
}

fn diagnose_and_coach_inner(
    response: &str,
    steps_joined: &str,
    spec_json: &str,
    lang: Lang,
) -> String {
    let spec = match VerifierSpec::from_json_bytes(spec_json.as_bytes()) {
        Ok(s) => s,
        Err(e) => return err_json(e),
    };
    let steps: Vec<&str> = steps_joined
        .split("||")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let step_opt = if steps.is_empty() {
        None
    } else {
        Some(steps.as_slice())
    };
    let hint = diagnose_and_coach_lang(response, step_opt, &spec, lang);
    format!("{{\"ok\":true,\"hint\":{}}}", hint.to_json_string())
}

#[wasm_bindgen]
pub fn wasm_diagnose_and_coach(response: &str, steps_joined: &str, spec_json: &str) -> String {
    diagnose_and_coach_inner(response, steps_joined, spec_json, Lang::En)
}

#[wasm_bindgen]
pub fn wasm_diagnose_and_coach_lang(
    response: &str,
    steps_joined: &str,
    spec_json: &str,
    lang: &str,
) -> String {
    let lg = match parse_lang(lang) {
        Ok(l) => l,
        Err(e) => return err_json(&e),
    };
    diagnose_and_coach_inner(response, steps_joined, spec_json, lg)
}

#[wasm_bindgen]
pub fn wasm_bench_verify(iterations: usize) -> String {
    let n = iterations.clamp(1, 20_000);
    let mut json_exact = BTreeMap::new();
    json_exact.insert("city".to_owned(), JsonExpectedVal::Str("Vienna".to_owned()));

    let cases: [(&str, Option<[&str; 2]>, VerifierSpec); 5] = [
        (
            "Therefore, it is Lyon, not Paris.",
            None,
            VerifierSpec::ExactLabel {
                expected: "Lyon".to_owned(),
                allowed_labels: vec!["Paris".to_owned(), "Lyon".to_owned()],
                case_sensitive: false,
            },
        ),
        (
            "5 km",
            Some(["Start: convert distance to meters.", "Unit: 5 km"]),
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
        ),
        (
            "Not mentioned in the provided passage.",
            None,
            VerifierSpec::AbstentionCheck {
                should_abstain: true,
                expected_answer: None,
                aliases: Vec::new(),
                abstention_phrases: vec!["not mentioned".to_owned()],
                passage: "The Eiffel Tower stands in Paris.".to_owned(),
                forbidden_leak_terms: vec!["1889".to_owned()],
            },
        ),
        (
            "{\"city\":\"Vienna\"}",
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
        ),
        (
            "Alpha, Beta",
            None,
            VerifierSpec::OrderedList {
                expected: vec!["Alpha".to_owned(), "Beta".to_owned()],
                allow_alias_per_slot: Vec::new(),
                require_strict_order: true,
            },
        ),
    ];

    let mut scratch = VerifyScratch::new();
    let mut passed = 0usize;
    let mut total_tokens = 0u64;
    for i in 0..n {
        let (resp, ref steps, ref spec) = cases[i % cases.len()];
        let vr = verify_with_steps_lang(
            resp.as_bytes(),
            steps.as_ref().map(|s| s.as_slice()),
            spec,
            Lang::En,
            &mut scratch,
        );
        if vr.outcome_ok && vr.format_ok {
            passed += 1;
        }
        total_tokens += approx_tokens(resp).max(1);
    }

    format!(
        "{{\"ok\":true,\"iterations\":{n},\"passed\":{passed},\"total_tokens\":{total_tokens}}}"
    )
}

#[wasm_bindgen]
pub fn wasm_tutor_reward_summary(
    clean_first_try: bool,
    raw_sum: f64,
    drill_count: usize,
) -> String {
    let cfg = TutorRewardConfig::default();
    let per_drill = per_drill_pass_bonus(&cfg, drill_count);
    let drill_fail = per_drill_fail_penalty(&cfg, drill_count);
    let r1 = tutor_fix_reward_for_round(&cfg, 1);
    let r2 = tutor_fix_reward_for_round(&cfg, 2);
    let episode = compute_episode_reward(&cfg, clean_first_try, raw_sum);
    format!(
        "{{\"ok\":true,\"clean_first_try_reward\":{:.4},\"first_try_fail_penalty\":{:.4},\"tutor_fix_round1_reward\":{:.4},\"tutor_fix_round2_reward\":{:.4},\"tutor_fix_fail_penalty\":{:.4},\"per_drill_pass_bonus\":{:.4},\"drill_fail_penalty\":{:.4},\"drill_bonus_cap\":{:.4},\"max_remediation_rounds\":{},\"episode_reward\":{:.4}}}",
        cfg.clean_first_try_reward,
        cfg.first_try_fail_penalty,
        r1,
        r2,
        cfg.tutor_fix_fail_penalty,
        per_drill,
        drill_fail,
        cfg.drill_bonus_cap,
        cfg.max_remediation_rounds,
        episode
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wasm_api_end_to_end() {
        assert_eq!(wasm_version(), 1);
        let info = wasm_pack_info();
        assert!(info.contains("\"ok\":true"));
        assert!(info.contains("\"entity_count\":25"));

        for fam in [
            "drt_entity_state",
            "syntax_isomorphism",
            "world_quant_compare",
            "rag_claim_verify",
        ] {
            let drill = wasm_generate_drill(fam, 3, 2, 2026, 0, "rlvr", "");
            assert!(drill.contains("\"ok\":true"), "gen failed for {fam}: {drill}");
            assert!(drill.contains("\"verified\":true"));
        }

        let spec = r#"{"kind":"ExactQty","expected_num":5000,"expected_den":1,"unit":"m","rel_tol_num":0,"rel_tol_den":1,"abs_tol_num":0,"abs_tol_den":1,"allow_equivalent_units":true}"#;
        let ver = wasm_verify_response("5 kg", "Start: convert.||Unit: 5 kg", spec);
        assert!(ver.contains("\"outcome_ok\":false"));
        assert!(ver.contains("UnitMismatch"));

        let coach = wasm_diagnose_and_coach("5 kg", "Start: convert.||Unit: 5 kg", spec);
        assert!(coach.contains("\"needs_coaching\":true"));
        assert!(coach.contains("\"answer_leaked\":false"));

        let bench = wasm_bench_verify(500);
        assert!(bench.contains("\"ok\":true"));
        assert!(bench.contains("\"iterations\":500"));
        assert!(bench.contains("\"passed\":500"));

        let custom_ok = wasm_load_pack_bytes(DEMO_PACK_BYTES);
        assert!(custom_ok.contains("\"is_custom\":true"));
        let bad_pack = wasm_load_pack_bytes(b"BAD");
        assert!(bad_pack.contains("\"ok\":false"));
        let reset = wasm_reset_demo_pack();
        assert!(reset.contains("\"is_custom\":false"));

        let rew = wasm_tutor_reward_summary(false, 0.80, 6);
        assert!(rew.contains("\"episode_reward\":0.8000"));

        // Direct-output parity: StrictJsonSchema & ConstraintBundle score 1.0000 in WASM
        let json_spec = r#"{"kind":"StrictJsonSchema","required_keys":[{"name":"city","ty":"Str","min":null,"max":null,"enum_vals":null}],"allow_extra_keys":false,"exact_values":{"city":{"ty":"Str","val":"Vienna"}}}"#;
        let json_res = wasm_verify_response(r#"{"city":"Vienna"}"#, "", json_spec);
        assert!(json_res.contains("\"outcome_ok\":true"), "{json_res}");
        assert!(json_res.contains("\"prm_score\":1.0000"), "{json_res}");
        assert!(json_res.contains("\"grpo_reward\":1.0000"), "{json_res}");

        let cb_spec = r#"{"kind":"ConstraintBundle","min_words":2,"max_words":6,"exact_sentences":1,"min_sentences":null,"max_sentences":null,"exact_items":null,"must_include":["oak"],"must_exclude":[],"require_acrostic":null,"require_sorted":false,"ending_punct":"."}"#;
        let cb_res = wasm_verify_response("Bright oak stands.", "", cb_spec);
        assert!(cb_res.contains("\"outcome_ok\":true"), "{cb_res}");
        assert!(cb_res.contains("\"prm_score\":1.0000"), "{cb_res}");
        assert!(cb_res.contains("\"grpo_reward\":1.0000"), "{cb_res}");
    }
}
