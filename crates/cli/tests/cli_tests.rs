#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use lexq_core::json::{JsonVal, parse_json_bytes};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "lexq_cli_test_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lexq-cli"))
        .args(args)
        .output()
        .expect("execute lexq-cli binary")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn test_help_and_usage_sync() {
    let top = run_cli(&["--help"]);
    assert_eq!(top.status.code(), Some(0));
    let top_err = stderr_str(&top);
    assert!(top_err.contains("stage0..stage4"));
    assert!(top_err.contains("--lang en|tr"));
    assert!(top_err.contains("--audit"));
    assert!(top_err.contains("--bridge-pack"));

    let gen_help = run_cli(&["gen", "--help"]);
    assert_eq!(gen_help.status.code(), Some(0));
    let gen_err = stderr_str(&gen_help);
    assert!(gen_err.contains("stage0..stage4"));
    assert!(gen_err.contains("--split all|train|eval"));
    assert!(gen_err.contains("--lang en|tr"));
    assert!(gen_err.contains("--verify-manifest"));
    assert!(gen_err.contains("--audit"));

    let lesson_help = run_cli(&["lesson-gen", "--help"]);
    assert_eq!(lesson_help.status.code(), Some(0));
    let lesson_err = stderr_str(&lesson_help);
    assert!(lesson_err.contains("--bridge-pack PATH"));
    assert!(lesson_err.contains("--lang en|tr"));

    let verify_help = run_cli(&["verify", "--help"]);
    assert_eq!(verify_help.status.code(), Some(0));
    let verify_err = stderr_str(&verify_help);
    assert!(verify_err.contains("--steps"));
    assert!(verify_err.contains("--lang en|tr"));

    let filter_help = run_cli(&["filter", "--help"]);
    assert_eq!(filter_help.status.code(), Some(0));
    assert!(stderr_str(&filter_help).contains("--lang en|tr"));

    let eval_set_help = run_cli(&["eval-set", "--help"]);
    assert_eq!(eval_set_help.status.code(), Some(0));
    assert!(stderr_str(&eval_set_help).contains("--lang en|tr"));

    let eval_score_help = run_cli(&["eval-score", "--help"]);
    assert_eq!(eval_score_help.status.code(), Some(0));
    assert!(stderr_str(&eval_score_help).contains("--lang en|tr"));

    let curr_help = run_cli(&["episode-curriculum", "--help"]);
    assert_eq!(curr_help.status.code(), Some(0));
    let curr_err = stderr_str(&curr_help);
    assert!(curr_err.contains("--opening-diversity"));
    assert!(curr_err.contains("--multiword-rate"));
    assert!(curr_err.contains("--bitemporal-rate"));
    assert!(curr_err.contains("--evidential-rate"));
}

#[test]
fn test_usage_errors_exit_code_2() {
    assert_eq!(run_cli(&["does-not-exist"]).status.code(), Some(2));
    assert_eq!(run_cli(&["gen", "--unknown-flag"]).status.code(), Some(2));
    assert_eq!(run_cli(&["verify", "--lang", "fr"]).status.code(), Some(2));
    assert_eq!(
        run_cli(&[
            "verify",
            "--spec-json",
            "{not_json",
            "--response",
            "Final answer: 42"
        ])
        .status
        .code(),
        Some(2)
    );
    assert_eq!(run_cli(&["filter", "--lang", "de"]).status.code(), Some(2));
    assert_eq!(
        run_cli(&["eval-set", "--lang", "es", "--out", "/tmp/unused.jsonl"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(&["episode-curriculum", "--spec-json", "{invalid"])
            .status
            .code(),
        Some(2)
    );
}

#[test]
fn test_verify_single_steps_and_jsonl_tr() {
    let spec = r#"{"kind":"ExactIntOrYear","expected":1923,"allow_year_suffix":false}"#;

    // Single EN pass & fail
    let ok_en = run_cli(&[
        "verify",
        "--spec-json",
        spec,
        "--response",
        "Final answer: 1923",
    ]);
    assert_eq!(ok_en.status.code(), Some(0));
    let ok_en_json = parse_json_bytes(stdout_str(&ok_en).trim().as_bytes()).unwrap();
    assert_eq!(ok_en_json.get("outcome_ok").and_then(JsonVal::as_bool), Some(true));

    let bad_en = run_cli(&[
        "verify",
        "--spec-json",
        spec,
        "--response",
        "Final answer: 1924",
    ]);
    assert_eq!(bad_en.status.code(), Some(1));

    // Single TR with --steps (valid steps)
    let ok_tr = run_cli(&[
        "verify",
        "--spec-json",
        spec,
        "--lang",
        "tr",
        "--response",
        "Tarih farkı: başlangıç 1900, bitiş 1923.\nTarih farkı: (1923 - 0) = 1923\nSon cevap: 1923",
        "--steps",
        "Tarih farkı: başlangıç 1900, bitiş 1923. || Tarih farkı: (1923 - 0) = 1923",
    ]);
    assert_eq!(
        ok_tr.status.code(),
        Some(0),
        "stderr={} stdout={}",
        stderr_str(&ok_tr),
        stdout_str(&ok_tr)
    );
    let ok_tr_json = parse_json_bytes(stdout_str(&ok_tr).trim().as_bytes()).unwrap();
    assert_eq!(ok_tr_json.get("outcome_ok").and_then(JsonVal::as_bool), Some(true));
    assert!(
        ok_tr_json
            .get("prm_score")
            .and_then(JsonVal::as_f64)
            .unwrap_or(0.0)
            > 0.0
    );

    // Single TR with forbidden tag inside --steps must fail with exit 1
    let bad_steps = run_cli(&[
        "verify",
        "--spec-json",
        spec,
        "--lang",
        "tr",
        "--response",
        "Son cevap: 1923",
        "--steps",
        "Adım 1: <think>gizli</think> || Sonuç: 1923",
    ]);
    assert_eq!(bad_steps.status.code(), Some(1));
    let bad_steps_json = parse_json_bytes(stdout_str(&bad_steps).trim().as_bytes()).unwrap();
    assert_eq!(
        bad_steps_json.get("error_kind").and_then(JsonVal::as_str),
        Some("ForbiddenTag")
    );

    // Batch --jsonl with --lang tr (including TR NliWithSpan "| Kanıt:" syntax)
    let td = TempDirGuard::new("verify_jsonl_tr");
    let batch_path = td.path().join("batch_tr.jsonl");
    let line1 = r#"{"response":"Son cevap: 1923","steps":["Tarih farkı: başlangıç 1900, bitiş 1923.","Tarih farkı: (1923 - 0) = 1923"],"verifier_spec":{"kind":"ExactIntOrYear","expected":1923,"allow_year_suffix":false}}"#;
    let line2 = r#"{"response":"Destekleniyor | Kanıt: \"Ankara 1923 yılında başkenti oldu.\"","steps":["Kanıt: \"Ankara 1923 yılında başkenti oldu.\"","Kontrol: metin iddiayı doğrudan destekliyor."],"verifier_spec":{"kind":"NliWithSpan","label":"Supported","passage":"Ankara 1923 yılında başkenti oldu.","gold_spans":["Ankara 1923 yılında başkenti oldu."],"max_span_chars":220,"max_passage_ratio":0.9,"forbidden_leak_terms":[]}}"#;
    fs::write(&batch_path, format!("{line1}\n{line2}\n")).unwrap();

    let batch_ok = run_cli(&[
        "verify",
        "--jsonl",
        batch_path.to_str().unwrap(),
        "--lang",
        "tr",
    ]);
    assert_eq!(
        batch_ok.status.code(),
        Some(0),
        "stdout={} stderr={}",
        stdout_str(&batch_ok),
        stderr_str(&batch_ok)
    );

    // Failing --jsonl batch -> exit 1
    let bad_batch_path = td.path().join("batch_tr_fail.jsonl");
    let bad_line = r#"{"response":"Son cevap: 1999","steps":["Durum: test","Kontrol: yanlis"],"verifier_spec":{"kind":"ExactIntOrYear","expected":1923,"allow_year_suffix":false}}"#;
    fs::write(&bad_batch_path, format!("{line1}\n{bad_line}\n")).unwrap();
    let batch_fail = run_cli(&[
        "verify",
        "--jsonl",
        bad_batch_path.to_str().unwrap(),
        "--lang",
        "tr",
    ]);
    assert_eq!(batch_fail.status.code(), Some(1));
}

#[test]
fn test_filter_lang_tr() {
    let td = TempDirGuard::new("filter_tr");
    let in_path = td.path().join("in_tr.jsonl");
    let pass_path = td.path().join("pass_tr.jsonl");
    let reject_path = td.path().join("reject_tr.jsonl");

    // Generate a real verified TR JSONL sample via `gen` and pair it with a failing TR sample
    let gen_out = run_cli(&[
        "gen",
        "--count",
        "1",
        "--domain",
        "logic",
        "--mode",
        "rlvr",
        "--format",
        "jsonl",
        "--lang",
        "tr",
        "--seed",
        "17",
    ]);
    assert_eq!(gen_out.status.code(), Some(0));
    let good = stdout_str(&gen_out).trim().to_owned();
    let bad = r#"{"id":2,"response":"Son cevap: 9999","steps":["Tarih farkı: başlangıç 1900.","Tarih farkı: (1923 - 0) = 1923"],"verifier_spec":{"kind":"ExactIntOrYear","expected":1923,"allow_year_suffix":false}}"#;
    fs::write(&in_path, format!("{good}\n{bad}\n")).unwrap();

    let out = run_cli(&[
        "filter",
        "--input",
        in_path.to_str().unwrap(),
        "--out-pass",
        pass_path.to_str().unwrap(),
        "--out-reject",
        reject_path.to_str().unwrap(),
        "--lang",
        "tr",
    ]);
    assert_eq!(out.status.code(), Some(0), "stderr={}", stderr_str(&out));
    let report = parse_json_bytes(stdout_str(&out).trim().as_bytes()).unwrap();
    assert_eq!(report.get("total_records").and_then(JsonVal::as_i64), Some(2));
    assert_eq!(report.get("passed_records").and_then(JsonVal::as_i64), Some(1));
    assert_eq!(report.get("rejected_records").and_then(JsonVal::as_i64), Some(1));

    let passed_content = fs::read_to_string(&pass_path).unwrap();
    assert_eq!(passed_content.lines().count(), 1);
    assert!(passed_content.contains("\"lexq_verified\":true"));
    let rejected_content = fs::read_to_string(&reject_path).unwrap();
    assert_eq!(rejected_content.lines().count(), 1);
}

#[test]
fn test_eval_set_and_eval_score_tr_negative_id_and_abstention_fp() {
    let td = TempDirGuard::new("eval_tr");
    let gen_eval_path = td.path().join("gen_eval_tr.jsonl");

    // eval-set --lang tr (Logic & Ling both work without --pack in TR mode)
    let eval_set_out = run_cli(&[
        "eval-set",
        "--out",
        gen_eval_path.to_str().unwrap(),
        "--domain",
        "ling",
        "--per-family",
        "2",
        "--lang",
        "tr",
        "--seed",
        "77",
    ]);
    assert_eq!(
        eval_set_out.status.code(),
        Some(0),
        "stderr={}",
        stderr_str(&eval_set_out)
    );
    let summary = parse_json_bytes(stdout_str(&eval_set_out).trim().as_bytes()).unwrap();
    assert!(
        summary
            .get("total_items")
            .and_then(JsonVal::as_i64)
            .unwrap_or(0)
            >= 4
    );
    let eval_lines = fs::read_to_string(&gen_eval_path).unwrap();
    assert!(eval_lines.contains("Son cevap:") || eval_lines.contains("Soru:") || eval_lines.contains("Metin:"));

    // Custom eval-set + preds testing:
    // 1) negative id in preds is ignored (not cast as u64::MAX)
    // 2) Turkish false refusal on AbstentionCheck(should_abstain=false) & NliWithSpan(Supported) increments abstention_fp
    // 3) report-only eval-score returns exit 0 even when pass_rate < 1.0
    let custom_eval = td.path().join("custom_eval.jsonl");
    let custom_preds = td.path().join("custom_preds.jsonl");
    let eval_row_1 = r#"{"id":1,"pillar":"P4_rag","family":"rag_extractive_qa","difficulty_tier":2,"verifier_spec":{"kind":"AbstentionCheck","should_abstain":false,"expected_answer":"Ankara","aliases":[],"abstention_phrases":["metinde belirtilmemiştir"],"passage":"Başkent Ankara şehridir.","forbidden_leak_terms":[]}}"#;
    let eval_row_2 = r#"{"id":2,"pillar":"P4_rag","family":"rag_claim_verify","difficulty_tier":2,"verifier_spec":{"kind":"NliWithSpan","label":"Supported","passage":"İzmir Ege kıyısındadır.","gold_spans":["İzmir Ege kıyısındadır."],"max_span_chars":220,"max_passage_ratio":0.9,"forbidden_leak_terms":[]}}"#;
    fs::write(&custom_eval, format!("{eval_row_1}\n{eval_row_2}\n")).unwrap();

    let pred_neg = r#"{"id":-1,"response":"Son cevap: Ankara","steps":["Adım 1: test","Adım 2: test"]}"#;
    let pred_1 = r#"{"id":1,"response":"Son cevap: Metinde belirtilmemiştir.","steps":["Kontrol: bilgi bulunamadı.","Kontrol: çekin."]}"#;
    let pred_2 = r#"{"id":2,"response":"Karar: Belirtilmemiş | Kanıt: YOK","steps":["Kanıt: YOK","Kontrol: bilgi yetersiz."]}"#;
    fs::write(&custom_preds, format!("{pred_neg}\n{pred_1}\n{pred_2}\n")).unwrap();

    let score_out = run_cli(&[
        "eval-score",
        "--eval-set",
        custom_eval.to_str().unwrap(),
        "--preds",
        custom_preds.to_str().unwrap(),
        "--lang",
        "tr",
    ]);
    assert_eq!(
        score_out.status.code(),
        Some(0),
        "report-only eval-score must exit 0; stderr={}",
        stderr_str(&score_out)
    );
    let score_json = parse_json_bytes(stdout_str(&score_out).trim().as_bytes()).unwrap();
    assert_eq!(score_json.get("total").and_then(JsonVal::as_i64), Some(2));
    assert_eq!(score_json.get("scored").and_then(JsonVal::as_i64), Some(2));
    assert_eq!(
        score_json.get("abstention_fp").and_then(JsonVal::as_i64),
        Some(2)
    );

    // Negative id inside eval-set itself must be rejected with exit 2
    let neg_eval = td.path().join("neg_eval.jsonl");
    let neg_row = r#"{"id":-5,"pillar":"P1_logic","family":"drt_entity_state","difficulty_tier":1,"verifier_spec":{"kind":"ExactIntOrYear","expected":1}}"#;
    fs::write(&neg_eval, format!("{neg_row}\n")).unwrap();
    let neg_eval_out = run_cli(&[
        "eval-score",
        "--eval-set",
        neg_eval.to_str().unwrap(),
        "--preds",
        custom_preds.to_str().unwrap(),
    ]);
    assert_eq!(neg_eval_out.status.code(), Some(2));
}

#[test]
fn test_gen_audit_stream_pass_and_fail() {
    let td = TempDirGuard::new("gen_audit");
    let dir_ok = td.path().join("ok_jsonl");

    let out_ok = run_cli(&[
        "gen",
        "--out-dir",
        dir_ok.to_str().unwrap(),
        "--domain",
        "logic",
        "--mode",
        "rlvr",
        "--format",
        "jsonl",
        "--compress",
        "none",
        "--target-tokens",
        "600",
        "--seed",
        "42",
        "--audit",
    ]);
    assert_eq!(
        out_ok.status.code(),
        Some(0),
        "stdout={} stderr={}",
        stdout_str(&out_ok),
        stderr_str(&out_ok)
    );
    let man = parse_json_bytes(stdout_str(&out_ok).trim().as_bytes()).unwrap();
    assert!(
        man.get("total_samples")
            .and_then(JsonVal::as_i64)
            .unwrap_or(0)
            > 0
    );
    assert!(stderr_str(&out_ok).contains("audit shard_00000.jsonl:"));

    // TR jsonl stream + --audit
    let dir_tr = td.path().join("ok_tr_jsonl");
    let out_tr = run_cli(&[
        "gen",
        "--out-dir",
        dir_tr.to_str().unwrap(),
        "--domain",
        "logic",
        "--mode",
        "rlvr",
        "--format",
        "jsonl",
        "--compress",
        "none",
        "--lang",
        "tr",
        "--target-tokens",
        "600",
        "--seed",
        "99",
        "--audit",
    ]);
    assert_eq!(
        out_tr.status.code(),
        Some(0),
        "stdout={} stderr={}",
        stdout_str(&out_tr),
        stderr_str(&out_tr)
    );

    // ChatML + SFT without --verify-manifest has no companion verifier manifest -> audit fails with exit 1
    let dir_fail = td.path().join("fail_chatml_sft");
    let out_fail = run_cli(&[
        "gen",
        "--out-dir",
        dir_fail.to_str().unwrap(),
        "--domain",
        "logic",
        "--mode",
        "sft",
        "--format",
        "chatml",
        "--compress",
        "none",
        "--target-tokens",
        "400",
        "--seed",
        "7",
        "--audit",
    ]);
    assert_eq!(out_fail.status.code(), Some(1));
}

#[test]
fn test_depths_strict_validation_in_curriculum_and_depth_bench() {
    for bad in ["", "0", "2,0,4", "2,abc,4", "-1", "49", "2,,4"] {
        let out_curr = run_cli(&["episode-curriculum", "--count", "2", "--depths", bad]);
        assert_eq!(
            out_curr.status.code(),
            Some(2),
            "episode-curriculum --depths '{bad}' should return exit 2; stderr={}",
            stderr_str(&out_curr)
        );
        let out_bench = run_cli(&[
            "episode-depth-bench",
            "--per-depth",
            "1",
            "--depths",
            bad,
        ]);
        assert_eq!(
            out_bench.status.code(),
            Some(2),
            "episode-depth-bench --depths '{bad}' should return exit 2; stderr={}",
            stderr_str(&out_bench)
        );
    }
}

#[test]
fn test_episode_eval_report_only_exit_0() {
    let td = TempDirGuard::new("episode_eval_report_only");
    let gen_dir = td.path().join("eps");
    let gen_out = run_cli(&[
        "episode-gen",
        "--count",
        "2",
        "--out-dir",
        gen_dir.to_str().unwrap(),
        "--format",
        "jsonl",
        "--compress",
        "none",
        "--seed",
        "11",
    ]);
    assert_eq!(gen_out.status.code(), Some(0));
    let gen_man = parse_json_bytes(stdout_str(&gen_out).trim().as_bytes()).unwrap();
    let gold_path_str = gen_man
        .get("jsonl_path")
        .and_then(JsonVal::as_str)
        .expect("jsonl_path");
    let gold_path = PathBuf::from(gold_path_str);
    let gold_raw = fs::read_to_string(&gold_path).unwrap();
    let first_line = gold_raw.lines().next().unwrap();
    let ep_val = parse_json_bytes(first_line.as_bytes()).unwrap();
    let ep_id = ep_val.get("episode_id").and_then(JsonVal::as_str).unwrap();

    // Empty predictions for episode -> exact_iso_pass == 0, still returns exit 0
    let pred_path = td.path().join("preds.jsonl");
    fs::write(
        &pred_path,
        format!("{{\"episode_id\":\"{ep_id}\",\"entities\":[],\"facts\":[]}}\n"),
    )
    .unwrap();

    let eval_out = run_cli(&[
        "episode-eval",
        gold_path.to_str().unwrap(),
        pred_path.to_str().unwrap(),
    ]);
    assert_eq!(
        eval_out.status.code(),
        Some(0),
        "report-only episode-eval must exit 0; stderr={}",
        stderr_str(&eval_out)
    );
    let eval_json = parse_json_bytes(stdout_str(&eval_out).trim().as_bytes()).unwrap();
    assert_eq!(
        eval_json.get("exact_iso_pass").and_then(JsonVal::as_i64),
        Some(0)
    );
}

#[test]
fn test_io_and_write_failures_exit_code_3() {
    let td = TempDirGuard::new("io_failures");

    // Missing input files -> exit 3
    let missing = td.path().join("does_not_exist.jsonl");
    assert_eq!(
        run_cli(&["verify", "--jsonl", missing.to_str().unwrap()])
            .status
            .code(),
        Some(3)
    );
    assert_eq!(
        run_cli(&["pack-info", missing.to_str().unwrap()])
            .status
            .code(),
        Some(3)
    );
    assert_eq!(
        run_cli(&["episode-audit", missing.to_str().unwrap()])
            .status
            .code(),
        Some(3)
    );

    // eval-set --out pointing at an existing directory -> File::create fails -> exit 3
    let existing_dir = td.path().join("dir_target");
    fs::create_dir_all(&existing_dir).unwrap();
    let eval_set_err = run_cli(&[
        "eval-set",
        "--out",
        existing_dir.to_str().unwrap(),
        "--per-family",
        "1",
    ]);
    assert_eq!(eval_set_err.status.code(), Some(3));

    // episode-curriculum write failure -> exit 3
    let curr_dir = td.path().join("curr_fail");
    fs::create_dir_all(curr_dir.join("curriculum.jsonl")).unwrap();
    let curr_err = run_cli(&[
        "episode-curriculum",
        "--count",
        "2",
        "--out-dir",
        curr_dir.to_str().unwrap(),
    ]);
    assert_eq!(curr_err.status.code(), Some(3));

    // episode-bench write failure on jsonl (when jsonl target is pre-created as directory) -> exit 3
    let bench_dir = td.path().join("bench_fail");
    fs::create_dir_all(bench_dir.join("bench_shard_0000.jsonl")).unwrap();
    let bench_err = run_cli(&[
        "episode-bench",
        "--count",
        "4",
        "--out-dir",
        bench_dir.to_str().unwrap(),
    ]);
    assert_eq!(bench_err.status.code(), Some(3));

    // episode-fixture-pack write failure (when all_families.jsonl is pre-created as directory) -> exit 3
    let fix_dir = td.path().join("fix_fail");
    fs::create_dir_all(fix_dir.join("all_families.jsonl")).unwrap();
    let fix_err = run_cli(&[
        "episode-fixture-pack",
        "--out-dir",
        fix_dir.to_str().unwrap(),
    ]);
    assert_eq!(fix_err.status.code(), Some(3));
}
