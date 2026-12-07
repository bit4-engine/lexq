use core::fmt::Write as _;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use lexq_core::{
    Compression, CurriculumProfile, Domain, GenMode, KnowledgePack, OutputFormat, PackError,
};
use lexq_gen::miner::mine_hard_examples_with_pack;
use lexq_gen::{
    FilterConfig, GenerateConfig, MineConfig, filter_dataset, generate_batch_with_pack,
    generate_stream_with_pack,
};
use lexq_verify::{
    LexqErrorKind, VerifierSpec, VerifyScratch, compute_grpo_reward, parse_json_bytes,
    score_lexq_steps, verify_bytes, verify_with_steps, write_json_str,
};

static PACK_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<KnowledgePack>>>> = OnceLock::new();

fn get_cached_pack(path: &PathBuf) -> Result<Arc<KnowledgePack>, PackError> {
    let cache = PACK_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(p) = guard.get(path) {
            return Ok(Arc::clone(p));
        }
    let loaded = Arc::new(KnowledgePack::open(path)?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(path.clone(), Arc::clone(&loaded));
    }
    Ok(loaded)
}

fn alloc_c_str(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("{\"error\":\"interior nul byte\"}")
            .unwrap()
            .into_raw(),
    }
}

fn err_json(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 16);
    out.push_str("{\"error\":");
    write_json_str(&mut out, msg);
    out.push('}');
    out
}

fn pack_err_json(err: PackError) -> String {
    match err {
        PackError::UnsupportedInMilestone(m) => {
            format!("{{\"error\":\"UnsupportedInMilestone\",\"milestone_required\":{m}}}")
        }
        other => err_json(&other.to_string()),
    }
}

#[allow(unsafe_code)]
unsafe fn opt_c_str<'a>(ptr: *const c_char) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let cs = unsafe { CStr::from_ptr(ptr) };
    cs.to_str()
        .map(Some)
        .map_err(|_| "invalid UTF-8 argument".to_owned())
}

fn run_ffi<F: FnOnce() -> String>(f: F) -> *mut c_char {
    let res = std::panic::catch_unwind(AssertUnwindSafe(f));
    match res {
        Ok(s) => alloc_c_str(s),
        Err(_) => alloc_c_str("{\"error\":\"panic inside lexq-py FFI\"}".to_owned()),
    }
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_verify_response(
    response: *const c_char,
    spec_json: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(resp) = (match unsafe { opt_c_str(response) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("response pointer is NULL");
        };
        let Some(sj) = (match unsafe { opt_c_str(spec_json) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("spec_json pointer is NULL");
        };
        let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(e),
        };
        let mut scratch = VerifyScratch::new();
        verify_bytes(resp.as_bytes(), &spec, &mut scratch).to_json_string()
    })
}

/// # Safety
/// Callers must pass a valid NUL-terminated C string (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_verify_batch_jsonl(items_jsonl: *const c_char) -> *mut c_char {
    run_ffi(|| {
        let Some(raw) = (match unsafe { opt_c_str(items_jsonl) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("items_jsonl pointer is NULL");
        };

        let lines: Vec<&str> = raw.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let results: Vec<Result<String, String>> = lines
            .par_iter()
            .map_init(VerifyScratch::new, |scratch, line| {
                let val = parse_json_bytes(line.as_bytes()).map_err(|e| e.to_owned())?;
                let resp = val
                    .get("response")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "missing response field".to_owned())?;
                let spec_val = val
                    .get("verifier_spec")
                    .ok_or_else(|| "missing verifier_spec field".to_owned())?;
                let spec = VerifierSpec::from_json_val(spec_val).map_err(|e| e.to_owned())?;
                let steps: Option<Vec<&str>> = val
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect());
                let vr = verify_with_steps(resp.as_bytes(), steps.as_deref(), &spec, scratch);
                Ok(vr.to_json_string())
            })
            .collect();

        let mut out = String::with_capacity(lines.len() * 112 + 2);
        out.push('[');
        for (i, item) in results.into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            match item {
                Ok(j) => out.push_str(&j),
                Err(e) => out.push_str(&err_json(&e)),
            }
        }
        out.push(']');
        out
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_score_prm_json(
    steps_joined: *const c_char,
    spec_json: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let joined = match unsafe { opt_c_str(steps_joined) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };
        let spec = match unsafe { opt_c_str(spec_json) } {
            Ok(Some(sj)) if !sj.trim().is_empty() => match VerifierSpec::from_json_bytes(sj.as_bytes()) {
                Ok(s) => Some(s),
                Err(e) => return err_json(e),
            },
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let steps: Vec<&str> = joined
            .split("||")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        score_lexq_steps(&steps, spec.as_ref()).to_json_string()
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_compute_grpo_reward_json(
    response: *const c_char,
    spec_json: *const c_char,
    steps_joined: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(resp) = (match unsafe { opt_c_str(response) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("response pointer is NULL");
        };
        let Some(sj) = (match unsafe { opt_c_str(spec_json) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("spec_json pointer is NULL");
        };
        let joined = match unsafe { opt_c_str(steps_joined) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };

        let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(e),
        };
        let mut scratch = VerifyScratch::new();
        let verify = verify_bytes(resp.as_bytes(), &spec, &mut scratch);

        let steps: Vec<&str> = joined
            .split("||")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();

        let (reward, effective_prm, first_err, err_kind) = if !verify.format_ok {
            (0.0, 0.0, verify.first_error_step, verify.error_kind)
        } else if steps.len() >= 2 {
            let prm = score_lexq_steps(&steps, Some(&spec));
            let has_real_progress = prm.steps.iter().any(|s| {
                s.soundness >= 0.5 && s.progress > 0.2 && s.error_kind != LexqErrorKind::NoProgress
            });
            let eff_prm = if has_real_progress {
                prm.overall_score
            } else {
                0.0
            };
            let rew = compute_grpo_reward(&verify, &steps, &prm.steps, prm.overall_score);
            let ek = if let Some(idx) = prm.first_error_step {
                prm.steps
                    .get(idx)
                    .map(|s| s.error_kind)
                    .unwrap_or(verify.error_kind)
            } else {
                verify.error_kind
            };
            (rew, eff_prm, prm.first_error_step, ek)
        } else {
            let rew = compute_grpo_reward(&verify, &steps, &[], 0.0);
            (rew, 0.0, verify.first_error_step, verify.error_kind)
        };

        let mut out = String::with_capacity(160);
        let _ = write!(
            out,
            "{{\"reward\":{:.6},\"outcome_ok\":{},\"format_ok\":{},\"prm_score\":{:.4},\"first_error_step\":",
            reward, verify.outcome_ok, verify.format_ok, effective_prm
        );
        match first_err {
            Some(idx) => {
                let _ = write!(out, "{idx}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"error_kind\":");
        write_json_str(&mut out, err_kind.as_str());
        out.push('}');
        out
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    mode: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let dom_str = match unsafe { opt_c_str(domain) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "mixed",
            Err(e) => return err_json(&e),
        };
        let mode_str = match unsafe { opt_c_str(mode) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "pretrain",
            Err(e) => return err_json(&e),
        };
        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let Some(dom) = Domain::parse(dom_str) else {
            return err_json("invalid domain");
        };
        let Some(m) = GenMode::parse(mode_str) else {
            return err_json("invalid mode");
        };

        let cached_pack = match &ppath {
            Some(p) => match get_cached_pack(p) {
                Ok(arc) => Some(arc),
                Err(e) => return pack_err_json(e),
            },
            None => None,
        };

        let cfg = GenerateConfig {
            seed,
            shard_id,
            domain: dom,
            mode: m,
            pack_path: ppath,
            ..GenerateConfig::default()
        };

        match generate_batch_with_pack(&cfg, count, cached_pack.as_deref()) {
            Ok(samples) => {
                let mut out = String::with_capacity(samples.len() * 512);
                for (i, s) in samples.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    s.write_jsonl(&mut out);
                }
                out
            }
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_stream_json(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: *const c_char,
    format: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    compress: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(od) = (match unsafe { opt_c_str(out_dir) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("out_dir pointer is NULL");
        };
        let dom_str = match unsafe { opt_c_str(domain) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "mixed",
            Err(e) => return err_json(&e),
        };
        let fmt_str = match unsafe { opt_c_str(format) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "textbook",
            Err(e) => return err_json(&e),
        };
        let mode_str = match unsafe { opt_c_str(mode) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "pretrain",
            Err(e) => return err_json(&e),
        };
        let cur_str = match unsafe { opt_c_str(curriculum) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "balanced",
            Err(e) => return err_json(&e),
        };
        let comp_str = match unsafe { opt_c_str(compress) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "zstd",
            Err(e) => return err_json(&e),
        };
        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let Some(dom) = Domain::parse(dom_str) else {
            return err_json("invalid domain");
        };
        let Some(fmt) = OutputFormat::parse(fmt_str) else {
            return err_json("invalid format");
        };
        let Some(m) = GenMode::parse(mode_str) else {
            return err_json("invalid mode");
        };
        let Some(cur) = CurriculumProfile::parse(cur_str) else {
            return err_json("invalid curriculum");
        };
        let Some(comp) = Compression::parse(comp_str) else {
            return err_json("invalid compress");
        };

        let cached_pack = match &ppath {
            Some(p) => match get_cached_pack(p) {
                Ok(arc) => Some(arc),
                Err(e) => return pack_err_json(e),
            },
            None => None,
        };

        let cfg = GenerateConfig {
            seed,
            shard_id: start_shard_id,
            domain: dom,
            format: fmt,
            mode: m,
            curriculum: cur,
            compress: comp,
            out_dir: PathBuf::from(od),
            target_tokens,
            shard_tokens,
            pack_path: ppath,
            ..GenerateConfig::default()
        };

        match generate_stream_with_pack(&cfg, cached_pack.as_deref()) {
            Ok(manifest) => manifest.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_mine_hard_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: *const c_char,
    failed_domains_csv: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let rules = match unsafe { opt_c_str(failed_rules_csv) } {
            Ok(Some(s)) => s.to_owned(),
            Ok(None) => String::new(),
            Err(e) => return err_json(&e),
        };
        let doms = match unsafe { opt_c_str(failed_domains_csv) } {
            Ok(Some(s)) => s.to_owned(),
            Ok(None) => String::new(),
            Err(e) => return err_json(&e),
        };
        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let cached_pack = match &ppath {
            Some(p) => match get_cached_pack(p) {
                Ok(arc) => Some(arc),
                Err(e) => return pack_err_json(e),
            },
            None => None,
        };

        let cfg = MineConfig {
            seed,
            shard_id,
            count,
            failed_rules_csv: rules,
            failed_domains_csv: doms,
            pack_path: ppath,
        };

        match mine_hard_examples_with_pack(&cfg, cached_pack.as_deref()) {
            Ok(samples) => {
                let mut out = String::with_capacity(samples.len() * 512);
                for (i, s) in samples.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    s.write_jsonl(&mut out);
                }
                out
            }
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_filter_dataset_json(
    input_path: *const c_char,
    out_pass: *const c_char,
    out_reject: *const c_char,
    min_prm: f64,
    reject_first_error: i32,
    max_records: usize,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(inp) = (match unsafe { opt_c_str(input_path) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("input_path pointer is NULL");
        };
        let Some(passp) = (match unsafe { opt_c_str(out_pass) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("out_pass pointer is NULL");
        };
        let rejp = match unsafe { opt_c_str(out_reject) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };
        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let cfg = FilterConfig {
            input_path: PathBuf::from(inp),
            out_pass_path: PathBuf::from(passp),
            out_reject_path: rejp,
            min_prm,
            reject_first_error: reject_first_error != 0,
            max_records: if max_records == 0 {
                None
            } else {
                Some(max_records)
            },
            pack_path: ppath,
        };

        match filter_dataset(&cfg) {
            Ok(report) => report.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass a valid NUL-terminated C string (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_pack_info_json(pack_path: *const c_char) -> *mut c_char {
    run_ffi(|| {
        let Some(pp) = (match unsafe { opt_c_str(pack_path) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("pack_path pointer is NULL");
        };
        match get_cached_pack(&PathBuf::from(pp)) {
            Ok(pack) => pack.pack_info_json(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// `ptr` must be a non-NULL pointer previously returned by `lexq_*` C-ABI functions (or NULL for a no-op).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_free_str(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}
