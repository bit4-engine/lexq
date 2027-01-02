use core::fmt::Write as _;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use lexq_core::{
    Compression, ContrastKind, CurriculumProfile, DifficultyTier, Domain, EpisodeSplitMode,
    EpisodeViewMask, FamilyId, GenMode, KnowledgePack, Lang, OutputFormat, PackError, PackSplit,
    WorldEpisode, decode_episode_bin, prompt_fingerprint, write_lxep_file,
};
use lexq_gen::curriculum::{CurriculumSpec, generate_curriculum_episodes};
use lexq_gen::filter::filter_dataset_lang;
use lexq_gen::miner::{
    generate_drill_with_index_lang, mine_hard_examples_with_pack_and_index,
    mine_hard_examples_with_pack_and_index_lang,
};
use lexq_gen::{
    AuditConfig, DrillConfig, EpisodeFamily, EpisodeGenConfig, FilterConfig, GenerateConfig,
    LessonConfig, MineConfig, PackGenIndex, audit_dataset_with_mode, audit_dataset_with_mode_lang,
    filter_dataset, generate_batch_with_pack_and_index, generate_drill_with_index,
    generate_episode_batch, generate_lesson_batch_with_pack_and_index,
    generate_lesson_batch_with_packs, generate_lesson_stream_with_pack_and_index,
    generate_lesson_stream_with_packs, generate_stream_with_pack_and_index,
};
use lexq_verify::{
    JsonVal, LexqErrorKind, SemanticIsoOptions, VariantEval, VerifierSpec, VerifyScratch,
    audit_world_episode, compute_grpo_reward_for_spec, diagnose_and_coach,
    diagnose_and_coach_lang, parse_json_bytes, score_lexq_steps, score_lexq_steps_lang,
    score_twin_probe, verify_bytes, verify_bytes_lang, verify_semantic_state_isomorphic,
    verify_with_steps, verify_with_steps_lang, write_json_str,
};

type PackCacheKey = (PathBuf, u64, u128, u8);
type CachedPackEntry = (Arc<KnowledgePack>, Arc<PackGenIndex>);
static PACK_CACHE: OnceLock<Mutex<HashMap<PackCacheKey, CachedPackEntry>>> = OnceLock::new();

#[inline]
const fn split_discriminant(split: PackSplit) -> u8 {
    match split {
        PackSplit::All => 0,
        PackSplit::Train => 1,
        PackSplit::Eval => 2,
    }
}

fn pack_cache_key(path: &PathBuf, split: PackSplit) -> Result<PackCacheKey, PackError> {
    let meta = std::fs::metadata(path)?;
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Ok((canon, meta.len(), modified_ns, split_discriminant(split)))
}

fn get_cached_pack_and_index_for_split(
    path: &PathBuf,
    split: PackSplit,
) -> Result<CachedPackEntry, PackError> {
    let key = pack_cache_key(path, split)?;
    let cache = PACK_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.get(&key) {
            return Ok((Arc::clone(&entry.0), Arc::clone(&entry.1)));
        }
    }
    let loaded = Arc::new(KnowledgePack::open(path)?);
    let idx = Arc::new(PackGenIndex::build_with_split(&loaded, split));
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 12 {
            guard.clear();
        }
        guard.insert(key, (Arc::clone(&loaded), Arc::clone(&idx)));
    }
    Ok((loaded, idx))
}

fn get_cached_pack_and_index(path: &PathBuf) -> Result<CachedPackEntry, PackError> {
    get_cached_pack_and_index_for_split(path, PackSplit::All)
}

fn get_cached_pack(path: &PathBuf) -> Result<Arc<KnowledgePack>, PackError> {
    get_cached_pack_and_index(path).map(|(p, _)| p)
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

fn parse_steps_input(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[')
        && let Ok(JsonVal::Array(arr)) = parse_json_bytes(trimmed.as_bytes())
    {
        return arr
            .into_iter()
            .filter_map(|v| match v {
                JsonVal::Str(s) => {
                    let t = s.trim().to_owned();
                    (!t.is_empty()).then_some(t)
                }
                _ => None,
            })
            .collect();
    }
    trimmed
        .split("||")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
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

        let owned_steps = parse_steps_input(joined);
        let step_refs: Vec<&str> = owned_steps.iter().map(String::as_str).collect();
        score_lexq_steps(&step_refs, spec.as_ref()).to_json_string()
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
        let owned_steps = parse_steps_input(joined);
        let steps: Vec<&str> = owned_steps.iter().map(String::as_str).collect();

        let mut scratch = VerifyScratch::new();
        let verify = verify_with_steps(
            resp.as_bytes(),
            (!steps.is_empty()).then_some(steps.as_slice()),
            &spec,
            &mut scratch,
        );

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
            let rew = compute_grpo_reward_for_spec(&verify, &spec, &steps, &prm.steps, prm.overall_score);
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
            let rew = compute_grpo_reward_for_spec(&verify, &spec, &steps, &[], 0.0);
            let eff_prm = if spec.is_direct_output() && verify.outcome_ok && steps.is_empty() {
                1.0
            } else {
                0.0
            };
            (rew, eff_prm, verify.first_error_step, verify.error_kind)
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

fn parse_families_csv(raw: &str) -> Result<Vec<FamilyId>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some(fam) = FamilyId::parse(tok) else {
            return Err(format!("invalid family: {tok}"));
        };
        if !out.contains(&fam) {
            out.push(fam);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn generate_jsonl_inner(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    split: *const c_char,
    pack_path: *const c_char,
) -> String {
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
    let cur_str = match unsafe { opt_c_str(curriculum) } {
        Ok(Some(s)) if !s.trim().is_empty() => s,
        Ok(_) => "balanced",
        Err(e) => return err_json(&e),
    };
    let tiers_raw = match unsafe { opt_c_str(tiers_csv) } {
        Ok(Some(s)) => s,
        Ok(None) => "",
        Err(e) => return err_json(&e),
    };
    let fams_raw = match unsafe { opt_c_str(families_csv) } {
        Ok(Some(s)) => s,
        Ok(None) => "",
        Err(e) => return err_json(&e),
    };
    let split_str = match unsafe { opt_c_str(split) } {
        Ok(Some(s)) if !s.trim().is_empty() => s,
        Ok(_) => "all",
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
    let Some(cur) = CurriculumProfile::parse(cur_str) else {
        return err_json("invalid curriculum");
    };
    let Some(sp) = PackSplit::parse(split_str) else {
        return err_json("invalid split");
    };
    let tier_mask = match CurriculumProfile::parse_tier_mask_csv(tiers_raw) {
        Ok(tm) => tm,
        Err(e) => return err_json(e),
    };
    let families = match parse_families_csv(fams_raw) {
        Ok(fs) => fs,
        Err(e) => return err_json(&e),
    };

    let cached = match &ppath {
        Some(p) => match get_cached_pack_and_index_for_split(p, sp) {
            Ok(entry) => Some(entry),
            Err(e) => return pack_err_json(e),
        },
        None => None,
    };

    let cfg = GenerateConfig {
        seed,
        shard_id,
        domain: dom,
        mode: m,
        curriculum: cur,
        tier_mask,
        families,
        pack_path: ppath,
        split: sp,
        ..GenerateConfig::default()
    };

    let p_ref = cached.as_ref().map(|e| e.0.as_ref());
    let i_ref = cached.as_ref().map(|e| e.1.as_ref());
    match generate_batch_with_pack_and_index(&cfg, count, p_ref, i_ref) {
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
    run_ffi(|| unsafe {
        generate_jsonl_inner(
            seed,
            shard_id,
            count,
            domain,
            mode,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            pack_path,
        )
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_jsonl_ex(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| unsafe {
        generate_jsonl_inner(
            seed,
            shard_id,
            count,
            domain,
            mode,
            curriculum,
            tiers_csv,
            families_csv,
            core::ptr::null(),
            pack_path,
        )
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_jsonl_v2(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    split: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| unsafe {
        generate_jsonl_inner(
            seed,
            shard_id,
            count,
            domain,
            mode,
            curriculum,
            tiers_csv,
            families_csv,
            split,
            pack_path,
        )
    })
}

#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn generate_stream_inner(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: *const c_char,
    format: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    split: *const c_char,
    compress: *const c_char,
    pack_path: *const c_char,
) -> String {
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
    let tiers_raw = match unsafe { opt_c_str(tiers_csv) } {
        Ok(Some(s)) => s,
        Ok(None) => "",
        Err(e) => return err_json(&e),
    };
    let fams_raw = match unsafe { opt_c_str(families_csv) } {
        Ok(Some(s)) => s,
        Ok(None) => "",
        Err(e) => return err_json(&e),
    };
    let split_str = match unsafe { opt_c_str(split) } {
        Ok(Some(s)) if !s.trim().is_empty() => s,
        Ok(_) => "all",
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
    let Some(sp) = PackSplit::parse(split_str) else {
        return err_json("invalid split");
    };
    let tier_mask = match CurriculumProfile::parse_tier_mask_csv(tiers_raw) {
        Ok(tm) => tm,
        Err(e) => return err_json(e),
    };
    let families = match parse_families_csv(fams_raw) {
        Ok(fs) => fs,
        Err(e) => return err_json(&e),
    };
    let Some(comp) = Compression::parse(comp_str) else {
        return err_json("invalid compress");
    };

    let cached = match &ppath {
        Some(p) => match get_cached_pack_and_index_for_split(p, sp) {
            Ok(entry) => Some(entry),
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
        tier_mask,
        families,
        compress: comp,
        out_dir: PathBuf::from(od),
        target_tokens,
        shard_tokens,
        pack_path: ppath,
        split: sp,
        ..GenerateConfig::default()
    };

    let p_ref = cached.as_ref().map(|e| e.0.as_ref());
    let i_ref = cached.as_ref().map(|e| e.1.as_ref());
    match generate_stream_with_pack_and_index(&cfg, p_ref, i_ref) {
        Ok(manifest) => manifest.to_json_string(),
        Err(e) => pack_err_json(e),
    }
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
    run_ffi(|| unsafe {
        generate_stream_inner(
            out_dir,
            seed,
            start_shard_id,
            target_tokens,
            shard_tokens,
            domain,
            format,
            mode,
            curriculum,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            compress,
            pack_path,
        )
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_stream_json_ex(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: *const c_char,
    format: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    compress: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| unsafe {
        generate_stream_inner(
            out_dir,
            seed,
            start_shard_id,
            target_tokens,
            shard_tokens,
            domain,
            format,
            mode,
            curriculum,
            tiers_csv,
            families_csv,
            core::ptr::null(),
            compress,
            pack_path,
        )
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_stream_json_v2(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: *const c_char,
    format: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    split: *const c_char,
    compress: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| unsafe {
        generate_stream_inner(
            out_dir,
            seed,
            start_shard_id,
            target_tokens,
            shard_tokens,
            domain,
            format,
            mode,
            curriculum,
            tiers_csv,
            families_csv,
            split,
            compress,
            pack_path,
        )
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_audit_dataset_json(
    input_path: *const c_char,
    mode: *const c_char,
    verify_manifest: *const c_char,
    max_records: usize,
) -> *mut c_char {
    run_ffi(|| {
        let Some(inp) = (match unsafe { opt_c_str(input_path) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("input_path pointer is NULL");
        };
        let parsed_mode = match unsafe { opt_c_str(mode) } {
            Ok(Some(s)) if !s.trim().is_empty() => match GenMode::parse(s) {
                Some(m) => Some(m),
                None => return err_json("invalid mode"),
            },
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };
        let vman = match unsafe { opt_c_str(verify_manifest) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };
        let cfg = AuditConfig {
            input_path: PathBuf::from(inp),
            max_records: if max_records == 0 {
                None
            } else {
                Some(max_records)
            },
        };
        match audit_dataset_with_mode(&cfg, parsed_mode, vman.as_deref()) {
            Ok(report) => report.to_json_string(),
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

        let cached = match &ppath {
            Some(p) => match get_cached_pack_and_index(p) {
                Ok(entry) => Some(entry),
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

        let p_ref = cached.as_ref().map(|e| e.0.as_ref());
        let i_ref = cached.as_ref().map(|e| e.1.as_ref());
        match mine_hard_examples_with_pack_and_index(&cfg, p_ref, i_ref) {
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
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_diagnose_and_coach_json(
    response: *const c_char,
    steps_json_or_joined: *const c_char,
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
        let steps_raw = match unsafe { opt_c_str(steps_json_or_joined) } {
            Ok(Some(s)) => s.trim(),
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };

        let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(e),
        };

        let owned_steps: Vec<String> = if steps_raw.starts_with('[') {
            match parse_json_bytes(steps_raw.as_bytes()) {
                Ok(JsonVal::Array(arr)) => arr
                    .into_iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect(),
                _ => Vec::new(),
            }
        } else {
            steps_raw
                .split("||")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        };
        let step_refs: Vec<&str> = owned_steps.iter().map(String::as_str).collect();
        let hint = diagnose_and_coach(
            resp,
            if step_refs.is_empty() {
                None
            } else {
                Some(&step_refs)
            },
            &spec,
        );
        hint.to_json_string()
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_drill_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    family: *const c_char,
    tier: u8,
    mode: *const c_char,
    exclude_fps_csv: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(fam_s) = (match unsafe { opt_c_str(family) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("family pointer is NULL or empty");
        };
        let Some(fam) = FamilyId::parse(fam_s) else {
            return err_json("invalid family");
        };
        let Some(t) = DifficultyTier::from_u8(tier) else {
            return err_json("invalid difficulty tier (expected 1..=5)");
        };
        let mode_str = match unsafe { opt_c_str(mode) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "rlvr",
            Err(e) => return err_json(&e),
        };
        let Some(m) = GenMode::parse(mode_str) else {
            return err_json("invalid mode");
        };
        let ex_csv = match unsafe { opt_c_str(exclude_fps_csv) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };
        let exclude_prompt_fps: Vec<u64> = ex_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<u64>().ok())
            .collect();

        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let cached = match &ppath {
            Some(p) => match get_cached_pack_and_index(p) {
                Ok(entry) => Some(entry),
                Err(e) => return pack_err_json(e),
            },
            None => None,
        };

        let cfg = DrillConfig {
            family: fam,
            tier: t,
            count,
            seed,
            shard_id,
            mode: m,
            exclude_prompt_fps,
            pack_path: ppath,
        };
        let p_ref = cached.as_ref().map(|e| e.0.as_ref());
        let i_ref = cached.as_ref().map(|e| e.1.as_ref());

        match generate_drill_with_index(&cfg, p_ref, i_ref) {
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
pub unsafe extern "C" fn lexq_generate_lessons_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    split: *const c_char,
    core_first: u8,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let split_str = match unsafe { opt_c_str(split) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "all",
            Err(e) => return err_json(&e),
        };
        let Some(sp) = PackSplit::parse(split_str) else {
            return err_json("invalid split");
        };
        let Some(pp) = (match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("pack_path is required for lesson generation");
        };
        let cached = match get_cached_pack_and_index_for_split(&pp, sp) {
            Ok(entry) => entry,
            Err(e) => return pack_err_json(e),
        };
        let cfg = LessonConfig {
            seed,
            shard_id,
            split: sp,
            core_first: core_first != 0,
            pack_path: Some(pp),
            ..LessonConfig::default()
        };
        match generate_lesson_batch_with_pack_and_index(
            &cfg,
            count,
            cached.0.as_ref(),
            Some(cached.1.as_ref()),
        ) {
            Ok(lessons) => {
                let mut out = String::with_capacity(lessons.len() * 2048);
                for (i, l) in lessons.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    out.push_str(&l.to_jsonl_line());
                }
                out
            }
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(clippy::too_many_arguments, unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_lesson_stream_json(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    split: *const c_char,
    core_first: u8,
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
        let split_str = match unsafe { opt_c_str(split) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "all",
            Err(e) => return err_json(&e),
        };
        let comp_str = match unsafe { opt_c_str(compress) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "zstd",
            Err(e) => return err_json(&e),
        };
        let Some(sp) = PackSplit::parse(split_str) else {
            return err_json("invalid split");
        };
        let Some(comp) = Compression::parse(comp_str) else {
            return err_json("invalid compress");
        };
        let Some(pp) = (match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("pack_path is required for lesson stream generation");
        };
        let cached = match get_cached_pack_and_index_for_split(&pp, sp) {
            Ok(entry) => entry,
            Err(e) => return pack_err_json(e),
        };
        let cfg = LessonConfig {
            seed,
            shard_id: start_shard_id,
            split: sp,
            lang: Lang::En,
            compress: comp,
            out_dir: PathBuf::from(od),
            target_tokens,
            shard_tokens,
            core_first: core_first != 0,
            pack_path: Some(pp),
            bridge_pack_path: None,
        };
        match generate_lesson_stream_with_pack_and_index(
            &cfg,
            cached.0.as_ref(),
            Some(cached.1.as_ref()),
        ) {
            Ok(manifest) => manifest.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_verify_response_lang(
    response: *const c_char,
    spec_json: *const c_char,
    lang: *const c_char,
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
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
        };
        let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(&format!("invalid spec_json: {e}")),
        };
        let mut scratch = VerifyScratch::new();
        verify_bytes_lang(resp.as_bytes(), &spec, lg, &mut scratch).to_json_string()
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_score_prm_lang_json(
    steps_json: *const c_char,
    spec_json: *const c_char,
    lang: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let joined = match unsafe { opt_c_str(steps_json) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
        };
        let spec = match unsafe { opt_c_str(spec_json) } {
            Ok(Some(raw)) if !raw.trim().is_empty() => match VerifierSpec::from_json_bytes(raw.as_bytes()) {
                Ok(sp) => Some(sp),
                Err(e) => return err_json(&format!("invalid spec_json: {e}")),
            },
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };
        let owned_steps = parse_steps_input(joined);
        let steps: Vec<&str> = owned_steps.iter().map(String::as_str).collect();
        score_lexq_steps_lang(&steps, spec.as_ref(), lg).to_json_string()
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_compute_grpo_reward_lang_json(
    response: *const c_char,
    spec_json: *const c_char,
    steps_json: *const c_char,
    lang: *const c_char,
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
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
        };
        let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(&format!("invalid spec_json: {e}")),
        };
        let joined = match unsafe { opt_c_str(steps_json) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };
        let step_owned = parse_steps_input(joined);
        let step_refs: Vec<&str> = step_owned.iter().map(String::as_str).collect();
        let step_opt = (!step_refs.is_empty()).then_some(step_refs.as_slice());
        let mut scratch = VerifyScratch::new();
        let vr = verify_with_steps_lang(resp.as_bytes(), step_opt, &spec, lg, &mut scratch);

        let (reward, eff_prm, first_err, err_kind) = if !vr.format_ok {
            (0.0, 0.0, vr.first_error_step, vr.error_kind)
        } else if step_refs.len() >= 2 {
            let prm = score_lexq_steps_lang(&step_refs, Some(&spec), lg);
            let has_real_progress = prm.steps.iter().any(|s| {
                s.soundness >= 0.5 && s.progress > 0.2 && s.error_kind != LexqErrorKind::NoProgress
            });
            let ep = if has_real_progress {
                prm.overall_score
            } else {
                0.0
            };
            let rew = compute_grpo_reward_for_spec(&vr, &spec, &step_refs, &prm.steps, prm.overall_score);
            let ek = if let Some(idx) = prm.first_error_step {
                prm.steps
                    .get(idx)
                    .map(|s| s.error_kind)
                    .unwrap_or(vr.error_kind)
            } else {
                vr.error_kind
            };
            (rew, ep, prm.first_error_step, ek)
        } else {
            let rew = compute_grpo_reward_for_spec(&vr, &spec, &step_refs, &[], 0.0);
            let ep = if spec.is_direct_output() && vr.outcome_ok && step_refs.is_empty() {
                1.0
            } else {
                0.0
            };
            (rew, ep, vr.first_error_step, vr.error_kind)
        };

        let mut out = String::with_capacity(192);
        let _ = write!(
            out,
            "{{\"reward\":{reward:.6},\"outcome_ok\":{},\"format_ok\":{},\"prm_score\":{eff_prm:.4},\"first_error_step\":",
            vr.outcome_ok, vr.format_ok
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
pub unsafe extern "C" fn lexq_diagnose_and_coach_lang_json(
    response: *const c_char,
    steps_json: *const c_char,
    spec_json: *const c_char,
    lang: *const c_char,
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
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
        };
        let spec = match VerifierSpec::from_json_bytes(sj.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(&format!("invalid spec_json: {e}")),
        };
        let joined = match unsafe { opt_c_str(steps_json) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };
        let step_owned = parse_steps_input(joined);
        let step_refs: Vec<&str> = step_owned.iter().map(String::as_str).collect();
        diagnose_and_coach_lang(
            resp,
            (!step_refs.is_empty()).then_some(step_refs.as_slice()),
            &spec,
            lg,
        )
        .to_json_string()
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_verify_batch_jsonl_lang(
    items_jsonl: *const c_char,
    lang: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(raw) = (match unsafe { opt_c_str(items_jsonl) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("items_jsonl pointer is NULL");
        };
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(default_lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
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
                let item_lg = match val.get("lang").and_then(|v| v.as_str()) {
                    Some(s) if !s.trim().is_empty() => {
                        Lang::parse(s).ok_or_else(|| "invalid lang (expected en|tr)".to_owned())?
                    }
                    _ => default_lg,
                };
                let steps: Option<Vec<&str>> = val
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect());
                let vr = verify_with_steps_lang(
                    resp.as_bytes(),
                    steps.as_deref(),
                    &spec,
                    item_lg,
                    scratch,
                );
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
pub unsafe extern "C" fn lexq_mine_hard_jsonl_lang(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: *const c_char,
    failed_domains_csv: *const c_char,
    lang: *const c_char,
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
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
        };
        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let cached = match &ppath {
            Some(p) => match get_cached_pack_and_index(p) {
                Ok(entry) => Some(entry),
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

        let p_ref = cached.as_ref().map(|e| e.0.as_ref());
        let i_ref = cached.as_ref().map(|e| e.1.as_ref());
        match mine_hard_examples_with_pack_and_index_lang(&cfg, p_ref, i_ref, lg) {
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
pub unsafe extern "C" fn lexq_filter_dataset_lang_json(
    input_path: *const c_char,
    out_pass: *const c_char,
    out_reject: *const c_char,
    min_prm: f64,
    reject_first_error: i32,
    max_records: usize,
    lang: *const c_char,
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
        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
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

        match filter_dataset_lang(&cfg, lg) {
            Ok(report) => report.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_drill_jsonl_lang(
    seed: u64,
    shard_id: u32,
    count: usize,
    family: *const c_char,
    tier: u8,
    mode: *const c_char,
    exclude_fps_csv: *const c_char,
    lang: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(fam_s) = (match unsafe { opt_c_str(family) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("family pointer is NULL or empty");
        };
        let Some(fam) = FamilyId::parse(fam_s) else {
            return err_json("invalid family");
        };
        let Some(t) = DifficultyTier::from_u8(tier) else {
            return err_json("invalid difficulty tier (expected 1..=5)");
        };
        let mode_str = match unsafe { opt_c_str(mode) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "rlvr",
            Err(e) => return err_json(&e),
        };
        let Some(m) = GenMode::parse(mode_str) else {
            return err_json("invalid mode");
        };
        let ex_csv = match unsafe { opt_c_str(exclude_fps_csv) } {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(e) => return err_json(&e),
        };
        let exclude_prompt_fps: Vec<u64> = ex_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<u64>().ok())
            .collect();

        let lang_str = match unsafe { opt_c_str(lang) } {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => "en",
            Err(e) => return err_json(&e),
        };
        let Some(lg) = Lang::parse(lang_str) else {
            return err_json("invalid lang (expected en|tr)");
        };
        let ppath = match unsafe { opt_c_str(pack_path) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };

        let cached = match &ppath {
            Some(p) => match get_cached_pack_and_index(p) {
                Ok(entry) => Some(entry),
                Err(e) => return pack_err_json(e),
            },
            None => None,
        };

        let cfg = DrillConfig {
            family: fam,
            tier: t,
            count,
            seed,
            shard_id,
            mode: m,
            exclude_prompt_fps,
            pack_path: ppath,
        };
        let p_ref = cached.as_ref().map(|e| e.0.as_ref());
        let i_ref = cached.as_ref().map(|e| e.1.as_ref());

        match generate_drill_with_index_lang(&cfg, p_ref, i_ref, lg) {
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
#[allow(clippy::too_many_arguments, unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_jsonl_v3(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    split: *const c_char,
    lang: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let dom_s = match unsafe { opt_c_str(domain) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "mixed", Err(e) => return err_json(&e) };
        let mode_s = match unsafe { opt_c_str(mode) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "pretrain", Err(e) => return err_json(&e) };
        let cur_s = match unsafe { opt_c_str(curriculum) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "balanced", Err(e) => return err_json(&e) };
        let tiers_s = match unsafe { opt_c_str(tiers_csv) } { Ok(Some(s)) => s, Ok(None) => "", Err(e) => return err_json(&e) };
        let fams_s = match unsafe { opt_c_str(families_csv) } { Ok(Some(s)) => s, Ok(None) => "", Err(e) => return err_json(&e) };
        let split_s = match unsafe { opt_c_str(split) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "all", Err(e) => return err_json(&e) };
        let lang_s = match unsafe { opt_c_str(lang) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "en", Err(e) => return err_json(&e) };
        let ppath = match unsafe { opt_c_str(pack_path) } { Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)), Ok(_) => None, Err(e) => return err_json(&e) };

        let (Some(dom), Some(m), Some(cur), Some(sp), Some(lg)) = (
            Domain::parse(dom_s), GenMode::parse(mode_s), CurriculumProfile::parse(cur_s),
            PackSplit::parse(split_s), Lang::parse(lang_s),
        ) else {
            return err_json("invalid domain/mode/curriculum/split/lang");
        };
        let tier_mask = match CurriculumProfile::parse_tier_mask_csv(tiers_s) { Ok(tm) => tm, Err(e) => return err_json(e) };
        let families = match parse_families_csv(fams_s) { Ok(fs) => fs, Err(e) => return err_json(&e) };
        let cached = match &ppath {
            Some(p) => match get_cached_pack_and_index_for_split(p, sp) { Ok(e) => Some(e), Err(e) => return pack_err_json(e) },
            None => None,
        };
        let cfg = GenerateConfig {
            seed, shard_id, domain: dom, mode: m, curriculum: cur, tier_mask, families,
            split: sp, lang: lg, pack_path: ppath, ..GenerateConfig::default()
        };
        match generate_batch_with_pack_and_index(&cfg, count, cached.as_ref().map(|e| e.0.as_ref()), cached.as_ref().map(|e| e.1.as_ref())) {
            Ok(samples) => {
                let mut out = String::with_capacity(samples.len() * 512);
                for (i, s) in samples.iter().enumerate() {
                    if i > 0 { out.push('\n'); }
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
#[allow(clippy::too_many_arguments, unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_stream_json_v3(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: *const c_char,
    format: *const c_char,
    mode: *const c_char,
    curriculum: *const c_char,
    tiers_csv: *const c_char,
    families_csv: *const c_char,
    split: *const c_char,
    lang: *const c_char,
    compress: *const c_char,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(od) = (match unsafe { opt_c_str(out_dir) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("out_dir pointer is NULL");
        };
        let dom_s = match unsafe { opt_c_str(domain) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "mixed", Err(e) => return err_json(&e) };
        let fmt_s = match unsafe { opt_c_str(format) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "textbook", Err(e) => return err_json(&e) };
        let mode_s = match unsafe { opt_c_str(mode) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "pretrain", Err(e) => return err_json(&e) };
        let cur_s = match unsafe { opt_c_str(curriculum) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "balanced", Err(e) => return err_json(&e) };
        let tiers_s = match unsafe { opt_c_str(tiers_csv) } { Ok(Some(s)) => s, Ok(None) => "", Err(e) => return err_json(&e) };
        let fams_s = match unsafe { opt_c_str(families_csv) } { Ok(Some(s)) => s, Ok(None) => "", Err(e) => return err_json(&e) };
        let split_s = match unsafe { opt_c_str(split) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "all", Err(e) => return err_json(&e) };
        let lang_s = match unsafe { opt_c_str(lang) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "en", Err(e) => return err_json(&e) };
        let comp_s = match unsafe { opt_c_str(compress) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "zstd", Err(e) => return err_json(&e) };
        let ppath = match unsafe { opt_c_str(pack_path) } { Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)), Ok(_) => None, Err(e) => return err_json(&e) };

        let (Some(dom), Some(fmt), Some(m), Some(cur), Some(sp), Some(lg), Some(comp)) = (
            Domain::parse(dom_s), OutputFormat::parse(fmt_s), GenMode::parse(mode_s),
            CurriculumProfile::parse(cur_s), PackSplit::parse(split_s), Lang::parse(lang_s),
            Compression::parse(comp_s),
        ) else {
            return err_json("invalid stream configuration argument");
        };
        let tier_mask = match CurriculumProfile::parse_tier_mask_csv(tiers_s) { Ok(tm) => tm, Err(e) => return err_json(e) };
        let families = match parse_families_csv(fams_s) { Ok(fs) => fs, Err(e) => return err_json(&e) };
        let cached = match &ppath {
            Some(p) => match get_cached_pack_and_index_for_split(p, sp) { Ok(e) => Some(e), Err(e) => return pack_err_json(e) },
            None => None,
        };
        let cfg = GenerateConfig {
            seed, shard_id: start_shard_id, domain: dom, format: fmt, mode: m, curriculum: cur,
            tier_mask, families, compress: comp, out_dir: PathBuf::from(od), target_tokens,
            shard_tokens, pack_path: ppath, split: sp, lang: lg, ..GenerateConfig::default()
        };
        match generate_stream_with_pack_and_index(&cfg, cached.as_ref().map(|e| e.0.as_ref()), cached.as_ref().map(|e| e.1.as_ref())) {
            Ok(man) => man.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_audit_dataset_lang_json(
    input_path: *const c_char,
    mode: *const c_char,
    verify_manifest: *const c_char,
    max_records: usize,
    lang: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(inp) = (match unsafe { opt_c_str(input_path) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("input_path pointer is NULL");
        };
        let m_opt = match unsafe { opt_c_str(mode) } {
            Ok(Some(s)) if !s.trim().is_empty() => match GenMode::parse(s) { Some(m) => Some(m), None => return err_json("invalid mode") },
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };
        let vm_opt = match unsafe { opt_c_str(verify_manifest) } {
            Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Ok(_) => None,
            Err(e) => return err_json(&e),
        };
        let lang_s = match unsafe { opt_c_str(lang) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "en", Err(e) => return err_json(&e) };
        let Some(lg) = Lang::parse(lang_s) else { return err_json("invalid lang (expected en|tr)"); };
        let cfg = AuditConfig {
            input_path: PathBuf::from(inp),
            max_records: (max_records > 0).then_some(max_records),
        };
        match audit_dataset_with_mode_lang(&cfg, m_opt, vm_opt.as_deref(), lg) {
            Ok(rep) => rep.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(clippy::too_many_arguments, unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_lessons_jsonl_v2(
    seed: u64,
    shard_id: u32,
    count: usize,
    split: *const c_char,
    lang: *const c_char,
    core_first: u8,
    pack_path: *const c_char,
    bridge_pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let split_s = match unsafe { opt_c_str(split) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "all", Err(e) => return err_json(&e) };
        let lang_s = match unsafe { opt_c_str(lang) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "en", Err(e) => return err_json(&e) };
        let (Some(sp), Some(lg)) = (PackSplit::parse(split_s), Lang::parse(lang_s)) else { return err_json("invalid split/lang"); };
        let Some(pp) = (match unsafe { opt_c_str(pack_path) } { Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)), Ok(_) => None, Err(e) => return err_json(&e) }) else {
            return err_json("pack_path is required");
        };
        let bp = match unsafe { opt_c_str(bridge_pack_path) } { Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)), Ok(_) => None, Err(e) => return err_json(&e) };
        let cached = match get_cached_pack_and_index_for_split(&pp, sp) { Ok(e) => e, Err(e) => return pack_err_json(e) };
        let bridge_cached = match &bp {
            Some(p) => match get_cached_pack_and_index_for_split(p, sp) { Ok(e) => Some(e), Err(e) => return pack_err_json(e) },
            None => None,
        };
        let cfg = LessonConfig {
            seed, shard_id, split: sp, lang: lg, core_first: core_first != 0,
            pack_path: Some(pp), bridge_pack_path: bp, ..LessonConfig::default()
        };
        match generate_lesson_batch_with_packs(&cfg, count, cached.0.as_ref(), Some(cached.1.as_ref()), bridge_cached.as_ref().map(|e| e.0.as_ref())) {
            Ok(lessons) => {
                let mut out = String::with_capacity(lessons.len() * 2048);
                for (i, l) in lessons.iter().enumerate() {
                    if i > 0 { out.push('\n'); }
                    out.push_str(&l.to_jsonl_line());
                }
                out
            }
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(clippy::too_many_arguments, unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_lesson_stream_json_v2(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    split: *const c_char,
    lang: *const c_char,
    core_first: u8,
    compress: *const c_char,
    pack_path: *const c_char,
    bridge_pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(od) = (match unsafe { opt_c_str(out_dir) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("out_dir pointer is NULL");
        };
        let split_s = match unsafe { opt_c_str(split) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "all", Err(e) => return err_json(&e) };
        let lang_s = match unsafe { opt_c_str(lang) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "en", Err(e) => return err_json(&e) };
        let comp_s = match unsafe { opt_c_str(compress) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "zstd", Err(e) => return err_json(&e) };
        let (Some(sp), Some(lg), Some(comp)) = (PackSplit::parse(split_s), Lang::parse(lang_s), Compression::parse(comp_s)) else {
            return err_json("invalid split/lang/compress");
        };
        let Some(pp) = (match unsafe { opt_c_str(pack_path) } { Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)), Ok(_) => None, Err(e) => return err_json(&e) }) else {
            return err_json("pack_path is required");
        };
        let bp = match unsafe { opt_c_str(bridge_pack_path) } { Ok(Some(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)), Ok(_) => None, Err(e) => return err_json(&e) };
        let cached = match get_cached_pack_and_index_for_split(&pp, sp) { Ok(e) => e, Err(e) => return pack_err_json(e) };
        let bridge_cached = match &bp {
            Some(p) => match get_cached_pack_and_index_for_split(p, sp) { Ok(e) => Some(e), Err(e) => return pack_err_json(e) },
            None => None,
        };
        let cfg = LessonConfig {
            seed, shard_id: start_shard_id, split: sp, lang: lg, compress: comp,
            out_dir: PathBuf::from(od), target_tokens, shard_tokens, core_first: core_first != 0,
            pack_path: Some(pp), bridge_pack_path: bp,
        };
        match generate_lesson_stream_with_packs(&cfg, cached.0.as_ref(), Some(cached.1.as_ref()), bridge_cached.as_ref().map(|e| e.0.as_ref())) {
            Ok(man) => man.to_json_string(),
            Err(e) => pack_err_json(e),
        }
    })
}

/// # Safety
/// Callers must pass a valid NUL-terminated C string (or NULL).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_prompt_fingerprint(prompt: *const c_char) -> u64 {
    match unsafe { opt_c_str(prompt) } {
        Ok(Some(s)) => prompt_fingerprint(s),
        _ => 0,
    }
}

fn parse_ep_view_ffi(s: &str) -> Option<EpisodeViewMask> {
    match s.trim().to_ascii_lowercase().as_str() {
        "full" | "" => Some(EpisodeViewMask::FULL),
        "surfaces_only" => Some(EpisodeViewMask::SURFACES_ONLY),
        "surfaces_outcomes" | "surfaces_and_outcomes" => Some(EpisodeViewMask::SURFACES_AND_OUTCOMES),
        "surfaces_spans" | "surfaces_and_spans" => Some(EpisodeViewMask::SURFACES_AND_SPANS),
        "hide_events" | "surfaces_and_states_hide_events" => {
            Some(EpisodeViewMask::SURFACES_AND_STATES_HIDE_EVENTS)
        }
        _ => None,
    }
}

fn parse_ep_split_mode_ffi(s: &str) -> Option<EpisodeSplitMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "group" | "group_random" | "" => Some(EpisodeSplitMode::GroupRandom),
        "compound_ood" | "mcd" => Some(EpisodeSplitMode::CompoundOod),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_episodes_ffi(
    seed: u64,
    shard_id: u32,
    count: usize,
    families_csv: Option<&str>,
    split_s: &str,
    split_mode_s: &str,
    view_s: &str,
    include_contrasts: bool,
    pack_path: Option<&str>,
) -> Result<Vec<WorldEpisode>, String> {
    let families = match families_csv {
        Some(csv) => EpisodeFamily::parse_csv(csv)?,
        None => Vec::new(),
    };
    let split = PackSplit::parse(split_s).ok_or_else(|| format!("invalid split: {split_s}"))?;
    let split_mode = parse_ep_split_mode_ffi(split_mode_s)
        .ok_or_else(|| format!("invalid split_mode: {split_mode_s}"))?;
    let view_mask =
        parse_ep_view_ffi(view_s).ok_or_else(|| format!("invalid view_mask: {view_s}"))?;
    let cfg = EpisodeGenConfig {
        seed,
        shard_id,
        count,
        split,
        split_mode,
        families,
        view_mask,
        include_contrasts,
        min_steps: None,
        max_steps: None,
    };
    let cached = match pack_path {
        Some(p) if !p.trim().is_empty() => {
            let pb = PathBuf::from(p);
            Some(get_cached_pack_and_index_for_split(&pb, split).map_err(|e| e.to_string())?)
        }
        _ => None,
    };
    Ok(generate_episode_batch(
        &cfg,
        cached.as_ref().map(|e| e.0.as_ref()),
        cached.as_ref().map(|e| e.1.as_ref()),
    ))
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_episodes_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    families_csv: *const c_char,
    split: *const c_char,
    split_mode: *const c_char,
    view_mask: *const c_char,
    include_contrasts: u8,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let fam_s = match unsafe { opt_c_str(families_csv) } { Ok(v) => v, Err(e) => return err_json(&e) };
        let sp_s = match unsafe { opt_c_str(split) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "all", Err(e) => return err_json(&e) };
        let sm_s = match unsafe { opt_c_str(split_mode) } { Ok(Some(s)) => s, Ok(_) => "group", Err(e) => return err_json(&e) };
        let vm_s = match unsafe { opt_c_str(view_mask) } { Ok(Some(s)) => s, Ok(_) => "full", Err(e) => return err_json(&e) };
        let pp_s = match unsafe { opt_c_str(pack_path) } { Ok(v) => v, Err(e) => return err_json(&e) };
        let eps = match build_episodes_ffi(seed, shard_id, count, fam_s, sp_s, sm_s, vm_s, include_contrasts != 0, pp_s) {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        };
        let mut out = String::with_capacity(eps.len() * 512);
        for (i, ep) in eps.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            ep.write_jsonl(&mut out);
        }
        out
    })
}

/// # Safety
/// Callers must pass valid NUL-terminated C strings (or NULL) and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_write_episodes_lxep(
    out_path: *const c_char,
    seed: u64,
    shard_id: u32,
    count: usize,
    families_csv: *const c_char,
    split: *const c_char,
    split_mode: *const c_char,
    view_mask: *const c_char,
    include_contrasts: u8,
    pack_path: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(op) = (match unsafe { opt_c_str(out_path) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("out_path pointer is NULL");
        };
        let fam_s = match unsafe { opt_c_str(families_csv) } { Ok(v) => v, Err(e) => return err_json(&e) };
        let sp_s = match unsafe { opt_c_str(split) } { Ok(Some(s)) if !s.trim().is_empty() => s, Ok(_) => "all", Err(e) => return err_json(&e) };
        let sm_s = match unsafe { opt_c_str(split_mode) } { Ok(Some(s)) => s, Ok(_) => "group", Err(e) => return err_json(&e) };
        let vm_s = match unsafe { opt_c_str(view_mask) } { Ok(Some(s)) => s, Ok(_) => "full", Err(e) => return err_json(&e) };
        let pp_s = match unsafe { opt_c_str(pack_path) } { Ok(v) => v, Err(e) => return err_json(&e) };
        let eps = match build_episodes_ffi(seed, shard_id, count, fam_s, sp_s, sm_s, vm_s, include_contrasts != 0, pp_s) {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        };
        let pb = PathBuf::from(op);
        if let Some(parent) = pb.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            return err_json(&e.to_string());
        }
        if let Err(e) = write_lxep_file(&pb, &eps) {
            return err_json(&e.to_string());
        }
        let mut out = String::with_capacity(128);
        out.push_str("{\"path\":");
        write_json_str(&mut out, op);
        let _ = write!(out, ",\"count\":{}}}", eps.len());
        out
    })
}

/// # Safety
/// Callers must pass a valid readable pointer `ptr` of length `len` and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_decode_episode_bin_json(
    ptr: *const u8,
    len: usize,
) -> *mut c_char {
    run_ffi(|| {
        if ptr.is_null() {
            return err_json("record pointer is NULL");
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        match decode_episode_bin(slice) {
            Ok(ep) => ep.to_jsonl_line(),
            Err(e) => err_json(&e.to_string()),
        }
    })
}

/// # Safety
/// Callers must pass a valid NUL-terminated C string and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_audit_episode_json(episode_json: *const c_char) -> *mut c_char {
    run_ffi(|| {
        let Some(raw) = (match unsafe { opt_c_str(episode_json) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("episode_json pointer is NULL");
        };
        let ep = match WorldEpisode::from_jsonl_line(raw) {
            Ok(e) => e,
            Err(e) => return err_json(&e),
        };
        let res = audit_world_episode(&ep);
        let mut out = String::with_capacity(128);
        let _ = write!(out, "{{\"ok\":{},\"errors\":[", if res.ok { "true" } else { "false" });
        for (i, err) in res.errors.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_str(&mut out, err);
        }
        out.push_str("]}");
        out
    })
}

fn wrap_entities_facts_json(ent: &JsonVal, facts: &JsonVal) -> Result<WorldEpisode, String> {
    let mut wrapped = String::from(
        "{\"schema_version\":1,\"episode_id\":\"0\",\"episode_group_id\":\"1\",\"producer\":\"ffi\",\"domain_id\":\"ffi\",\"compound_tags\":[],\"entities\":",
    );
    lexq_core::write_json_val(&mut wrapped, ent);
    wrapped.push_str(",\"facts\":");
    lexq_core::write_json_val(&mut wrapped, facts);
    wrapped.push_str(
        ",\"events\":[],\"observations\":[],\"beliefs\":[],\"info_trace\":[],\"surfaces\":[],\"queries\":[],\"contrasts\":[],\"descriptive_hints\":null,\"domain_ext\":null}",
    );
    WorldEpisode::from_jsonl_line(&wrapped)
}

/// # Safety
/// Callers must pass a valid NUL-terminated C string and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_verify_semantic_iso_json(payload_json: *const c_char) -> *mut c_char {
    run_ffi(|| {
        let Some(raw) = (match unsafe { opt_c_str(payload_json) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("payload_json pointer is NULL");
        };
        let v = match parse_json_bytes(raw.as_bytes()) {
            Ok(val) => val,
            Err(e) => return err_json(e),
        };
        let (Some(ge), Some(gf), Some(pe), Some(pf)) = (
            v.get("gold_entities"),
            v.get("gold_facts"),
            v.get("pred_entities"),
            v.get("pred_facts"),
        ) else {
            return err_json("payload requires gold_entities, gold_facts, pred_entities, pred_facts");
        };
        let gold = match wrap_entities_facts_json(ge, gf) { Ok(e) => e, Err(e) => return err_json(&e) };
        let pred = match wrap_entities_facts_json(pe, pf) { Ok(e) => e, Err(e) => return err_json(&e) };
        let opts = SemanticIsoOptions {
            check_bitemporal: v.get("check_bitemporal").and_then(JsonVal::as_bool).unwrap_or(true),
            check_source_reliability: v.get("check_source_reliability").and_then(JsonVal::as_bool).unwrap_or(true),
            check_evidentiality: v.get("check_evidentiality").and_then(JsonVal::as_bool).unwrap_or(true),
            max_backtrack_steps: 50_000,
        };
        let res = verify_semantic_state_isomorphic(&gold.entities, &gold.facts, &pred.entities, &pred.facts, opts);
        let mut out = String::with_capacity(256);
        let _ = write!(out, "{{\"matched\":{},\"entity_mapping\":[", if res.matched { "true" } else { "false" });
        for (i, (p, g)) in res.entity_mapping.iter().enumerate() {
            if i > 0 { out.push(','); }
            let _ = write!(out, "[{p},{g}]");
        }
        out.push_str("],\"anchored_mismatches\":[");
        for (i, m) in res.anchored_mismatches.iter().enumerate() {
            if i > 0 { out.push(','); }
            write_json_str(&mut out, m);
        }
        let _ = write!(out, "],\"epistemic_mismatches\":{},\"reason\":", res.epistemic_mismatches);
        match res.reason {
            Some(ref r) => write_json_str(&mut out, r),
            None => out.push_str("null"),
        }
        out.push('}');
        out
    })
}

/// # Safety
/// Callers must pass a valid NUL-terminated C string and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_score_twin_probe_json(payload_json: *const c_char) -> *mut c_char {
    run_ffi(|| {
        let Some(raw) = (match unsafe { opt_c_str(payload_json) } { Ok(v) => v, Err(e) => return err_json(&e) }) else {
            return err_json("payload_json pointer is NULL");
        };
        let v = match parse_json_bytes(raw.as_bytes()) {
            Ok(val) => val,
            Err(e) => return err_json(e),
        };
        let orig_ok = match v.get("orig_ok").and_then(JsonVal::as_bool) {
            Some(b) => b,
            None => return err_json("missing bool orig_ok"),
        };
        let Some(arr) = v.get("variants").and_then(JsonVal::as_array) else {
            return err_json("missing variants array");
        };
        let mut variants = Vec::with_capacity(arr.len());
        for item in arr {
            let ep_id = match item.get("episode_id") {
                Some(JsonVal::Str(s)) => s.parse::<u64>().ok(),
                Some(JsonVal::Int(n)) if *n >= 0 => Some(*n as u64),
                _ => None,
            }.unwrap_or(0);
            let Some(kind_s) = item.get("kind").and_then(JsonVal::as_str) else {
                return err_json("variant missing kind string");
            };
            let kind = match ContrastKind::parse(kind_s) {
                Ok(k) => k,
                Err(e) => return err_json(&e),
            };
            let matched_own_gold = item.get("matched_own_gold").and_then(JsonVal::as_bool).unwrap_or(false);
            let matched_orig_gold = item.get("matched_orig_gold").and_then(JsonVal::as_bool).unwrap_or(false);
            variants.push(VariantEval { episode_id: ep_id, kind, matched_own_gold, matched_orig_gold });
        }
        let s = score_twin_probe(orig_ok, &variants);
        format!(
            "{{\"orig_ok\":{},\"paraphrase_passed\":{},\"paraphrase_total\":{},\"counterfactual_passed\":{},\"counterfactual_total\":{},\"counterfactual_frozen_on_orig\":{},\"strict_twin_pass\":{}}}",
            if s.orig_ok { "true" } else { "false" },
            s.paraphrase_passed,
            s.paraphrase_total,
            s.counterfactual_passed,
            s.counterfactual_total,
            s.counterfactual_frozen_on_orig,
            if s.strict_twin_pass { "true" } else { "false" },
        )
    })
}

/// # Safety
/// Callers must pass a valid NUL-terminated JSON string and free the returned pointer with `lexq_free_str`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexq_generate_curriculum_episodes_jsonl(
    spec_json: *const c_char,
) -> *mut c_char {
    run_ffi(|| {
        let Some(raw) = (match unsafe { opt_c_str(spec_json) } {
            Ok(v) => v,
            Err(e) => return err_json(&e),
        }) else {
            return err_json("spec_json pointer is NULL");
        };
        let spec = match CurriculumSpec::from_json_bytes(raw.as_bytes()) {
            Ok(s) => s,
            Err(e) => return err_json(&e),
        };
        let (eps, report) = generate_curriculum_episodes(&spec);
        let mut jsonl = String::with_capacity(eps.len().saturating_mul(512));
        for ep in &eps {
            jsonl.push_str(&ep.to_jsonl_line());
            jsonl.push('\n');
        }
        let mut out = String::with_capacity(jsonl.len() + 512);
        out.push_str("{\"episodes_jsonl\":");
        write_json_str(&mut out, &jsonl);
        out.push_str(",\"report\":");
        out.push_str(&report.to_json_string());
        out.push('}');
        out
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
