use core::fmt::Write as _;
use core::hash::BuildHasherDefault;
use std::collections::{BTreeMap, HashMap, HashSet};

use lexq_core::{
    AnswerStyle, DifficultyTier, FamilyId, IdentityHasher, Pillar, TraceStyle, prompt_fingerprint,
};
use lexq_verify::write_json_str;

use crate::sample::SyntheticSample;

pub const DEDUP_HALF_WINDOW: usize = 2_000_000;
pub const AUTO_FREEZE_CONSECUTIVE_REJECTS: u32 = 500;
pub const GLOBAL_REJECT_LIMIT: u32 = 5_000;

#[derive(Debug, Clone)]
pub struct StreamManifest {
    pub out_dir: String,
    pub total_samples: u64,
    pub total_approx_tokens: u64,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub dedup_hash: &'static str,
    pub dedup_rejects: u64,
    pub quota_rejects: u64,
    pub verify_rejects: u64,
    pub dedup_rejects_by_family: BTreeMap<String, u64>,
    pub verify_rejects_by_family: BTreeMap<String, u64>,
    pub frozen_families: Vec<String>,
    pub stopped_early: bool,
    pub stop_reason: Option<String>,
    pub pack_version: Option<u32>,
    pub pack_payload_xxh3_64: Option<String>,
    pub shards: Vec<String>,
    pub verify_shards: Vec<String>,
    pub by_pillar: BTreeMap<String, u64>,
    pub by_family: BTreeMap<String, u64>,
    pub by_tier: BTreeMap<String, u64>,
    pub by_answer_style: BTreeMap<String, u64>,
    pub by_style: BTreeMap<String, u64>,
}

impl StreamManifest {
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n  \"out_dir\": ");
        write_json_str(&mut out, &self.out_dir);
        let _ = writeln!(out, ",\n  \"total_samples\": {},", self.total_samples);
        let _ = writeln!(out, "  \"total_approx_tokens\": {},", self.total_approx_tokens);
        let _ = writeln!(out, "  \"elapsed_secs\": {:.4},", self.elapsed_secs);
        let _ = writeln!(out, "  \"tokens_per_sec\": {:.2},", self.tokens_per_sec);
        let _ = writeln!(out, "  \"dedup_hash\": \"{}\",", self.dedup_hash);
        let _ = writeln!(out, "  \"dedup_rejects\": {},", self.dedup_rejects);
        let _ = writeln!(out, "  \"quota_rejects\": {},", self.quota_rejects);
        let _ = writeln!(out, "  \"verify_rejects\": {},", self.verify_rejects);

        out.push_str("  \"dedup_rejects_by_family\": ");
        write_u64_map(&mut out, &self.dedup_rejects_by_family);
        out.push_str(",\n  \"verify_rejects_by_family\": ");
        write_u64_map(&mut out, &self.verify_rejects_by_family);
        out.push_str(",\n  \"frozen_families\": [");
        for (i, f) in self.frozen_families.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, f);
        }
        let _ = writeln!(out, "],\n  \"stopped_early\": {},", self.stopped_early);
        out.push_str("  \"stop_reason\": ");
        match &self.stop_reason {
            Some(r) => write_json_str(&mut out, r),
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"pack_version\": ");
        match self.pack_version {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"pack_payload_xxh3_64\": ");
        match &self.pack_payload_xxh3_64 {
            Some(h) => write_json_str(&mut out, h),
            None => out.push_str("null"),
        }
        out.push_str(",\n  \"shards\": [");
        for (i, s) in self.shards.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, s);
        }
        out.push_str("],\n  \"verify_shards\": [");
        for (i, s) in self.verify_shards.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write_json_str(&mut out, s);
        }
        out.push_str("],\n  \"by_pillar\": ");
        write_u64_map(&mut out, &self.by_pillar);
        out.push_str(",\n  \"by_family\": ");
        write_u64_map(&mut out, &self.by_family);
        out.push_str(",\n  \"by_tier\": ");
        write_u64_map(&mut out, &self.by_tier);
        out.push_str(",\n  \"by_answer_style\": ");
        write_u64_map(&mut out, &self.by_answer_style);
        out.push_str(",\n  \"by_style\": ");
        write_u64_map(&mut out, &self.by_style);
        out.push_str("\n}\n");
        out
    }
}

fn write_u64_map(out: &mut String, map: &BTreeMap<String, u64>) {
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_json_str(out, k);
        let _ = write!(out, ": {v}");
    }
    out.push('}');
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectOutcome {
    Accepted,
    DedupReject,
    QuotaReject,
}

pub struct QuotaTracker {
    cur_hashes: HashSet<u64, BuildHasherDefault<IdentityHasher>>,
    prev_hashes: HashSet<u64, BuildHasherDefault<IdentityHasher>>,
    bucket_counts: HashMap<(u8, u8, u16), u64>,
    max_per_bucket: u64,
    pub dedup_rejects: u64,
    pub quota_rejects: u64,
    pub verify_rejects: u64,
    pub dedup_rejects_by_family: [u64; FamilyId::COUNT],
    pub verify_rejects_by_family: [u64; FamilyId::COUNT],
    pub consecutive_rejects_by_family: [u32; FamilyId::COUNT],
    pub global_consecutive_rejects: u32,
    pub frozen_mask: u32,
    pub frozen_families: Vec<FamilyId>,
    pub active_family_mask: u32,
}

impl QuotaTracker {
    pub fn new(est_samples: u64, active_families: &[FamilyId]) -> Self {
        let mut active_mask = 0u32;
        for f in active_families {
            active_mask |= 1u32 << f.index();
        }
        Self {
            cur_hashes: HashSet::with_hasher(BuildHasherDefault::default()),
            prev_hashes: HashSet::with_hasher(BuildHasherDefault::default()),
            bucket_counts: HashMap::new(),
            max_per_bucket: (est_samples / 45).max(1_000),
            dedup_rejects: 0,
            quota_rejects: 0,
            verify_rejects: 0,
            dedup_rejects_by_family: [0; FamilyId::COUNT],
            verify_rejects_by_family: [0; FamilyId::COUNT],
            consecutive_rejects_by_family: [0; FamilyId::COUNT],
            global_consecutive_rejects: 0,
            frozen_mask: 0,
            frozen_families: Vec::new(),
            active_family_mask: active_mask,
        }
    }

    pub fn try_accept(&mut self, sample: &SyntheticSample) -> RejectOutcome {
        let f_idx = sample.family.index();
        let fp = prompt_fingerprint(&sample.prompt);

        if self.cur_hashes.contains(&fp) || self.prev_hashes.contains(&fp) {
            self.dedup_rejects += 1;
            self.dedup_rejects_by_family[f_idx] += 1;
            self.record_family_reject(sample.family);
            return RejectOutcome::DedupReject;
        }

        let bucket_key = (
            sample.family as u8,
            sample.difficulty_tier.as_u8(),
            sample.template_id,
        );
        let cnt = self.bucket_counts.entry(bucket_key).or_insert(0);
        if *cnt >= self.max_per_bucket {
            self.quota_rejects += 1;
            self.record_family_reject(sample.family);
            return RejectOutcome::QuotaReject;
        }

        *cnt += 1;
        if self.cur_hashes.len() >= DEDUP_HALF_WINDOW {
            self.prev_hashes = core::mem::take(&mut self.cur_hashes);
        }
        self.cur_hashes.insert(fp);
        self.consecutive_rejects_by_family[f_idx] = 0;
        self.global_consecutive_rejects = 0;
        RejectOutcome::Accepted
    }

    pub fn record_verify_reject(&mut self, family: FamilyId, count: u32) {
        if count == 0 {
            return;
        }
        let idx = family.index();
        self.verify_rejects += count as u64;
        self.verify_rejects_by_family[idx] += count as u64;
        for _ in 0..count {
            self.record_family_reject(family);
        }
    }

    fn record_family_reject(&mut self, family: FamilyId) {
        let idx = family.index();
        self.consecutive_rejects_by_family[idx] =
            self.consecutive_rejects_by_family[idx].saturating_add(1);
        self.global_consecutive_rejects = self.global_consecutive_rejects.saturating_add(1);

        if self.consecutive_rejects_by_family[idx] >= AUTO_FREEZE_CONSECUTIVE_REJECTS
            && (self.frozen_mask & (1u32 << idx)) == 0
        {
            self.frozen_mask |= 1u32 << idx;
            self.frozen_families.push(family);
        }
    }

    pub fn check_stop_reason(&self) -> Option<&'static str> {
        if (self.active_family_mask & !self.frozen_mask) == 0 {
            Some("all_families_frozen")
        } else if self.global_consecutive_rejects >= GLOBAL_REJECT_LIMIT {
            Some("global_reject_limit")
        } else {
            None
        }
    }
}

pub fn telemetry_init(
    by_pillar: &mut BTreeMap<String, u64>,
    by_family: &mut BTreeMap<String, u64>,
    by_tier: &mut BTreeMap<String, u64>,
    by_answer_style: &mut BTreeMap<String, u64>,
    by_style: &mut BTreeMap<String, u64>,
    sample: &SyntheticSample,
) {
    *by_pillar
        .entry(sample.pillar.as_wire().to_owned())
        .or_insert(0) += 1;
    *by_family
        .entry(sample.family.as_str().to_owned())
        .or_insert(0) += 1;
    *by_tier
        .entry(sample.difficulty_tier.manifest_key().to_owned())
        .or_insert(0) += 1;
    *by_answer_style
        .entry(sample.answer_style.as_str().to_owned())
        .or_insert(0) += 1;
    *by_style
        .entry(sample.style.as_str().to_owned())
        .or_insert(0) += 1;
}

pub fn pillar_counts_init() -> BTreeMap<String, u64> {
    let m = BTreeMap::new();
    for p in Pillar::ALL {
        let _ = p;
    }
    m
}

pub fn tier_counts_init() -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for t in DifficultyTier::ALL {
        m.insert(t.manifest_key().to_owned(), 0);
    }
    m
}

pub fn answer_style_counts_init() -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for a in AnswerStyle::ALL {
        m.insert(a.as_str().to_owned(), 0);
    }
    m
}

pub fn trace_style_counts_init() -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for s in TraceStyle::ALL {
        m.insert(s.as_str().to_owned(), 0);
    }
    m
}
