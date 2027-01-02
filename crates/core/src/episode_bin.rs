//! Zero-copy `.lxep` binary shard codec for [`WorldEpisode`] records.
//!
//! Layout (all little-endian):
//! - Header: 64 bytes (`magic = "LXEP"`, `format_version = 1`, `schema_version = 1`,
//!   `endian_bom = 0x0102_0304`, counts, offsets, `payload_xxh3_64`).
//! - Index table: `episode_count * 40` bytes starting at byte 64.
//! - Payload: concatenated binary-encoded [`WorldEpisode`] records starting at `payload_offset`.
//!
//! Pure safe Rust (`unsafe_code = "deny"`), WASM-safe core; filesystem helpers are gated behind
//! `#[cfg(not(target_arch = "wasm32"))]`.

use core::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use xxhash_rust::xxh3::xxh3_64;

use crate::episode::{
    AnchorMode, BeliefRec, BitemporalSpan, CandidateQuery, ContrastKind, ContrastLink,
    CountPrecision, DescriptiveHints, EntityNode, EpistemicStatus, EpisodeQuery, EpisodeViewMask,
    EventRec, Evidentiality, FactRec, InfoStepRec, InfoStepRole, MentionKind, Modality,
    ObservationMode, ObservationRec, Polarity, QueryKind, RevisionKind, SemanticValue,
    SourceReliability, SpanTarget, SurfaceRealization, Tense, TextSpan, TimePoint, VarEntropy,
    VisibilitySpec, WORLD_EPISODE_SCHEMA_VERSION, WorldEpisode,
};
use crate::json::JsonVal;
use crate::types::Lang;

pub const LXEP_MAGIC: [u8; 4] = *b"LXEP";
pub const LXEP_FORMAT_VERSION: u32 = 1;
pub const LXEP_ENDIAN_BOM: u32 = 0x0102_0304;
pub const LXEP_HEADER_LEN: usize = 64;
pub const LXEP_INDEX_ENTRY_LEN: usize = 40;
const MAX_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LxepError {
    Io(String),
    TooSmall,
    BadMagic,
    UnsupportedFormatVersion(u32),
    UnsupportedSchemaVersion(u16),
    UnsupportedEndianness,
    ChecksumMismatch,
    OutOfBounds,
    InvalidTag(&'static str, u8),
    InvalidUtf8,
    TrailingBytes,
    Overflow,
    NonFiniteFloat,
    ZeroDenominator,
}

impl fmt::Display for LxepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LxepError::Io(msg) => write!(f, "LXEP I/O error: {msg}"),
            LxepError::TooSmall => write!(f, "LXEP buffer smaller than header or index"),
            LxepError::BadMagic => write!(f, "bad LXEP magic (expected LXEP)"),
            LxepError::UnsupportedFormatVersion(v) => {
                write!(f, "unsupported LXEP format version: {v}")
            }
            LxepError::UnsupportedSchemaVersion(v) => {
                write!(f, "unsupported WorldEpisode schema version: {v}")
            }
            LxepError::UnsupportedEndianness => write!(f, "unsupported LXEP endianness"),
            LxepError::ChecksumMismatch => write!(f, "LXEP payload xxh3_64 checksum mismatch"),
            LxepError::OutOfBounds => write!(f, "LXEP offset or length out of bounds"),
            LxepError::InvalidTag(kind, tag) => write!(f, "invalid LXEP {kind} tag: {tag}"),
            LxepError::InvalidUtf8 => write!(f, "invalid UTF-8 string in LXEP record"),
            LxepError::TrailingBytes => write!(f, "trailing bytes in LXEP record"),
            LxepError::Overflow => write!(f, "arithmetic overflow validating LXEP bounds"),
            LxepError::NonFiniteFloat => write!(f, "non-finite float in LXEP record"),
            LxepError::ZeroDenominator => write!(f, "zero rational denominator in LXEP record"),
        }
    }
}

impl std::error::Error for LxepError {}

#[cfg(not(target_arch = "wasm32"))]
impl From<std::io::Error> for LxepError {
    fn from(err: std::io::Error) -> Self {
        LxepError::Io(err.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LxepHeader {
    pub magic: [u8; 4],
    pub format_version: u32,
    pub schema_version: u16,
    pub flags: u16,
    pub endian_bom: u32,
    pub episode_count: u64,
    pub index_offset: u64,
    pub payload_offset: u64,
    pub payload_len: u64,
    pub payload_xxh3_64: u64,
    pub reserved: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LxepIndexEntry {
    pub episode_id: u64,
    pub episode_group_id: u64,
    pub compound_sig: u64,
    pub record_offset: u64,
    pub record_len: u32,
    pub surface_count: u16,
    pub entity_count: u16,
}

// -----------------------------------------------------------------------------
// Safe little-endian encoder / decoder primitives
// -----------------------------------------------------------------------------

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_i128(&mut self, v: i128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_str(&mut self, s: &str) -> Result<(), LxepError> {
        let len: u32 = u32::try_from(s.len()).map_err(|_| LxepError::Overflow)?;
        self.write_u32(len);
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }

    #[inline]
    fn write_opt_str(&mut self, s: Option<&str>) -> Result<(), LxepError> {
        match s {
            Some(txt) => {
                self.write_u8(1);
                self.write_str(txt)?;
            }
            None => self.write_u8(0),
        }
        Ok(())
    }

    #[inline]
    fn write_opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(n) => {
                self.write_u8(1);
                self.write_u32(n);
            }
            None => self.write_u8(0),
        }
    }

    #[inline]
    fn write_opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(f) => {
                self.write_u8(1);
                self.write_f64(f);
            }
            None => self.write_u8(0),
        }
    }

    fn write_vec<T>(
        &mut self,
        items: &[T],
        mut f: impl FnMut(&mut Self, &T) -> Result<(), LxepError>,
    ) -> Result<(), LxepError> {
        let len: u32 = u32::try_from(items.len()).map_err(|_| LxepError::Overflow)?;
        self.write_u32(len);
        for item in items {
            f(self, item)?;
        }
        Ok(())
    }
}

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], LxepError> {
        let end = self.pos.checked_add(n).ok_or(LxepError::Overflow)?;
        if end > self.bytes.len() {
            return Err(LxepError::OutOfBounds);
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, LxepError> {
        Ok(self.take(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool, LxepError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(LxepError::InvalidTag("bool", t)),
        }
    }

    fn read_u16(&mut self) -> Result<u16, LxepError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, LxepError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, LxepError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, LxepError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i128(&mut self) -> Result<i128, LxepError> {
        let b = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(i128::from_le_bytes(arr))
    }

    fn read_u128(&mut self) -> Result<u128, LxepError> {
        let b = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(u128::from_le_bytes(arr))
    }

    fn read_f64(&mut self) -> Result<f64, LxepError> {
        let b = self.take(8)?;
        let v = f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]);
        if !v.is_finite() {
            return Err(LxepError::NonFiniteFloat);
        }
        Ok(v)
    }

    fn read_str(&mut self) -> Result<String, LxepError> {
        let len = usize::try_from(self.read_u32()?).map_err(|_| LxepError::Overflow)?;
        let raw = self.take(len)?;
        let s = core::str::from_utf8(raw).map_err(|_| LxepError::InvalidUtf8)?;
        Ok(s.to_owned())
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, LxepError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?)),
            t => Err(LxepError::InvalidTag("Option<String>", t)),
        }
    }

    fn read_opt_u32(&mut self) -> Result<Option<u32>, LxepError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u32()?)),
            t => Err(LxepError::InvalidTag("Option<u32>", t)),
        }
    }

    fn read_opt_f64(&mut self) -> Result<Option<f64>, LxepError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_f64()?)),
            t => Err(LxepError::InvalidTag("Option<f64>", t)),
        }
    }

    fn read_vec<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, LxepError>,
    ) -> Result<Vec<T>, LxepError> {
        let count = usize::try_from(self.read_u32()?).map_err(|_| LxepError::Overflow)?;
        if count > self.bytes.len().saturating_sub(self.pos) {
            return Err(LxepError::OutOfBounds);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(f(self)?);
        }
        Ok(out)
    }
}

// -----------------------------------------------------------------------------
// Field-level encoders & decoders
// -----------------------------------------------------------------------------

fn encode_time_point(w: &mut BinWriter, t: &TimePoint) -> Result<(), LxepError> {
    match t {
        TimePoint::Step(s) => {
            w.write_u8(0);
            w.write_i64(*s);
        }
        TimePoint::IsoDate(d) => {
            w.write_u8(1);
            w.write_str(d)?;
        }
    }
    Ok(())
}

fn decode_time_point(r: &mut BinReader<'_>) -> Result<TimePoint, LxepError> {
    match r.read_u8()? {
        0 => Ok(TimePoint::Step(r.read_i64()?)),
        1 => Ok(TimePoint::IsoDate(r.read_str()?)),
        t => Err(LxepError::InvalidTag("TimePoint", t)),
    }
}

fn encode_opt_time_point(w: &mut BinWriter, t: Option<&TimePoint>) -> Result<(), LxepError> {
    match t {
        Some(tp) => {
            w.write_u8(1);
            encode_time_point(w, tp)?;
        }
        None => w.write_u8(0),
    }
    Ok(())
}

fn decode_opt_time_point(r: &mut BinReader<'_>) -> Result<Option<TimePoint>, LxepError> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => Ok(Some(decode_time_point(r)?)),
        t => Err(LxepError::InvalidTag("Option<TimePoint>", t)),
    }
}

fn encode_bitemporal(w: &mut BinWriter, b: &BitemporalSpan) -> Result<(), LxepError> {
    encode_opt_time_point(w, b.valid_from.as_ref())?;
    encode_opt_time_point(w, b.valid_until.as_ref())?;
    encode_opt_time_point(w, b.recorded_from.as_ref())?;
    encode_opt_time_point(w, b.recorded_until.as_ref())?;
    w.write_opt_u32(b.supersedes_fact_id);
    w.write_u8(match b.revision_kind {
        RevisionKind::Initial => 0,
        RevisionKind::WorldUpdate => 1,
        RevisionKind::Correction => 2,
        RevisionKind::Retraction => 3,
    });
    Ok(())
}

fn decode_bitemporal(r: &mut BinReader<'_>) -> Result<BitemporalSpan, LxepError> {
    let valid_from = decode_opt_time_point(r)?;
    let valid_until = decode_opt_time_point(r)?;
    let recorded_from = decode_opt_time_point(r)?;
    let recorded_until = decode_opt_time_point(r)?;
    let supersedes_fact_id = r.read_opt_u32()?;
    let revision_kind = match r.read_u8()? {
        0 => RevisionKind::Initial,
        1 => RevisionKind::WorldUpdate,
        2 => RevisionKind::Correction,
        3 => RevisionKind::Retraction,
        t => return Err(LxepError::InvalidTag("RevisionKind", t)),
    };
    Ok(BitemporalSpan {
        valid_from,
        valid_until,
        recorded_from,
        recorded_until,
        supersedes_fact_id,
        revision_kind,
    })
}

fn encode_axes(
    w: &mut BinWriter,
    pol: Polarity,
    modality: Modality,
    tense: Tense,
    evid: Evidentiality,
    epi: EpistemicStatus,
    rel: SourceReliability,
) {
    w.write_u8(match pol {
        Polarity::Positive => 0,
        Polarity::Negative => 1,
    });
    w.write_u8(match modality {
        Modality::Actual => 0,
        Modality::Hypothetical => 1,
        Modality::Planned => 2,
        Modality::Possible => 3,
        Modality::Obligatory => 4,
        Modality::Counterfactual => 5,
    });
    w.write_u8(match tense {
        Tense::Past => 0,
        Tense::Present => 1,
        Tense::Future => 2,
        Tense::Timeless => 3,
    });
    w.write_u8(match evid {
        Evidentiality::Direct => 0,
        Evidentiality::Reported => 1,
        Evidentiality::Inferred => 2,
        Evidentiality::Unspecified => 3,
    });
    w.write_u8(match epi {
        EpistemicStatus::SyntheticWorldTruth => 0,
        EpistemicStatus::SourceSupportedClaim => 1,
        EpistemicStatus::AgentBelief => 2,
        EpistemicStatus::ConflictingClaims => 3,
        EpistemicStatus::Unknown => 4,
    });
    w.write_u8(match rel {
        SourceReliability::SyntheticOracle => 0,
        SourceReliability::VerifiedReference => 1,
        SourceReliability::UnverifiedReport => 2,
        SourceReliability::Conflicting => 3,
        SourceReliability::Adversarial => 4,
        SourceReliability::Unknown => 5,
    });
}

fn decode_epistemic(r: &mut BinReader<'_>) -> Result<EpistemicStatus, LxepError> {
    match r.read_u8()? {
        0 => Ok(EpistemicStatus::SyntheticWorldTruth),
        1 => Ok(EpistemicStatus::SourceSupportedClaim),
        2 => Ok(EpistemicStatus::AgentBelief),
        3 => Ok(EpistemicStatus::ConflictingClaims),
        4 => Ok(EpistemicStatus::Unknown),
        t => Err(LxepError::InvalidTag("EpistemicStatus", t)),
    }
}

fn decode_reliability(r: &mut BinReader<'_>) -> Result<SourceReliability, LxepError> {
    match r.read_u8()? {
        0 => Ok(SourceReliability::SyntheticOracle),
        1 => Ok(SourceReliability::VerifiedReference),
        2 => Ok(SourceReliability::UnverifiedReport),
        3 => Ok(SourceReliability::Conflicting),
        4 => Ok(SourceReliability::Adversarial),
        5 => Ok(SourceReliability::Unknown),
        t => Err(LxepError::InvalidTag("SourceReliability", t)),
    }
}

fn decode_axes(
    r: &mut BinReader<'_>,
) -> Result<
    (
        Polarity,
        Modality,
        Tense,
        Evidentiality,
        EpistemicStatus,
        SourceReliability,
    ),
    LxepError,
> {
    let pol = match r.read_u8()? {
        0 => Polarity::Positive,
        1 => Polarity::Negative,
        t => return Err(LxepError::InvalidTag("Polarity", t)),
    };
    let modality = match r.read_u8()? {
        0 => Modality::Actual,
        1 => Modality::Hypothetical,
        2 => Modality::Planned,
        3 => Modality::Possible,
        4 => Modality::Obligatory,
        5 => Modality::Counterfactual,
        t => return Err(LxepError::InvalidTag("Modality", t)),
    };
    let tense = match r.read_u8()? {
        0 => Tense::Past,
        1 => Tense::Present,
        2 => Tense::Future,
        3 => Tense::Timeless,
        t => return Err(LxepError::InvalidTag("Tense", t)),
    };
    let evid = match r.read_u8()? {
        0 => Evidentiality::Direct,
        1 => Evidentiality::Reported,
        2 => Evidentiality::Inferred,
        3 => Evidentiality::Unspecified,
        t => return Err(LxepError::InvalidTag("Evidentiality", t)),
    };
    let epi = decode_epistemic(r)?;
    let rel = decode_reliability(r)?;
    Ok((pol, modality, tense, evid, epi, rel))
}

fn encode_semantic_value(w: &mut BinWriter, v: &SemanticValue) -> Result<(), LxepError> {
    match v {
        SemanticValue::Entity(id) => {
            w.write_u8(0);
            w.write_u32(*id);
        }
        SemanticValue::Str(s) => {
            w.write_u8(1);
            w.write_str(s)?;
        }
        SemanticValue::Int(n) => {
            w.write_u8(2);
            w.write_i64(*n);
        }
        SemanticValue::Rational { num, den, unit } => {
            w.write_u8(3);
            w.write_i128(*num);
            w.write_u128(*den);
            w.write_opt_str(unit.as_deref())?;
        }
        SemanticValue::Bool(b) => {
            w.write_u8(4);
            w.write_bool(*b);
        }
        SemanticValue::Time(tp) => {
            w.write_u8(5);
            encode_time_point(w, tp)?;
        }
        SemanticValue::Unknown => w.write_u8(6),
    }
    Ok(())
}

fn decode_semantic_value(r: &mut BinReader<'_>) -> Result<SemanticValue, LxepError> {
    match r.read_u8()? {
        0 => Ok(SemanticValue::Entity(r.read_u32()?)),
        1 => Ok(SemanticValue::Str(r.read_str()?)),
        2 => Ok(SemanticValue::Int(r.read_i64()?)),
        3 => {
            let num = r.read_i128()?;
            let den = r.read_u128()?;
            if den == 0 {
                return Err(LxepError::ZeroDenominator);
            }
            let unit = r.read_opt_str()?;
            Ok(SemanticValue::Rational { num, den, unit })
        }
        4 => Ok(SemanticValue::Bool(r.read_bool()?)),
        5 => Ok(SemanticValue::Time(decode_time_point(r)?)),
        6 => Ok(SemanticValue::Unknown),
        t => Err(LxepError::InvalidTag("SemanticValue", t)),
    }
}

fn encode_precision(w: &mut BinWriter, p: CountPrecision) {
    w.write_u8(match p {
        CountPrecision::Exact => 0,
        CountPrecision::LowerBound => 1,
        CountPrecision::Estimated => 2,
    });
}

fn decode_precision(r: &mut BinReader<'_>) -> Result<CountPrecision, LxepError> {
    match r.read_u8()? {
        0 => Ok(CountPrecision::Exact),
        1 => Ok(CountPrecision::LowerBound),
        2 => Ok(CountPrecision::Estimated),
        t => Err(LxepError::InvalidTag("CountPrecision", t)),
    }
}

fn encode_json_val(w: &mut BinWriter, val: &JsonVal) -> Result<(), LxepError> {
    match val {
        JsonVal::Null => w.write_u8(0),
        JsonVal::Bool(b) => {
            w.write_u8(1);
            w.write_bool(*b);
        }
        JsonVal::Int(n) => {
            w.write_u8(2);
            w.write_i64(*n);
        }
        JsonVal::Float(f) => {
            w.write_u8(3);
            w.write_f64(*f);
        }
        JsonVal::Str(s) => {
            w.write_u8(4);
            w.write_str(s)?;
        }
        JsonVal::Array(items) => {
            w.write_u8(5);
            w.write_vec(items, encode_json_val)?;
        }
        JsonVal::Object(entries) => {
            w.write_u8(6);
            w.write_vec(entries, |w, (k, v)| {
                w.write_str(k)?;
                encode_json_val(w, v)
            })?;
        }
    }
    Ok(())
}

fn decode_json_val(r: &mut BinReader<'_>, depth: usize) -> Result<JsonVal, LxepError> {
    if depth > MAX_JSON_DEPTH {
        return Err(LxepError::Overflow);
    }
    match r.read_u8()? {
        0 => Ok(JsonVal::Null),
        1 => Ok(JsonVal::Bool(r.read_bool()?)),
        2 => Ok(JsonVal::Int(r.read_i64()?)),
        3 => Ok(JsonVal::Float(r.read_f64()?)),
        4 => Ok(JsonVal::Str(r.read_str()?)),
        5 => Ok(JsonVal::Array(
            r.read_vec(|r| decode_json_val(r, depth + 1))?,
        )),
        6 => Ok(JsonVal::Object(r.read_vec(|r| {
            let k = r.read_str()?;
            let v = decode_json_val(r, depth + 1)?;
            Ok((k, v))
        })?)),
        t => Err(LxepError::InvalidTag("JsonVal", t)),
    }
}

fn encode_fact(w: &mut BinWriter, f: &FactRec) -> Result<(), LxepError> {
    w.write_u32(f.id);
    w.write_str(&f.predicate)?;
    w.write_u32(f.subject);
    w.write_vec(&f.args, |w, (k, v)| {
        w.write_str(k)?;
        encode_semantic_value(w, v)
    })?;
    encode_axes(
        w,
        f.polarity,
        f.modality,
        f.tense,
        f.evidentiality,
        f.epistemic,
        f.source_reliability,
    );
    w.write_opt_str(f.source_id.as_deref())?;
    encode_bitemporal(w, &f.bitemporal)?;
    Ok(())
}

fn decode_fact(r: &mut BinReader<'_>) -> Result<FactRec, LxepError> {
    let id = r.read_u32()?;
    let predicate = r.read_str()?;
    let subject = r.read_u32()?;
    let args = r.read_vec(|r| Ok((r.read_str()?, decode_semantic_value(r)?)))?;
    let (polarity, modality, tense, evidentiality, epistemic, source_reliability) = decode_axes(r)?;
    let source_id = r.read_opt_str()?;
    let bitemporal = decode_bitemporal(r)?;
    Ok(FactRec {
        id,
        predicate,
        subject,
        args,
        polarity,
        modality,
        tense,
        evidentiality,
        epistemic,
        source_reliability,
        source_id,
        bitemporal,
    })
}

/// Fallible encoding of a single [`WorldEpisode`] into its canonical little-endian binary record format.
pub fn try_encode_episode_bin(ep: &WorldEpisode) -> Result<Vec<u8>, LxepError> {
    let mut w = BinWriter::with_capacity(512);
    w.write_u16(ep.schema_version);
    w.write_u64(ep.episode_id);
    w.write_u64(ep.episode_group_id);
    w.write_str(&ep.producer)?;
    w.write_str(&ep.domain_id)?;
    w.write_vec(&ep.compound_tags, |w, t| w.write_str(t))?;

    w.write_vec(&ep.entities, |w, e| {
        w.write_u32(e.id);
        w.write_str(&e.kind)?;
        w.write_u8(match e.anchor {
            AnchorMode::Anchored => 0,
            AnchorMode::Anonymous => 1,
        });
        w.write_str(&e.canonical)?;
        w.write_vec(&e.aliases, |w, a| w.write_str(a))?;
        w.write_opt_str(e.external_ref.as_deref())
    })?;

    w.write_vec(&ep.facts, encode_fact)?;

    w.write_vec(&ep.events, |w, ev| {
        w.write_u32(ev.id);
        w.write_i64(ev.step);
        w.write_str(&ev.relation)?;
        w.write_vec(&ev.roles, |w, (k, v)| {
            w.write_str(k)?;
            encode_semantic_value(w, v)
        })?;
        encode_axes(
            w,
            ev.polarity,
            ev.modality,
            ev.tense,
            ev.evidentiality,
            ev.epistemic,
            ev.source_reliability,
        );
        match &ev.visibility {
            VisibilitySpec::Global => w.write_u8(0),
            VisibilitySpec::Agents(ids) => {
                w.write_u8(1);
                w.write_vec(ids, |w, &id| {
                    w.write_u32(id);
                    Ok(())
                })?;
            }
            VisibilitySpec::Hidden => w.write_u8(2),
        }
        w.write_bool(ev.commits_world_state);
        w.write_vec(&ev.added_fact_ids, |w, &id| {
            w.write_u32(id);
            Ok(())
        })?;
        w.write_vec(&ev.closed_fact_ids, |w, &id| {
            w.write_u32(id);
            Ok(())
        })?;
        w.write_vec(&ev.unchanged_entity_ids, |w, &id| {
            w.write_u32(id);
            Ok(())
        })
    })?;

    w.write_vec(&ep.observations, |w, o| {
        w.write_u32(o.id);
        w.write_i64(o.step);
        w.write_u32(o.observer_entity_id);
        w.write_opt_u32(o.target_event_id);
        w.write_opt_u32(o.target_fact_id);
        encode_time_point(w, &o.observed_at)?;
        w.write_u8(match o.mode {
            ObservationMode::Direct => 0,
            ObservationMode::Communicated => 1,
            ObservationMode::Inferred => 2,
            ObservationMode::Unobserved => 3,
        });
        Ok(())
    })?;

    w.write_vec(&ep.beliefs, |w, b| {
        w.write_u32(b.id);
        w.write_u32(b.holder_entity_id);
        w.write_opt_u32(b.about_holder_entity_id);
        w.write_opt_u32(b.about_belief_id);
        w.write_u32(b.fact_id);
        w.write_u8(match b.epistemic {
            EpistemicStatus::SyntheticWorldTruth => 0,
            EpistemicStatus::SourceSupportedClaim => 1,
            EpistemicStatus::AgentBelief => 2,
            EpistemicStatus::ConflictingClaims => 3,
            EpistemicStatus::Unknown => 4,
        });
        w.write_u8(match b.source_reliability {
            SourceReliability::SyntheticOracle => 0,
            SourceReliability::VerifiedReference => 1,
            SourceReliability::UnverifiedReport => 2,
            SourceReliability::Conflicting => 3,
            SourceReliability::Adversarial => 4,
            SourceReliability::Unknown => 5,
        });
        encode_bitemporal(w, &b.bitemporal)
    })?;

    w.write_vec(&ep.info_trace, |w, s| {
        w.write_i64(s.step);
        w.write_opt_u32(s.event_id);
        w.write_u64(s.world_count_before);
        w.write_u64(s.world_count_after);
        encode_precision(w, s.precision);
        w.write_opt_f64(s.world_entropy_before_bits);
        w.write_opt_f64(s.world_entropy_after_bits);
        w.write_opt_f64(s.world_ig_bits);
        w.write_opt_str(s.target_variable.as_deref())?;
        w.write_opt_f64(s.target_entropy_before_bits);
        w.write_opt_f64(s.target_entropy_after_bits);
        w.write_opt_f64(s.target_ig_bits);
        w.write_f64(s.observation_cost);
        w.write_u8(match s.role {
            InfoStepRole::Initial => 0,
            InfoStepRole::Informative => 1,
            InfoStepRole::Redundant => 2,
            InfoStepRole::Contradiction => 3,
        });
        w.write_vec(&s.unsat_core_steps, |w, &st| {
            w.write_i64(st);
            Ok(())
        })?;
        w.write_vec(&s.unresolved_vars, |w, v| {
            w.write_str(&v.variable)?;
            w.write_u64(v.candidate_values);
            w.write_f64(v.entropy_bits);
            encode_precision(w, v.precision);
            Ok(())
        })?;
        w.write_vec(&s.optimal_next_queries, |w, q| {
            w.write_str(&q.query_id)?;
            w.write_str(&q.prompt_hint)?;
            w.write_opt_str(q.target_variable.as_deref())?;
            w.write_f64(q.world_eig_bits);
            w.write_opt_f64(q.target_eig_bits);
            w.write_f64(q.query_cost);
            w.write_f64(q.eig_per_cost);
            encode_precision(w, q.precision);
            Ok(())
        })
    })?;

    w.write_vec(&ep.surfaces, |w, s| {
        w.write_str(&s.surface_id)?;
        w.write_u8(s.lang as u8);
        w.write_str(&s.text)?;
        w.write_vec(&s.style_tags, |w, t| w.write_str(t))?;
        w.write_vec(&s.spans, |w, sp| {
            w.write_u64(sp.byte_start as u64);
            w.write_u64(sp.byte_end as u64);
            match &sp.target {
                SpanTarget::Entity(id) => {
                    w.write_u8(0);
                    w.write_u32(*id);
                }
                SpanTarget::Event(id) => {
                    w.write_u8(1);
                    w.write_u32(*id);
                }
                SpanTarget::Fact(id) => {
                    w.write_u8(2);
                    w.write_u32(*id);
                }
                SpanTarget::Role { event_id, role } => {
                    w.write_u8(3);
                    w.write_u32(*event_id);
                    w.write_str(role)?;
                }
                SpanTarget::SourceEvidence(id) => {
                    w.write_u8(4);
                    w.write_u32(*id);
                }
            }
            w.write_u8(match sp.mention_kind {
                MentionKind::Canonical => 0,
                MentionKind::Alias => 1,
                MentionKind::Inflected => 2,
                MentionKind::Pronoun => 3,
                MentionKind::Descriptive => 4,
                MentionKind::Verbatim => 5,
            });
            Ok(())
        })
    })?;

    w.write_vec(&ep.queries, |w, q| {
        w.write_str(&q.query_id)?;
        match &q.kind {
            QueryKind::FinalState => w.write_u8(0),
            QueryKind::BitemporalAsOf {
                valid_at,
                recorded_at,
            } => {
                w.write_u8(1);
                encode_time_point(w, valid_at)?;
                encode_time_point(w, recorded_at)?;
            }
            QueryKind::AgentBelief {
                holder_entity_id,
                valid_at,
                recorded_at,
            } => {
                w.write_u8(2);
                w.write_u32(*holder_entity_id);
                encode_time_point(w, valid_at)?;
                encode_time_point(w, recorded_at)?;
            }
            QueryKind::EpistemicStatus => w.write_u8(3),
            QueryKind::MissingInfoBestQuery => w.write_u8(4),
            QueryKind::Ordering => w.write_u8(5),
            QueryKind::ExactFact => w.write_u8(6),
        }
        w.write_str(&q.question_en)?;
        w.write_opt_str(q.question_tr.as_deref())?;
        w.write_vec(&q.expected_facts, encode_fact)?;
        w.write_opt_str(q.expected_answer.as_deref())?;
        w.write_opt_str(q.expected_best_query_id.as_deref())
    })?;

    w.write_vec(&ep.contrasts, |w, c| {
        w.write_u64(c.target_episode_id);
        w.write_u8(match c.kind {
            ContrastKind::Paraphrase => 0,
            ContrastKind::CrossLingual => 1,
            ContrastKind::RoleSwap => 2,
            ContrastKind::PolarityFlip => 3,
            ContrastKind::ModalityFlip => 4,
            ContrastKind::TenseShift => 5,
            ContrastKind::BitemporalRevision => 6,
            ContrastKind::SpanMutation => 7,
            ContrastKind::PolysemyHomonym => 8,
        });
        w.write_vec(&c.changed_axes, |w, a| w.write_str(a))?;
        w.write_bool(c.preserves_meaning);
        Ok(())
    })?;

    w.write_opt_str(ep.descriptive_hints.structure_hint.as_deref())?;
    w.write_vec(&ep.descriptive_hints.ambiguity_tags, |w, t| w.write_str(t))?;
    w.write_vec(&ep.descriptive_hints.notes, |w, n| w.write_str(n))?;

    match &ep.domain_ext {
        Some(v) => {
            w.write_u8(1);
            encode_json_val(&mut w, v)?;
        }
        None => w.write_u8(0),
    }

    Ok(w.buf)
}

/// Encodes a single [`WorldEpisode`] into its canonical little-endian binary record format.
pub fn encode_episode_bin(ep: &WorldEpisode) -> Vec<u8> {
    try_encode_episode_bin(ep).expect("episode binary record exceeds u32 length")
}

/// Decodes a single binary-encoded [`WorldEpisode`] record, enforcing exact end-of-slice and
/// strict UTF-8 / enum tag validation.
pub fn decode_episode_bin(bytes: &[u8]) -> Result<WorldEpisode, LxepError> {
    let mut r = BinReader::new(bytes);
    let schema_version = r.read_u16()?;
    if schema_version != WORLD_EPISODE_SCHEMA_VERSION {
        return Err(LxepError::UnsupportedSchemaVersion(schema_version));
    }
    let episode_id = r.read_u64()?;
    let episode_group_id = r.read_u64()?;
    let producer = r.read_str()?;
    let domain_id = r.read_str()?;
    let compound_tags = r.read_vec(BinReader::read_str)?;

    let entities = r.read_vec(|r| {
        let id = r.read_u32()?;
        let kind = r.read_str()?;
        let anchor = match r.read_u8()? {
            0 => AnchorMode::Anchored,
            1 => AnchorMode::Anonymous,
            t => return Err(LxepError::InvalidTag("AnchorMode", t)),
        };
        let canonical = r.read_str()?;
        let aliases = r.read_vec(BinReader::read_str)?;
        let external_ref = r.read_opt_str()?;
        Ok(EntityNode {
            id,
            kind,
            anchor,
            canonical,
            aliases,
            external_ref,
        })
    })?;

    let facts = r.read_vec(decode_fact)?;

    let events = r.read_vec(|r| {
        let id = r.read_u32()?;
        let step = r.read_i64()?;
        let relation = r.read_str()?;
        let roles = r.read_vec(|r| Ok((r.read_str()?, decode_semantic_value(r)?)))?;
        let (polarity, modality, tense, evidentiality, epistemic, source_reliability) =
            decode_axes(r)?;
        let visibility = match r.read_u8()? {
            0 => VisibilitySpec::Global,
            1 => VisibilitySpec::Agents(r.read_vec(BinReader::read_u32)?),
            2 => VisibilitySpec::Hidden,
            t => return Err(LxepError::InvalidTag("VisibilitySpec", t)),
        };
        let commits_world_state = r.read_bool()?;
        let added_fact_ids = r.read_vec(BinReader::read_u32)?;
        let closed_fact_ids = r.read_vec(BinReader::read_u32)?;
        let unchanged_entity_ids = r.read_vec(BinReader::read_u32)?;
        Ok(EventRec {
            id,
            step,
            relation,
            roles,
            polarity,
            modality,
            tense,
            evidentiality,
            epistemic,
            source_reliability,
            visibility,
            commits_world_state,
            added_fact_ids,
            closed_fact_ids,
            unchanged_entity_ids,
        })
    })?;

    let observations = r.read_vec(|r| {
        let id = r.read_u32()?;
        let step = r.read_i64()?;
        let observer_entity_id = r.read_u32()?;
        let target_event_id = r.read_opt_u32()?;
        let target_fact_id = r.read_opt_u32()?;
        let observed_at = decode_time_point(r)?;
        let mode = match r.read_u8()? {
            0 => ObservationMode::Direct,
            1 => ObservationMode::Communicated,
            2 => ObservationMode::Inferred,
            3 => ObservationMode::Unobserved,
            t => return Err(LxepError::InvalidTag("ObservationMode", t)),
        };
        Ok(ObservationRec {
            id,
            step,
            observer_entity_id,
            target_event_id,
            target_fact_id,
            observed_at,
            mode,
        })
    })?;

    let beliefs = r.read_vec(|r| {
        let id = r.read_u32()?;
        let holder_entity_id = r.read_u32()?;
        let about_holder_entity_id = r.read_opt_u32()?;
        let about_belief_id = r.read_opt_u32()?;
        let fact_id = r.read_u32()?;
        let epistemic = decode_epistemic(r)?;
        let source_reliability = decode_reliability(r)?;
        let bitemporal = decode_bitemporal(r)?;
        Ok(BeliefRec {
            id,
            holder_entity_id,
            about_holder_entity_id,
            about_belief_id,
            fact_id,
            epistemic,
            source_reliability,
            bitemporal,
        })
    })?;

    let info_trace = r.read_vec(|r| {
        let step = r.read_i64()?;
        let event_id = r.read_opt_u32()?;
        let world_count_before = r.read_u64()?;
        let world_count_after = r.read_u64()?;
        let precision = decode_precision(r)?;
        let world_entropy_before_bits = r.read_opt_f64()?;
        let world_entropy_after_bits = r.read_opt_f64()?;
        let world_ig_bits = r.read_opt_f64()?;
        let target_variable = r.read_opt_str()?;
        let target_entropy_before_bits = r.read_opt_f64()?;
        let target_entropy_after_bits = r.read_opt_f64()?;
        let target_ig_bits = r.read_opt_f64()?;
        let observation_cost = r.read_f64()?;
        let role = match r.read_u8()? {
            0 => InfoStepRole::Initial,
            1 => InfoStepRole::Informative,
            2 => InfoStepRole::Redundant,
            3 => InfoStepRole::Contradiction,
            t => return Err(LxepError::InvalidTag("InfoStepRole", t)),
        };
        let unsat_core_steps = r.read_vec(BinReader::read_i64)?;
        let unresolved_vars = r.read_vec(|r| {
            Ok(VarEntropy {
                variable: r.read_str()?,
                candidate_values: r.read_u64()?,
                entropy_bits: r.read_f64()?,
                precision: decode_precision(r)?,
            })
        })?;
        let optimal_next_queries = r.read_vec(|r| {
            Ok(CandidateQuery {
                query_id: r.read_str()?,
                prompt_hint: r.read_str()?,
                target_variable: r.read_opt_str()?,
                world_eig_bits: r.read_f64()?,
                target_eig_bits: r.read_opt_f64()?,
                query_cost: r.read_f64()?,
                eig_per_cost: r.read_f64()?,
                precision: decode_precision(r)?,
            })
        })?;
        Ok(InfoStepRec {
            step,
            event_id,
            world_count_before,
            world_count_after,
            precision,
            world_entropy_before_bits,
            world_entropy_after_bits,
            world_ig_bits,
            target_variable,
            target_entropy_before_bits,
            target_entropy_after_bits,
            target_ig_bits,
            observation_cost,
            role,
            unsat_core_steps,
            unresolved_vars,
            optimal_next_queries,
        })
    })?;

    let surfaces = r.read_vec(|r| {
        let surface_id = r.read_str()?;
        let lang = match r.read_u8()? {
            0 => Lang::En,
            1 => Lang::Tr,
            t => return Err(LxepError::InvalidTag("Lang", t)),
        };
        let text = r.read_str()?;
        let style_tags = r.read_vec(BinReader::read_str)?;
        let spans = r.read_vec(|r| {
            let byte_start = usize::try_from(r.read_u64()?).map_err(|_| LxepError::Overflow)?;
            let byte_end = usize::try_from(r.read_u64()?).map_err(|_| LxepError::Overflow)?;
            let target = match r.read_u8()? {
                0 => SpanTarget::Entity(r.read_u32()?),
                1 => SpanTarget::Event(r.read_u32()?),
                2 => SpanTarget::Fact(r.read_u32()?),
                3 => SpanTarget::Role {
                    event_id: r.read_u32()?,
                    role: r.read_str()?,
                },
                4 => SpanTarget::SourceEvidence(r.read_u32()?),
                t => return Err(LxepError::InvalidTag("SpanTarget", t)),
            };
            let mention_kind = match r.read_u8()? {
                0 => MentionKind::Canonical,
                1 => MentionKind::Alias,
                2 => MentionKind::Inflected,
                3 => MentionKind::Pronoun,
                4 => MentionKind::Descriptive,
                5 => MentionKind::Verbatim,
                t => return Err(LxepError::InvalidTag("MentionKind", t)),
            };
            Ok(TextSpan {
                byte_start,
                byte_end,
                target,
                mention_kind,
            })
        })?;
        Ok(SurfaceRealization {
            surface_id,
            lang,
            text,
            style_tags,
            spans,
        })
    })?;

    let queries = r.read_vec(|r| {
        let query_id = r.read_str()?;
        let kind = match r.read_u8()? {
            0 => QueryKind::FinalState,
            1 => QueryKind::BitemporalAsOf {
                valid_at: decode_time_point(r)?,
                recorded_at: decode_time_point(r)?,
            },
            2 => QueryKind::AgentBelief {
                holder_entity_id: r.read_u32()?,
                valid_at: decode_time_point(r)?,
                recorded_at: decode_time_point(r)?,
            },
            3 => QueryKind::EpistemicStatus,
            4 => QueryKind::MissingInfoBestQuery,
            5 => QueryKind::Ordering,
            6 => QueryKind::ExactFact,
            t => return Err(LxepError::InvalidTag("QueryKind", t)),
        };
        let question_en = r.read_str()?;
        let question_tr = r.read_opt_str()?;
        let expected_facts = r.read_vec(decode_fact)?;
        let expected_answer = r.read_opt_str()?;
        let expected_best_query_id = r.read_opt_str()?;
        Ok(EpisodeQuery {
            query_id,
            kind,
            question_en,
            question_tr,
            expected_facts,
            expected_answer,
            expected_best_query_id,
        })
    })?;

    let contrasts = r.read_vec(|r| {
        let target_episode_id = r.read_u64()?;
        let kind = match r.read_u8()? {
            0 => ContrastKind::Paraphrase,
            1 => ContrastKind::CrossLingual,
            2 => ContrastKind::RoleSwap,
            3 => ContrastKind::PolarityFlip,
            4 => ContrastKind::ModalityFlip,
            5 => ContrastKind::TenseShift,
            6 => ContrastKind::BitemporalRevision,
            7 => ContrastKind::SpanMutation,
            8 => ContrastKind::PolysemyHomonym,
            t => return Err(LxepError::InvalidTag("ContrastKind", t)),
        };
        let changed_axes = r.read_vec(BinReader::read_str)?;
        let preserves_meaning = r.read_bool()?;
        Ok(ContrastLink {
            target_episode_id,
            kind,
            changed_axes,
            preserves_meaning,
        })
    })?;

    let structure_hint = r.read_opt_str()?;
    let ambiguity_tags = r.read_vec(BinReader::read_str)?;
    let notes = r.read_vec(BinReader::read_str)?;

    let domain_ext = match r.read_u8()? {
        0 => None,
        1 => Some(decode_json_val(&mut r, 0)?),
        t => return Err(LxepError::InvalidTag("Option<JsonVal>", t)),
    };

    if r.pos != r.bytes.len() {
        return Err(LxepError::TrailingBytes);
    }

    Ok(WorldEpisode {
        schema_version,
        episode_id,
        episode_group_id,
        producer,
        domain_id,
        compound_tags,
        entities,
        facts,
        events,
        observations,
        beliefs,
        info_trace,
        surfaces,
        queries,
        contrasts,
        descriptive_hints: DescriptiveHints {
            structure_hint,
            ambiguity_tags,
            notes,
        },
        domain_ext,
    })
}

// -----------------------------------------------------------------------------
// Shard writer & zero-copy reader
// -----------------------------------------------------------------------------

/// Fallible encoding of a slice of [`WorldEpisode`] records into a checksummed `.lxep` binary shard.
pub fn try_write_lxep_shard(episodes: &[WorldEpisode]) -> Result<Vec<u8>, LxepError> {
    let index_len = episodes
        .len()
        .checked_mul(LXEP_INDEX_ENTRY_LEN)
        .ok_or(LxepError::Overflow)?;
    let payload_offset = LXEP_HEADER_LEN
        .checked_add(index_len)
        .ok_or(LxepError::Overflow)?;

    let mut index_bytes = Vec::with_capacity(index_len);
    let mut payload_bytes = Vec::with_capacity(episodes.len().saturating_mul(512));

    for ep in episodes {
        let rec = try_encode_episode_bin(ep)?;
        let rec_offset = payload_bytes.len() as u64;
        let rec_len = u32::try_from(rec.len()).map_err(|_| LxepError::Overflow)?;
        let surface_count = ep.surfaces.len().min(u16::MAX as usize) as u16;
        let entity_count = ep.entities.len().min(u16::MAX as usize) as u16;

        index_bytes.extend_from_slice(&ep.episode_id.to_le_bytes());
        index_bytes.extend_from_slice(&ep.episode_group_id.to_le_bytes());
        index_bytes.extend_from_slice(&ep.compound_signature().to_le_bytes());
        index_bytes.extend_from_slice(&rec_offset.to_le_bytes());
        index_bytes.extend_from_slice(&rec_len.to_le_bytes());
        index_bytes.extend_from_slice(&surface_count.to_le_bytes());
        index_bytes.extend_from_slice(&entity_count.to_le_bytes());

        payload_bytes.extend_from_slice(&rec);
    }

    let total_len = payload_offset
        .checked_add(payload_bytes.len())
        .ok_or(LxepError::Overflow)?;
    let mut out = Vec::with_capacity(total_len);
    out.resize(LXEP_HEADER_LEN, 0);
    out.extend_from_slice(&index_bytes);
    out.extend_from_slice(&payload_bytes);

    let checksum = xxh3_64(&out[LXEP_HEADER_LEN..]);
    out[0..4].copy_from_slice(&LXEP_MAGIC);
    out[4..8].copy_from_slice(&LXEP_FORMAT_VERSION.to_le_bytes());
    out[8..10].copy_from_slice(&WORLD_EPISODE_SCHEMA_VERSION.to_le_bytes());
    out[10..12].copy_from_slice(&0u16.to_le_bytes());
    out[12..16].copy_from_slice(&LXEP_ENDIAN_BOM.to_le_bytes());
    out[16..24].copy_from_slice(&(episodes.len() as u64).to_le_bytes());
    out[24..32].copy_from_slice(&(LXEP_HEADER_LEN as u64).to_le_bytes());
    out[32..40].copy_from_slice(&(payload_offset as u64).to_le_bytes());
    out[40..48].copy_from_slice(&(payload_bytes.len() as u64).to_le_bytes());
    out[48..56].copy_from_slice(&checksum.to_le_bytes());
    out[56..64].copy_from_slice(&0u64.to_le_bytes());
    Ok(out)
}

/// Encodes a slice of [`WorldEpisode`] records into a checksummed `.lxep` binary shard.
pub fn write_lxep_shard(episodes: &[WorldEpisode]) -> Vec<u8> {
    try_write_lxep_shard(episodes).expect("episode binary record exceeds u32")
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_lxep_file(path: &Path, episodes: &[WorldEpisode]) -> Result<(), LxepError> {
    let bytes = try_write_lxep_shard(episodes)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn read_u16_at(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_at(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_at(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn parse_header(bytes: &[u8]) -> Result<LxepHeader, LxepError> {
    if bytes.len() < LXEP_HEADER_LEN {
        return Err(LxepError::TooSmall);
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != LXEP_MAGIC {
        return Err(LxepError::BadMagic);
    }
    let format_version = read_u32_at(bytes, 4);
    if format_version != LXEP_FORMAT_VERSION {
        return Err(LxepError::UnsupportedFormatVersion(format_version));
    }
    let schema_version = read_u16_at(bytes, 8);
    if schema_version != WORLD_EPISODE_SCHEMA_VERSION {
        return Err(LxepError::UnsupportedSchemaVersion(schema_version));
    }
    let flags = read_u16_at(bytes, 10);
    let endian_bom = read_u32_at(bytes, 12);
    if endian_bom != LXEP_ENDIAN_BOM {
        return Err(LxepError::UnsupportedEndianness);
    }
    let episode_count = read_u64_at(bytes, 16);
    let index_offset = read_u64_at(bytes, 24);
    let payload_offset = read_u64_at(bytes, 32);
    let payload_len = read_u64_at(bytes, 40);
    let payload_xxh3_64 = read_u64_at(bytes, 48);
    let reserved = read_u64_at(bytes, 56);

    if index_offset != LXEP_HEADER_LEN as u64 {
        return Err(LxepError::OutOfBounds);
    }
    let index_bytes = episode_count
        .checked_mul(LXEP_INDEX_ENTRY_LEN as u64)
        .ok_or(LxepError::Overflow)?;
    let expected_payload_offset = index_offset
        .checked_add(index_bytes)
        .ok_or(LxepError::Overflow)?;
    if payload_offset != expected_payload_offset {
        return Err(LxepError::OutOfBounds);
    }
    let expected_total = payload_offset
        .checked_add(payload_len)
        .ok_or(LxepError::Overflow)?;
    if expected_total != bytes.len() as u64 {
        return Err(LxepError::OutOfBounds);
    }

    Ok(LxepHeader {
        magic,
        format_version,
        schema_version,
        flags,
        endian_bom,
        episode_count,
        index_offset,
        payload_offset,
        payload_len,
        payload_xxh3_64,
        reserved,
    })
}

fn parse_index_entry(bytes: &[u8], off: usize) -> LxepIndexEntry {
    LxepIndexEntry {
        episode_id: read_u64_at(bytes, off),
        episode_group_id: read_u64_at(bytes, off + 8),
        compound_sig: read_u64_at(bytes, off + 16),
        record_offset: read_u64_at(bytes, off + 24),
        record_len: read_u32_at(bytes, off + 32),
        surface_count: read_u16_at(bytes, off + 36),
        entity_count: read_u16_at(bytes, off + 38),
    }
}

/// Borrowed zero-copy reader over a validated `.lxep` shard byte slice.
#[derive(Debug, Clone, Copy)]
pub struct LxepShardRef<'a> {
    bytes: &'a [u8],
    header: LxepHeader,
}

impl<'a> LxepShardRef<'a> {
    pub fn from_slice(bytes: &'a [u8]) -> Result<Self, LxepError> {
        let header = parse_header(bytes)?;
        let actual_checksum = xxh3_64(&bytes[LXEP_HEADER_LEN..]);
        if actual_checksum != header.payload_xxh3_64 {
            return Err(LxepError::ChecksumMismatch);
        }
        let count = usize::try_from(header.episode_count).map_err(|_| LxepError::Overflow)?;
        for i in 0..count {
            let entry = parse_index_entry(bytes, LXEP_HEADER_LEN + i * LXEP_INDEX_ENTRY_LEN);
            let rec_end = entry
                .record_offset
                .checked_add(entry.record_len as u64)
                .ok_or(LxepError::Overflow)?;
            if rec_end > header.payload_len {
                return Err(LxepError::OutOfBounds);
            }
        }
        Ok(Self { bytes, header })
    }

    #[inline]
    pub fn header(&self) -> LxepHeader {
        self.header
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.header.episode_count as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.header.episode_count == 0
    }

    pub fn index_entry(&self, idx: usize) -> Option<LxepIndexEntry> {
        if idx >= self.len() {
            return None;
        }
        Some(parse_index_entry(
            self.bytes,
            LXEP_HEADER_LEN + idx * LXEP_INDEX_ENTRY_LEN,
        ))
    }

    pub fn raw_record(&self, idx: usize) -> Option<&'a [u8]> {
        let entry = self.index_entry(idx)?;
        let start = self.header.payload_offset as usize + entry.record_offset as usize;
        let end = start + entry.record_len as usize;
        self.bytes.get(start..end)
    }

    pub fn get(&self, idx: usize) -> Result<WorldEpisode, LxepError> {
        let raw = self.raw_record(idx).ok_or(LxepError::OutOfBounds)?;
        decode_episode_bin(raw)
    }

    pub fn get_masked(&self, idx: usize, mask: EpisodeViewMask) -> Result<WorldEpisode, LxepError> {
        self.get(idx).map(|ep| ep.masked_view(mask))
    }
}

/// Owned `.lxep` shard container.
#[derive(Debug, Clone)]
pub struct LxepShard {
    bytes: Vec<u8>,
    header: LxepHeader,
}

impl LxepShard {
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, LxepError> {
        let header = LxepShardRef::from_slice(&bytes)?.header;
        Ok(Self { bytes, header })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self, LxepError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(bytes)
    }

    #[inline]
    pub fn as_ref(&self) -> LxepShardRef<'_> {
        LxepShardRef {
            bytes: &self.bytes,
            header: self.header,
        }
    }

    #[inline]
    pub fn header(&self) -> LxepHeader {
        self.header
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_ref().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_ref().is_empty()
    }

    pub fn index_entry(&self, idx: usize) -> Option<LxepIndexEntry> {
        self.as_ref().index_entry(idx)
    }

    pub fn raw_record(&self, idx: usize) -> Option<&[u8]> {
        self.as_ref().raw_record(idx)
    }

    pub fn get(&self, idx: usize) -> Result<WorldEpisode, LxepError> {
        self.as_ref().get(idx)
    }

    pub fn get_masked(&self, idx: usize, mask: EpisodeViewMask) -> Result<WorldEpisode, LxepError> {
        self.as_ref().get_masked(idx, mask)
    }
}
