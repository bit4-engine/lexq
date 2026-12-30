use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Lang {
    #[default]
    En = 0,
    Tr = 1,
}

impl Lang {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::Tr => "tr",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "en" | "english" | "ingilizce" => Some(Lang::En),
            "tr" | "turkish" | "türkçe" | "turkce" => Some(Lang::Tr),
            _ => None,
        }
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Pillar {
    Logic = 0,
    Ling = 1,
    World = 2,
    Rag = 3,
}

impl Pillar {
    pub const ALL: [Pillar; 4] = [Pillar::Logic, Pillar::Ling, Pillar::World, Pillar::Rag];

    #[inline]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Pillar::Logic => "P1",
            Pillar::Ling => "P2",
            Pillar::World => "P3",
            Pillar::Rag => "P4",
        }
    }

    #[inline]
    pub const fn domain(self) -> Domain {
        match self {
            Pillar::Logic => Domain::Logic,
            Pillar::Ling => Domain::Ling,
            Pillar::World => Domain::World,
            Pillar::Rag => Domain::Rag,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    Mixed,
    Logic,
    Ling,
    World,
    Rag,
}

impl Domain {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Domain::Mixed => "mixed",
            Domain::Logic => "logic",
            Domain::Ling => "ling",
            Domain::World => "world",
            Domain::Rag => "rag",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mixed" | "all" => Some(Domain::Mixed),
            "logic" | "p1" => Some(Domain::Logic),
            "ling" | "linguistic" | "p2" => Some(Domain::Ling),
            "world" | "p3" => Some(Domain::World),
            "rag" | "p4" => Some(Domain::Rag),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FamilyId {
    // Pillar 1 (M1)
    DrtTransitiveOrder = 0,
    DrtEntityState = 1,
    DrtScheduleGrid = 2,
    DrtUnsolvableTrap = 3,
    ConstraintNumberedList = 4,
    ConstraintStrictJson = 5,
    ConstraintMultiRule = 6,
    // Pillar 2 (M3)
    NatlogMonotonicity = 7,
    SyntaxIsomorphism = 8,
    LexSenseContrast = 9,
    CommonsenseConflict = 10,
    // Pillar 3 (M2)
    WorldCleanSummary = 11,
    WorldTemporalMath = 12,
    WorldTwoHopGraph = 13,
    WorldQuantCompare = 14,
    // Pillar 4 (M2)
    RagClaimVerify = 15,
    RagExtractiveQa = 16,
    RagTwoDocConflict = 17,
}

impl FamilyId {
    pub const COUNT: usize = 18;

    pub const ALL: [FamilyId; 18] = [
        FamilyId::DrtTransitiveOrder,
        FamilyId::DrtEntityState,
        FamilyId::DrtScheduleGrid,
        FamilyId::DrtUnsolvableTrap,
        FamilyId::ConstraintNumberedList,
        FamilyId::ConstraintStrictJson,
        FamilyId::ConstraintMultiRule,
        FamilyId::NatlogMonotonicity,
        FamilyId::SyntaxIsomorphism,
        FamilyId::LexSenseContrast,
        FamilyId::CommonsenseConflict,
        FamilyId::WorldCleanSummary,
        FamilyId::WorldTemporalMath,
        FamilyId::WorldTwoHopGraph,
        FamilyId::WorldQuantCompare,
        FamilyId::RagClaimVerify,
        FamilyId::RagExtractiveQa,
        FamilyId::RagTwoDocConflict,
    ];

    pub const P1_FAMILIES: [FamilyId; 7] = [
        FamilyId::DrtTransitiveOrder,
        FamilyId::DrtEntityState,
        FamilyId::DrtScheduleGrid,
        FamilyId::DrtUnsolvableTrap,
        FamilyId::ConstraintNumberedList,
        FamilyId::ConstraintStrictJson,
        FamilyId::ConstraintMultiRule,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            FamilyId::DrtTransitiveOrder => "drt_transitive_order",
            FamilyId::DrtEntityState => "drt_entity_state",
            FamilyId::DrtScheduleGrid => "drt_schedule_grid",
            FamilyId::DrtUnsolvableTrap => "drt_unsolvable_trap",
            FamilyId::ConstraintNumberedList => "constraint_numbered_list",
            FamilyId::ConstraintStrictJson => "constraint_strict_json",
            FamilyId::ConstraintMultiRule => "constraint_multi_rule",
            FamilyId::NatlogMonotonicity => "natlog_monotonicity",
            FamilyId::SyntaxIsomorphism => "syntax_isomorphism",
            FamilyId::LexSenseContrast => "lex_sense_contrast",
            FamilyId::CommonsenseConflict => "commonsense_conflict",
            FamilyId::WorldCleanSummary => "world_clean_summary",
            FamilyId::WorldTemporalMath => "world_temporal_math",
            FamilyId::WorldTwoHopGraph => "world_two_hop_graph",
            FamilyId::WorldQuantCompare => "world_quant_compare",
            FamilyId::RagClaimVerify => "rag_claim_verify",
            FamilyId::RagExtractiveQa => "rag_extractive_qa",
            FamilyId::RagTwoDocConflict => "rag_two_doc_conflict",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "drt_transitive_order" => Some(FamilyId::DrtTransitiveOrder),
            "drt_entity_state" => Some(FamilyId::DrtEntityState),
            "drt_schedule_grid" => Some(FamilyId::DrtScheduleGrid),
            "drt_unsolvable_trap" => Some(FamilyId::DrtUnsolvableTrap),
            "constraint_numbered_list" => Some(FamilyId::ConstraintNumberedList),
            "constraint_strict_json" => Some(FamilyId::ConstraintStrictJson),
            "constraint_multi_rule" => Some(FamilyId::ConstraintMultiRule),
            "natlog_monotonicity" => Some(FamilyId::NatlogMonotonicity),
            "syntax_isomorphism" => Some(FamilyId::SyntaxIsomorphism),
            "lex_sense_contrast" => Some(FamilyId::LexSenseContrast),
            "commonsense_conflict" => Some(FamilyId::CommonsenseConflict),
            "world_clean_summary" => Some(FamilyId::WorldCleanSummary),
            "world_temporal_math" => Some(FamilyId::WorldTemporalMath),
            "world_two_hop_graph" => Some(FamilyId::WorldTwoHopGraph),
            "world_quant_compare" => Some(FamilyId::WorldQuantCompare),
            "rag_claim_verify" => Some(FamilyId::RagClaimVerify),
            "rag_extractive_qa" => Some(FamilyId::RagExtractiveQa),
            "rag_two_doc_conflict" => Some(FamilyId::RagTwoDocConflict),
            _ => None,
        }
    }

    #[inline]
    pub const fn pillar(self) -> Pillar {
        match self {
            FamilyId::DrtTransitiveOrder
            | FamilyId::DrtEntityState
            | FamilyId::DrtScheduleGrid
            | FamilyId::DrtUnsolvableTrap
            | FamilyId::ConstraintNumberedList
            | FamilyId::ConstraintStrictJson
            | FamilyId::ConstraintMultiRule => Pillar::Logic,
            FamilyId::NatlogMonotonicity
            | FamilyId::SyntaxIsomorphism
            | FamilyId::LexSenseContrast
            | FamilyId::CommonsenseConflict => Pillar::Ling,
            FamilyId::WorldCleanSummary
            | FamilyId::WorldTemporalMath
            | FamilyId::WorldTwoHopGraph
            | FamilyId::WorldQuantCompare => Pillar::World,
            FamilyId::RagClaimVerify
            | FamilyId::RagExtractiveQa
            | FamilyId::RagTwoDocConflict => Pillar::Rag,
        }
    }

    #[inline]
    pub const fn domain(self) -> Domain {
        self.pillar().domain()
    }

    #[inline]
    pub const fn required_milestone(self) -> u8 {
        match self.pillar() {
            Pillar::Logic => 1,
            Pillar::World | Pillar::Rag => 2,
            Pillar::Ling => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DifficultyTier {
    Tier1 = 1,
    Tier2 = 2,
    Tier3 = 3,
    Tier4 = 4,
    Tier5 = 5,
}

impl DifficultyTier {
    pub const ALL: [DifficultyTier; 5] = [
        DifficultyTier::Tier1,
        DifficultyTier::Tier2,
        DifficultyTier::Tier3,
        DifficultyTier::Tier4,
        DifficultyTier::Tier5,
    ];

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Tier1),
            2 => Some(Self::Tier2),
            3 => Some(Self::Tier3),
            4 => Some(Self::Tier4),
            5 => Some(Self::Tier5),
            _ => None,
        }
    }

    #[inline]
    pub const fn manifest_key(self) -> &'static str {
        match self {
            DifficultyTier::Tier1 => "tier_1",
            DifficultyTier::Tier2 => "tier_2",
            DifficultyTier::Tier3 => "tier_3",
            DifficultyTier::Tier4 => "tier_4",
            DifficultyTier::Tier5 => "tier_5",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PackSplit {
    #[default]
    All,
    Train,
    Eval,
}

impl PackSplit {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            PackSplit::All => "all",
            PackSplit::Train => "train",
            PackSplit::Eval => "eval",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Some(PackSplit::All),
            "train" => Some(PackSplit::Train),
            "eval" | "test" | "holdout" => Some(PackSplit::Eval),
            _ => None,
        }
    }

    /// Holds out ~20% of deterministic P1 skins and acrostic pool entries for `Eval`.
    #[inline]
    pub const fn allows_pool_idx(self, idx: usize) -> bool {
        match self {
            PackSplit::All => true,
            PackSplit::Train => idx % 5 != 4,
            PackSplit::Eval => idx % 5 == 4,
        }
    }

    /// Holds out 10% of pack entities (`qid_num % 10 == 9`) when the pack is large enough
    /// (`>= 200` entities) so synthetic test fixtures remain runnable.
    #[inline]
    pub const fn allows_entity_qid(self, qid_num: u64, total_entities: usize) -> bool {
        if total_entities < 200 {
            return true;
        }
        match self {
            PackSplit::All => true,
            PackSplit::Train => qid_num % 10 != 9,
            PackSplit::Eval => qid_num % 10 == 9,
        }
    }

    /// Holds out 10% of standalone wiki docs (`doc_id % 10 == 9`) when `total_docs >= 50`.
    #[inline]
    pub const fn allows_doc_id(self, doc_id: u64, total_docs: usize) -> bool {
        if total_docs < 50 {
            return true;
        }
        match self {
            PackSplit::All => true,
            PackSplit::Train => doc_id % 10 != 9,
            PackSplit::Eval => doc_id % 10 == 9,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CurriculumProfile {
    Easy,
    Pretrain,
    Balanced,
    Hard,
    Stage0,
    Stage1,
    Stage2,
    Stage3,
    Stage4,
}

impl CurriculumProfile {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            CurriculumProfile::Easy => "easy",
            CurriculumProfile::Pretrain => "pretrain",
            CurriculumProfile::Balanced => "balanced",
            CurriculumProfile::Hard => "hard",
            CurriculumProfile::Stage0 => "stage0",
            CurriculumProfile::Stage1 => "stage1",
            CurriculumProfile::Stage2 => "stage2",
            CurriculumProfile::Stage3 => "stage3",
            CurriculumProfile::Stage4 => "stage4",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "easy" => Some(CurriculumProfile::Easy),
            "pretrain" => Some(CurriculumProfile::Pretrain),
            "balanced" => Some(CurriculumProfile::Balanced),
            "hard" => Some(CurriculumProfile::Hard),
            "stage0" | "pstage0" | "p-stage-0" | "stage_0" => Some(CurriculumProfile::Stage0),
            "stage1" | "pstage1" | "p-stage-1" | "stage_1" => Some(CurriculumProfile::Stage1),
            "stage2" | "pstage2" | "p-stage-2" | "stage_2" => Some(CurriculumProfile::Stage2),
            "stage3" | "pstage3" | "p-stage-3" | "stage_3" => Some(CurriculumProfile::Stage3),
            "stage4" | "pstage4" | "p-stage-4" | "stage_4" => Some(CurriculumProfile::Stage4),
            _ => None,
        }
    }

    #[inline]
    pub const fn tier_weights(self) -> [u32; 5] {
        match self {
            CurriculumProfile::Easy => [55, 40, 5, 0, 0],
            CurriculumProfile::Pretrain => [30, 35, 20, 10, 5],
            CurriculumProfile::Balanced => [20, 30, 30, 20, 0],
            CurriculumProfile::Hard => [0, 0, 35, 40, 25],
            CurriculumProfile::Stage0 => [95, 5, 0, 0, 0],
            CurriculumProfile::Stage1 => [55, 45, 0, 0, 0],
            CurriculumProfile::Stage2 => [15, 45, 40, 0, 0],
            CurriculumProfile::Stage3 => [0, 10, 35, 35, 20],
            CurriculumProfile::Stage4 => [15, 20, 25, 25, 15],
        }
    }

    /// Optional synthetic pretraining stratum mix `[ST-0, ST-1, ST-2, ST-3, ST-4]`
    /// for progressive `P-Stage 0..4` profiles.
    #[inline]
    pub const fn stratum_ratios(self) -> Option<[u32; 5]> {
        match self {
            CurriculumProfile::Stage0 => Some([50, 40, 5, 5, 0]),
            CurriculumProfile::Stage1 => Some([15, 35, 25, 20, 5]),
            CurriculumProfile::Stage2 => Some([5, 20, 35, 25, 15]),
            CurriculumProfile::Stage3 => Some([5, 10, 30, 25, 30]),
            CurriculumProfile::Stage4 => Some([5, 5, 30, 25, 35]),
            _ => None,
        }
    }

    #[inline]
    pub fn sample_tier(self, roll_0_to_99: u64) -> DifficultyTier {
        self.sample_tier_masked(roll_0_to_99, 0)
    }

    #[inline]
    pub fn sample_tier_masked(self, roll: u64, tier_mask: u8) -> DifficultyTier {
        let base = self.tier_weights();
        let active_mask = tier_mask & 0x1F;
        let mut weights = [0u32; 5];
        let mut total = 0u64;
        for (idx, w_slot) in weights.iter_mut().enumerate() {
            let allowed = active_mask == 0 || (active_mask & (1u8 << idx)) != 0;
            if allowed {
                *w_slot = base[idx];
                total += base[idx] as u64;
            }
        }
        if total == 0 {
            for (idx, w_slot) in weights.iter_mut().enumerate() {
                if active_mask == 0 || (active_mask & (1u8 << idx)) != 0 {
                    *w_slot = 1;
                    total += 1;
                }
            }
        }
        let mut r = roll % total.max(1);
        for (idx, &w) in weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            if r < (w as u64) {
                return DifficultyTier::ALL[idx];
            }
            r -= w as u64;
        }
        DifficultyTier::Tier1
    }

    pub fn parse_tier_mask_csv(csv: &str) -> Result<u8, &'static str> {
        let trimmed = csv.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let mut mask = 0u8;
        for part in trimmed.split(',') {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            let num: u8 = t.parse().map_err(|_| "invalid tier integer")?;
            if !(1..=5).contains(&num) {
                return Err("tier must be in 1..=5");
            }
            mask |= 1u8 << (num - 1);
        }
        Ok(mask)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputFormat {
    Textbook,
    ChatMl,
    Jsonl,
}

impl OutputFormat {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            OutputFormat::Textbook => "textbook",
            OutputFormat::ChatMl => "chatml",
            OutputFormat::Jsonl => "jsonl",
        }
    }

    #[inline]
    pub const fn extension(self) -> &'static str {
        match self {
            OutputFormat::Textbook => "txt",
            OutputFormat::ChatMl => "chatml",
            OutputFormat::Jsonl => "jsonl",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "textbook" | "txt" => Some(OutputFormat::Textbook),
            "chatml" => Some(OutputFormat::ChatMl),
            "jsonl" => Some(OutputFormat::Jsonl),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnswerStyle {
    Natural,
    Labeled,
    StrictStructured,
}

impl AnswerStyle {
    pub const ALL: [AnswerStyle; 3] = [
        AnswerStyle::Natural,
        AnswerStyle::Labeled,
        AnswerStyle::StrictStructured,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            AnswerStyle::Natural => "natural",
            AnswerStyle::Labeled => "labeled",
            AnswerStyle::StrictStructured => "strict_structured",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceStyle {
    DenseStep,
    VerifyAndCite,
    ContradictionSearch,
    BridgeTrace,
}

impl TraceStyle {
    pub const ALL: [TraceStyle; 4] = [
        TraceStyle::DenseStep,
        TraceStyle::VerifyAndCite,
        TraceStyle::ContradictionSearch,
        TraceStyle::BridgeTrace,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            TraceStyle::DenseStep => "dense_step",
            TraceStyle::VerifyAndCite => "verify_and_cite",
            TraceStyle::ContradictionSearch => "contradiction_search",
            TraceStyle::BridgeTrace => "bridge_trace",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenMode {
    Pretrain,
    Sft,
    Rlvr,
}

impl GenMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            GenMode::Pretrain => "pretrain",
            GenMode::Sft => "sft",
            GenMode::Rlvr => "rlvr",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pretrain" => Some(GenMode::Pretrain),
            "sft" => Some(GenMode::Sft),
            "rlvr" => Some(GenMode::Rlvr),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compression {
    Zstd,
    None,
}

impl Compression {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Compression::Zstd => "zstd",
            Compression::None => "none",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "zstd" | "zst" => Some(Compression::Zstd),
            "none" | "raw" => Some(Compression::None),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    Io(String),
    TooSmall,
    BadMagic,
    UnsupportedVersion,
    UnsupportedEndianness,
    ChecksumMismatch,
    Overflow,
    OutOfBounds,
    DuplicateSection,
    MissingSection,
    OverlappingSections,
    AlignmentMismatch,
    InvalidUtf8,
    InvalidCsrRange,
    InvalidForeignIndex,
    UnsupportedInMilestone(u8),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackError::Io(msg) => write!(f, "pack I/O error: {msg}"),
            PackError::TooSmall => write!(f, "pack file smaller than 128-byte header"),
            PackError::BadMagic => write!(f, "bad pack magic (expected LEXQ)"),
            PackError::UnsupportedVersion => write!(f, "unsupported pack format version"),
            PackError::UnsupportedEndianness => write!(f, "unsupported pack endianness"),
            PackError::ChecksumMismatch => write!(f, "pack payload xxh3_64 checksum mismatch"),
            PackError::Overflow => write!(f, "arithmetic overflow validating pack offsets"),
            PackError::OutOfBounds => write!(f, "pack section or string offset out of bounds"),
            PackError::DuplicateSection => write!(f, "duplicate section kind in pack header"),
            PackError::MissingSection => write!(f, "missing required section in pack"),
            PackError::OverlappingSections => write!(f, "overlapping sections in pack"),
            PackError::AlignmentMismatch => write!(f, "pack section alignment mismatch"),
            PackError::InvalidUtf8 => write!(f, "invalid UTF-8 inside StringArena"),
            PackError::InvalidCsrRange => write!(f, "invalid CSR range in pack"),
            PackError::InvalidForeignIndex => write!(f, "invalid foreign index in pack"),
            PackError::UnsupportedInMilestone(m) => {
                write!(f, "UnsupportedInMilestone: requires milestone {m}")
            }
        }
    }
}

impl std::error::Error for PackError {}

impl From<std::io::Error> for PackError {
    fn from(err: std::io::Error) -> Self {
        PackError::Io(err.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DateError {
    ZeroYearForbidden,
    OutOfRangeYear,
    InvalidMonth,
    InvalidDay,
    InsufficientPrecision,
}

impl fmt::Display for DateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DateError::ZeroYearForbidden => write!(f, "historical year 0 is forbidden"),
            DateError::OutOfRangeYear => write!(f, "date year out of supported range"),
            DateError::InvalidMonth => write!(f, "invalid month (must be 1..=12)"),
            DateError::InvalidDay => write!(f, "invalid day for month/year"),
            DateError::InsufficientPrecision => write!(f, "insufficient date precision"),
        }
    }
}

impl std::error::Error for DateError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitError {
    UnknownUnit,
    DimensionMismatch,
    InvalidNumber,
    DivisionByZero,
    Overflow,
    AffineScaleUnsupported,
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnitError::UnknownUnit => write!(f, "unknown unit symbol"),
            UnitError::DimensionMismatch => write!(f, "unit dimension mismatch"),
            UnitError::InvalidNumber => write!(f, "invalid numeric quantity"),
            UnitError::DivisionByZero => write!(f, "division by zero in unit arithmetic"),
            UnitError::Overflow => write!(f, "rational arithmetic overflow"),
            UnitError::AffineScaleUnsupported => {
                write!(f, "affine temperature scale unsupported in compound operation")
            }
        }
    }
}

impl std::error::Error for UnitError {}
