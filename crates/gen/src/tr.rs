//! Native Turkish (`Lang::Tr`) generator covering all 18 families across P1–P4
//! (Phases 6A + 6B). Pure Rust, zero `std::fs` (WASM-safe), morphologically
//! inflected via [`lexq_core::tr_morph`], and verified against
//! `lexq_verify::verify_with_steps_lang(..., Lang::Tr)`.

use std::collections::BTreeMap;

use lexq_core::pack::schema::{
    CN_REL_AT_LOCATION, CN_REL_CAPABLE_OF, CN_REL_NOT_CAPABLE_OF, CN_REL_NOT_HAS_PROPERTY,
    CN_REL_NOT_USED_FOR, CN_REL_USED_FOR, DATE_FLAG_HAS_DAY, DATE_FLAG_HAS_MONTH,
    WIKI_SENT_FLAG_PARA_START,
};
use lexq_core::tr_morph::{
    tr_ablative, tr_accusative, tr_active_past, tr_dative, tr_genitive, tr_locative,
    tr_passive_past, tr_plural,
};
use lexq_core::units::{to_si_rational, unit_by_id};
use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, PackSplit, Pillar,
    SplitMix64, TraceStyle, completed_years, count_words_bytes, days_from_civil, hist_to_astro,
    is_valid_text, tr_to_lowercase,
};
use lexq_verify::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, NliLabel, VerifierSpec, write_json_str,
};

use crate::csp::{OrderClue, solve_order_count};
use crate::index::PackGenIndex;
use crate::p3::{format_claim_value, format_clean_qty_number, format_hist_date};
use crate::sample::SyntheticSample;

struct TrOrderSkin {
    items: &'static [&'static str],
    verb: &'static str,
    prompt_hdr: &'static str,
}

const TR_ORDER_SKINS: &[TrOrderSkin] = &[
    TrOrderSkin {
        items: &["Deniz", "Ece", "Kaan", "Mert", "Selin", "Zeynep", "Arda", "Defne"],
        verb: "sıradan önce gelir",
        prompt_hdr: "Yarışmacıların sıralama ipuçları:",
    },
    TrOrderSkin {
        items: &["Kuzey", "Güney", "Doğu", "Batı", "Yıldız", "Poyraz", "Lodos", "Karayel"],
        verb: "seferden önce kalkar",
        prompt_hdr: "Tren kalkış sırası kısıtları:",
    },
    TrOrderSkin {
        items: &["Alfa", "Beta", "Gama", "Delta", "Epsilon", "Zeta", "Eta", "Teta"],
        verb: "işlemden önce çalışır",
        prompt_hdr: "Görev zamanlama bağımlılıkları:",
    },
    TrOrderSkin {
        items: &["Aydın", "Bursa", "Edirne", "İzmir", "Konya", "Mardin", "Samsun", "Trabzon"],
        verb: "duraktan önce ziyaret edilir",
        prompt_hdr: "Güzergah ziyaret sırası kuralları:",
    },
    TrOrderSkin {
        items: &["Çınar", "Elma", "Meşe", "Sedir", "Söğüt", "Kavak", "Zeytin", "Ladin"],
        verb: "ağaçtan önce incelenir",
        prompt_hdr: "Botanik inceleme sırası ipuçları:",
    },
    TrOrderSkin {
        items: &["Bakır", "Demir", "Gümüş", "Kalay", "Nikel", "Çinko", "Altın", "Krom"],
        verb: "numuneden önce ölçülür",
        prompt_hdr: "Laboratuvar ölçüm sırası kısıtları:",
    },
];

const TR_LOCATIONS: &[&str] = &[
    "Ankara", "İstanbul", "İzmir", "Bursa", "Atölye", "Arşiv", "Kütüphane", "Laboratuvar",
];
const TR_ACTORS: &[&str] = &["Ayşe", "Mehmet", "Elif", "Can", "Zehra", "Emre", "Leyla", "Murat"];
const TR_DAYS: &[&str] = &["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi"];
const TR_ITEMS: &[&str] = &[
    "pusula", "harita", "defter", "ölçer", "dosya", "lamba", "kablo", "kutu", "kalem", "saat",
    "cetvel", "büyüteç",
];

const TR_TAXONOMY: &[(&str, &str)] = &[
    ("kedi", "memeli"),
    ("köpek", "memeli"),
    ("balina", "memeli"),
    ("kartal", "kuş"),
    ("penguen", "kuş"),
    ("somon", "balık"),
    ("papatya", "bitki"),
    ("çınar", "ağaç"),
    ("meşe", "ağaç"),
    ("çekiç", "alet"),
    ("tornavida", "alet"),
    ("pusula", "ölçüm cihazı"),
    ("keman", "müzik aleti"),
    ("flüt", "müzik aleti"),
    ("buğday", "tahıl"),
    ("elma", "meyve"),
    ("portakal", "meyve"),
    ("şahin", "yırtıcı kuş"),
    ("granit", "kayaç"),
    ("bakır", "metal"),
];

const TR_DISJOINT_SUPERS: &[(&str, &str)] = &[
    ("kedi", "kuş"),
    ("köpek", "balık"),
    ("kartal", "memeli"),
    ("çekiç", "meyve"),
    ("keman", "metal"),
    ("elma", "alet"),
    ("granit", "bitki"),
    ("bakır", "tahıl"),
    ("somon", "ağaç"),
    ("papatya", "müzik aleti"),
];

const TR_ACTION_VERBS: &[&str] = &[
    "kes", "hazırla", "onar", "incele", "temizle", "taşı", "ölç", "boya", "yaz", "çiz", "topla",
    "paketle", "düzenle", "kaydet", "kur", "aç", "kapat", "gönder", "üret", "işle", "tasarla",
    "güncelle", "doğrula", "kontrol et", "test et", "tamir et",
];

const TR_AGENTS: &[&str] = &[
    "mühendis", "uzman", "teknisyen", "araştırmacı", "tasarımcı", "editör", "gözlemci", "mimar",
];
const TR_PATIENTS: &[&str] = &[
    "rapor", "plan", "dosya", "cihaz", "harita", "şema", "kutu", "defter", "tablo", "numune",
];

const TR_LEX_CONTRAST: &[(&str, &str, &str)] = &[
    (
        "pusula",
        "manyetik iğnesiyle yön bulmaya yarayan araç",
        "sıvı sıcaklığını ölçen cam tüplü alet",
    ),
    (
        "mikroskop",
        "çok küçük nesneleri büyüterek incelemeyi sağlayan düzenek",
        "uzak gök cisimlerini gözlemlemeye yarayan ayna sistemi",
    ),
    (
        "kronometre",
        "geçen süreyi hassas biçimde ölçmeye yarayan zamanlayıcı",
        "atmosfer basıncını kaydeden ölçüm cihazı",
    ),
    (
        "sözlük",
        "sözcüklerin anlamlarını alfabetik sırayla açıklayan başvuru kaynağı",
        "ülkelerin sınırlarını ve başkentlerini gösteren çizim",
    ),
    (
        "algoritma",
        "bir problemi çözmek için tanımlanan sonlu ve sıralı işlem adımları",
        "bir cihazın yalnızca dış gövdesini koruyan metal kapak",
    ),
    (
        "katalizör",
        "kendisi tükenmeden kimyasal tepkime hızını artıran madde",
        "elektrik devresinde akımı tamamen kesen yalıtkan parça",
    ),
];

const TR_COMMONSENSE_PLAUSIBLE: &[(&str, &str)] = &[
    ("pusula", "yön bulmak"),
    ("makas", "kağıt kesmek"),
    ("fırın", "ekmek pişirmek"),
    ("köprü", "nehri geçmek"),
    ("şemsiye", "yağmurdan korunmak"),
    ("teleskop", "yıldızları gözlemlemek"),
    ("kalem", "not yazmak"),
    ("çekiç", "çivi çakmak"),
];

const TR_COMMONSENSE_IMPLAUSIBLE: &[(&str, &str)] = &[
    ("kağıt bardak", "çelik kiriş kesmek"),
    ("buz parçası", "kaynar suyu ısıtmak"),
    ("pamuk iplik", "beton duvar kırmak"),
    ("tahta kaşık", "elektrik akımı üretmek"),
    ("kum saati", "radyo sinyali yayınlamak"),
    ("cam şişe", "ağır treni çekmek"),
    ("kuru yaprak", "demir levha eritmek"),
    ("tüy kalem", "kaya parçalamak"),
];

#[inline]
fn pick_tr_skin_idx(len: usize, split: PackSplit, rng: &mut SplitMix64) -> usize {
    let mut allowed = Vec::with_capacity(len);
    for i in 0..len {
        if split.allows_pool_idx(i) {
            allowed.push(i);
        }
    }
    if allowed.is_empty() {
        rng.gen_range_usize(len)
    } else {
        allowed[rng.gen_range_usize(allowed.len())]
    }
}

#[inline]
fn end_dot(s: &str) -> &'static str {
    if s.ends_with('.') { "" } else { "." }
}

fn prop_label(pack: &KnowledgePack, pid: u32) -> String {
    pack.property_meta(pid)
        .map(|pm| pack.str_at(pm.label).to_owned())
        .unwrap_or_else(|| format!("P{pid}"))
}

#[allow(clippy::too_many_arguments)]
pub fn generate_tr_sample(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match family {
        FamilyId::DrtTransitiveOrder => gen_tr_transitive_order(id, tier, mode, split, rng),
        FamilyId::DrtEntityState => gen_tr_entity_state(id, tier, mode, split, rng),
        FamilyId::DrtScheduleGrid => gen_tr_schedule_grid(id, tier, mode, split, rng),
        FamilyId::DrtUnsolvableTrap => gen_tr_unsolvable_trap(id, tier, mode, split, rng),
        FamilyId::ConstraintNumberedList => gen_tr_numbered_list(id, tier, mode, split, rng),
        FamilyId::ConstraintStrictJson => gen_tr_strict_json(id, tier, mode, split, rng),
        FamilyId::ConstraintMultiRule => gen_tr_multi_rule(id, tier, mode, split, rng),
        FamilyId::NatlogMonotonicity => gen_tr_natlog(id, tier, mode, pack, index, rng),
        FamilyId::SyntaxIsomorphism => gen_tr_syntax_iso(id, tier, mode, pack, index, rng),
        FamilyId::LexSenseContrast => gen_tr_lex_sense(id, tier, mode, pack, index, rng),
        FamilyId::CommonsenseConflict => gen_tr_commonsense(id, tier, mode, pack, index, rng),
        FamilyId::WorldCleanSummary => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_world_summary(id, tier, mode, p, idx, rng))
        }
        FamilyId::WorldTemporalMath => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_world_temporal(id, tier, mode, p, idx, rng))
        }
        FamilyId::WorldTwoHopGraph => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_world_two_hop(id, tier, mode, p, idx, rng))
        }
        FamilyId::WorldQuantCompare => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_world_quant(id, tier, mode, p, idx, rng))
        }
        FamilyId::RagClaimVerify => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_rag_claim(id, tier, mode, p, idx, rng))
        }
        FamilyId::RagExtractiveQa => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_rag_qa(id, tier, mode, p, idx, rng))
        }
        FamilyId::RagTwoDocConflict => {
            pack.zip(index)
                .and_then(|(p, idx)| gen_tr_rag_conflict(id, tier, mode, p, idx, rng))
        }
    }
}

fn gen_tr_transitive_order(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let skin_idx = pick_tr_skin_idx(TR_ORDER_SKINS.len(), split, rng);
    let skin = &TR_ORDER_SKINS[skin_idx];
    let n = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 => 4,
        DifficultyTier::Tier3 => 5,
        DifficultyTier::Tier4 => 5,
        DifficultyTier::Tier5 => 6,
    };

    let mut chosen: Vec<&str> = skin.items.iter().copied().take(n).collect();
    for i in (1..n).rev() {
        let j = rng.gen_range_usize(i + 1);
        chosen.swap(i, j);
    }

    // Build minimal chain clues guaranteed unique by solve_order_count
    let mut clues = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        clues.push(OrderClue::Before(i, i + 1));
    }
    let solved = solve_order_count(n, &clues, 2);
    if solved.count != 1 {
        return None;
    }

    let mut clue_lines = Vec::new();
    let mut perm_idx: Vec<usize> = (0..(n - 1)).collect();
    for i in (1..perm_idx.len()).rev() {
        let j = rng.gen_range_usize(i + 1);
        perm_idx.swap(i, j);
    }
    for (ci, &idx) in perm_idx.iter().enumerate() {
        clue_lines.push(format!(
            "{}. {}, {} {}.",
            ci + 1,
            chosen[idx],
            tr_ablative(chosen[idx + 1], true),
            skin.verb
        ));
    }

    let mut prompt = format!(
        "{}\n{}\nİlk sıradan son sıraya tek doğru düzeni belirle.",
        skin.prompt_hdr,
        clue_lines.join("\n")
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satırı şu biçimde yaz: Son cevap: A, B, ...");
    }

    let chain_str = chosen.join(" -> ");
    let final_ans = chosen.join(", ");
    let steps = vec![
        format!("Kısıt: {} -> {}.", chosen[0], chosen[1]),
        format!("Durum: sıralama {chain_str}."),
    ];
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {final_ans}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtTransitiveOrder,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["drt_transitive_order", "tr", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: VerifierSpec::OrderedList {
            expected: chosen.into_iter().map(str::to_owned).collect(),
            allow_alias_per_slot: vec![Vec::new(); n],
            require_strict_order: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_entity_state(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let n = match tier {
        DifficultyTier::Tier1 => 2,
        DifficultyTier::Tier2 | DifficultyTier::Tier3 => 3,
        _ => 4,
    };
    let skin_idx = pick_tr_skin_idx(4, split, rng);
    let actor_off = (skin_idx * 2) % TR_ACTORS.len();
    let loc_off = (skin_idx * 2) % TR_LOCATIONS.len();

    let mut actors = Vec::with_capacity(n);
    let mut locs = Vec::with_capacity(n);
    for i in 0..n {
        actors.push(TR_ACTORS[(actor_off + i) % TR_ACTORS.len()]);
        locs.push(TR_LOCATIONS[(loc_off + i) % TR_LOCATIONS.len()]);
    }

    let mut state: Vec<usize> = (0..n).collect();
    let mut events = Vec::new();
    let mut steps = Vec::new();
    let mut init_pairs = Vec::new();
    for i in 0..n {
        init_pairs.push(format!("{}={}", actors[i], locs[state[i]]));
    }

    let moves = match tier {
        DifficultyTier::Tier1 => 1,
        DifficultyTier::Tier2 => 2,
        _ => 3,
    }
    .min(n);
    let is_tr_proper_loc = |loc: &str| matches!(loc, "Ankara" | "İstanbul" | "İzmir" | "Bursa");
    for m in 0..moves {
        let a_idx = m;
        let cur_l = state[a_idx];
        let next_l = (cur_l + 1 + rng.gen_range_usize(TR_LOCATIONS.len().max(2) - 1))
            % TR_LOCATIONS.len();
        let next_loc_name = TR_LOCATIONS[next_l];
        let cur_loc_name = if cur_l < locs.len() {
            locs[cur_l]
        } else {
            TR_LOCATIONS[cur_l % TR_LOCATIONS.len()]
        };
        if next_loc_name == cur_loc_name {
            continue;
        }
        let from_s = tr_ablative(cur_loc_name, is_tr_proper_loc(cur_loc_name));
        let to_s = tr_dative(next_loc_name, is_tr_proper_loc(next_loc_name));
        events.push(format!("{}, {from_s} {to_s} taşındı.", actors[a_idx]));
        state[a_idx] = next_l;
        steps.push(format!(
            "Adım {}: {}={next_loc_name}; {from_s} {to_s} taşındı.",
            steps.len() + 1,
            actors[a_idx]
        ));
    }
    if steps.is_empty() {
        return None;
    }

    let mut expected = BTreeMap::new();
    let mut final_pairs = Vec::new();
    for i in 0..n {
        let loc_name = TR_LOCATIONS[state[i] % TR_LOCATIONS.len()];
        expected.insert(actors[i].to_owned(), loc_name.to_owned());
        final_pairs.push(format!("{}={loc_name}", actors[i]));
    }
    let final_ans = final_pairs.join(", ");
    steps.push(format!("Durum: final {final_ans}."));
    let mut prompt = format!(
        "Başlangıç konumları: {}.\n{}\nSon konumları eşleştir.",
        init_pairs.join(", "),
        events.join(" ")
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: kişi=yer, ...");
    }

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {final_ans}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtEntityState,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["drt_entity_state", "tr", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: VerifierSpec::KeyValueMap {
            expected,
            aliases: BTreeMap::new(),
            require_all_keys: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_schedule_grid(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let n = match tier {
        DifficultyTier::Tier1 | DifficultyTier::Tier2 => 3,
        _ => 4,
    };
    let skin_idx = pick_tr_skin_idx(4, split, rng);
    let people: Vec<&str> = (0..n)
        .map(|i| TR_ACTORS[(skin_idx + i) % TR_ACTORS.len()])
        .collect();
    let days: Vec<&str> = (0..n)
        .map(|i| TR_DAYS[(i + (skin_idx % 2)) % TR_DAYS.len()])
        .collect();

    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.gen_range_usize(i + 1);
        perm.swap(i, j);
    }

    let mut clues = Vec::new();
    for i in 0..(n - 1) {
        clues.push(OrderClue::Before(perm[i], perm[i + 1]));
    }
    if solve_order_count(n, &clues, 2).count != 1 {
        return None;
    }

    let mut clue_texts = Vec::new();
    for i in 0..(n - 1) {
        clue_texts.push(format!(
            "{} günü nöbeti olan {}, {} günü olandan öncedir.",
            days[i], people[perm[i]], days[i + 1]
        ));
    }
    let mut expected = BTreeMap::new();
    let mut kv_pairs = Vec::new();
    for i in 0..n {
        expected.insert(people[perm[i]].to_owned(), days[i].to_owned());
        kv_pairs.push(format!("{}={}", people[perm[i]], days[i]));
    }
    let final_ans = kv_pairs.join(", ");

    let mut prompt = format!(
        "Çizelge eşleştirme ({}):\n{}\nHer kişiyi doğru güne ata.",
        days.join(", "),
        clue_texts.join(" ")
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: kişi=gün, ...");
    }

    let steps = vec![
        format!("Durum: {}={}.", people[perm[0]], days[0]),
        format!("Durum: final {final_ans}."),
    ];
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {final_ans}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtScheduleGrid,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["drt_schedule_grid", "tr", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: VerifierSpec::KeyValueMap {
            expected,
            aliases: BTreeMap::new(),
            require_all_keys: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_unsolvable_trap(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let skin_idx = pick_tr_skin_idx(TR_ORDER_SKINS.len(), split, rng);
    let skin = &TR_ORDER_SKINS[skin_idx];
    let a = skin.items[0];
    let b = skin.items[1];
    let c = skin.items[2];
    let is_contradiction = rng.gen_bool();

    let (clues_text, expected, steps) = if is_contradiction {
        (
            format!(
                "1. {}, {} öncedir.\n2. {}, {} öncedir.\n3. {}, {} öncedir.",
                a,
                tr_ablative(b, true),
                b,
                tr_ablative(c, true),
                c,
                tr_ablative(a, true)
            ),
            "Çelişki",
            vec![
                format!("Kısıt: {a} -> {b} -> {c} -> {a} döngü oluşturuyor."),
                "Durum: ipucu kümesi tutarsız, sınıflandırıldı: Çelişki.".to_owned(),
            ],
        )
    } else {
        (
            format!(
                "1. {}, {} öncedir.\n2. {}, {} öncedir.",
                a,
                tr_ablative(b, true),
                a,
                tr_ablative(c, true)
            ),
            "Yetersiz Bilgi",
            vec![
                format!("Kısıt: {b} ile {c} arasında sıra belirleyen ipucu yok."),
                "Durum: birden çok atama mümkün, sınıflandırıldı: Yetersiz Bilgi.".to_owned(),
            ],
        )
    };

    let mut prompt = format!(
        "Aşağıdaki ipuçlarını değerlendir ve 'Çelişki' ya da 'Yetersiz Bilgi' olarak sınıflandır:\n{clues_text}"
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <Çelişki|Yetersiz Bilgi>");
    }

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {expected}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtUnsolvableTrap,
        difficulty_tier: tier,
        style: TraceStyle::ContradictionSearch,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["drt_unsolvable_trap", "tr"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec!["Çelişki".to_owned(), "Yetersiz Bilgi".to_owned()],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_numbered_list(
    id: u64,
    tier: DifficultyTier,
    _mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let n = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 | DifficultyTier::Tier3 => 4,
        _ => 5,
    };
    let skin_idx = pick_tr_skin_idx(6, split, rng);
    let mut picked = Vec::with_capacity(n);
    for i in 0..n {
        picked.push(TR_ITEMS[(skin_idx + i * 2) % TR_ITEMS.len()]);
    }
    let response = picked
        .iter()
        .enumerate()
        .map(|(i, item)| format!("{}. {item}", i + 1))
        .collect::<Vec<_>>()
        .join("\n");

    let prompt = format!(
        "Tam olarak {n} numaralı madde ('1.'..'{n}.') kullanarak şu öğeleri eksiksiz listele: {}. Başka açıklama ekleme.",
        picked.join(", ")
    );

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::ConstraintNumberedList,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["constraint_numbered_list", "tr", "direct_output"],
        prompt,
        response: response.clone(),
        steps: Vec::new(),
        final_answer: response,
        verifier_spec: VerifierSpec::ConstraintBundle {
            min_words: None,
            max_words: None,
            exact_sentences: None,
            min_sentences: None,
            max_sentences: None,
            exact_items: Some(n),
            must_include: picked.into_iter().map(str::to_owned).collect(),
            must_exclude: Vec::new(),
            require_acrostic: None,
            require_sorted: false,
            ending_punct: None,
            forbid_markdown_bullets: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_strict_json(
    id: u64,
    tier: DifficultyTier,
    _mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let skin_idx = pick_tr_skin_idx(6, split, rng);
    let actor = TR_ACTORS[(skin_idx + rng.gen_range_usize(TR_ACTORS.len())) % TR_ACTORS.len()];
    let city = TR_LOCATIONS[(skin_idx + rng.gen_range_usize(4)) % 4];
    let count = (2 + rng.gen_range_usize(9)) as i64;
    let active = rng.gen_bool();

    let mut json_out = String::from("{");
    let mut exact_vals = BTreeMap::new();
    let mut req_keys = vec![
        JsonFieldSpec {
            name: "aktif".to_owned(),
            ty: JsonFieldType::Bool,
            min: None,
            max: None,
            enum_vals: None,
        },
        JsonFieldSpec {
            name: "kisi".to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: None,
        },
        JsonFieldSpec {
            name: "sayi".to_owned(),
            ty: JsonFieldType::Int,
            min: None,
            max: None,
            enum_vals: None,
        },
    ];
    write_json_str(&mut json_out, "aktif");
    json_out.push_str(if active { ":true," } else { ":false," });
    exact_vals.insert("aktif".to_owned(), JsonExpectedVal::Bool(active));
    write_json_str(&mut json_out, "kisi");
    json_out.push(':');
    write_json_str(&mut json_out, actor);
    json_out.push(',');
    exact_vals.insert("kisi".to_owned(), JsonExpectedVal::Str(actor.to_owned()));
    write_json_str(&mut json_out, "sayi");
    json_out.push(':');
    json_out.push_str(&count.to_string());
    exact_vals.insert("sayi".to_owned(), JsonExpectedVal::Int(count));

    if tier >= DifficultyTier::Tier3 {
        json_out.push(',');
        write_json_str(&mut json_out, "sehir");
        json_out.push(':');
        write_json_str(&mut json_out, city);
        req_keys.push(JsonFieldSpec {
            name: "sehir".to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: None,
        });
        exact_vals.insert("sehir".to_owned(), JsonExpectedVal::Str(city.to_owned()));
    }
    json_out.push('}');

    let prompt = if tier >= DifficultyTier::Tier3 {
        format!(
            "Yalnızca geçerli JSON döndür. Anahtarlar: aktif (bool={active}), kisi (string={actor}), sayi (integer={count}), sehir (string={city}). Ek metin veya kod bloğu yazma."
        )
    } else {
        format!(
            "Yalnızca geçerli JSON döndür. Anahtarlar: aktif (bool={active}), kisi (string={actor}), sayi (integer={count}). Ek metin veya kod bloğu yazma."
        )
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::ConstraintStrictJson,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["constraint_strict_json", "tr", "direct_output"],
        prompt,
        response: json_out.clone(),
        steps: Vec::new(),
        final_answer: json_out,
        verifier_spec: VerifierSpec::StrictJsonSchema {
            required_keys: req_keys,
            allow_extra_keys: false,
            exact_values: Some(exact_vals),
            require_sorted_keys: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_multi_rule(
    id: u64,
    tier: DifficultyTier,
    _mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let skin_idx = pick_tr_skin_idx(6, split, rng);
    let kw1 = TR_ITEMS[skin_idx % TR_ITEMS.len()];
    let kw2 = TR_ITEMS[(skin_idx + 3) % TR_ITEMS.len()];
    let banned = "yasak";
    let city = TR_LOCATIONS[skin_idx % 4];

    let response = format!(
        "{} {kw1} ve {kw2} düzenli olarak incelendi. Tüm ölçümler zamanında tamamlandı ve arşivde saklandı.",
        tr_locative(city, true)
    );
    let wc = count_words_bytes(response.as_bytes());
    let prompt = format!(
        "Tam olarak 2 cümlelik, {}-{} kelime arası, '{kw1}' ve '{kw2}' sözcüklerini içeren, '{banned}' sözcüğünü içermeyen ve nokta ile biten Türkçe bir açıklama yaz.",
        wc.saturating_sub(2),
        wc + 2
    );

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::ConstraintMultiRule,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_idx as u16,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["constraint_multi_rule", "tr", "direct_output"],
        prompt,
        response: response.clone(),
        steps: Vec::new(),
        final_answer: response,
        verifier_spec: VerifierSpec::ConstraintBundle {
            min_words: Some(wc.saturating_sub(2)),
            max_words: Some(wc + 2),
            exact_sentences: Some(2),
            min_sentences: None,
            max_sentences: None,
            exact_items: None,
            must_include: vec![kw1.to_owned(), kw2.to_owned()],
            must_exclude: vec![banned.to_owned()],
            require_acrostic: None,
            require_sorted: false,
            ending_punct: Some('.'),
            forbid_markdown_bullets: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

// ---------- Pillar 2 (Phase 6B): Native Turkish Linguistic Reasoning ----------

fn gen_tr_natlog(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    _pack: Option<&KnowledgePack>,
    _index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let pick = rng.gen_range_usize(3);
    let (premise, hyp, expected, steps) = match pick {
        0 => {
            let (sub, sup) = TR_TAXONOMY[rng.gen_range_usize(TR_TAXONOMY.len())];
            (
                format!("Tüm {} hareket eder.", tr_plural(sup)),
                format!("Tüm {} hareket eder.", tr_plural(sub)),
                "Destekleniyor",
                vec![
                    format!("Kural: taksonomi ilişkisinde {sub} bir alt kavram ve {sup} üst kavramdır."),
                    "Durum: yukarıdan aşağı monoton aktarım sonucu Destekleniyor.".to_owned(),
                ],
            )
        }
        1 => {
            let (sub, sup) = TR_TAXONOMY[rng.gen_range_usize(TR_TAXONOMY.len())];
            (
                format!("Hiçbir {sup} suda batmaz."),
                format!("Bazı {} suda batar.", tr_plural(sub)),
                "Çürütülüyor",
                vec![
                    format!("Kural: alt küme {sub}, üst küme {sup} özelliğini dışlar."),
                    "Durum: çelişen tümdengelim sonucu Çürütülüyor.".to_owned(),
                ],
            )
        }
        _ => {
            let (sub, sup) = TR_TAXONOMY[rng.gen_range_usize(TR_TAXONOMY.len())];
            (
                format!("Bazı {} hızlı gelişir.", tr_plural(sup)),
                format!("Tüm {} hızlı gelişir.", tr_plural(sub)),
                "Belirtilmemiş",
                vec![
                    format!("Kural: {sup} için kısmi önerme, alt kavram {sub} için genellenemez."),
                    "Durum: monotonluk garantisi yok, Belirtilmemiş.".to_owned(),
                ],
            )
        }
    };

    let mut prompt = format!(
        "Öncül: {premise}\nHipotez: {hyp}\nMantıksal ilişkiyi 'Destekleniyor', 'Çürütülüyor' veya 'Belirtilmemiş' olarak etiketle."
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <Destekleniyor|Çürütülüyor|Belirtilmemiş>");
    }

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {expected}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::NatlogMonotonicity,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: pick as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["natlog_monotonicity", "tr"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec![
                "Destekleniyor".to_owned(),
                "Çürütülüyor".to_owned(),
                "Belirtilmemiş".to_owned(),
            ],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn pick_tr_action_verb(pack: Option<&KnowledgePack>, index: Option<&PackGenIndex>, rng: &mut SplitMix64) -> String {
    if let (Some(p), Some(idx)) = (pack, index)
        && !idx.action_verbs.is_empty()
    {
        let e_idx = idx.action_verbs[rng.gen_range_usize(idx.action_verbs.len())];
        let w = p.str_at(p.kaikki_entries()[e_idx as usize].word).trim();
        if !w.is_empty() && is_valid_text(w.as_bytes(), lexq_core::Lang::Tr) {
            return w
                .strip_suffix("mak")
                .or_else(|| w.strip_suffix("mek"))
                .unwrap_or(w)
                .to_owned();
        }
    }
    TR_ACTION_VERBS[rng.gen_range_usize(TR_ACTION_VERBS.len())].to_owned()
}

fn gen_tr_syntax_iso(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let verb = pick_tr_action_verb(pack, index, rng);
    let agent = TR_AGENTS[rng.gen_range_usize(TR_AGENTS.len())];
    let patient = TR_PATIENTS[rng.gen_range_usize(TR_PATIENTS.len())];
    let other_agent = TR_AGENTS[(rng.gen_range_usize(TR_AGENTS.len() - 1) + 1) % TR_AGENTS.len()];
    let is_equiv = rng.gen_bool();

    let s_active = format!(
        "{} {} {}.",
        agent,
        tr_accusative(patient, false),
        tr_active_past(&verb)
    );
    let passive_agent = if is_equiv || other_agent == agent {
        agent
    } else {
        other_agent
    };
    let s_passive = format!(
        "{} {} tarafından {}.",
        patient,
        passive_agent,
        tr_passive_past(&verb)
    );
    let equiv = passive_agent == agent;
    let expected = if equiv { "Eşdeğer" } else { "Farklı" };
    let steps = vec![
        format!("Kural: etken ve edilgen çatı dönüşümünde özne={agent}, nesne={patient} karşılaştırılır."),
        format!(
            "Durum: anlam {} -> {expected}.",
            if equiv { "korundu" } else { "özne değişti" }
        ),
    ];

    let mut prompt = format!(
        "Cümle 1: {s_active}\nCümle 2: {s_passive}\nBu iki cümle anlamsal olarak 'Eşdeğer' mi yoksa 'Farklı' mı?"
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <Eşdeğer|Farklı>");
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {expected}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::SyntaxIsomorphism,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: if equiv { 0 } else { 1 },
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["syntax_isomorphism", "tr", "active_passive"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec!["Eşdeğer".to_owned(), "Farklı".to_owned()],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_lex_sense(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let (target_word, good_gloss, bad_gloss) = if let (Some(p), Some(idx)) = (pack, index)
        && idx.kaikki_valid_all.len() >= 2
    {
        let i1 = rng.gen_range_usize(idx.kaikki_valid_all.len());
        let i2 = (i1 + 1 + rng.gen_range_usize(idx.kaikki_valid_all.len() - 1))
            % idx.kaikki_valid_all.len();
        let (_, e1, s1) = idx.kaikki_valid_all[i1];
        let (_, e2, s2) = idx.kaikki_valid_all[i2];
        let w = p.str_at(p.kaikki_entries()[e1 as usize].word).to_owned();
        let g1 = p.str_at(p.kaikki_senses()[s1 as usize].gloss).to_owned();
        let g2 = p.str_at(p.kaikki_senses()[s2 as usize].gloss).to_owned();
        let w_pref = tr_to_lowercase(&w);
        if w_pref != tr_to_lowercase(p.str_at(p.kaikki_entries()[e2 as usize].word))
            && !g1.is_empty()
            && !g2.is_empty()
            && g1 != g2
        {
            (w, g1, g2)
        } else {
            let (cw, cg, cb) = TR_LEX_CONTRAST[rng.gen_range_usize(TR_LEX_CONTRAST.len())];
            (cw.to_owned(), cg.to_owned(), cb.to_owned())
        }
    } else {
        let (cw, cg, cb) = TR_LEX_CONTRAST[rng.gen_range_usize(TR_LEX_CONTRAST.len())];
        (cw.to_owned(), cg.to_owned(), cb.to_owned())
    };

    let swap = rng.gen_bool();
    let (opt_a, opt_b, expected) = if swap {
        (bad_gloss.as_str(), good_gloss.as_str(), "B")
    } else {
        (good_gloss.as_str(), bad_gloss.as_str(), "A")
    };
    let steps = vec![
        format!("Kural: '{target_word}' sözcüğünün doğru tanım anlamı seçilmelidir."),
        format!("Durum: {expected} seçeneği gerçek anlama uyuyor."),
    ];
    let mut prompt = format!(
        "'{target_word}' sözcüğüne en uygun tanım hangisidir?\nA) {opt_a}\nB) {opt_b}"
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <A|B>");
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {expected}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::LexSenseContrast,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: if swap { 1 } else { 0 },
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["lex_sense_contrast", "tr"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec!["A".to_owned(), "B".to_owned()],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_commonsense(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: Option<&KnowledgePack>,
    index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let use_plausible = rng.gen_bool();
    let (statement, expected, cue) = if let (Some(p), Some(idx)) = (pack, index)
        && ((use_plausible && !idx.cn_pos_edges.is_empty())
            || (!use_plausible && !idx.cn_neg_edges.is_empty()))
    {
        if use_plausible {
            let e_idx = idx.cn_pos_edges[rng.gen_range_usize(idx.cn_pos_edges.len())];
            let e = &p.cn_edges()[e_idx as usize];
            let s = p.str_at(e.subj);
            let o = p.str_at(e.obj);
            let verb_ph = match e.rel {
                CN_REL_CAPABLE_OF => format!("{s}, {o} yapabilir."),
                CN_REL_USED_FOR => format!("{s}, {o} için kullanılır."),
                CN_REL_AT_LOCATION => format!("{s}, {} bulunabilir.", tr_locative(o, false)),
                _ => format!("{s}, {} yapılmıştır.", tr_ablative(o, false)),
            };
            (verb_ph, "Mantıklı", "sağduyu ilişkisi destekleniyor")
        } else {
            let e_idx = idx.cn_neg_edges[rng.gen_range_usize(idx.cn_neg_edges.len())];
            let e = &p.cn_edges()[e_idx as usize];
            let s = p.str_at(e.subj);
            let o = p.str_at(e.obj);
            let stmt = match e.rel {
                CN_REL_NOT_CAPABLE_OF => format!("{s}, {o} yapabilir."),
                CN_REL_NOT_USED_FOR => format!("{s}, {o} için kullanılır."),
                CN_REL_NOT_HAS_PROPERTY => format!("{s}, {o} özelliğine sahiptir."),
                _ => format!("{s} ve {o} tamamen aynı şeydir."),
            };
            (stmt, "Mantıksız", "fiziksel ve kullanım özelliği çelişiyor")
        }
    } else if use_plausible {
        let (subj, use_for) = TR_COMMONSENSE_PLAUSIBLE[rng.gen_range_usize(TR_COMMONSENSE_PLAUSIBLE.len())];
        (
            format!("{subj}, {use_for} için kullanılır."),
            "Mantıklı",
            "günlük kullanım ve fiziksel işlev uyumlu",
        )
    } else if rng.gen_bool() {
        let (subj, bad_use) = TR_COMMONSENSE_IMPLAUSIBLE[rng.gen_range_usize(TR_COMMONSENSE_IMPLAUSIBLE.len())];
        (
            format!("{subj}, {bad_use} için kullanılır."),
            "Mantıksız",
            "fiziksel özellik ve kullanım çelişiyor",
        )
    } else {
        let (a, b) = TR_DISJOINT_SUPERS[rng.gen_range_usize(TR_DISJOINT_SUPERS.len())];
        (
            format!("Her {a} bir {} türüdür.", tr_strip_vowel_stub(b)),
            "Mantıksız",
            "sağduyu taksonomisi ayrık sınıfları reddeder",
        )
    };

    let steps = vec![
        format!("Kural: {cue}."),
        format!("Durum: ifade sınıflandırıldı: {expected}."),
    ];
    let mut prompt = format!(
        "Aşağıdaki ifadeyi sağduyu açısından 'Mantıklı' veya 'Mantıksız' olarak değerlendir:\n{statement}"
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <Mantıklı|Mantıksız>");
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {expected}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::CommonsenseConflict,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: if use_plausible { 0 } else { 1 },
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["commonsense_conflict", "tr"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec!["Mantıklı".to_owned(), "Mantıksız".to_owned()],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

#[inline]
fn tr_strip_vowel_stub(s: &str) -> &str {
    s
}

// ---------- Pillar 3: Turkish Grounded World Knowledge ----------

fn gen_tr_world_summary(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if mode != GenMode::Rlvr && !index.wiki_lead_docs.is_empty() {
        let doc_idx = index.wiki_lead_docs[rng.gen_range_usize(index.wiki_lead_docs.len())];
        let doc = &pack.wiki_docs()[doc_idx as usize];
        let title = pack.str_at(doc.title);
        let mut body = String::new();
        for s in pack.doc_sents(doc) {
            let txt = pack.str_at(s.text).trim();
            if txt.is_empty() {
                continue;
            }
            if !body.is_empty() {
                if (s.flags & WIKI_SENT_FLAG_PARA_START) != 0 {
                    body.push_str("\n\n");
                } else {
                    body.push(' ');
                }
            }
            body.push_str(txt);
        }
        if !title.is_empty() && !body.is_empty() {
            let response = format!("# {title}\n{body}");
            let wc = count_words_bytes(response.as_bytes());
            let mut sample = SyntheticSample {
                id,
                pillar: Pillar::World,
                domain: Domain::World,
                family: FamilyId::WorldCleanSummary,
                difficulty_tier: tier,
                style: TraceStyle::BridgeTrace,
                template_id: (doc.page_id % 100) as u16,
                answer_style: AnswerStyle::Natural,
                approx_tokens: 0,
                rule_tags: if mode == GenMode::Pretrain {
                    vec!["world_clean_summary", "tr", "pretrain_prose"]
                } else {
                    vec!["world_clean_summary", "tr"]
                },
                prompt: format!("{title} hakkında kısa ve doğru bir ansiklopedi özeti yaz."),
                response: response.clone(),
                steps: Vec::new(),
                final_answer: response,
                verifier_spec: VerifierSpec::ConstraintBundle {
                    min_words: Some(wc.saturating_sub(2)),
                    max_words: Some(wc + 2),
                    exact_sentences: None,
                    min_sentences: Some(1),
                    max_sentences: None,
                    exact_items: None,
                    must_include: vec![title.to_owned()],
                    must_exclude: Vec::new(),
                    require_acrostic: None,
                    require_sorted: false,
                    ending_punct: None,
                    forbid_markdown_bullets: false,
                },
                verified: false,
            };
            sample.recompute_approx_tokens();
            return Some(sample);
        }
    }

    if index.summary_entities.is_empty() {
        return None;
    }
    let ent_idx = index.summary_entities[rng.gen_range_usize(index.summary_entities.len())];
    let ent = pack.entities().get(ent_idx as usize)?;
    let mut attrs: Vec<(String, String, Vec<String>)> = Vec::new();
    for c in pack.entity_claims(ent) {
        let pl = prop_label(pack, c.prop_pid);
        if attrs.iter().any(|(k, _, _)| k == &pl) {
            continue;
        }
        if let Some((val_s, als)) = format_claim_value(pack, c) {
            attrs.push((pl, val_s, als));
        }
    }
    if attrs.len() < 2 {
        return None;
    }
    let take_n = if tier == DifficultyTier::Tier1 {
        2
    } else {
        attrs.len().min(3)
    };
    let chosen = &attrs[..take_n];
    let ent_name = pack.str_at(ent.label);
    let mut expected_map = BTreeMap::new();
    let mut alias_map = BTreeMap::new();
    let mut kv_pairs = Vec::new();
    let mut steps = Vec::new();
    for (k, v, als) in chosen {
        expected_map.insert(k.clone(), v.clone());
        if !als.is_empty() {
            alias_map.insert(k.clone(), als.clone());
        }
        kv_pairs.push(format!("{k}={v}"));
        steps.push(format!("Durum: {k} -> {v}."));
    }
    let final_ans = kv_pairs.join(", ");
    let req_keys: Vec<&str> = chosen.iter().map(|(k, _, _)| k.as_str()).collect();
    let mut prompt = format!(
        "{} doğrulanan bilgilerini bildir: {}.",
        tr_genitive(ent_name, true),
        req_keys.join(", ")
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: alan=değer, ...");
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {final_ans}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldCleanSummary,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: (ent.qid_num % 100) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["world_clean_summary", "tr"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: VerifierSpec::KeyValueMap {
            expected: expected_map,
            aliases: alias_map,
            require_all_keys: true,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_world_temporal(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.date_facts.len() < 2 {
        return None;
    }
    let i1 = rng.gen_range_usize(index.date_facts.len());
    let mut f1 = index.date_facts[i1];
    let mut f2 = index.date_facts
        [(i1 + 1 + rng.gen_range_usize(index.date_facts.len() - 1)) % index.date_facts.len()];
    if (f1.year, f1.month, f1.day) > (f2.year, f2.month, f2.day) {
        core::mem::swap(&mut f1, &mut f2);
    }
    let ents = pack.entities();
    let e1 = pack.str_at(ents[f1.ent_idx as usize].label);
    let e2 = pack.str_at(ents[f2.ent_idx as usize].label);
    let p1 = prop_label(pack, f1.pid);
    let p2 = prop_label(pack, f2.pid);
    let d1 = format_hist_date(f1.year, f1.month, f1.day, f1.flags);
    let d2 = format_hist_date(f2.year, f2.month, f2.day, f2.flags);
    let full_day = (f1.flags & DATE_FLAG_HAS_DAY) != 0
        && (f1.flags & DATE_FLAG_HAS_MONTH) != 0
        && (f2.flags & DATE_FLAG_HAS_DAY) != 0
        && (f2.flags & DATE_FLAG_HAS_MONTH) != 0;

    let (q, expected, steps) = if full_day && tier >= DifficultyTier::Tier4 && rng.gen_bool() {
        let j1 = days_from_civil(f1.year, f1.month, f1.day).ok()?;
        let j2 = days_from_civil(f2.year, f2.month, f2.day).ok()?;
        let delta = j2 - j1;
        (
            format!(
                "{} {p1} ({d1}) ile {} {p2} ({d2}) arasında tam kaç takvim günü vardır?",
                tr_genitive(e1, true),
                tr_genitive(e2, true)
            ),
            delta,
            vec![
                format!("Tarih farkı: başlangıç {d1}; bitiş {d2}."),
                format!("Tarih farkı: gün farkı = {delta}."),
            ],
        )
    } else if full_day && rng.gen_bool() {
        let age = completed_years((f1.year, f1.month, f1.day), (f2.year, f2.month, f2.day)).ok()?;
        (
            format!(
                "{} {p1} ({d1}) ile {} {p2} ({d2}) arasında kaç tam yıl geçmiştir?",
                tr_genitive(e1, true),
                tr_genitive(e2, true)
            ),
            age,
            vec![
                format!("Tarih farkı: başlangıç {d1}; hedef {d2}."),
                format!("Tarih farkı: tam yıl = {age}."),
            ],
        )
    } else {
        let a1 = hist_to_astro(f1.year).ok()?;
        let a2 = hist_to_astro(f2.year).ok()?;
        let diff = a2 - a1;
        (
            format!(
                "{} {p1} ({d1}) ile {} {p2} ({d2}) arasındaki yıl farkı kaçtır?",
                tr_genitive(e1, true),
                tr_genitive(e2, true)
            ),
            diff,
            vec![
                format!("Tarih farkı: astronomik ölçekte {a1} ve {a2}."),
                format!("Tarih farkı: ({a2} - {a1}) = {diff}."),
            ],
        )
    };

    let mut prompt = q;
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <tamsayı>");
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {expected}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldTemporalMath,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: (i1 % 16) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["world_temporal_math", "tr"],
        prompt,
        response,
        steps,
        final_answer: expected.to_string(),
        verifier_spec: VerifierSpec::ExactIntOrYear {
            expected,
            allow_year_suffix: false,
            min_val: Some(0),
            max_val: Some(50_000_000),
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_world_two_hop(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.two_hop_chains.is_empty() {
        return None;
    }
    let (a_idx, p1, b_idx, p2, c_idx) =
        index.two_hop_chains[rng.gen_range_usize(index.two_hop_chains.len())];
    let ents = pack.entities();
    let a = pack.str_at(ents[a_idx as usize].label);
    let b = pack.str_at(ents[b_idx as usize].label);
    let c = pack.str_at(ents[c_idx as usize].label);
    let p1_lbl = prop_label(pack, p1);
    let p2_lbl = prop_label(pack, p2);

    let mut prompt = format!(
        "İki adımlı bilgi sorgusu: {} {p1_lbl} varlığının {p2_lbl} nedir?",
        tr_genitive(a, true)
    );
    if mode == GenMode::Rlvr {
        prompt.push_str(" Ara köprü varlığını yaz ve şu satırla bitir: Son cevap: <varlık>");
    }
    let steps = vec![
        format!("Köprü: {} {p1_lbl} -> {b}{}", tr_genitive(a, true), end_dot(b)),
        format!("Adım 2: {} {p2_lbl} -> {c}{}", tr_genitive(b, true), end_dot(c)),
    ];
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {c}"));
    let aliases: Vec<String> = pack
        .entity_aliases(&ents[c_idx as usize])
        .iter()
        .map(|al| pack.str_at(al.alias).to_owned())
        .collect();

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::World,
        domain: Domain::World,
        family: FamilyId::WorldTwoHopGraph,
        difficulty_tier: tier,
        style: TraceStyle::BridgeTrace,
        template_id: ((p1 ^ p2) % 64) as u16,
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["world_two_hop_graph", "tr", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: c.to_owned(),
        verifier_spec: VerifierSpec::ExactEntityAlias {
            canonical: c.to_owned(),
            aliases,
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_world_quant(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.qty_buckets.is_empty() {
        return None;
    }
    let ents = pack.entities();
    let bucket = &index.qty_buckets[rng.gen_range_usize(index.qty_buckets.len())];
    for i in 0..bucket.len().min(24) {
        for j in (i + 1)..bucket.len().min(24) {
            let a = &bucket[i];
            let b = &bucket[j];
            if ents[a.ent_idx as usize].qid_num == ents[b.ent_idx as usize].qid_num {
                continue;
            }
            if let (Some(ua), Some(ub)) = (unit_by_id(a.unit_id), unit_by_id(b.unit_id))
                && let (Ok(sa), Ok(sb)) = (
                    to_si_rational(a.num, a.den, ua),
                    to_si_rational(b.num, b.den, ub),
                )
                && sa != sb
            {
                let a_ent = &ents[a.ent_idx as usize];
                let b_ent = &ents[b.ent_idx as usize];
                let a_name = pack.str_at(a_ent.label);
                let b_name = pack.str_at(b_ent.label);
                let pl = prop_label(pack, a.pid);
                let a_val = format_clean_qty_number(a.num, a.den);
                let b_val = format_clean_qty_number(b.num, b.den);
                let (winner, w_ent) = if sb.le_same_dim(sa).unwrap_or(false) {
                    (a_name, a_ent)
                } else {
                    (b_name, b_ent)
                };
                let mut prompt = format!(
                    "Birim karşılaştırması ({pl}): {a_name} {a_val} {}, {b_name} {b_val} {}. Hangisinin {pl} değeri daha büyüktür?",
                    ua.canonical, ub.canonical
                );
                if mode == GenMode::Rlvr {
                    prompt.push_str(" Son satır: Son cevap: <varlık>");
                }
                let steps = vec![
                    format!(
                        "Birim: {a_val} {} ve {b_val} {} ortak SI tabanına çevrilir.",
                        ua.canonical, ub.canonical
                    ),
                    format!("Birim: {winner} {pl} açısından daha büyüktür."),
                ];
                let mut response = steps.join("\n");
                response.push('\n');
                response.push_str(&format!("Son cevap: {winner}"));
                let aliases: Vec<String> = pack
                    .entity_aliases(w_ent)
                    .iter()
                    .map(|al| pack.str_at(al.alias).to_owned())
                    .collect();
                let mut sample = SyntheticSample {
                    id,
                    pillar: Pillar::World,
                    domain: Domain::World,
                    family: FamilyId::WorldQuantCompare,
                    difficulty_tier: tier,
                    style: TraceStyle::BridgeTrace,
                    template_id: (a.pid % 64) as u16,
                    answer_style: AnswerStyle::Labeled,
                    approx_tokens: 0,
                    rule_tags: vec!["world_quant_compare", "tr", "unit_convert"],
                    prompt,
                    response,
                    steps,
                    final_answer: winner.to_owned(),
                    verifier_spec: VerifierSpec::ExactEntityAlias {
                        canonical: winner.to_owned(),
                        aliases,
                        case_sensitive: false,
                    },
                    verified: false,
                };
                sample.recompute_approx_tokens();
                return Some(sample);
            }
        }
    }
    None
}

// ---------- Pillar 4: Turkish Grounded Extractive RAG ----------

fn extract_tr_year(s: &str) -> Option<(usize, &str)> {
    for (idx, tok) in s.split_whitespace().enumerate() {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_digit());
        if clean.len() == 4
            && (clean.starts_with('1') || clean.starts_with('2'))
            && let Some(pos) = s.find(clean)
        {
            let _ = idx;
            return Some((pos, clean));
        }
    }
    None
}

fn gen_tr_rag_claim(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.wiki_lead_docs.is_empty() {
        return None;
    }
    let doc_idx = index.wiki_lead_docs[rng.gen_range_usize(index.wiki_lead_docs.len())];
    let doc = &pack.wiki_docs()[doc_idx as usize];
    let title = pack.str_at(doc.title);
    let sents: Vec<&str> = pack
        .doc_sents(doc)
        .iter()
        .map(|s| pack.str_at(s.text).trim())
        .filter(|s| s.len() >= 20)
        .collect();
    if sents.is_empty() {
        return None;
    }
    let passage = sents.join(" ");
    let target_sent = sents[rng.gen_range_usize(sents.len())];
    let span_lim = target_sent.len().min(140);
    let mut cut = span_lim;
    while cut > 0 && !target_sent.is_char_boundary(cut) {
        cut -= 1;
    }
    let span_slice = if cut < target_sent.len() {
        target_sent[..cut]
            .rfind(' ')
            .map(|sp| target_sent[..sp].trim())
            .unwrap_or(target_sent[..cut].trim())
    } else {
        target_sent.trim()
    };
    if span_slice.len() < 12 || !passage.contains(span_slice) {
        return None;
    }

    let roll = rng.gen_range_usize(3);
    let (claim, label, verdict_tr, span_out, steps) = if roll == 0 {
        (
            target_sent.to_owned(),
            NliLabel::Supported,
            "Destekleniyor",
            format!("\"{span_slice}\""),
            vec![
                format!("Kanıt: \"{span_slice}\""),
                "Kontrol: metin iddiayı doğrudan destekliyor.".to_owned(),
            ],
        )
    } else if roll == 1
        && let Some((ypos, yr_str)) = extract_tr_year(target_sent)
        && let Ok(yr_num) = yr_str.parse::<i32>()
    {
        let bad_yr = (yr_num + 17).to_string();
        let mut mutated = String::with_capacity(target_sent.len());
        mutated.push_str(&target_sent[..ypos]);
        mutated.push_str(&bad_yr);
        mutated.push_str(&target_sent[ypos + yr_str.len()..]);
        (
            mutated,
            NliLabel::Refuted,
            "Çürütülüyor",
            format!("\"{span_slice}\""),
            vec![
                format!("Kanıt: \"{span_slice}\""),
                format!("Kontrol: metin {yr_str} diyor, {bad_yr} iddiasını çürütüyor."),
            ],
        )
    } else {
        (
            format!("{title} 2099 yılında okyanus dibinde ödül kazanmıştır."),
            NliLabel::NotMentioned,
            "Belirtilmemiş",
            "YOK".to_owned(),
            vec![
                "Kanıt: YOK".to_owned(),
                format!("Kontrol: {title} metninde bu iddiayı doğrulayan bilgi belirtilmemiş."),
            ],
        )
    };

    let mut prompt = format!("Metin:\n{passage}\n\nİddia: {claim}\nİddiayı metne göre doğrula.");
    if mode == GenMode::Rlvr {
        prompt.push_str(
            "\nSon satırlar:\nKarar: <Destekleniyor|Çürütülüyor|Belirtilmemiş>\nKanıt: \"<birebir alıntı veya YOK>\"",
        );
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Karar: {verdict_tr}\nKanıt: {span_out}"));

    let gold_spans = if label == NliLabel::NotMentioned {
        Vec::new()
    } else {
        vec![span_slice.to_owned()]
    };
    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Rag,
        domain: Domain::Rag,
        family: FamilyId::RagClaimVerify,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: roll as u16,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["rag_claim_verify", "tr"],
        prompt,
        response,
        steps,
        final_answer: verdict_tr.to_owned(),
        verifier_spec: VerifierSpec::NliWithSpan {
            label,
            passage,
            gold_spans,
            max_span_chars: 220,
            max_passage_ratio: 0.90,
            forbidden_leak_terms: Vec::new(),
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_rag_qa(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.wiki_lead_docs.is_empty() {
        return None;
    }
    let doc_idx = index.wiki_lead_docs[rng.gen_range_usize(index.wiki_lead_docs.len())];
    let doc = &pack.wiki_docs()[doc_idx as usize];
    let title = pack.str_at(doc.title);
    let sents: Vec<&str> = pack
        .doc_sents(doc)
        .iter()
        .map(|s| pack.str_at(s.text).trim())
        .filter(|s| s.len() >= 18)
        .collect();
    if sents.is_empty() {
        return None;
    }
    let passage = sents.join(" ");
    let abstain = rng.gen_bool();
    let (question, expected_opt, answer_str, steps) = if abstain {
        (
            format!("{title} için verilen metinde resmi posta kodu nedir?"),
            None,
            "Metinde belirtilmemiştir.".to_owned(),
            vec![
                format!("Kontrol: {title} metninde posta kodu bilgisi belirtilmemiş, çekin."),
                format!("Kontrol: {title} için uydurma yapmadan çekinme yanıtı ver."),
            ],
        )
    } else if let Some((_, yr_str)) = extract_tr_year(&passage) {
        (
            format!("{title} hakkında verilen metinde geçen yıl hangisidir?"),
            Some(yr_str.to_owned()),
            yr_str.to_owned(),
            vec![
                format!("Kanıt: metinde {yr_str} yılı yer alıyor."),
                format!("Kontrol: {yr_str} tam eşleşme."),
            ],
        )
    } else {
        (
            "Verilen metin hangi konu başlığı hakkındadır?".to_owned(),
            Some(title.to_owned()),
            title.to_owned(),
            vec![
                format!("Kanıt: metin doğrudan {title} konusunu anlatıyor."),
                format!("Kontrol: {title} tam eşleşme."),
            ],
        )
    };

    let mut prompt = format!("Metin:\n{passage}\n\nSoru: {question}");
    if mode == GenMode::Rlvr {
        prompt.push_str(" Son satır: Son cevap: <yanıt veya Metinde belirtilmemiştir.>");
    }
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&format!("Son cevap: {answer_str}"));

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Rag,
        domain: Domain::Rag,
        family: FamilyId::RagExtractiveQa,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: if abstain { 1 } else { 0 },
        answer_style: AnswerStyle::Labeled,
        approx_tokens: 0,
        rule_tags: vec!["rag_extractive_qa", "tr"],
        prompt,
        response,
        steps,
        final_answer: answer_str,
        verifier_spec: VerifierSpec::AbstentionCheck {
            should_abstain: abstain,
            expected_answer: expected_opt,
            aliases: Vec::new(),
            abstention_phrases: vec!["metinde belirtilmemiştir".to_owned()],
            passage,
            forbidden_leak_terms: Vec::new(),
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_tr_rag_conflict(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let (entity_name, attr, val_a, val_b) = if !index.date_facts.is_empty() {
        let df = index.date_facts[rng.gen_range_usize(index.date_facts.len())];
        let name = pack.str_at(pack.entities()[df.ent_idx as usize].label).to_owned();
        let attr = prop_label(pack, df.pid);
        let va = df.year.abs().to_string();
        let vb = (df.year.abs() + 12).to_string();
        (name, attr, va, vb)
    } else if !index.wiki_lead_docs.is_empty() {
        let d = &pack.wiki_docs()[index.wiki_lead_docs[rng.gen_range_usize(index.wiki_lead_docs.len())] as usize];
        let name = pack.str_at(d.title).to_owned();
        let va = (1910 + rng.gen_range_usize(90)).to_string();
        let vb = (1910 + ((rng.gen_range_usize(80) + 10) % 90)).to_string();
        if va == vb {
            return None;
        }
        (name, "kuruluş yılı".to_owned(), va, vb)
    } else {
        return None;
    };

    let doc_a = format!("Kaynak A: {} {attr} {val_a} olarak kaydedilmiştir.", tr_genitive(&entity_name, true));
    let doc_b = format!("Kaynak B: {} {attr} {val_b} olarak bildirilmiştir.", tr_genitive(&entity_name, true));
    let steps = vec![
        format!("Kontrol: Kaynak A {attr} için {val_a} veriyor."),
        format!("Kontrol: Kaynak B {attr} için {val_b} veriyor; çelişki var."),
    ];
    let mut prompt = format!("{doc_a}\n{doc_b}\nİki kaynak arasındaki çelişkiyi raporla.");
    if mode == GenMode::Rlvr {
        prompt.push_str("\nSon satırlar:\nÖzellik: <alan>\nKaynak A: <değer A>\nKaynak B: <değer B>");
    }
    let response = format!(
        "{}\nÖzellik: {attr}\nKaynak A: {val_a}\nKaynak B: {val_b}",
        steps.join("\n")
    );

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Rag,
        domain: Domain::Rag,
        family: FamilyId::RagTwoDocConflict,
        difficulty_tier: tier,
        style: TraceStyle::ContradictionSearch,
        template_id: 0,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["rag_two_doc_conflict", "tr"],
        prompt,
        response,
        steps,
        final_answer: format!("{val_a} vs {val_b}"),
        verifier_spec: VerifierSpec::ConflictPairCheck {
            claim_a: val_a,
            claim_b: val_b,
            conflict_attr: attr,
            doc_a,
            doc_b,
            allow_aliases_a: Vec::new(),
            allow_aliases_b: Vec::new(),
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}
