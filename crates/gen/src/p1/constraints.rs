use core::fmt::Write as _;
use std::collections::BTreeMap;

use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, PackSplit, Pillar,
    SplitMix64, TraceStyle, count_sentences_bytes, count_words_bytes,
};
use lexq_verify::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, VerifierSpec, write_json_str,
};

use crate::index::PackGenIndex;
use crate::sample::SyntheticSample;
use crate::skins::pick_skin_for_split;

const LEXICAL_ITEMS: &[(&str, &str)] = &[
    ("Amber", "Amber lantern on shelf"),
    ("Anchor", "Anchor cable coiled neatly"),
    ("Apricot", "Apricot basket near gate"),
    ("Beacon", "Beacon light flashes twice"),
    ("Bronze", "Bronze compass inside case"),
    ("Banyan", "Banyan shade covers path"),
    ("Cedar", "Cedar plank nailed straight"),
    ("Cobalt", "Cobalt glaze on bowl"),
    ("Canyon", "Canyon trail winds north"),
    ("Delta", "Delta boat moored safely"),
    ("Dune", "Dune ridge faces west"),
    ("Damask", "Damask cloth folded cleanly"),
    ("Emerald", "Emerald ring inside drawer"),
    ("Estuary", "Estuary tide rises fast"),
    ("Elm", "Elm branch shades bench"),
    ("Falcon", "Falcon glides above ridge"),
    ("Fjord", "Fjord water stays calm"),
    ("Flint", "Flint spark lights stove"),
    ("Granite", "Granite step worn smooth"),
    ("Grove", "Grove path leads home"),
    ("Garnet", "Garnet pin on coat"),
    ("Harbor", "Harbor bell rings noon"),
    ("Hazel", "Hazel twig bends east"),
    ("Horizon", "Horizon line glows gold"),
    ("Indigo", "Indigo dye stains wool"),
    ("Island", "Island ferry docks early"),
    ("Ivory", "Ivory chess piece carved"),
    ("Jasper", "Jasper stone polished bright"),
    ("Juniper", "Juniper shrub scents air"),
    ("Jetty", "Jetty lamp burns steady"),
    ("Kestrel", "Kestrel perches on post"),
    ("Kettle", "Kettle boils before dawn"),
    ("Kelp", "Kelp dries on rock"),
    ("Lantern", "Lantern oil lasts overnight"),
    ("Lichen", "Lichen covers old stone"),
    ("Loom", "Loom shuttle moves briskly"),
    ("Marble", "Marble arch stands tall"),
    ("Meadow", "Meadow grass sways gently"),
    ("Monsoon", "Monsoon rain cools soil"),
    ("Nectar", "Nectar draws busy bees"),
    ("Nutmeg", "Nutmeg spice warms cider"),
    ("North", "North wind brings frost"),
    ("Opal", "Opal pendant catches light"),
    ("Orchard", "Orchard gate opens wide"),
    ("Osprey", "Osprey dives toward river"),
    ("Pebble", "Pebble skips across pond"),
    ("Pine", "Pine needle scents forest"),
    ("Prairie", "Prairie sky stretches far"),
    ("Quartz", "Quartz crystal gleams clear"),
    ("Quarry", "Quarry wall shows strata"),
    ("Quill", "Quill pen rests beside"),
    ("Redwood", "Redwood trunk towers high"),
    ("Ripple", "Ripple spreads over lake"),
    ("Rivet", "Rivet holds iron plate"),
    ("Saffron", "Saffron thread colors rice"),
    ("Spruce", "Spruce cone drops softly"),
    ("Summit", "Summit camp greets sunrise"),
    ("Thistle", "Thistle blooms near fence"),
    ("Timber", "Timber beam supports roof"),
    ("Tundra", "Tundra moss hugs ground"),
    ("Umber", "Umber pigment shades canvas"),
    ("Upland", "Upland stream runs cold"),
    ("Urn", "Urn rests on plinth"),
    ("Velvet", "Velvet curtain blocks glare"),
    ("Vessel", "Vessel enters quiet bay"),
    ("Viola", "Viola string hums clear"),
    ("Walnut", "Walnut table gleams bright"),
    ("Willow", "Willow bough sweeps stream"),
    ("Wren", "Wren sings at sunrise"),
    ("Xenon", "Xenon bulb illuminates hall"),
    ("Xylem", "Xylem tissue carries water"),
    ("Yarrow", "Yarrow herb grows wild"),
    ("Yew", "Yew hedge borders lawn"),
    ("Zebra", "Zebra finch hops lightly"),
    ("Zenith", "Zenith star shines overhead"),
    ("Zircon", "Zircon gem sparkles blue"),
    ("Alder", "Alder creek flows swiftly downhill"),
    ("Basalt", "Basalt column stands beside trail"),
    ("Clover", "Clover field blooms every spring"),
    ("Derrick", "Derrick crane lifts timber beams"),
    ("Ember", "Ember hearth warms cold cabin"),
    ("Fennel", "Fennel seed scents warm bread"),
    ("Gale", "Gale sweeps across outer harbor"),
    ("Helix", "Helix staircase climbs brick tower"),
    ("Iron", "Iron hinge swings heavy gate"),
    ("Jade", "Jade clasp fastens travel cloak"),
    ("Kayak", "Kayak glides past rocky headland"),
    ("Larch", "Larch needle turns bright gold"),
    ("Maple", "Maple sap fills copper bucket"),
    ("Nettle", "Nettle leaf borders stone path"),
    ("Ochre", "Ochre ridge catches sunset glow"),
    ("Plover", "Plover nests along sandy dune"),
    ("Quince", "Quince jam fills glass jar"),
    ("Rowan", "Rowan berry feeds winter birds"),
    ("Slate", "Slate roof sheds heavy rain"),
    ("Tarn", "Tarn reflects distant granite peak"),
    ("Umbra", "Umbra shadow cools dry meadow"),
    ("Vireo", "Vireo calls from tall cedar"),
    ("Wedge", "Wedge holds oak plank steady"),
    ("Xeric", "Xeric shrub survives desert frost"),
    ("Yucca", "Yucca bloom towers above sand"),
    ("Zephyr", "Zephyr ripples calm morning bay"),
];

const ACROSTIC_WORDS: &[&str] = &[
    "STAR", "WIND", "LAMP", "SHIP", "GOLD", "ROCK", "WAVE", "BARK", "COLD", "FERN", "MINT",
    "PEAK", "SAND", "TIME", "GLOW", "CLAY",
    "AMBER", "CEDAR", "FLINT", "GROVE", "MAPLE", "ORBIT", "PRISM", "RIDGE", "SHORE", "SPARK",
    "BADGE", "CLOUD", "DELTA", "FROST", "HAVEN", "QUART",
    "BRIDGE", "PLANET", "SIGNAL", "BEACON", "ANCHOR", "HARBOR", "CASTLE", "FALCON", "GARDEN",
    "ISLAND", "JUNGLE", "MEADOW", "SILVER", "TIMBER", "VESSEL", "WINTER",
    "BRIGADE", "CHAPTER", "COMPASS", "GLACIER", "GRANITE", "HORIZON", "JOURNEY", "LANTERN",
    "NETWORK", "ORCHARD", "PHANTOM", "QUARTET", "TRANSIT", "VENTURE",
];

const BANNED_POOL: &[&str] = &[
    "plastic", "steam", "rubber", "diesel", "nylon", "coal", "sugar", "neon", "vinyl", "chalk",
    "velvet", "soot", "rust", "tar", "ash", "foam",
];

const ADJECTIVES: &[&str] = &[
    "steady", "clean", "bright", "calm", "tight", "fresh", "smooth", "clear", "cool", "warm",
    "sharp", "brisk",
];

const VERBS_TRANS: &[&str] = &[
    "carries", "monitors", "delivers", "records", "inspects", "routes", "shields", "guides",
    "calibrates", "balances", "checks", "secures",
];

const TIME_PHRASES: &[&str] = &[
    "before dawn",
    "near the gate",
    "at noon",
    "along the pier",
    "inside the bay",
    "before dusk",
    "on schedule",
    "each hour",
    "every morning",
    "through the pass",
    "across the yard",
    "under clear skies",
];

pub fn gen_numbered_list(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_numbered_list_for_split(id, tier, mode, PackSplit::All, rng)
}

pub fn gen_numbered_list_for_split(
    id: u64,
    tier: DifficultyTier,
    _mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let n_items = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 => 4,
        DifficultyTier::Tier3 => 5,
        DifficultyTier::Tier4 => 6,
        DifficultyTier::Tier5 => 7,
    };

    let use_acrostic = tier >= DifficultyTier::Tier3;
    let require_sorted = !use_acrostic && tier >= DifficultyTier::Tier2 && rng.gen_bool();
    let banned_word = BANNED_POOL[rng.gen_range_usize(BANNED_POOL.len())];

    let mut chosen: Vec<&str> = Vec::with_capacity(n_items);
    let mut acrostic_str: Option<String> = None;

    if use_acrostic {
        let mut valid_acro: Vec<&str> = ACROSTIC_WORDS
            .iter()
            .enumerate()
            .filter(|(idx, w)| w.len() == n_items && split.allows_pool_idx(*idx))
            .map(|(_, &w)| w)
            .collect();
        if valid_acro.is_empty() {
            valid_acro = ACROSTIC_WORDS
                .iter()
                .copied()
                .filter(|w| w.len() == n_items)
                .collect();
        }
        let word = if !valid_acro.is_empty() {
            valid_acro[rng.gen_range_usize(valid_acro.len())]
        } else {
            "SIGNAL"
        };
        acrostic_str = Some(word.to_owned());
        for ch in word.chars() {
            let matches: Vec<&str> = LEXICAL_ITEMS
                .iter()
                .filter(|(lead, phrase)| {
                    lead.starts_with(ch) && !phrase.to_ascii_lowercase().contains(banned_word)
                })
                .map(|(_, phrase)| *phrase)
                .collect();
            let pick = matches[rng.gen_range_usize(matches.len())];
            chosen.push(pick);
        }
    } else {
        let mut idxs: Vec<usize> = (0..LEXICAL_ITEMS.len()).collect();
        rng.shuffle(&mut idxs);
        for i in idxs {
            let phrase = LEXICAL_ITEMS[i].1;
            if !phrase.to_ascii_lowercase().contains(banned_word) {
                chosen.push(phrase);
                if chosen.len() == n_items {
                    break;
                }
            }
        }
        if require_sorted {
            chosen.sort_by_key(|s| s.to_ascii_lowercase());
        }
    }

    let min_w = chosen
        .iter()
        .map(|s| count_words_bytes(s.as_bytes()))
        .min()
        .unwrap_or(2);
    let max_w = chosen
        .iter()
        .map(|s| count_words_bytes(s.as_bytes()))
        .max()
        .unwrap_or(5);

    let inc_candidate = chosen[rng.gen_range_usize(chosen.len())]
        .split_whitespace()
        .next()
        .unwrap_or("amber")
        .to_ascii_lowercase();

    let mut response = String::with_capacity(256);
    for (idx, item) in chosen.iter().enumerate() {
        if idx > 0 {
            response.push('\n');
        }
        let _ = write!(response, "{}. {item}", idx + 1);
    }

    let word_rule = if min_w == max_w {
        format!("Each item must have exactly {min_w} words.")
    } else {
        format!("Each item must have {min_w} to {max_w} words.")
    };
    let mut prompt = String::with_capacity(256);
    let list_intro = match rng.gen_range_usize(5) {
        0 => format!("Output an exact numbered list of {n_items} items (`1.` through `{n_items}.`) with no intro or outro text."),
        1 => format!("Produce strictly {n_items} numbered lines (`1.` to `{n_items}.`) with zero preamble or trailing commentary."),
        2 => format!("Format a clean {n_items}-entry numbered inventory (`1.`..`{n_items}.`) and emit nothing outside the list."),
        3 => format!("Write exactly {n_items} items numbered `1.` through `{n_items}.`; omit any explanation before or after."),
        _ => format!("Return a bare {n_items}-line numbered checklist (`1.` through `{n_items}.`) obeying every constraint below."),
    };
    let _ = write!(
        prompt,
        "{list_intro}\nRules:\n- {word_rule}\n- Include the word \"{inc_candidate}\" in at least one item.\n- Do NOT use the word \"{banned_word}\"."
    );
    if require_sorted {
        prompt.push_str("\n- Items must be in alphabetical order.");
    }
    if let Some(ref acro) = acrostic_str {
        let _ = write!(
            prompt,
            "\n- The first letters of the {n_items} items must spell \"{acro}\"."
        );
    }

    let spec = VerifierSpec::ConstraintBundle {
        min_words: Some(min_w),
        max_words: Some(max_w),
        exact_sentences: None,
        min_sentences: None,
        max_sentences: None,
        exact_items: Some(n_items),
        must_include: vec![inc_candidate],
        must_exclude: vec![banned_word.to_owned()],
        require_acrostic: acrostic_str,
        require_sorted,
        ending_punct: None,
        forbid_markdown_bullets: false,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::ConstraintNumberedList,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: (rng.next_u64() % 16) as u16,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["constraint_numbered_list", "format_obedience"],
        prompt,
        response: response.clone(),
        steps: Vec::new(),
        final_answer: response,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}

pub fn gen_strict_json(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_strict_json_for_split(id, tier, mode, PackSplit::All, rng)
}

pub fn gen_strict_json_for_split(
    id: u64,
    tier: DifficultyTier,
    _mode: GenMode,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let (skin, skin_id) = pick_skin_for_split(rng, split);
    let entity = skin.entities[rng.gen_range_usize(skin.entities.len())];
    let slot = skin.slots[rng.gen_range_usize(skin.slots.len())];
    let role = skin.roles[rng.gen_range_usize(skin.roles.len())];
    let obj1 = skin.objects[rng.gen_range_usize(skin.objects.len())];
    let obj2 = skin.objects[(rng.gen_range_usize(skin.objects.len() - 1) + 1) % skin.objects.len()];
    let active = rng.gen_bool();
    let priority = (rng.gen_range_u64(9) + 1) as i64;
    let code_a = (rng.gen_range_u64(40) + 10) as i64;
    let code_b = (rng.gen_range_u64(40) + 51) as i64;

    let (k_flag, k_name, k_num, k_tag, k_arr_s, k_arr_i) = match rng.gen_range_usize(6) {
        0 => ("active", "entity", "priority", "role", "items", "codes"),
        1 => ("enabled", "unit", "level", "zone", "sensors", "ports"),
        2 => ("cleared", "subject", "rank", "sector", "assets", "pins"),
        3 => ("verified", "label", "score", "group", "tags", "ids"),
        4 => ("ready", "asset", "tier", "track", "tools", "slots"),
        _ => ("valid", "node", "grade", "class", "keys", "nums"),
    };

    let mut required_keys = vec![
        JsonFieldSpec {
            name: k_flag.to_owned(),
            ty: JsonFieldType::Bool,
            min: None,
            max: None,
            enum_vals: None,
        },
        JsonFieldSpec {
            name: k_name.to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: None,
        },
        JsonFieldSpec {
            name: k_num.to_owned(),
            ty: JsonFieldType::Int,
            min: Some(1),
            max: Some(10),
            enum_vals: None,
        },
    ];

    let mut exact_map = BTreeMap::new();
    exact_map.insert(k_flag.to_owned(), JsonExpectedVal::Bool(active));
    exact_map.insert(k_name.to_owned(), JsonExpectedVal::Str(entity.to_owned()));
    exact_map.insert(k_num.to_owned(), JsonExpectedVal::Int(priority));

    if tier >= DifficultyTier::Tier2 {
        required_keys.push(JsonFieldSpec {
            name: k_tag.to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: Some(vec![role.to_owned(), slot.to_owned()]),
        });
        exact_map.insert(k_tag.to_owned(), JsonExpectedVal::Str(role.to_owned()));
    }
    if tier >= DifficultyTier::Tier3 {
        required_keys.push(JsonFieldSpec {
            name: k_arr_s.to_owned(),
            ty: JsonFieldType::ArrayStr,
            min: Some(2),
            max: Some(2),
            enum_vals: None,
        });
        exact_map.insert(
            k_arr_s.to_owned(),
            JsonExpectedVal::ArrayStr(vec![obj1.to_owned(), obj2.to_owned()]),
        );
    }
    if tier >= DifficultyTier::Tier4 {
        let code_c = (code_b + 7) % 90 + 10;
        let arr_len = if tier >= DifficultyTier::Tier5 { 3i64 } else { 2i64 };
        required_keys.push(JsonFieldSpec {
            name: k_arr_i.to_owned(),
            ty: JsonFieldType::ArrayInt,
            min: Some(arr_len),
            max: Some(arr_len),
            enum_vals: None,
        });
        exact_map.insert(
            k_arr_i.to_owned(),
            JsonExpectedVal::ArrayInt(if tier >= DifficultyTier::Tier5 {
                vec![code_a, code_b, code_c]
            } else {
                vec![code_a, code_b]
            }),
        );
    }
    if tier >= DifficultyTier::Tier5 {
        required_keys.push(JsonFieldSpec {
            name: "location".to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: Some(vec![slot.to_owned(), obj1.to_owned()]),
        });
        exact_map.insert("location".to_owned(), JsonExpectedVal::Str(slot.to_owned()));
    }

    required_keys.sort_by(|a, b| a.name.cmp(&b.name));

    let mut json_out = String::from("{");
    for (idx, field) in required_keys.iter().enumerate() {
        if idx > 0 {
            json_out.push(',');
        }
        write_json_str(&mut json_out, &field.name);
        json_out.push(':');
        match &exact_map[&field.name] {
            JsonExpectedVal::Bool(b) => {
                let _ = write!(json_out, "{b}");
            }
            JsonExpectedVal::Int(n) => {
                let _ = write!(json_out, "{n}");
            }
            JsonExpectedVal::Str(s) => write_json_str(&mut json_out, s),
            JsonExpectedVal::ArrayStr(arr) => {
                json_out.push('[');
                for (j, s) in arr.iter().enumerate() {
                    if j > 0 {
                        json_out.push(',');
                    }
                    write_json_str(&mut json_out, s);
                }
                json_out.push(']');
            }
            JsonExpectedVal::ArrayInt(arr) => {
                json_out.push('[');
                for (j, n) in arr.iter().enumerate() {
                    if j > 0 {
                        json_out.push(',');
                    }
                    let _ = write!(json_out, "{n}");
                }
                json_out.push(']');
            }
        }
    }
    json_out.push('}');

    let json_lead = match rng.gen_range_usize(5) {
        0 => format!(
            "Generate a strict JSON object (no markdown fences, no extra text) for {} `{entity}` with {k_flag}={active}, {k_num}={priority} (range 1..10)",
            skin.id
        ),
        1 => format!(
            "Emit a bare JSON payload (no code blocks, no prose) representing {} record `{entity}`: {k_flag}={active}, {k_num}={priority} (1..10)",
            skin.id
        ),
        2 => format!(
            "Serialize a compact telemetry JSON object (only raw `{{...}}`) for {} `{entity}` where {k_flag}={active}, {k_num}={priority} (1..10)",
            skin.id
        ),
        3 => format!(
            "Produce a machine-readable JSON config for {} `{entity}` with {k_flag}={active}, {k_num}={priority} (1..10)",
            skin.id
        ),
        _ => format!(
            "Output a single schema-locked JSON record (zero markdown backticks) for {} `{entity}` with {k_flag}={active}, {k_num}={priority} (1..10)",
            skin.id
        ),
    };
    let mut prompt = json_lead;
    if tier >= DifficultyTier::Tier2 {
        let _ = write!(prompt, ", {k_tag}=\"{role}\"");
    }
    if tier >= DifficultyTier::Tier3 {
        let _ = write!(prompt, ", {k_arr_s}=[\"{obj1}\", \"{obj2}\"]");
    }
    if tier >= DifficultyTier::Tier4 {
        let code_c = (code_b + 7) % 90 + 10;
        if tier >= DifficultyTier::Tier5 {
            let _ = write!(prompt, ", {k_arr_i}=[{code_a}, {code_b}, {code_c}], location=\"{slot}\"");
        } else {
            let _ = write!(prompt, ", {k_arr_i}=[{code_a}, {code_b}]");
        }
    }
    prompt.push_str(". Keys must be sorted alphabetically with no extra keys.");

    let spec = VerifierSpec::StrictJsonSchema {
        required_keys,
        allow_extra_keys: false,
        exact_values: Some(exact_map),
        require_sorted_keys: true,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::ConstraintStrictJson,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_id,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["constraint_strict_json", "strict_json", "no_fences"],
        prompt,
        response: json_out.clone(),
        steps: Vec::new(),
        final_answer: json_out,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}

pub fn gen_multi_rule(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_multi_rule_for_split(id, tier, mode, PackSplit::All, pack, pack_index, rng)
}

pub fn gen_multi_rule_for_split(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    split: PackSplit,
    pack: Option<&KnowledgePack>,
    pack_index: Option<&PackGenIndex>,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let target_sents = match tier {
        DifficultyTier::Tier1 => 2,
        DifficultyTier::Tier2 | DifficultyTier::Tier3 => 3,
        _ => 4,
    };

    // Anti-Swamp #1: in Pretrain/SFT with a pack, emit genuine curated human Wiki prose
    // rather than CFG-assembled sentences as gold targets.
    if mode != GenMode::Rlvr
        && let (Some(p), Some(idx)) = (pack, pack_index)
        && !idx.wiki_lead_docs.is_empty()
    {
        for _ in 0..16 {
            let doc_idx = idx.wiki_lead_docs[rng.gen_range_usize(idx.wiki_lead_docs.len())];
            let doc = &p.wiki_docs()[doc_idx as usize];
            let sents: Vec<&str> = p
                .doc_sents(doc)
                .iter()
                .map(|s| p.str_at(s.text).trim())
                .filter(|s| !s.is_empty())
                .collect();
            let take_n = target_sents.min(sents.len());
            if take_n < 2 {
                continue;
            }
            let excerpt = sents[..take_n].join(" ");
            let sc = count_sentences_bytes(excerpt.as_bytes());
            if !(2..=4).contains(&sc) {
                continue;
            }
            let Some(last_ch) = excerpt.chars().last() else {
                continue;
            };
            if !matches!(last_ch, '.' | '!' | '?') {
                continue;
            }
            let wc = count_words_bytes(excerpt.as_bytes());
            if wc < 16 {
                continue;
            }
            let low = excerpt.to_ascii_lowercase();
            let mut inc_words: Vec<String> = Vec::new();
            for raw in excerpt.split(|c: char| !c.is_ascii_alphanumeric()) {
                if raw.len() >= 6
                    && raw.bytes().all(|b| b.is_ascii_alphabetic())
                    && !inc_words.iter().any(|w| w.eq_ignore_ascii_case(raw))
                {
                    inc_words.push(raw.to_owned());
                    if inc_words.len() == 2 {
                        break;
                    }
                }
            }
            if inc_words.len() < 2 {
                continue;
            }
            let ban_start = rng.gen_range_usize(BANNED_POOL.len());
            let Some(banned) = (0..BANNED_POOL.len())
                .map(|off| BANNED_POOL[(ban_start + off) % BANNED_POOL.len()])
                .find(|b| !low.contains(b))
            else {
                continue;
            };
            let min_w = wc.saturating_sub(4).max(12);
            let max_w = wc + 4;
            let prompt = format!(
                "Write a factual English summary paragraph about `{}` satisfying ALL rules:\n- Exact sentence count: {sc}\n- Word count between {min_w} and {max_w} words\n- Must include: {}\n- Must NOT include: \"{}\"\n- Must end with `{last_ch}`",
                p.str_at(doc.title),
                inc_words.join(", "),
                banned
            );
            let spec = VerifierSpec::ConstraintBundle {
                min_words: Some(min_w),
                max_words: Some(max_w),
                exact_sentences: Some(sc),
                min_sentences: None,
                max_sentences: None,
                exact_items: None,
                must_include: inc_words,
                must_exclude: vec![banned.to_owned()],
                require_acrostic: None,
                require_sorted: false,
                ending_punct: Some(last_ch),
                forbid_markdown_bullets: false,
            };
            let mut sample = SyntheticSample {
                id,
                pillar: Pillar::Logic,
                domain: Domain::Logic,
                family: FamilyId::ConstraintMultiRule,
                difficulty_tier: tier,
                style: TraceStyle::DenseStep,
                template_id: (doc.page_id % 100) as u16,
                answer_style: AnswerStyle::Natural,
                approx_tokens: 0,
                rule_tags: vec!["constraint_multi_rule", "format_obedience", "wiki_lead_prose"],
                prompt,
                response: excerpt.clone(),
                steps: Vec::new(),
                final_answer: excerpt,
                verifier_spec: spec,
                verified: false,
            };
            sample.recompute_approx_tokens();
            return sample;
        }
    }

    let (skin, skin_id) = pick_skin_for_split(rng, split);
    let ent1 = skin.entities[rng.gen_range_usize(skin.entities.len())];
    let ent2 = skin.entities[(rng.gen_range_usize(skin.entities.len() - 1) + 1) % skin.entities.len()];
    let slot = skin.slots[rng.gen_range_usize(skin.slots.len())];
    let role = skin.roles[rng.gen_range_usize(skin.roles.len())];
    let obj = skin.objects[rng.gen_range_usize(skin.objects.len())];
    let adj1 = ADJECTIVES[rng.gen_range_usize(ADJECTIVES.len())];
    let adj2 = ADJECTIVES[(rng.gen_range_usize(ADJECTIVES.len() - 1) + 1) % ADJECTIVES.len()];
    let verb1 = VERBS_TRANS[rng.gen_range_usize(VERBS_TRANS.len())];
    let verb2 = VERBS_TRANS[(rng.gen_range_usize(VERBS_TRANS.len() - 1) + 1) % VERBS_TRANS.len()];
    let tp1 = TIME_PHRASES[rng.gen_range_usize(TIME_PHRASES.len())];
    let tp2 = TIME_PHRASES[(rng.gen_range_usize(TIME_PHRASES.len() - 1) + 1) % TIME_PHRASES.len()];

    let end_char = if tier >= DifficultyTier::Tier4 && rng.gen_bool() {
        '!'
    } else {
        '.'
    };

    let para_variant = rng.gen_range_usize(4);
    let [s1, s2, s3, s4] = match para_variant {
        0 => [
            format!("The {adj1} {} {ent1} {verb1} the {obj} {tp1}.", skin.entity_noun),
            format!("Station {slot} assigns {role} crew to support {ent2} {tp2}."),
            format!("Every {adj2} team {verb2} the {role} log before inspection closes."),
            format!("Final records confirm {ent1} and {ent2} remain fully synchronized."),
        ],
        1 => [
            format!("Operations at {slot} cleared {} {ent1} after testing the {obj}.", skin.entity_noun),
            format!("Meanwhile {ent2} {verb1} the {adj1} {role} checklist {tp1}."),
            format!("Supervisors report that {slot} stays steady under {adj2} load."),
            format!("The log confirms both {ent1} and {ent2} passed audit {tp2}."),
        ],
        2 => [
            format!("During shift handover, {ent1} transfers the {obj} through {slot} {tp1}."),
            format!("Each {adj1} technician {verb2} the {role} sensor beside {ent2}."),
            format!("No faults appear while the {adj2} unit holds pressure {tp2}."),
            format!("Dispatch closes {slot} once {ent1} signs off."),
        ],
        _ => [
            format!("Field archive entries show {} {ent1} arriving at {slot} {tp1}.", skin.entity_noun),
            format!("Inspectors paired {role} equipment with {adj1} {ent2} {tp2}."),
            format!("Routine calibration {verb1} the {obj} along a {adj2} corridor."),
            format!("Updated ledgers list {ent1} alongside {slot} without error."),
        ],
    };

    let all_sents = [s1, s2, s3, s4];
    let mut text = String::with_capacity(256);
    for (i, s) in all_sents.iter().enumerate().take(target_sents) {
        if i > 0 {
            text.push(' ');
        }
        if i + 1 == target_sents {
            text.push_str(&s[..s.len() - 1]);
            text.push(end_char);
        } else {
            text.push_str(s);
        }
    }

    let text_lower = text.to_ascii_lowercase();
    let ban_start = rng.gen_range_usize(BANNED_POOL.len());
    let banned = (0..BANNED_POOL.len())
        .map(|off| BANNED_POOL[(ban_start + off) % BANNED_POOL.len()])
        .find(|cand| !text_lower.contains(cand))
        .unwrap_or(BANNED_POOL[ban_start]);

    let wc = count_words_bytes(text.as_bytes());
    let min_w = wc.saturating_sub(4).max(8);
    let max_w = wc + 4;

    let must_include = vec![ent1.to_owned(), slot.to_owned()];
    let must_exclude = vec![banned.to_owned()];

    let header = match rng.gen_range_usize(5) {
        0 => "Write a clean English paragraph satisfying ALL rules:",
        1 => "Draft a concise operational note obeying every constraint below:",
        2 => "Compose a compliant prose brief matching all specifications:",
        3 => "Author a plain-text editorial summary satisfying all rules:",
        _ => "Produce a structured multi-sentence summary meeting every rule:",
    };
    let mut prompt = format!(
        "{header}\n- Exact sentence count: {target_sents}\n- Word count between {min_w} and {max_w} words\n- Must include: {}\n- Must NOT include: \"{}\"\n- Must end with `{end_char}`",
        must_include.join(", "),
        banned
    );
    if tier >= DifficultyTier::Tier3 {
        prompt.push_str("\n- Do not include markdown formatting or bullet points.");
    }

    let spec = VerifierSpec::ConstraintBundle {
        min_words: Some(min_w),
        max_words: Some(max_w),
        exact_sentences: Some(target_sents),
        min_sentences: None,
        max_sentences: None,
        exact_items: None,
        must_include,
        must_exclude,
        require_acrostic: None,
        require_sorted: false,
        ending_punct: Some(end_char),
        forbid_markdown_bullets: tier >= DifficultyTier::Tier3,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::ConstraintMultiRule,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_id,
        answer_style: AnswerStyle::StrictStructured,
        approx_tokens: 0,
        rule_tags: vec!["constraint_multi_rule", "format_obedience"],
        prompt,
        response: text.clone(),
        steps: Vec::new(),
        final_answer: text,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}
