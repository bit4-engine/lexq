use core::fmt::Write as _;
use std::collections::BTreeMap;

use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, Pillar, SplitMix64,
    TraceStyle, count_sentences_bytes, count_words_bytes,
};
use lexq_verify::{
    JsonExpectedVal, JsonFieldSpec, JsonFieldType, VerifierSpec, write_json_str,
};

use crate::index::PackGenIndex;
use crate::sample::SyntheticSample;
use crate::skins::SKINS;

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
];

const ACROSTIC_WORDS: &[&str] = &[
    "STAR", "WIND", "LAMP", "SHIP", "GOLD", "ROCK", "WAVE", "BARK", "COLD", "FERN", "MINT",
    "PEAK", "SAND", "TIME", "GLOW", "CLAY", "AMBER", "CEDAR", "FLINT", "GROVE", "MAPLE", "ORBIT",
    "PRISM", "RIDGE", "SHORE", "SPARK", "BRIDGE", "PLANET", "SIGNAL", "BEACON", "ANCHOR", "HARBOR",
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
    _mode: GenMode,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let n_items = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 => 4,
        DifficultyTier::Tier3 => 5,
        DifficultyTier::Tier4 => 6,
        DifficultyTier::Tier5 => 6,
    };

    let use_acrostic = tier >= DifficultyTier::Tier3;
    let require_sorted = !use_acrostic && tier >= DifficultyTier::Tier2 && rng.gen_bool();
    let banned_word = BANNED_POOL[rng.gen_range_usize(BANNED_POOL.len())];

    let mut chosen: Vec<&str> = Vec::with_capacity(n_items);
    let mut acrostic_str: Option<String> = None;

    if use_acrostic {
        let valid_acro: Vec<&str> = ACROSTIC_WORDS
            .iter()
            .copied()
            .filter(|w| w.len() == n_items)
            .collect();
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
    let _ = write!(
        prompt,
        "Output an exact numbered list of {n_items} items (`1.` through `{n_items}.`) with no intro or outro text.\nRules:\n- {word_rule}\n- Include the word \"{inc_candidate}\" in at least one item.\n- Do NOT use the word \"{banned_word}\"."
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
    _mode: GenMode,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let skin_idx = rng.gen_range_usize(SKINS.len());
    let skin = &SKINS[skin_idx];
    let entity = skin.entities[rng.gen_range_usize(skin.entities.len())];
    let slot = skin.slots[rng.gen_range_usize(skin.slots.len())];
    let role = skin.roles[rng.gen_range_usize(skin.roles.len())];
    let obj1 = skin.objects[rng.gen_range_usize(skin.objects.len())];
    let obj2 = skin.objects[(rng.gen_range_usize(skin.objects.len() - 1) + 1) % skin.objects.len()];
    let active = rng.gen_bool();
    let priority = (rng.gen_range_u64(9) + 1) as i64;
    let code_a = (rng.gen_range_u64(40) + 10) as i64;
    let code_b = (rng.gen_range_u64(40) + 51) as i64;

    let mut required_keys = vec![
        JsonFieldSpec {
            name: "active".to_owned(),
            ty: JsonFieldType::Bool,
            min: None,
            max: None,
            enum_vals: None,
        },
        JsonFieldSpec {
            name: "entity".to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: None,
        },
        JsonFieldSpec {
            name: "priority".to_owned(),
            ty: JsonFieldType::Int,
            min: Some(1),
            max: Some(10),
            enum_vals: None,
        },
    ];

    let mut exact_map = BTreeMap::new();
    exact_map.insert("active".to_owned(), JsonExpectedVal::Bool(active));
    exact_map.insert("entity".to_owned(), JsonExpectedVal::Str(entity.to_owned()));
    exact_map.insert("priority".to_owned(), JsonExpectedVal::Int(priority));

    if tier >= DifficultyTier::Tier2 {
        required_keys.push(JsonFieldSpec {
            name: "role".to_owned(),
            ty: JsonFieldType::Str,
            min: None,
            max: None,
            enum_vals: Some(vec![role.to_owned(), slot.to_owned()]),
        });
        exact_map.insert("role".to_owned(), JsonExpectedVal::Str(role.to_owned()));
    }
    if tier >= DifficultyTier::Tier3 {
        required_keys.push(JsonFieldSpec {
            name: "items".to_owned(),
            ty: JsonFieldType::ArrayStr,
            min: Some(2),
            max: Some(2),
            enum_vals: None,
        });
        exact_map.insert(
            "items".to_owned(),
            JsonExpectedVal::ArrayStr(vec![obj1.to_owned(), obj2.to_owned()]),
        );
    }
    if tier >= DifficultyTier::Tier4 {
        required_keys.push(JsonFieldSpec {
            name: "codes".to_owned(),
            ty: JsonFieldType::ArrayInt,
            min: Some(2),
            max: Some(2),
            enum_vals: None,
        });
        exact_map.insert(
            "codes".to_owned(),
            JsonExpectedVal::ArrayInt(vec![code_a, code_b]),
        );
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

    let mut prompt = format!(
        "Generate a strict JSON object (no markdown fences, no extra text) for {} record `{entity}` with active={active}, priority={priority} (range 1..10)",
        skin.id
    );
    if tier >= DifficultyTier::Tier2 {
        let _ = write!(prompt, ", role=\"{role}\"");
    }
    if tier >= DifficultyTier::Tier3 {
        let _ = write!(prompt, ", items=[\"{obj1}\", \"{obj2}\"]");
    }
    if tier >= DifficultyTier::Tier4 {
        let _ = write!(prompt, ", codes=[{code_a}, {code_b}]");
    }
    prompt.push_str(". Keys must be sorted alphabetically with no extra keys.");

    let spec = VerifierSpec::StrictJsonSchema {
        required_keys,
        allow_extra_keys: false,
        exact_values: Some(exact_map),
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
            let Some(banned) = BANNED_POOL.iter().copied().find(|b| !low.contains(b)) else {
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

    let skin_idx = rng.gen_range_usize(SKINS.len());
    let skin = &SKINS[skin_idx];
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

    let s1 = format!("The {adj1} {} {ent1} {verb1} the {obj} {tp1}.", skin.entity_noun);
    let s2 = format!(
        "Station {slot} assigns {role} crew to support {ent2} {tp2}."
    );
    let s3 = format!(
        "Every {adj2} team {verb2} the {role} log before inspection closes."
    );
    let s4 = format!(
        "Final records confirm {ent1} and {ent2} remain fully synchronized."
    );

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
    let mut banned = BANNED_POOL[rng.gen_range_usize(BANNED_POOL.len())];
    for cand in BANNED_POOL {
        if !text_lower.contains(cand) {
            banned = cand;
            break;
        }
    }

    let wc = count_words_bytes(text.as_bytes());
    let min_w = wc.saturating_sub(4).max(8);
    let max_w = wc + 4;

    let must_include = vec![ent1.to_owned(), slot.to_owned()];
    let must_exclude = vec![banned.to_owned()];

    let mut prompt = format!(
        "Write a clean English paragraph satisfying ALL rules:\n- Exact sentence count: {target_sents}\n- Word count between {min_w} and {max_w} words\n- Must include: {}\n- Must NOT include: \"{}\"\n- Must end with `{end_char}`",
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
    };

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
