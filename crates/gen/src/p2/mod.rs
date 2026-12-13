use std::collections::BTreeMap;

use lexq_core::pack::schema::{
    CN_REL_AT_LOCATION, CN_REL_CAPABLE_OF, CN_REL_NOT_CAPABLE_OF, CN_REL_NOT_HAS_PROPERTY,
    CN_REL_NOT_USED_FOR, CN_REL_USED_FOR, WN_FLAG_CONCRETE, WN_FLAG_MONOSEMOUS_DOMINANT, WnLemmaRec, WnSynsetRec,
};
use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, KnowledgePack, Pillar, SplitMix64,
    TraceStyle, indefinite_article,
};
use lexq_verify::{VerifierSpec, write_json_str};

use crate::index::{PackGenIndex, pos_bucket_idx};
use crate::p1::choose_answer_style;
use crate::sample::SyntheticSample;

pub fn generate_p2_sample(
    id: u64,
    family: FamilyId,
    tier: DifficultyTier,
    mode: GenMode,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let answer_style = choose_answer_style(family, mode, rng.next_u64());
    match family {
        FamilyId::NatlogMonotonicity => {
            gen_natlog_monotonicity(id, tier, mode, answer_style, pack, index, rng)
        }
        FamilyId::SyntaxIsomorphism => {
            gen_syntax_isomorphism(id, tier, mode, answer_style, pack, index, rng)
        }
        FamilyId::LexSenseContrast => {
            gen_lex_sense_contrast(id, tier, mode, answer_style, pack, index, rng)
        }
        FamilyId::CommonsenseConflict => {
            gen_commonsense_conflict(id, tier, mode, answer_style, pack, index, rng)
        }
        _ => None,
    }
}

/// Normalizes an English word to a stem root and detects shared `>= 4` char prefixes (§4.3).
pub fn normalize_stem(word: &str) -> String {
    let mut s = word
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase();
    for suffix in ["tion", "ment", "ing", "ies", "es", "ed", "er", "ly", "s"] {
        if s.len() > suffix.len() + 3 && s.ends_with(suffix) {
            s.truncate(s.len() - suffix.len());
            break;
        }
    }
    s
}

fn prefix_n_chars(s: &str, n: usize) -> Option<&str> {
    let mut iter = s.char_indices();
    for _ in 0..n {
        iter.next()?;
    }
    match iter.next() {
        Some((byte_idx, _)) => Some(&s[..byte_idx]),
        None => Some(s),
    }
}

pub fn shares_stem(candidate: &str, text: &str) -> bool {
    let c_stem = normalize_stem(candidate);
    let Some(c_prefix) = prefix_n_chars(&c_stem, 4) else {
        return text.to_ascii_lowercase().split_whitespace().any(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric()) == candidate.to_ascii_lowercase()
        });
    };
    for tok in text.split(|c: char| !c.is_alphabetic()) {
        if tok.is_empty() {
            continue;
        }
        let t_stem = normalize_stem(tok);
        if prefix_n_chars(&t_stem, 4).is_some_and(|t_prefix| {
            t_stem == c_stem || (t_stem.starts_with(c_prefix) && c_stem.starts_with(t_prefix))
        }) {
            return true;
        }
    }
    false
}

pub(crate) fn dominant_concrete_lemma<'a>(
    pack: &'a KnowledgePack,
    s: &WnSynsetRec,
) -> Option<&'a str> {
    if (s.flags & WN_FLAG_CONCRETE) == 0 || (s.flags & WN_FLAG_MONOSEMOUS_DOMINANT) == 0 {
        return None;
    }
    for l in pack.synset_lemmas(s) {
        if l.lemma_sense_count == 1 || l.sense_freq_pct >= 75 {
            let txt = pack.str_at(l.lemma);
            if !txt.is_empty() && txt.bytes().all(|b| b.is_ascii_alphabetic() || b == b' ') {
                return Some(txt);
            }
        }
    }
    None
}

pub(crate) fn best_lemma_for_synset<'a>(
    pack: &'a KnowledgePack,
    s: &WnSynsetRec,
) -> Option<&'a str> {
    pack.synset_lemmas(s)
        .first()
        .map(|l| pack.str_at(l.lemma))
        .filter(|t| !t.is_empty())
}

fn gen_natlog_monotonicity(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let synsets = pack.wn_synsets();
    if index.wn_chains.is_empty() {
        return None;
    }

    let (sub_idx, sup_idx) = index.wn_chains[rng.gen_range_usize(index.wn_chains.len())];
    let sub = dominant_concrete_lemma(pack, &synsets[sub_idx as usize])?;
    let sup = dominant_concrete_lemma(pack, &synsets[sup_idx as usize])
        .or_else(|| best_lemma_for_synset(pack, &synsets[sup_idx as usize]))?;
    let predicates = [
        "entered the courtyard",
        "remained in the room",
        "appeared on the table",
        "moved past the gate",
        "crossed the wooden bridge",
        "stayed inside the workshop",
        "reached the northern ridge",
        "rested near the fountain",
        "shifted across the floor",
        "cleared the narrow channel",
        "passed through the corridor",
        "arrived at the station",
    ];
    let pred = predicates[rng.gen_range_usize(predicates.len())];

    // Choose quantifier polarity pattern cleanly and scale surface complexity by tier
    let eff_pred = if tier >= DifficultyTier::Tier3 {
        let mods = ["that morning", "without delay", "before dusk", "under observation"];
        format!("{pred} {}", mods[rng.gen_range_usize(mods.len())])
    } else {
        pred.to_owned()
    };
    let case_idx = rng.gen_range_usize(6);
    let (premise, hypothesis, expected, rule_desc) = match case_idx {
        0 => (
            format!("Every {sub} {eff_pred}."),
            format!("Every {sup} {eff_pred}."),
            "Neutral",
            format!("Rule: 'Every' is upward on the right; widening {sub} -> {sup} in subject is not valid -> Neutral."),
        ),
        1 => (
            format!("Every {sup} {eff_pred}."),
            format!("Every {sub} {eff_pred}."),
            "Entails",
            format!("Rule: 'Every' is downward monotone in its subject; {sub} is a hyponym of {sup} -> Entails."),
        ),
        2 => (
            format!("No {sup} {eff_pred}."),
            format!("No {sub} {eff_pred}."),
            "Entails",
            format!("Rule: 'No' is downward monotone in its subject; {sub} is a hyponym of {sup} -> Entails."),
        ),
        3 => (
            format!("Some {sup} {eff_pred}."),
            format!("Some {sub} {eff_pred}."),
            "Neutral",
            format!("Rule: 'Some' is upward monotone in its subject; {sup} -> {sub} narrows the set -> Neutral."),
        ),
        4 => (
            format!("Some {sub} {eff_pred}."),
            format!("Some {sup} {eff_pred}."),
            "Entails",
            format!("Rule: 'Some' is upward monotone in its subject; taxonomy subset {sub} -> {sup} preserves truth -> Entails."),
        ),
        _ => (
            format!("No {sup} {eff_pred}."),
            format!("At least one {sub} {eff_pred}."),
            "Contradicts",
            format!("Rule: 'No {sup}' excludes every {sub}; 'At least one {sub}' is incompatible -> Contradicts."),
        ),
    };

    let art = indefinite_article(sup, None);
    let mut prompt = match rng.gen_range_usize(3) {
        0 => format!(
            "Natural Logic NLI (taxonomy fact: every {sub} is {art} {sup}):\nPremise: {premise}\nHypothesis: {hypothesis}\nClassify whether the premise Entails, Contradicts, or is Neutral toward the hypothesis.",
        ),
        1 => format!(
            "Given that every {sub} belongs to the category {sup}:\nPremise: {premise}\nHypothesis: {hypothesis}\nDoes the premise yield Entails, Contradicts, or Neutral?",
        ),
        _ => format!(
            "Monotonicity Inference (category relation: {sub} -> {sup}):\nPremise: {premise}\nHypothesis: {hypothesis}\nDetermine the relation: Entails, Contradicts, or Neutral.",
        ),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(" End with a final line: Final answer: <Entails|Contradicts|Neutral>");
    }

    let rule0 = if mode == GenMode::Pretrain {
        match rng.gen_range_usize(3) {
            0 => format!("Rule: upward/downward monotonicity over taxonomy {sub} <= {sup} rules out invalid shifts."),
            1 => format!("Rule: check monotone taxonomy {sub} subset {sup} while ruling out unsupported inversions."),
            _ => format!("Rule: verify quantifier polarity along {sub} -> {sup} (contrast opposite case)."),
        }
    } else {
        match rng.gen_range_usize(4) {
            0 => format!("Rule: verify taxonomy relation {sub} subset {sup}."),
            1 => format!("Rule: check monotone taxonomy link ({sub} is hyponym of {sup})."),
            2 => format!("Rule: resolve quantifier polarity via taxonomy subset {sub} <= {sup}."),
            _ => format!("Rule: evaluate upward/downward entailment over taxonomy {sub} -> {sup}."),
        }
    };
    let steps = vec![rule0, rule_desc];
    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };
    let tail = match eff_style {
        AnswerStyle::Natural => format!("Therefore, the relation is {expected}."),
        _ => format!("Final answer: {expected}"),
    };
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::NatlogMonotonicity,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: (case_idx as u16),
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["natlog_monotonicity", "monotonicity"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec![
                "Entails".to_owned(),
                "Contradicts".to_owned(),
                "Neutral".to_owned(),
            ],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

pub fn conjugate_action_verb(base: &str) -> (String, String) {
    let low = base.to_ascii_lowercase();
    match low.as_str() {
        "build" => ("built".to_owned(), "built".to_owned()),
        "write" => ("wrote".to_owned(), "written".to_owned()),
        "read" => ("read".to_owned(), "read".to_owned()),
        "draw" => ("drew".to_owned(), "drawn".to_owned()),
        "drive" => ("drove".to_owned(), "driven".to_owned()),
        "send" => ("sent".to_owned(), "sent".to_owned()),
        "grind" => ("ground".to_owned(), "ground".to_owned()),
        "make" => ("made".to_owned(), "made".to_owned()),
        "take" => ("took".to_owned(), "taken".to_owned()),
        "give" => ("gave".to_owned(), "given".to_owned()),
        "keep" => ("kept".to_owned(), "kept".to_owned()),
        "hold" => ("held".to_owned(), "held".to_owned()),
        "cut" => ("cut".to_owned(), "cut".to_owned()),
        "set" => ("set".to_owned(), "set".to_owned()),
        "put" => ("put".to_owned(), "put".to_owned()),
        "freeze" => ("froze".to_owned(), "frozen".to_owned()),
        "choose" => ("chose".to_owned(), "chosen".to_owned()),
        "steal" => ("stole".to_owned(), "stolen".to_owned()),
        "break" => ("broke".to_owned(), "broken".to_owned()),
        "bring" => ("brought".to_owned(), "brought".to_owned()),
        "buy" => ("bought".to_owned(), "bought".to_owned()),
        "catch" => ("caught".to_owned(), "caught".to_owned()),
        "teach" => ("taught".to_owned(), "taught".to_owned()),
        "think" => ("thought".to_owned(), "thought".to_owned()),
        "fight" => ("fought".to_owned(), "fought".to_owned()),
        "seek" => ("sought".to_owned(), "sought".to_owned()),
        "speak" => ("spoke".to_owned(), "spoken".to_owned()),
        "weave" => ("wove".to_owned(), "woven".to_owned()),
        "throw" => ("threw".to_owned(), "thrown".to_owned()),
        "know" => ("knew".to_owned(), "known".to_owned()),
        "grow" => ("grew".to_owned(), "grown".to_owned()),
        "blow" => ("blew".to_owned(), "blown".to_owned()),
        "fly" => ("flew".to_owned(), "flown".to_owned()),
        "show" => ("showed".to_owned(), "shown".to_owned()),
        "sing" => ("sang".to_owned(), "sung".to_owned()),
        "ring" => ("rang".to_owned(), "rung".to_owned()),
        "begin" => ("began".to_owned(), "begun".to_owned()),
        "swim" => ("swam".to_owned(), "swum".to_owned()),
        "drink" => ("drank".to_owned(), "drunk".to_owned()),
        "find" => ("found".to_owned(), "found".to_owned()),
        "bind" => ("bound".to_owned(), "bound".to_owned()),
        "wind" => ("wound".to_owned(), "wound".to_owned()),
        "sell" => ("sold".to_owned(), "sold".to_owned()),
        "tell" => ("told".to_owned(), "told".to_owned()),
        "lose" => ("lost".to_owned(), "lost".to_owned()),
        "shoot" => ("shot".to_owned(), "shot".to_owned()),
        "meet" => ("met".to_owned(), "met".to_owned()),
        "lead" => ("led".to_owned(), "led".to_owned()),
        "feed" => ("fed".to_owned(), "fed".to_owned()),
        "spend" => ("spent".to_owned(), "spent".to_owned()),
        "bend" => ("bent".to_owned(), "bent".to_owned()),
        "lend" => ("lent".to_owned(), "lent".to_owned()),
        "hit" => ("hit".to_owned(), "hit".to_owned()),
        "let" => ("let".to_owned(), "let".to_owned()),
        "shut" => ("shut".to_owned(), "shut".to_owned()),
        "split" => ("split".to_owned(), "split".to_owned()),
        "spread" => ("spread".to_owned(), "spread".to_owned()),
        "wear" => ("wore".to_owned(), "worn".to_owned()),
        "tear" => ("tore".to_owned(), "torn".to_owned()),
        "bear" => ("bore".to_owned(), "born".to_owned()),
        "shake" => ("shook".to_owned(), "shaken".to_owned()),
        "wake" => ("woke".to_owned(), "woken".to_owned()),
        "hide" => ("hid".to_owned(), "hidden".to_owned()),
        "bite" => ("bit".to_owned(), "bitten".to_owned()),
        "ride" => ("rode".to_owned(), "ridden".to_owned()),
        "rise" => ("rose".to_owned(), "risen".to_owned()),
        "run" => ("ran".to_owned(), "run".to_owned()),
        "come" => ("came".to_owned(), "come".to_owned()),
        "become" => ("became".to_owned(), "become".to_owned()),
        "get" => ("got".to_owned(), "gotten".to_owned()),
        "forget" => ("forgot".to_owned(), "forgotten".to_owned()),
        "win" => ("won".to_owned(), "won".to_owned()),
        "dig" => ("dug".to_owned(), "dug".to_owned()),
        "hang" => ("hung".to_owned(), "hung".to_owned()),
        "swing" => ("swung".to_owned(), "swung".to_owned()),
        "stick" => ("stuck".to_owned(), "stuck".to_owned()),
        "strike" => ("struck".to_owned(), "struck".to_owned()),
        // Short-vowel CVC consonant doubling
        "log" | "map" | "plan" | "scan" | "ship" | "tag" | "trim" | "wrap" | "stop" | "drop"
        | "skip" | "flip" | "drag" | "grab" | "snap" | "trip" | "step" | "slip" | "chop"
        | "clip" | "pin" | "rub" | "scrub" | "plug" | "swap" => {
            let last = low.as_bytes()[low.len() - 1] as char;
            let p = format!("{low}{last}ed");
            (p.clone(), p)
        }
        _ if low.ends_with('e') => {
            let p = format!("{low}d");
            (p.clone(), p)
        }
        _ if low.ends_with('y')
            && !matches!(
                low.as_bytes().get(low.len().saturating_sub(2)),
                Some(b'a' | b'e' | b'i' | b'o' | b'u')
            ) =>
        {
            let stem = &low[..low.len() - 1];
            let p = format!("{stem}ied");
            (p.clone(), p)
        }
        _ => {
            let p = format!("{low}ed");
            (p.clone(), p)
        }
    }
}

fn gen_syntax_isomorphism(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.action_verbs.is_empty() || index.wn_persons.is_empty() || index.wn_artifacts.is_empty() {
        return None;
    }
    let e_idx = index.action_verbs[rng.gen_range_usize(index.action_verbs.len())];
    let verb = pack.str_at(pack.kaikki_entries()[e_idx as usize].word);
    let (past, past_part) = conjugate_action_verb(verb);

    let synsets = pack.wn_synsets();
    let agent_idx = index.wn_persons[rng.gen_range_usize(index.wn_persons.len())];
    let patient_idx = index.wn_artifacts[rng.gen_range_usize(index.wn_artifacts.len())];
    let agent = dominant_concrete_lemma(pack, &synsets[agent_idx as usize])?;
    let patient = dominant_concrete_lemma(pack, &synsets[patient_idx as usize])?;
    if agent.eq_ignore_ascii_case(patient) {
        return None;
    }

    let form_idx = rng.gen_range_usize(3);
    let surface = match form_idx {
        0 => format!("The {patient} was {past_part} by the {agent}."),
        1 => format!("It was the {patient} that the {agent} {past}."),
        _ => format!("The {agent} {past} the {patient}."),
    };

    let ask_roles_map = tier >= DifficultyTier::Tier3 && rng.gen_bool();
    if ask_roles_map {
        let mut expected = BTreeMap::new();
        expected.insert("Agent".to_owned(), agent.to_owned());
        expected.insert("Action".to_owned(), verb.to_owned());
        expected.insert("Patient".to_owned(), patient.to_owned());

        let mut prompt = match rng.gen_range_usize(3) {
            0 => format!(
                "Syntactic Role Extraction: Identify the semantic Agent, base Action verb, and Patient in:\n\"{surface}\""
            ),
            1 => format!(
                "Parse the sentence structure and extract Agent, base Action verb, and Patient:\n\"{surface}\""
            ),
            _ => format!(
                "Voice & Argument Analysis: Determine the Agent, Action (base form), and Patient for:\n\"{surface}\""
            ),
        };
        if mode == GenMode::Rlvr {
            if answer_style == AnswerStyle::StrictStructured {
                prompt.push_str(" Output JSON with keys Agent, Action, Patient.");
            } else {
                prompt.push_str(" End with: Final answer: Agent=<agent>, Action=<verb>, Patient=<patient>");
            }
        }

        let step0 = match rng.gen_range_usize(3) {
            0 => format!("Rule: identify syntactic voice of '{verb}' ({past}/{past_part})."),
            1 => format!("Rule: map active/passive voice roles for action '{verb}'."),
            _ => format!("Rule: parse syntactic voice structure around verb '{verb}'."),
        };
        let steps = vec![
            step0,
            format!("State: Agent={agent}, Action={verb}, Patient={patient}."),
        ];
        let mut json_obj = String::from("{");
        for (i, (k, v)) in expected.iter().enumerate() {
            if i > 0 {
                json_obj.push(',');
            }
            write_json_str(&mut json_obj, k);
            json_obj.push(':');
            write_json_str(&mut json_obj, v);
        }
        json_obj.push('}');

        let kv_str = format!("Action={verb}, Agent={agent}, Patient={patient}");
        let (tail, final_ans) = match answer_style {
            AnswerStyle::Natural => (
                format!("Therefore, {agent} performed {verb} on {patient} ({kv_str})."),
                kv_str,
            ),
            AnswerStyle::Labeled => (format!("Final answer: {kv_str}"), kv_str),
            AnswerStyle::StrictStructured => (format!("Final answer: {json_obj}"), json_obj),
        };

        let mut response = steps.join("\n");
        response.push('\n');
        response.push_str(&tail);

        let mut sample = SyntheticSample {
            id,
            pillar: Pillar::Ling,
            domain: Domain::Ling,
            family: FamilyId::SyntaxIsomorphism,
            difficulty_tier: tier,
            style: TraceStyle::VerifyAndCite,
            template_id: form_idx as u16,
            answer_style,
            approx_tokens: 0,
            rule_tags: vec!["syntax_isomorphism", "action_transitive"],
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
        return Some(sample);
    }

    let ask_agent = rng.gen_bool();
    let (q_role, target) = if ask_agent {
        ("performed the action (Agent)", agent)
    } else {
        ("received the action (Patient)", patient)
    };

    let mut prompt = match rng.gen_range_usize(3) {
        0 => format!("Sentence: \"{surface}\"\nWhich noun {q_role}?"),
        1 => format!("Read the sentence carefully:\n\"{surface}\"\nIdentify the entity that {q_role}."),
        _ => format!("Argument Role Question:\n\"{surface}\"\nState which participant {q_role}."),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(" End with a final line: Final answer: <noun>");
    }
    let step0 = match rng.gen_range_usize(3) {
        0 => format!("Rule: parse voice transformation around action verb '{verb}'."),
        1 => format!("Rule: determine active/passive syntactic voice for action verb '{verb}'."),
        _ => format!("Rule: trace semantic roles under syntactic voice of '{verb}'."),
    };
    let steps = vec![
        step0,
        format!("State: Agent={agent}; Patient={patient}."),
    ];
    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };
    let tail = match eff_style {
        AnswerStyle::Natural => format!("Therefore, the answer is {target}."),
        _ => format!("Final answer: {target}"),
    };
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::SyntaxIsomorphism,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: form_idx as u16,
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["syntax_isomorphism", "action_transitive"],
        prompt,
        response,
        steps,
        final_answer: target.to_owned(),
        verifier_spec: VerifierSpec::ExactEntityAlias {
            canonical: target.to_owned(),
            aliases: Vec::new(),
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_lex_sense_contrast(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if index.kaikki_valid_all.is_empty() {
        return None;
    }
    let entries = pack.kaikki_entries();
    let senses = pack.kaikki_senses();

    let (target_pos, target_e_idx, target_s_idx) =
        index.kaikki_valid_all[rng.gen_range_usize(index.kaikki_valid_all.len())];
    let target_word = pack.str_at(entries[target_e_idx as usize].word);
    let gloss = pack.str_at(senses[target_s_idx as usize].gloss);

    let bucket = &index.kaikki_valid_by_pos[pos_bucket_idx(target_pos)];
    if bucket.len() < 4 {
        return None;
    }

    // O(1) bounded distractor selection across large dictionaries
    let mut distractors: Vec<&str> = Vec::with_capacity(3);
    let probes = bucket.len().min(64);
    let random_mode = bucket.len() > 64;
    let start_off = rng.gen_range_usize(bucket.len());
    for i in 0..probes {
        let (cand_e_idx, _) = if random_mode {
            bucket[rng.gen_range_usize(bucket.len())]
        } else {
            bucket[(start_off + i) % bucket.len()]
        };
        let cand_w = pack.str_at(entries[cand_e_idx as usize].word);
        if !cand_w.eq_ignore_ascii_case(target_word)
            && !shares_stem(cand_w, target_word)
            && !shares_stem(cand_w, gloss)
            && !distractors.iter().any(|d| d.eq_ignore_ascii_case(cand_w))
        {
            distractors.push(cand_w);
            if distractors.len() == 3 {
                break;
            }
        }
    }
    if distractors.len() < 3 {
        return None;
    }

    let mut options = vec![target_word, distractors[0], distractors[1], distractors[2]];
    rng.shuffle(&mut options);

    let mut prompt = match rng.gen_range_usize(4) {
        0 => format!(
            "Lexical Definition Match:\nDefinition: \"{gloss}\"\nOptions: {}\nSelect the exact option matching the definition.",
            options.join(", ")
        ),
        1 => format!(
            "Word-Sense Disambiguation:\nMeaning: \"{gloss}\"\nCandidates: {}\nChoose the single candidate defined above.",
            options.join(", ")
        ),
        2 => format!(
            "Vocabulary Precision:\nGiven the gloss \"{gloss}\", which of [{}] matches it?",
            options.join(", ")
        ),
        _ => format!(
            "Dictionary Entry Lookup:\nDescription: \"{gloss}\"\nChoices: {}\nReport the exact matching term.",
            options.join(", ")
        ),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(" End with a final line: Final answer: <option>");
    }

    let step0 = if mode == GenMode::Pretrain {
        match rng.gen_range_usize(3) {
            0 => "Rule: align definition semantics and rule out mismatched lexical distractors.".to_string(),
            1 => "Rule: contrast gloss definition against candidate meanings to isolate exact term.".to_string(),
            _ => "Rule: verify lexical sense cues while excluding non-matching choices.".to_string(),
        }
    } else {
        match rng.gen_range_usize(4) {
            0 => "Rule: align definition semantics while excluding unrelated candidates.".to_string(),
            1 => "Rule: match exact lexical gloss against candidate meanings.".to_string(),
            2 => "Rule: identify the term whose dictionary definition fits the gloss.".to_string(),
            _ => "Rule: contrast semantic gloss cues and filter out distractors.".to_string(),
        }
    };
    let steps = vec![
        step0,
        format!("State: '{target_word}' matches the gloss exactly."),
    ];
    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };
    let tail = match eff_style {
        AnswerStyle::Natural => format!("Therefore, the matching term is {target_word}."),
        _ => format!("Final answer: {target_word}"),
    };
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::LexSenseContrast,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: target_pos as u16,
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["lex_sense_contrast", "stem_safe"],
        prompt,
        response,
        steps,
        final_answer: target_word.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: target_word.to_owned(),
            allowed_labels: options.into_iter().map(str::to_owned).collect(),
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn gen_commonsense_conflict(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    pack: &KnowledgePack,
    index: &PackGenIndex,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let want_implausible = rng.gen_bool();
    let edges = pack.cn_edges();
    let synsets = pack.wn_synsets();

    let (claim_text, expected, rule_trace, sub_tmpl) = if !want_implausible {
        if !index.cn_pos_edges.is_empty() {
            let e_idx = index.cn_pos_edges[rng.gen_range_usize(index.cn_pos_edges.len())];
            let e = &edges[e_idx as usize];
            let subj = pack.str_at(e.subj);
            let obj = pack.str_at(e.obj);
            let art = indefinite_article(subj, None);
            let (txt, sub_id) = match e.rel {
                CN_REL_CAPABLE_OF => (format!("{art} {subj} is capable of {obj}."), 0u16),
                CN_REL_USED_FOR => (format!("{art} {subj} is used for {obj}."), 1u16),
                CN_REL_AT_LOCATION => (format!("{art} {subj} can be found at {obj}."), 2u16),
                _ => (format!("{art} {subj} is made of {obj}."), 3u16),
            };
            (
                capitalize_first(&txt),
                "Plausible",
                format!("Rule: ConceptNet verifies positive physical/functional relation ({subj} -> {obj})."),
                sub_id,
            )
        } else {
            return None;
        }
    } else if !index.cn_neg_edges.is_empty() && rng.gen_bool() {
        let e_idx = index.cn_neg_edges[rng.gen_range_usize(index.cn_neg_edges.len())];
        let e = &edges[e_idx as usize];
        let subj = pack.str_at(e.subj);
        let obj = pack.str_at(e.obj);
        let art = indefinite_article(subj, None);
        // Use identical neutral syntax as positive claims so classifiers cannot shortcut on adverb cues
        let (txt, sub_id) = match e.rel {
            CN_REL_NOT_CAPABLE_OF => (format!("{art} {subj} is capable of {obj}."), 4u16),
            CN_REL_NOT_USED_FOR => (format!("{art} {subj} is used for {obj}."), 5u16),
            CN_REL_NOT_HAS_PROPERTY => (format!("{art} {subj} has the property {obj}."), 6u16),
            _ => (format!("{art} {subj} can be found at {obj}."), 7u16),
        };
        (
            capitalize_first(&txt),
            "Implausible",
            format!("Rule: explicit negative ConceptNet constraint excludes ({subj} -> {obj})."),
            sub_id,
        )
    } else if !index.wn_artifacts_or_substances.is_empty()
        && (index.wn_feelings.is_empty() || rng.gen_bool())
    {
        let art_idx = index.wn_artifacts_or_substances
            [rng.gen_range_usize(index.wn_artifacts_or_substances.len())];
        let art_noun = dominant_concrete_lemma(pack, &synsets[art_idx as usize])?;
        let ind = indefinite_article(art_noun, None);
        let k = rng.gen_range_usize(5);
        let stmt = match k {
            0 => format!("A hungry hiker ate {ind} {art_noun} for breakfast."),
            1 => format!("The chef sliced and tasted {ind} {art_noun} for lunch."),
            2 => format!("Tired travelers chewed {ind} {art_noun} for quick energy."),
            3 => format!("The baker stirred chopped {art_noun} into the soup pot."),
            _ => format!("Two campers digested {ind} {art_noun} after dinner."),
        };
        (
            stmt,
            "Implausible",
            format!("Rule: consumption verb rejects '{art_noun}' (disjoint non-food supersense)."),
            (8 + k) as u16,
        )
    } else if !index.wn_feelings.is_empty() && !index.wn_foods.is_empty() {
        let feel_idx = index.wn_feelings[rng.gen_range_usize(index.wn_feelings.len())];
        let feel = best_lemma_for_synset(pack, &synsets[feel_idx as usize])?;
        let k = rng.gen_range_usize(5);
        let stmt = match k {
            0 => format!("The engineer bolted {feel} onto the steel bridge."),
            1 => format!("Workers packed {feel} inside heavy wooden shipping crates."),
            2 => format!("A carpenter painted {feel} with two coats of varnish."),
            3 => format!("Technicians weighed {feel} on a calibrated brass scale."),
            _ => format!("The machinist drilled two holes straight through {feel}."),
        };
        (
            stmt,
            "Implausible",
            format!("Rule: physical manipulation verb rejects abstract noun '{feel}' (noun.feeling)."),
            (13 + k) as u16,
        )
    } else {
        return None;
    };

    let mut prompt = match rng.gen_range_usize(4) {
        0 => format!(
            "Commonsense Plausibility Check:\nStatement: \"{claim_text}\"\nIs this statement physically/functionally Plausible or Implausible?"
        ),
        1 => format!(
            "Physical & Functional Sanity Check:\nClaim: \"{claim_text}\"\nClassify this statement as Plausible or Implausible."
        ),
        2 => format!(
            "Affordance Reasoning:\nEvaluate whether the following scenario is Plausible or Implausible:\n\"{claim_text}\""
        ),
        _ => format!(
            "Everyday World Knowledge:\nStatement: \"{claim_text}\"\nDetermine whether it is Plausible or Implausible."
        ),
    };
    if mode == GenMode::Rlvr {
        prompt.push_str(" End with a final line: Final answer: <Plausible|Implausible>");
    }
    let steps = vec![
        rule_trace,
        format!("State: statement classified as {expected}."),
    ];
    let eff_style = if answer_style == AnswerStyle::StrictStructured {
        AnswerStyle::Labeled
    } else {
        answer_style
    };
    let tail = match eff_style {
        AnswerStyle::Natural => format!("Therefore, the statement is {expected}."),
        _ => format!("Final answer: {expected}"),
    };
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Ling,
        domain: Domain::Ling,
        family: FamilyId::CommonsenseConflict,
        difficulty_tier: tier,
        style: TraceStyle::VerifyAndCite,
        template_id: sub_tmpl,
        answer_style: eff_style,
        approx_tokens: 0,
        rule_tags: vec!["commonsense_conflict", "supersense_guard"],
        prompt,
        response,
        steps,
        final_answer: expected.to_owned(),
        verifier_spec: VerifierSpec::ExactLabel {
            expected: expected.to_owned(),
            allowed_labels: vec!["Plausible".to_owned(), "Implausible".to_owned()],
            case_sensitive: false,
        },
        verified: false,
    };
    sample.recompute_approx_tokens();
    Some(sample)
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

pub fn is_monosemous_concrete_noun(pack: &KnowledgePack, lemma: &WnLemmaRec, syn: &WnSynsetRec) -> bool {
    (syn.flags & WN_FLAG_CONCRETE) != 0
        && (lemma.lemma_sense_count == 1 || lemma.sense_freq_pct >= 75)
        && !pack.str_at(lemma.lemma).is_empty()
}
