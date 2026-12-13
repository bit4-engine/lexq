use core::fmt::Write as _;
use std::collections::BTreeMap;

use lexq_core::{
    AnswerStyle, DifficultyTier, Domain, FamilyId, GenMode, PackSplit, Pillar, SplitMix64,
    TraceStyle, count_words_bytes,
};
use lexq_verify::{VerifierSpec, write_json_str};

use crate::csp::{GridClue, OrderClue, solve_grid_count, solve_order_count};
use crate::sample::SyntheticSample;
use crate::skins::DomainSkin;

fn pick_distinct<'a>(pool: &'a [&'a str], k: usize, rng: &mut SplitMix64) -> Vec<&'a str> {
    let mut idxs: Vec<usize> = (0..pool.len()).collect();
    rng.shuffle(&mut idxs);
    idxs.into_iter().take(k).map(|i| pool[i]).collect()
}

fn format_markov_kv_state(entities: &[&str], held: &[&str]) -> String {
    let mut out = String::with_capacity(96);
    for (i, (&e, &h)) in entities.iter().zip(held.iter()).enumerate() {
        if i > 0 {
            if i % 2 == 0 {
                out.push_str("; ");
            } else {
                out.push_str(", ");
            }
        }
        let _ = write!(out, "{e}={h}");
    }
    out
}

fn pick_skin(rng: &mut SplitMix64, split: PackSplit) -> (&'static DomainSkin, u16) {
    crate::skins::pick_skin_for_split(rng, split)
}

fn format_final_ordered(
    answer_style: AnswerStyle,
    items: &[&str],
    skin: &DomainSkin,
    arrow_format: bool,
    rng: &mut SplitMix64,
) -> (String, String) {
    let joined = items.join(", ");
    match answer_style {
        AnswerStyle::Natural => {
            let lead = match rng.gen_range_usize(3) {
                0 => format!("Therefore, the complete {} order from first to last is {joined}.", skin.entity_noun),
                1 => format!("Based on the constraints, the exact sequence is {joined}."),
                _ => format!("From earliest to latest, the {} order is {joined}.", skin.entity_noun),
            };
            (lead, joined)
        }
        AnswerStyle::Labeled => {
            if arrow_format {
                let arrow = items.join(" -> ");
                (format!("Final answer: {arrow}"), joined)
            } else {
                (format!("Final answer: {joined}"), joined)
            }
        }
        AnswerStyle::StrictStructured => {
            let mut arr = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    arr.push(',');
                }
                write_json_str(&mut arr, item);
            }
            arr.push(']');
            (format!("Final answer: {arr}"), joined)
        }
    }
}

pub fn gen_transitive_order(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_transitive_order_for_split(id, tier, mode, answer_style, PackSplit::All, rng)
}

pub fn gen_transitive_order_for_split(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let (skin, skin_id) = pick_skin(rng, split);
    let n = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 => 4,
        DifficultyTier::Tier3 => 5,
        DifficultyTier::Tier4 => 6,
        DifficultyTier::Tier5 => rng.gen_range_usize(2) + 7, // 7 or 8
    };
    let entities = pick_distinct(skin.entities, n, rng);

    // True permutation: pos_to_ent[pos] = ent_idx (0..n), target order is entities[pos_to_ent[0..n]]
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let mut pos_of = vec![0usize; n];
    for (p, &e) in perm.iter().enumerate() {
        pos_of[e] = p;
    }

    // Build minimal clues proving num_solutions == 1
    let mut clues: Vec<OrderClue> = Vec::new();
    for p in 0..(n - 1) {
        let a = perm[p];
        let b = perm[p + 1];
        if rng.gen_range_usize(4) == 0 && tier >= DifficultyTier::Tier2 {
            clues.push(OrderClue::ImmediatelyBefore(a, b));
        } else {
            clues.push(OrderClue::Before(a, b));
        }
    }
    // Add 1-2 extra valid non-redundant cross clues for tiers >= 2 and shuffle presentation
    if tier >= DifficultyTier::Tier2 && n >= 4 {
        let a = perm[0];
        let b = perm[n - 1];
        if rng.gen_range_usize(3) == 0 {
            clues.push(OrderClue::AtPos(a, 0));
        } else if rng.gen_bool() {
            clues.push(OrderClue::Before(a, b));
        } else {
            clues.push(OrderClue::NotAtPos(b, 0));
        }
    }
    if tier >= DifficultyTier::Tier4 && n >= 5 {
        let mid = perm[n / 2];
        if rng.gen_bool() {
            clues.push(OrderClue::NotAtPos(mid, 0));
        } else {
            clues.push(OrderClue::AtPos(mid, n / 2));
        }
    }

    // Prove uniqueness via exact solver
    let check = solve_order_count(n, &clues, 2);
    debug_assert_eq!(check.count, 1);

    let mut presented_clues = clues.clone();
    rng.shuffle(&mut presented_clues);

    let mut prompt = String::with_capacity(384);
    let open_tmpl = match rng.gen_range_usize(5) {
        0 => format!(
            "Context ({}): {} {} ({}) are ordered sequentially from position 1 to {n}.\nClues:\n",
            skin.id,
            n,
            skin.entity_plural,
            entities.join(", ")
        ),
        1 => format!(
            "Dispatch Sequence ({}): Rank the {n} {} ({}) strictly from earliest (1) to latest ({n}).\nConstraints:\n",
            skin.id,
            skin.entity_plural,
            entities.join(", ")
        ),
        2 => format!(
            "Chronology Audit ({}): Determine the unique 1..{n} ordering among {n} {} ({}).\nGiven:\n",
            skin.id,
            skin.entity_plural,
            entities.join(", ")
        ),
        3 => format!(
            "Timeline Reconstruction ({}): {n} {} [{}] were logged one at a time without ties.\nEvidence:\n",
            skin.id,
            skin.entity_plural,
            entities.join(", ")
        ),
        _ => format!(
            "Operational Briefing ({}): Order {} {} ({}) from position 1 through {n}.\nConditions:\n",
            skin.id,
            n,
            skin.entity_plural,
            entities.join(", ")
        ),
    };
    prompt.push_str(&open_tmpl);
    for (i, clue) in presented_clues.iter().enumerate() {
        let line = match *clue {
            OrderClue::Before(a, b) => {
                if rng.gen_bool() {
                    format!("- {} {} {}.", entities[a], skin.before_phrase, entities[b])
                } else {
                    format!("- {} {} {}.", entities[b], skin.after_phrase, entities[a])
                }
            }
            OrderClue::ImmediatelyBefore(a, b) => {
                if rng.gen_bool() {
                    format!(
                        "- {} was {} immediately before {}.",
                        entities[a], skin.order_verb, entities[b]
                    )
                } else {
                    format!(
                        "- {} followed directly after {} with zero items in between.",
                        entities[b], entities[a]
                    )
                }
            }
            OrderClue::AtPos(e, p) => {
                if rng.gen_bool() {
                    format!("- {} was at position {}.", entities[e], p + 1)
                } else {
                    format!("- {} occupied slot #{} in the sequence.", entities[e], p + 1)
                }
            }
            OrderClue::NotAtPos(e, p) => {
                if rng.gen_bool() {
                    format!("- {} was not at position {}.", entities[e], p + 1)
                } else {
                    format!("- {} did not occupy slot #{}.", entities[e], p + 1)
                }
            }
        };
        let _ = writeln!(prompt, "{}. {}", i + 1, &line[2..]);
    }

    let mut distractor_note = String::new();
    if tier >= DifficultyTier::Tier3 {
        let e0 = entities[perm[0]];
        let role0 = skin.roles[rng.gen_range_usize(skin.roles.len())];
        let _ = writeln!(
            prompt,
            "Note: {} carried {} {}, which does not affect sequence order.",
            e0, skin.role_noun, role0
        );
        distractor_note = format!("Constraint: ignore non-ordering {} note on {e0}.", skin.role_noun);
    }

    let use_arrow = answer_style == AnswerStyle::Labeled && rng.gen_bool();
    let ordered_names: Vec<&str> = perm.iter().map(|&e| entities[e]).collect();
    if mode == GenMode::Rlvr {
        if answer_style == AnswerStyle::StrictStructured {
            prompt.push_str("Determine the unique order from first to last. End with a final line: Final answer: [\"<first>\", ...]");
        } else if use_arrow {
            prompt.push_str("Determine the unique order from first to last. End with a final line: Final answer: <first -> second -> ...>");
        } else {
            prompt.push_str("Determine the unique order from first to last. End with a final line: Final answer: <comma-separated names>");
        }
    } else {
        prompt.push_str("Determine the unique order from first to last.");
    }

    // Build 0-KV single-delta steps (<= 28 words per line; compact no-space chain for large n)
    let mut steps = Vec::with_capacity(n + 1);
    if !distractor_note.is_empty() {
        steps.push(distractor_note);
    }
    let compact_sep = if n >= 7 { "<" } else { " < " };
    let mut chain = String::from(ordered_names[0]);
    for idx in 1..ordered_names.len() {
        let next_name = ordered_names[idx];
        chain.push_str(compact_sep);
        chain.push_str(next_name);
        if mode == GenMode::Pretrain {
            steps.push(format!(
                "Constraint: {} precedes {next_name} (ruling out {next_name} first) -> Order: {chain}.",
                ordered_names[idx - 1]
            ));
        } else {
            steps.push(format!(
                "Constraint: {} precedes {next_name} -> Order: {chain}.",
                ordered_names[idx - 1]
            ));
        }
    }
    let summary_sep = if n >= 7 { "->" } else { " -> " };
    steps.push(format!(
        "State: unique {n}-item linear order confirmed ({}).",
        ordered_names.join(summary_sep)
    ));

    let (tail, final_ans) = format_final_ordered(answer_style, &ordered_names, skin, use_arrow, rng);
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let spec = VerifierSpec::OrderedList {
        expected: ordered_names.iter().map(|s| (*s).to_owned()).collect(),
        allow_alias_per_slot: vec![Vec::new(); n],
        require_strict_order: true,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtTransitiveOrder,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_id,
        answer_style,
        approx_tokens: 0,
        rule_tags: vec!["drt_transitive_order", "csp_unique", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}

pub fn gen_entity_state(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_entity_state_for_split(id, tier, mode, answer_style, PackSplit::All, rng)
}

pub fn gen_entity_state_for_split(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let (skin, skin_id) = pick_skin(rng, split);
    let n_entities = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 => 4,
        DifficultyTier::Tier3 => 4,
        DifficultyTier::Tier4 => 5,
        DifficultyTier::Tier5 => 6,
    };
    let n_ops = match tier {
        DifficultyTier::Tier1 => 4,
        DifficultyTier::Tier2 => 5,
        DifficultyTier::Tier3 => 6,
        DifficultyTier::Tier4 => 8,
        DifficultyTier::Tier5 => 10,
    };

    let entities = pick_distinct(skin.entities, n_entities, rng);
    let objects = pick_distinct(skin.objects, n_entities, rng);

    // Each entity initially holds one distinct object
    let mut held: Vec<&str> = objects.clone();
    let mut prompt = String::with_capacity(512);
    let header_line = match rng.gen_range_usize(5) {
        0 => format!("State Tracking ({}): Initial {} assignments:", skin.id, skin.item_noun),
        1 => format!("Inventory Log ({}): Starting {} held by each {}:", skin.id, skin.item_noun, skin.entity_noun),
        2 => format!("Shift Ledger ({}): Baseline {} allocations:", skin.id, skin.item_noun),
        3 => format!("Handover Trace ({}): Initial {} distribution:", skin.id, skin.item_noun),
        _ => format!("Asset Audit ({}): Track {} ownership across all transfers:", skin.id, skin.item_noun),
    };
    let _ = writeln!(prompt, "{header_line}");
    for (i, (&e, &o)) in entities.iter().zip(held.iter()).enumerate() {
        let _ = writeln!(prompt, "- {e} holds {o}");
        let _ = i;
    }
    prompt.push_str("Sequential updates:\n");

    let mut steps = Vec::with_capacity(n_ops + 1);
    for op_idx in 0..n_ops {
        let a = rng.gen_range_usize(n_entities);
        let mut b = rng.gen_range_usize(n_entities - 1);
        if b >= a {
            b += 1;
        }
        let op_kind = rng.gen_range_usize(3);
        if op_kind == 0 {
            // Swap items between a and b
            held.swap(a, b);
            let _ = writeln!(
                prompt,
                "{}. {} and {} swap their held items.",
                op_idx + 1,
                entities[a],
                entities[b]
            );
            let full_state = format_markov_kv_state(&entities, &held);
            steps.push(format!(
                "Step {} (swap {}/{}): {full_state}.",
                op_idx + 1,
                entities[a],
                entities[b]
            ));
        } else if op_kind == 1 {
            // Cyclic 3-way rotation on tiers >= 3, else swap
            if n_entities >= 3 && tier >= DifficultyTier::Tier3 {
                let mut c = rng.gen_range_usize(n_entities);
                while c == a || c == b {
                    c = (c + 1) % n_entities;
                }
                let tmp = held[c];
                held[c] = held[b];
                held[b] = held[a];
                held[a] = tmp;
                let _ = writeln!(
                    prompt,
                    "{}. {} passes to {}, {} passes to {}, and {} passes to {}.",
                    op_idx + 1,
                    entities[a],
                    entities[b],
                    entities[b],
                    entities[c],
                    entities[c],
                    entities[a]
                );
                let full_state = format_markov_kv_state(&entities, &held);
                steps.push(format!(
                    "Step {} (rotate {}/{}/{}): {full_state}.",
                    op_idx + 1,
                    entities[a],
                    entities[b],
                    entities[c]
                ));
            } else {
                held.swap(a, b);
                let _ = writeln!(
                    prompt,
                    "{}. {} trades items with {}.",
                    op_idx + 1,
                    entities[a],
                    entities[b]
                );
                let full_state = format_markov_kv_state(&entities, &held);
                steps.push(format!(
                    "Step {} (trade {}/{}): {full_state}.",
                    op_idx + 1,
                    entities[a],
                    entities[b]
                ));
            }
        } else {
            // Replace with a fresh spare or swap in a second way
            held.swap(a, b);
            let _ = writeln!(
                prompt,
                "{}. {} exchanges its assigned item with {}.",
                op_idx + 1,
                entities[a],
                entities[b]
            );
            let full_state = format_markov_kv_state(&entities, &held);
            if mode == GenMode::Pretrain {
                steps.push(format!(
                    "Step {} (swap {}/{}, others unchanged): {full_state}.",
                    op_idx + 1,
                    entities[a],
                    entities[b]
                ));
            } else {
                steps.push(format!(
                    "Step {} (exchange {}/{}): {full_state}.",
                    op_idx + 1,
                    entities[a],
                    entities[b]
                ));
            }
        }
    }

    let mut expected_map = BTreeMap::new();
    for (&e, &o) in entities.iter().zip(held.iter()) {
        expected_map.insert(e.to_owned(), o.to_owned());
    }

    let summary_kv: Vec<String> = expected_map.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let summary_colon: Vec<String> = expected_map.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    steps.push(format!("State: final assignments {}", summary_kv.join(", ")));

    let mut json_obj = String::from("{");
    for (i, (k, v)) in expected_map.iter().enumerate() {
        if i > 0 {
            json_obj.push(',');
        }
        write_json_str(&mut json_obj, k);
        json_obj.push(':');
        write_json_str(&mut json_obj, v);
    }
    json_obj.push('}');

    let use_colon_kv = answer_style == AnswerStyle::Labeled && rng.gen_bool();
    if mode == GenMode::Rlvr {
        if answer_style == AnswerStyle::StrictStructured {
            prompt.push_str("Report the final item held by each entity. Output a final JSON object mapping each entity to its item.");
        } else if use_colon_kv {
            prompt.push_str("Report the final item held by each entity. End with a final line: Final answer: <Entity1: item1; Entity2: item2; ...>");
        } else {
            prompt.push_str("Report the final item held by each entity. End with a final line: Final answer: <Entity1=item1, Entity2=item2, ...>");
        }
    } else {
        prompt.push_str("Report the final item held by each entity.");
    }

    let (tail, final_ans) = match answer_style {
        AnswerStyle::Natural => (
            format!(
                "Therefore, the final {} mapping is {}.",
                skin.item_noun,
                summary_kv.join(", ")
            ),
            summary_kv.join(", "),
        ),
        AnswerStyle::Labeled => {
            if use_colon_kv {
                (
                    format!("Final answer: {}", summary_colon.join("; ")),
                    summary_kv.join(", "),
                )
            } else {
                (
                    format!("Final answer: {}", summary_kv.join(", ")),
                    summary_kv.join(", "),
                )
            }
        }
        AnswerStyle::StrictStructured => (format!("Final answer: {json_obj}"), json_obj.clone()),
    };

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let spec = VerifierSpec::KeyValueMap {
        expected: expected_map,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtEntityState,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_id,
        answer_style,
        approx_tokens: 0,
        rule_tags: vec!["drt_entity_state", "state_tracking", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}

pub fn gen_schedule_grid(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_schedule_grid_for_split(id, tier, mode, answer_style, PackSplit::All, rng)
}

pub fn gen_schedule_grid_for_split(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let (skin, skin_id) = pick_skin(rng, split);
    let n = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 | DifficultyTier::Tier3 => 4,
        DifficultyTier::Tier4 | DifficultyTier::Tier5 => 5,
    };

    let entities = pick_distinct(skin.entities, n, rng);
    let slots = pick_distinct(skin.slots, n, rng);
    let roles = pick_distinct(skin.roles, n, rng);

    let mut slot_perm: Vec<usize> = (0..n).collect();
    let mut role_perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut slot_perm);
    rng.shuffle(&mut role_perm);

    // Construct a minimal clue set that uniquely solves the n x n x n grid (`num_solutions == 1`).
    let mut candidate_clues: Vec<GridClue> = Vec::new();
    // Anchor slots and roles with negative and relational clues across GridClue variants
    for e in 0..n {
        if e == 0 {
            candidate_clues.push(GridClue::EntitySlot(e, slot_perm[e]));
            candidate_clues.push(GridClue::EntityRole(e, role_perm[e]));
        } else if e == n - 1 {
            candidate_clues.push(GridClue::SlotRole(slot_perm[e], role_perm[e]));
            for s in 0..n {
                if s != slot_perm[e] {
                    candidate_clues.push(GridClue::EntityNotSlot(e, s));
                }
            }
        } else {
            candidate_clues.push(GridClue::SlotRole(slot_perm[e], role_perm[e]));
            if tier >= DifficultyTier::Tier2 {
                for r in 0..n {
                    if r != role_perm[e] {
                        candidate_clues.push(GridClue::EntityNotRole(e, r));
                    }
                }
                candidate_clues.push(GridClue::SlotNotRole(slot_perm[e], (role_perm[e] + 1) % n));
            }
            candidate_clues.push(GridClue::EntityRole(e, role_perm[e]));
        }
    }
    // Add ordering clues between distinct slot entities/roles
    for a in 0..n {
        for b in (a + 1)..n {
            if slot_perm[a] < slot_perm[b] {
                candidate_clues.push(GridClue::EntityBefore(a, b));
                if tier >= DifficultyTier::Tier3 {
                    candidate_clues.push(GridClue::RoleBeforeEntity(role_perm[a], b));
                }
            } else {
                candidate_clues.push(GridClue::EntityBefore(b, a));
                if tier >= DifficultyTier::Tier3 {
                    candidate_clues.push(GridClue::RoleBeforeEntity(role_perm[b], a));
                }
            }
        }
    }
    rng.shuffle(&mut candidate_clues);

    // Greedily pick clues until solve_grid_count == 1
    let mut clues: Vec<GridClue> = Vec::new();
    for clue in &candidate_clues {
        clues.push(*clue);
        let res = solve_grid_count(n, &clues, 2);
        if res.count == 1 {
            break;
        }
    }
    // Guarantee uniqueness even in fallback
    let mut check = solve_grid_count(n, &clues, 2);
    if check.count != 1 {
        clues.clear();
        for e in 0..n {
            clues.push(GridClue::EntitySlot(e, slot_perm[e]));
            clues.push(GridClue::EntityRole(e, role_perm[e]));
        }
        check = solve_grid_count(n, &clues, 2);
    }
    debug_assert_eq!(check.count, 1);

    // Prune any redundant clues while preserving count == 1
    let mut i = 0usize;
    while i < clues.len() && clues.len() > n {
        let removed = clues.remove(i);
        if solve_grid_count(n, &clues, 2).count != 1 {
            clues.insert(i, removed);
            i += 1;
        }
    }

    let mut prompt = String::with_capacity(512);
    let grid_open = match rng.gen_range_usize(5) {
        0 => format!(
            "Schedule Grid ({}): Assign each {} ({}) to a unique {} ({}, in the listed order) and {} ({}).",
            skin.id, skin.entity_noun, entities.join(", "), skin.slot_noun, slots.join(", "), skin.role_noun, roles.join(", ")
        ),
        1 => format!(
            "Allocation Matrix ({}): Pair each {} [{}] with exactly one {} [{}, ordered] and one {} [{}].",
            skin.id, skin.entity_noun, entities.join(", "), skin.slot_noun, slots.join(", "), skin.role_noun, roles.join(", ")
        ),
        2 => format!(
            "Dispatch Roster ({}): Match {n} {} ({}) one-to-one with {} ({}, ordered) and {} ({}).",
            skin.id, skin.entity_plural, entities.join(", "), skin.slot_noun, slots.join(", "), skin.role_noun, roles.join(", ")
        ),
        3 => format!(
            "Assignment Puzzle ({}): Determine the unique mapping from {} ({}) to {} ({}, listed earliest-to-latest) and {} ({}).",
            skin.id, skin.entity_plural, entities.join(", "), skin.slot_noun, slots.join(", "), skin.role_noun, roles.join(", ")
        ),
        _ => format!(
            "2D Constraint Grid ({}): Resolve the distinct {} ({}) for every {} ({}) and {} ({}).",
            skin.id, skin.slot_noun, slots.join(", "), skin.entity_noun, entities.join(", "), skin.role_noun, roles.join(", ")
        ),
    };
    let _ = writeln!(prompt, "{grid_open}");
    prompt.push_str("Clues:\n");
    for (idx, clue) in clues.iter().enumerate() {
        let txt = match *clue {
            GridClue::EntitySlot(e, s) => {
                format!("{} is assigned to {}.", entities[e], slots[s])
            }
            GridClue::EntityNotSlot(e, s) => {
                format!("{} is not assigned to {}.", entities[e], slots[s])
            }
            GridClue::EntityRole(e, r) => {
                format!("{} is paired with {} {}.", entities[e], skin.role_noun, roles[r])
            }
            GridClue::EntityNotRole(e, r) => {
                format!("{} is not paired with {}.", entities[e], roles[r])
            }
            GridClue::SlotRole(s, r) => {
                format!("{} has {} {}.", slots[s], skin.role_noun, roles[r])
            }
            GridClue::SlotNotRole(s, r) => {
                format!("{} does not have {}.", slots[s], roles[r])
            }
            GridClue::EntityBefore(a, b) => {
                format!(
                    "{} is assigned to an earlier listed {} than {}.",
                    entities[a], skin.slot_noun, entities[b]
                )
            }
            GridClue::RoleBeforeEntity(r, e) => {
                format!(
                    "{} is assigned to an earlier listed {} than {}.",
                    roles[r], skin.slot_noun, entities[e]
                )
            }
        };
        let _ = writeln!(prompt, "{}. {txt}", idx + 1);
    }

    let mut expected_map = BTreeMap::new();
    let mut steps = Vec::with_capacity(n + 1);
    let elim_step = match rng.gen_range_usize(4) {
        0 => format!(
            "Eliminate: prune impossible {}-{} pairs from clues.",
            skin.slot_noun, skin.role_noun
        ),
        1 => format!(
            "Eliminate: rule out invalid {}-{} combinations from clues.",
            skin.slot_noun, skin.role_noun
        ),
        2 => format!(
            "Eliminate: narrow valid {}-{} domains sequentially.",
            skin.entity_noun, skin.slot_noun
        ),
        _ => format!(
            "Eliminate: cross off forbidden {}/{} pairings.",
            skin.slot_noun, skin.role_noun
        ),
    };
    steps.push(elim_step);
    for clue in clues.iter().take(2) {
        let narrow = match *clue {
            GridClue::EntityNotSlot(e, s) => Some(format!(
                "Eliminate: prune {} at {} pair via exclusion clue.",
                entities[e], slots[s]
            )),
            GridClue::EntityNotRole(e, r) => Some(format!(
                "Eliminate: prune {} with {} pair via exclusion clue.",
                entities[e], roles[r]
            )),
            GridClue::SlotNotRole(s, r) => Some(format!(
                "Eliminate: rule out {} with {} slot-role pair via clue.",
                slots[s], roles[r]
            )),
            GridClue::EntityBefore(a, b) => Some(format!(
                "Eliminate: prune pair ordering {} before {} across slots.",
                entities[a], entities[b]
            )),
            GridClue::RoleBeforeEntity(r, e) => Some(format!(
                "Eliminate: prune pair ordering role {} before {} across slots.",
                roles[r], entities[e]
            )),
            _ => None,
        };
        if let Some(st) = narrow
            && count_words_bytes(st.as_bytes()) <= 26
        {
            steps.push(st);
        }
    }
    let mut kv_pairs = Vec::with_capacity(n);
    let mut kv_colon = Vec::with_capacity(n);
    for e in 0..n {
        let val = format!("{}|{}", slots[slot_perm[e]], roles[role_perm[e]]);
        expected_map.insert(entities[e].to_owned(), val.clone());
        kv_pairs.push(format!("{}={val}", entities[e]));
        kv_colon.push(format!("{}: {val}", entities[e]));
        steps.push(format!(
            "Assign: {} -> {} ({}).",
            entities[e], slots[slot_perm[e]], roles[role_perm[e]]
        ));
    }

    let mut json_obj = String::from("{");
    for (idx, (k, v)) in expected_map.iter().enumerate() {
        if idx > 0 {
            json_obj.push(',');
        }
        write_json_str(&mut json_obj, k);
        json_obj.push(':');
        write_json_str(&mut json_obj, v);
    }
    json_obj.push('}');

    let use_colon_kv = answer_style == AnswerStyle::Labeled && rng.gen_bool();
    if mode == GenMode::Rlvr {
        if answer_style == AnswerStyle::StrictStructured {
            prompt.push_str("Solve the grid uniquely. Output JSON mapping each entity to \"<slot>|<role>\".");
        } else if use_colon_kv {
            prompt.push_str("Solve the grid uniquely. End with a final line: Final answer: <Entity1: slot|role; Entity2: slot|role; ...>");
        } else {
            prompt.push_str("Solve the grid uniquely. End with a final line: Final answer: <Entity1=slot|role, ...>");
        }
    } else {
        prompt.push_str("Solve the grid uniquely for every entity.");
    }

    let (tail, final_ans) = match answer_style {
        AnswerStyle::Natural => (
            format!("Therefore, the unique schedule is {}.", kv_pairs.join(", ")),
            kv_pairs.join(", "),
        ),
        AnswerStyle::Labeled => {
            if use_colon_kv {
                (
                    format!("Final answer: {}", kv_colon.join("; ")),
                    kv_pairs.join(", "),
                )
            } else {
                (
                    format!("Final answer: {}", kv_pairs.join(", ")),
                    kv_pairs.join(", "),
                )
            }
        }
        AnswerStyle::StrictStructured => (format!("Final answer: {json_obj}"), json_obj),
    };

    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    let spec = VerifierSpec::KeyValueMap {
        expected: expected_map,
        aliases: BTreeMap::new(),
        require_all_keys: true,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtScheduleGrid,
        difficulty_tier: tier,
        style: TraceStyle::DenseStep,
        template_id: skin_id,
        answer_style,
        approx_tokens: 0,
        rule_tags: vec!["drt_schedule_grid", "csp_grid", "0kv_checkpoint"],
        prompt,
        response,
        steps,
        final_answer: final_ans,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}

pub fn gen_unsolvable_trap(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    gen_unsolvable_trap_for_split(id, tier, mode, answer_style, PackSplit::All, rng)
}

pub fn gen_unsolvable_trap_for_split(
    id: u64,
    tier: DifficultyTier,
    mode: GenMode,
    answer_style: AnswerStyle,
    split: PackSplit,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let (skin, skin_id) = pick_skin(rng, split);
    let n = match tier {
        DifficultyTier::Tier1 => 3,
        DifficultyTier::Tier2 => 4,
        DifficultyTier::Tier3 => 4,
        DifficultyTier::Tier4 => 5,
        DifficultyTier::Tier5 => 6,
    };
    let entities = pick_distinct(skin.entities, n, rng);
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);

    let is_contradiction = rng.gen_bool();
    let mut clues: Vec<OrderClue> = Vec::new();
    let (expected_label, steps, rule_tag) = if is_contradiction {
        // 50% Contradiction: build chain plus an explicit cycle e_k < e_0
        for p in 0..(n - 1) {
            clues.push(OrderClue::Before(perm[p], perm[p + 1]));
        }
        let conflict_idx = if n >= 4 && rng.gen_bool() { 2 } else { n - 1 };
        let conflict_clue = OrderClue::Before(perm[conflict_idx], perm[0]);
        clues.push(conflict_clue);
        let check = solve_order_count(n, &clues, 2);
        debug_assert_eq!(check.count, 0);

        let a = entities[perm[0]];
        let b = entities[perm[1]];
        let c = entities[perm[conflict_idx]];
        let trace = vec![
            format!("Constraint: chain places {a} before {b} and ultimately before {c}."),
            format!("Check: clue also requires {c} before {a}, forming cycle {a} < ... < {c} < {a}."),
            "State: 0 valid assignments exist (Contradiction).".to_owned(),
        ];
        ("Contradiction", trace, "trap_contradiction")
    } else {
        // 50% Underdetermined: omit link between two adjacent entities so >= 2 valid orders exist
        let split_p = rng.gen_range_usize(n - 1);
        for p in 0..(n - 1) {
            if p != split_p {
                clues.push(OrderClue::Before(perm[p], perm[p + 1]));
            }
        }
        // Anchor remaining order cleanly without linking perm[split_p] and perm[split_p+1]
        if split_p > 0 {
            clues.push(OrderClue::Before(perm[0], perm[split_p + 1]));
        }
        if split_p + 2 < n {
            clues.push(OrderClue::Before(perm[split_p], perm[n - 1]));
        }
        let check = solve_order_count(n, &clues, 2);
        debug_assert!(check.count >= 2);
        let w1: Vec<&str> = check
            .first
            .unwrap()
            .iter()
            .map(|&idx| entities[idx])
            .collect();
        let w2: Vec<&str> = check
            .second
            .unwrap()
            .iter()
            .map(|&idx| entities[idx])
            .collect();
        let trace = vec![
            format!(
                "Constraint: no clue constrains {} relative to {}.",
                entities[perm[split_p]],
                entities[perm[split_p + 1]]
            ),
            format!("Check: witness 1 is [{}].", w1.join(", ")),
            format!("State: witness 2 is [{}] -> Cannot be determined.", w2.join(", ")),
        ];
        ("Cannot be determined", trace, "trap_underdetermined")
    };

    rng.shuffle(&mut clues);
    let mut prompt = String::with_capacity(384);
    let trap_open = match rng.gen_range_usize(5) {
        0 => format!(
            "Consistency Check ({}): {} {} ({}) are evaluated for a strict 1..{n} sequence.\nClues:",
            skin.id, n, skin.entity_plural, entities.join(", ")
        ),
        1 => format!(
            "Feasibility Audit ({}): Inspect whether {n} {} ({}) permit a unique 1..{n} ordering.\nRules:",
            skin.id, skin.entity_plural, entities.join(", ")
        ),
        2 => format!(
            "Satisfiability Review ({}): Verify the proposed 1..{n} sequence over {} ({}).\nConditions:",
            skin.id, skin.entity_plural, entities.join(", ")
        ),
        3 => format!(
            "Schedule Validation ({}): Check if {n} {} ({}) admit zero solutions or multiple valid sequences.\nGiven:",
            skin.id, skin.entity_plural, entities.join(", ")
        ),
        _ => format!(
            "Sequence Sanity Check ({}): Test the ordering constraints across {n} {} [{}].\nClues:",
            skin.id, skin.entity_plural, entities.join(", ")
        ),
    };
    let _ = writeln!(prompt, "{trap_open}");
    for (i, clue) in clues.iter().enumerate() {
        let s = match *clue {
            OrderClue::Before(a, b) => format!("{} {} {}.", entities[a], skin.before_phrase, entities[b]),
            _ => unreachable!(),
        };
        let _ = writeln!(prompt, "{}. {s}", i + 1);
    }
    if mode == GenMode::Rlvr {
        prompt.push_str("If clues are impossible, output Contradiction; if multiple valid orders exist, output Cannot be determined. End with: Final answer: <Contradiction|Cannot be determined>");
    } else {
        prompt.push_str("Determine whether the clues yield a contradiction or cannot be uniquely determined.");
    }

    let tail = match answer_style {
        AnswerStyle::Natural => format!("Therefore, the status is {expected_label}."),
        AnswerStyle::Labeled => format!("Final answer: {expected_label}"),
        AnswerStyle::StrictStructured => format!("Final answer: {{\"verdict\":\"{expected_label}\"}}"),
    };
    let final_ans = expected_label.to_owned();
    let mut response = steps.join("\n");
    response.push('\n');
    response.push_str(&tail);

    // Note: in strict JSON mode when answer_style == StrictStructured for unsolvable trap,
    // use Labeled to match ExactLabel seamlessly.
    let (final_style, final_resp) = if answer_style == AnswerStyle::StrictStructured {
        let mut r = steps.join("\n");
        r.push_str("\nFinal answer: ");
        r.push_str(expected_label);
        (AnswerStyle::Labeled, r)
    } else {
        (answer_style, response)
    };

    let spec = VerifierSpec::ExactLabel {
        expected: expected_label.to_owned(),
        allowed_labels: vec![
            "Contradiction".to_owned(),
            "Cannot be determined".to_owned(),
        ],
        case_sensitive: false,
    };

    let mut sample = SyntheticSample {
        id,
        pillar: Pillar::Logic,
        domain: Domain::Logic,
        family: FamilyId::DrtUnsolvableTrap,
        difficulty_tier: tier,
        style: TraceStyle::ContradictionSearch,
        template_id: skin_id,
        answer_style: final_style,
        approx_tokens: 0,
        rule_tags: vec!["drt_unsolvable_trap", "unsolvable_trap", rule_tag],
        prompt,
        response: final_resp,
        steps,
        final_answer: final_ans,
        verifier_spec: spec,
        verified: false,
    };
    sample.recompute_approx_tokens();
    sample
}
