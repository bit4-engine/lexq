#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderClue {
    /// `pos[a] < pos[b]` (a is before b)
    Before(usize, usize),
    /// `pos[a] + 1 == pos[b]`
    ImmediatelyBefore(usize, usize),
    /// `pos[a] == pos`
    AtPos(usize, usize),
    /// `pos[a] != pos`
    NotAtPos(usize, usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderSolveResult {
    pub count: usize,
    pub first: Option<Vec<usize>>,
    pub second: Option<Vec<usize>>,
}

/// Exact backtracking solver proving `num_solutions == 1` (solvable),
/// `0` (contradiction), or `>= 2` (underdetermined).
/// Permutation representation: `order[pos] = entity_idx`, `pos_of[entity_idx] = pos`.
pub fn solve_order_count(n: usize, clues: &[OrderClue], max_count: usize) -> OrderSolveResult {
    assert!(n <= 8);
    let mut order = [usize::MAX; 8];
    let mut pos_of = [usize::MAX; 8];
    let mut used_mask: u8 = 0;

    // Precompute allowed position bitmask for each entity
    let all_mask: u8 = if n == 8 { 0xFF } else { (1u8 << n) - 1 };
    let mut domain = [all_mask; 8];
    for clue in clues {
        match *clue {
            OrderClue::AtPos(e, p) => {
                if p < n {
                    domain[e] &= 1u8 << p;
                } else {
                    domain[e] = 0;
                }
            }
            OrderClue::NotAtPos(e, p) => {
                if p < n {
                    domain[e] &= !(1u8 << p);
                }
            }
            OrderClue::Before(a, b) => {
                if a == b {
                    return OrderSolveResult {
                        count: 0,
                        first: None,
                        second: None,
                    };
                }
                domain[a] &= !(1u8 << (n - 1));
                domain[b] &= !1u8;
            }
            OrderClue::ImmediatelyBefore(a, b) => {
                if a == b {
                    return OrderSolveResult {
                        count: 0,
                        first: None,
                        second: None,
                    };
                }
                domain[a] &= !(1u8 << (n - 1));
                domain[b] &= !1u8;
            }
        }
    }

    for &d in &domain[..n] {
        if d == 0 {
            return OrderSolveResult {
                count: 0,
                first: None,
                second: None,
            };
        }
    }

    let mut res = OrderSolveResult {
        count: 0,
        first: None,
        second: None,
    };

    #[allow(clippy::too_many_arguments)]
    fn backtrack(
        pos: usize,
        n: usize,
        clues: &[OrderClue],
        domain: &[u8; 8],
        order: &mut [usize; 8],
        pos_of: &mut [usize; 8],
        used_mask: &mut u8,
        max_count: usize,
        res: &mut OrderSolveResult,
    ) {
        if res.count >= max_count {
            return;
        }
        if pos == n {
            // Verify all clues on complete assignment
            for clue in clues {
                let ok = match *clue {
                    OrderClue::Before(a, b) => pos_of[a] < pos_of[b],
                    OrderClue::ImmediatelyBefore(a, b) => pos_of[a] + 1 == pos_of[b],
                    OrderClue::AtPos(e, p) => pos_of[e] == p,
                    OrderClue::NotAtPos(e, p) => pos_of[e] != p,
                };
                if !ok {
                    return;
                }
            }
            res.count += 1;
            let sol = order[..n].to_vec();
            if res.first.is_none() {
                res.first = Some(sol);
            } else if res.second.is_none() {
                res.second = Some(sol);
            }
            return;
        }

        for e in 0..n {
            if (*used_mask & (1u8 << e)) != 0 {
                continue;
            }
            if (domain[e] & (1u8 << pos)) == 0 {
                continue;
            }

            // Incremental pruning against already-placed entities
            order[pos] = e;
            pos_of[e] = pos;
            let mut partial_ok = true;
            for clue in clues {
                match *clue {
                    OrderClue::Before(a, b) => {
                        if a == e && pos_of[b] != usize::MAX && pos >= pos_of[b] {
                            partial_ok = false;
                            break;
                        }
                        if b == e && pos_of[a] != usize::MAX && pos_of[a] >= pos {
                            partial_ok = false;
                            break;
                        }
                    }
                    OrderClue::ImmediatelyBefore(a, b) => {
                        if b == e
                            && (pos == 0 || order[pos - 1] != a) {
                                partial_ok = false;
                                break;
                            }
                    }
                    OrderClue::AtPos(x, p) => {
                        if x == e && pos != p {
                            partial_ok = false;
                            break;
                        }
                    }
                    OrderClue::NotAtPos(x, p) => {
                        if x == e && pos == p {
                            partial_ok = false;
                            break;
                        }
                    }
                }
            }

            if partial_ok {
                *used_mask |= 1u8 << e;
                backtrack(
                    pos + 1,
                    n,
                    clues,
                    domain,
                    order,
                    pos_of,
                    used_mask,
                    max_count,
                    res,
                );
                *used_mask &= !(1u8 << e);
            }

            order[pos] = usize::MAX;
            pos_of[e] = usize::MAX;
            if res.count >= max_count {
                return;
            }
        }
    }

    backtrack(
        0,
        n,
        clues,
        &domain,
        &mut order,
        &mut pos_of,
        &mut used_mask,
        max_count,
        &mut res,
    );
    res
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridClue {
    /// Entity `e` is assigned to slot `s`
    EntitySlot(usize, usize),
    /// Entity `e` is NOT assigned to slot `s`
    EntityNotSlot(usize, usize),
    /// Entity `e` has role `r`
    EntityRole(usize, usize),
    /// Entity `e` does NOT have role `r`
    EntityNotRole(usize, usize),
    /// The entity at slot `s` has role `r`
    SlotRole(usize, usize),
    /// The entity at slot `s` does NOT have role `r`
    SlotNotRole(usize, usize),
    /// Entity `a` is in an earlier slot index than entity `b`
    EntityBefore(usize, usize),
    /// Role `r` is in an earlier slot index than entity `e`
    RoleBeforeEntity(usize, usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridAssignment {
    /// `slot_of_entity[e] = s`
    pub slot_of_entity: Vec<usize>,
    /// `role_of_entity[e] = r`
    pub role_of_entity: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridSolveResult {
    pub count: usize,
    pub first: Option<GridAssignment>,
}

/// Exact bitmask CSP solver for `n` entities x `n` slots x `n` roles (`n in 3..=5`).
pub fn solve_grid_count(n: usize, clues: &[GridClue], max_count: usize) -> GridSolveResult {
    assert!(n <= 6);
    let mut slot_of = [usize::MAX; 6];
    let mut role_of = [usize::MAX; 6];
    let mut used_slots: u8 = 0;
    let mut used_roles: u8 = 0;
    let mut res = GridSolveResult {
        count: 0,
        first: None,
    };

    #[allow(clippy::too_many_arguments)]
    fn backtrack(
        e: usize,
        n: usize,
        clues: &[GridClue],
        slot_of: &mut [usize; 6],
        role_of: &mut [usize; 6],
        used_slots: &mut u8,
        used_roles: &mut u8,
        max_count: usize,
        res: &mut GridSolveResult,
    ) {
        if res.count >= max_count {
            return;
        }
        if e == n {
            // Check cross-entity clues
            for clue in clues {
                let ok = match *clue {
                    GridClue::EntityBefore(a, b) => slot_of[a] < slot_of[b],
                    GridClue::RoleBeforeEntity(r, ent) => {
                        let r_slot = (0..n)
                            .find(|&x| role_of[x] == r)
                            .map(|x| slot_of[x])
                            .unwrap_or(usize::MAX);
                        r_slot < slot_of[ent]
                    }
                    _ => true,
                };
                if !ok {
                    return;
                }
            }
            res.count += 1;
            if res.first.is_none() {
                res.first = Some(GridAssignment {
                    slot_of_entity: slot_of[..n].to_vec(),
                    role_of_entity: role_of[..n].to_vec(),
                });
            }
            return;
        }

        for s in 0..n {
            if (*used_slots & (1u8 << s)) != 0 {
                continue;
            }
            // Local slot check
            let mut slot_ok = true;
            for clue in clues {
                match *clue {
                    GridClue::EntitySlot(ent, target_s) if ent == e && s != target_s => {
                        slot_ok = false;
                        break;
                    }
                    GridClue::EntityNotSlot(ent, bad_s) if ent == e && s == bad_s => {
                        slot_ok = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !slot_ok {
                continue;
            }

            for r in 0..n {
                if (*used_roles & (1u8 << r)) != 0 {
                    continue;
                }
                let mut pair_ok = true;
                for clue in clues {
                    match *clue {
                        GridClue::EntityRole(ent, target_r) if ent == e && r != target_r => {
                            pair_ok = false;
                            break;
                        }
                        GridClue::EntityNotRole(ent, bad_r) if ent == e && r == bad_r => {
                            pair_ok = false;
                            break;
                        }
                        GridClue::SlotRole(target_s, target_r) => {
                            if s == target_s && r != target_r {
                                pair_ok = false;
                                break;
                            }
                            if r == target_r && s != target_s {
                                pair_ok = false;
                                break;
                            }
                        }
                        GridClue::SlotNotRole(bad_s, bad_r) if s == bad_s && r == bad_r => {
                            pair_ok = false;
                            break;
                        }
                        _ => {}
                    }
                }
                if !pair_ok {
                    continue;
                }

                slot_of[e] = s;
                role_of[e] = r;
                *used_slots |= 1u8 << s;
                *used_roles |= 1u8 << r;

                backtrack(
                    e + 1,
                    n,
                    clues,
                    slot_of,
                    role_of,
                    used_slots,
                    used_roles,
                    max_count,
                    res,
                );

                *used_slots &= !(1u8 << s);
                *used_roles &= !(1u8 << r);
                slot_of[e] = usize::MAX;
                role_of[e] = usize::MAX;

                if res.count >= max_count {
                    return;
                }
            }
        }
    }

    backtrack(
        0,
        n,
        clues,
        &mut slot_of,
        &mut role_of,
        &mut used_slots,
        &mut used_roles,
        max_count,
        &mut res,
    );
    res
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderEnumResult {
    pub solutions: Vec<Vec<usize>>,
    /// `true` iff the solver exhausted the full search space without hitting `max_solutions`.
    pub exact: bool,
}

/// Enumerates up to `max_solutions` valid permutations (`n <= 8`).
/// Sets `exact = true` strictly when `total_solutions <= max_solutions`; otherwise sets
/// `exact = false` so callers can label counts as `CountPrecision::LowerBound`.
pub fn enumerate_order_solutions(
    n: usize,
    clues: &[OrderClue],
    max_solutions: usize,
) -> OrderEnumResult {
    assert!(n <= 8);
    let mut order = [usize::MAX; 8];
    let mut pos_of = [usize::MAX; 8];
    let mut used_mask: u8 = 0;

    let all_mask: u8 = if n == 8 { 0xFF } else { (1u8 << n) - 1 };
    let mut domain = [all_mask; 8];
    for clue in clues {
        match *clue {
            OrderClue::AtPos(e, p) => {
                if p < n {
                    domain[e] &= 1u8 << p;
                } else {
                    domain[e] = 0;
                }
            }
            OrderClue::NotAtPos(e, p) => {
                if p < n {
                    domain[e] &= !(1u8 << p);
                }
            }
            OrderClue::Before(a, b) | OrderClue::ImmediatelyBefore(a, b) => {
                if a == b {
                    return OrderEnumResult {
                        solutions: Vec::new(),
                        exact: true,
                    };
                }
                domain[a] &= !(1u8 << (n - 1));
                domain[b] &= !1u8;
            }
        }
    }
    for &d in &domain[..n] {
        if d == 0 {
            return OrderEnumResult {
                solutions: Vec::new(),
                exact: true,
            };
        }
    }

    let cap = max_solutions.saturating_add(1);
    let mut solutions = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn backtrack(
        pos: usize,
        n: usize,
        clues: &[OrderClue],
        domain: &[u8; 8],
        order: &mut [usize; 8],
        pos_of: &mut [usize; 8],
        used_mask: &mut u8,
        cap: usize,
        solutions: &mut Vec<Vec<usize>>,
    ) {
        if solutions.len() >= cap {
            return;
        }
        if pos == n {
            for clue in clues {
                let ok = match *clue {
                    OrderClue::Before(a, b) => pos_of[a] < pos_of[b],
                    OrderClue::ImmediatelyBefore(a, b) => pos_of[a] + 1 == pos_of[b],
                    OrderClue::AtPos(e, p) => pos_of[e] == p,
                    OrderClue::NotAtPos(e, p) => pos_of[e] != p,
                };
                if !ok {
                    return;
                }
            }
            solutions.push(order[..n].to_vec());
            return;
        }

        for e in 0..n {
            if (*used_mask & (1u8 << e)) != 0 || (domain[e] & (1u8 << pos)) == 0 {
                continue;
            }
            order[pos] = e;
            pos_of[e] = pos;
            let mut partial_ok = true;
            for clue in clues {
                match *clue {
                    OrderClue::Before(a, b) => {
                        if a == e && pos_of[b] != usize::MAX && pos >= pos_of[b] {
                            partial_ok = false;
                            break;
                        }
                        if b == e && pos_of[a] != usize::MAX && pos_of[a] >= pos {
                            partial_ok = false;
                            break;
                        }
                    }
                    OrderClue::ImmediatelyBefore(a, b) => {
                        if b == e && (pos == 0 || order[pos - 1] != a) {
                            partial_ok = false;
                            break;
                        }
                    }
                    OrderClue::AtPos(x, p) => {
                        if x == e && pos != p {
                            partial_ok = false;
                            break;
                        }
                    }
                    OrderClue::NotAtPos(x, p) => {
                        if x == e && pos == p {
                            partial_ok = false;
                            break;
                        }
                    }
                }
            }
            if partial_ok {
                *used_mask |= 1u8 << e;
                backtrack(pos + 1, n, clues, domain, order, pos_of, used_mask, cap, solutions);
                *used_mask &= !(1u8 << e);
            }
            order[pos] = usize::MAX;
            pos_of[e] = usize::MAX;
            if solutions.len() >= cap {
                return;
            }
        }
    }

    backtrack(
        0,
        n,
        clues,
        &domain,
        &mut order,
        &mut pos_of,
        &mut used_mask,
        cap,
        &mut solutions,
    );
    let exact = solutions.len() <= max_solutions;
    if !exact {
        solutions.truncate(max_solutions);
    }
    OrderEnumResult { solutions, exact }
}

/// Computes an exact minimal unsatisfiable core of clue indices when `clues` admits 0 solutions.
/// Returns an empty vector if `clues` is satisfiable.
pub fn compute_minimal_unsat_core_order(n: usize, clues: &[OrderClue]) -> Vec<usize> {
    if solve_order_count(n, clues, 1).count > 0 {
        return Vec::new();
    }
    let mut keep = vec![true; clues.len()];
    for i in 0..clues.len() {
        keep[i] = false;
        let sub: Vec<OrderClue> = clues
            .iter()
            .enumerate()
            .filter_map(|(j, &c)| keep[j].then_some(c))
            .collect();
        if solve_order_count(n, &sub, 1).count > 0 {
            keep[i] = true;
        }
    }
    keep.into_iter()
        .enumerate()
        .filter_map(|(i, k)| k.then_some(i))
        .collect()
}
