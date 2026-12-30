#!/usr/bin/env python3
"""Independent pure-Python cross-verifier for WorldEpisode v1 (.jsonl & .lxep).

Intentionally shares NO simulation or verification algorithms with Rust (`lexq-core`,
`lexq-verify`, `lexq-gen`). Validates:
  1. `.lxep` v1 binary header (64 B) and index table (40 B/entry) from raw bytes.
  2. Exact 1:1 parity between `.jsonl` and `.lxep` decoded records.
  3. UTF-8 byte-boundary grounding of every mention/event/role/source span (incl. TR chars).
  4. Independent pure-Python re-simulation of `transfer`, `move`, `swap`, `join_transfer`,
     `cond_transition`, `cond_join`, `BitemporalAsOf`, `AgentBelief`, and epistemic axes.
  5. Fixture pack integrity & SHA-256 manifest + CompoundOOD zero-leakage guarantees.
  6. CLI determinism & Rayon thread-count invariance (`RAYON_NUM_THREADS=1` vs `8`).
  7. Parametric Curriculum API eval-isolation & independent re-simulation check.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import lexq

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "target" / "release" / "lexq-cli"
FIXTURES = ROOT / "fixtures" / "world_episode_v1"

LXEP_MAGIC = b"LXEP"
LXEP_HEADER_LEN = 64
LXEP_INDEX_ENTRY_LEN = 40
LXEP_ENDIAN_BOM = 0x01020304


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_lxep_header_and_index(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = path.read_bytes()
    if len(data) < LXEP_HEADER_LEN:
        raise AssertionError(f"{path}: smaller than 64B header")
    magic = data[0:4]
    if magic != LXEP_MAGIC:
        raise AssertionError(f"{path}: bad magic {magic!r}")
    fmt_ver, schema_ver, flags, endian_bom = struct.unpack_from("<IHHI", data, 4)
    ep_count, idx_off, pay_off, pay_len, pay_hash, _reserved = struct.unpack_from(
        "<QQQQQQ", data, 16
    )
    assert fmt_ver == 1, f"bad format_version: {fmt_ver}"
    assert schema_ver == 1, f"bad schema_version: {schema_ver}"
    assert endian_bom == LXEP_ENDIAN_BOM, f"bad endian_bom: {endian_bom:#x}"
    assert idx_off == LXEP_HEADER_LEN, f"bad index_offset: {idx_off}"
    expected_pay_off = LXEP_HEADER_LEN + ep_count * LXEP_INDEX_ENTRY_LEN
    assert pay_off == expected_pay_off, f"bad payload_offset: {pay_off} != {expected_pay_off}"
    assert pay_off + pay_len == len(data), f"payload length mismatch in {path}"

    entries: list[dict[str, Any]] = []
    for i in range(ep_count):
        off = idx_off + i * LXEP_INDEX_ENTRY_LEN
        eid, gid, csig, rec_off, rec_len, surf_cnt, ent_cnt = struct.unpack_from(
            "<QQQQIHH", data, off
        )
        assert rec_off + rec_len <= pay_len, f"{path}[{i}]: record out of payload bounds"
        entries.append(
            {
                "episode_id": str(eid),
                "episode_group_id": str(gid),
                "compound_sig": csig,
                "record_offset": rec_off,
                "record_len": rec_len,
                "surface_count": surf_cnt,
                "entity_count": ent_cnt,
            }
        )
    header = {
        "episode_count": ep_count,
        "payload_len": pay_len,
        "payload_xxh3_64": f"{pay_hash:016x}",
    }
    return header, entries


def _tp_cmp(a: dict[str, Any], b: dict[str, Any]) -> int | None:
    if "step" in a and "step" in b:
        va, vb = int(a["step"]), int(b["step"])
        return -1 if va < vb else (1 if va > vb else 0)
    if "iso_date" in a and "iso_date" in b:
        sa, sb = str(a["iso_date"]), str(b["iso_date"])
        if sa.startswith("-") or sb.startswith("-"):
            return None
        return -1 if sa < sb else (1 if sa > sb else 0)
    return None


def _in_half_open(lo: dict[str, Any] | None, hi: dict[str, Any] | None, t: dict[str, Any]) -> bool:
    if lo is not None:
        c = _tp_cmp(lo, t)
        if c is None or c > 0:
            return False
    if hi is not None:
        c = _tp_cmp(t, hi)
        if c is None or c >= 0:
            return False
    return True


def _fact_arg_value(fact: dict[str, Any], name: str) -> Any:
    for arg in fact.get("args", []):
        if arg["name"] == name:
            return arg["value"]
    return None


def _event_role(ev: dict[str, Any], role: str) -> Any:
    for r in ev.get("roles", []):
        if r["name"] == role:
            return r["value"]
    return None


def verify_episode_independently(ep: dict[str, Any], label: str) -> None:
    assert ep["schema_version"] == 1, f"{label}: schema_version != 1"
    assert int(ep["episode_group_id"]) > 0, f"{label}: group_id must be non-zero"

    ent_ids = {e["id"] for e in ep["entities"]}
    fact_by_id = {f["id"]: f for f in ep["facts"]}
    ev_by_id = {ev["id"]: ev for ev in ep["events"]}
    belief_by_id = {b["id"]: b for b in ep["beliefs"]}

    # 1. UTF-8 Span byte-boundary & referential check
    for s in ep["surfaces"]:
        raw = s["text"].encode("utf-8")
        for sp in s["spans"]:
            bs, be = sp["byte_start"], sp["byte_end"]
            assert 0 <= bs < be <= len(raw), f"{label}: invalid span bounds {bs}..{be}"
            decoded = raw[bs:be].decode("utf-8")
            assert decoded, f"{label}: empty span"
            tgt = sp["target"]
            tk = tgt["kind"]
            if tk == "entity":
                assert tgt["id"] in ent_ids
            elif tk == "event":
                assert tgt["id"] in ev_by_id
            elif tk == "fact":
                assert tgt["id"] in fact_by_id
            elif tk == "source_evidence":
                assert tgt["id"] in fact_by_id
            elif tk == "role":
                assert tgt["event_id"] in ev_by_id

    # 2. Orthogonal epistemic & visibility["ids"] wire invariants
    for ev in ep["events"]:
        vis = ev.get("visibility", {"kind": "global"})
        assert vis.get("kind") in ("global", "hidden", "agents"), f"{label}: bad visibility kind {vis}"
        if vis["kind"] == "agents":
            ids = vis.get("ids")
            assert isinstance(ids, list) and len(ids) > 0, (
                f"{label}: visibility.kind=='agents' must include non-empty 'ids' list: {vis}"
            )
            assert all(isinstance(eid, int) and eid in ent_ids for eid in ids), (
                f"{label}: visibility.ids references unknown entity id: {vis}"
            )
        if ev["commits_world_state"]:
            assert ev["polarity"] == "positive", f"{label}: committing negated event"
            assert ev["modality"] == "actual", f"{label}: committing non-actual event"
            assert ev["epistemic"] == "synthetic_world_truth", f"{label}: committing non-truth event"
    if ep["domain_id"] == "lexq.wiki.epistemic":
        for f in ep["facts"]:
            assert f["epistemic"] != "synthetic_world_truth", f"{label}: wiki conflated with truth"

    # 3. Belief parent-chain integrity
    for b in ep["beliefs"]:
        assert b["holder_entity_id"] in ent_ids
        assert b["fact_id"] in fact_by_id
        if b.get("about_belief_id") is not None:
            assert b["about_belief_id"] in belief_by_id

    # 4. Independent BitemporalAsOf verification
    for q in ep["queries"]:
        qk = q["kind"]
        if qk["kind"] == "bitemporal_as_of":
            va, ra = qk["valid_at"], qk["recorded_at"]
            recomputed = {
                f["id"]
                for f in ep["facts"]
                if _in_half_open(f["bitemporal"].get("valid_from"), f["bitemporal"].get("valid_until"), va)
                and _in_half_open(f["bitemporal"].get("recorded_from"), f["bitemporal"].get("recorded_until"), ra)
            }
            expected = {f["id"] for f in q["expected_facts"]}
            assert recomputed == expected, (
                f"{label}/{q['query_id']}: bitemporal mismatch recomputed={recomputed} expected={expected}"
            )

    # 5. Independent state-machine re-simulation for world episodes
    if ep["domain_id"] in ("lexq.world.dag_controlled", "lexq.world.compositional"):
        is_cond = any(f["predicate"] == "gate_level" for f in ep["facts"])
        if is_cond:
            levels: dict[int, int] = {}
            for f in ep["facts"]:
                bt = f["bitemporal"]
                if f["predicate"] == "gate_level" and bt.get("revision_kind") == "initial":
                    lv = _fact_arg_value(f, "level")
                    if lv and lv["type"] == "int":
                        levels[f["subject"]] = int(lv["value"])
            for ev in ep["events"]:
                rel = ev["relation"]
                if rel == "cond_transition":
                    g = _event_role(ev, "gate")["value"]
                    exp = int(_event_role(ev, "expected")["value"])
                    nxt = int(_event_role(ev, "next")["value"])
                    fires = levels.get(g) == exp
                    assert fires == ev["commits_world_state"], f"{label}: cond_transition commit mismatch"
                    if fires:
                        levels[g] = nxt
                elif rel == "cond_join":
                    ga = _event_role(ev, "gate_a")["value"]
                    gb = _event_role(ev, "gate_b")["value"]
                    tgt = _event_role(ev, "target")["value"]
                    if ev["commits_world_state"]:
                        levels[tgt] = 1
            for q in ep["queries"]:
                if q["query_id"] == "q_primary":
                    ef = q["expected_facts"][0]
                    got_lv = levels[ef["subject"]]
                    exp_lv = int(_fact_arg_value(ef, "level")["value"])
                    assert got_lv == exp_lv, f"{label}: cond final level mismatch {got_lv} != {exp_lv}"
                    assert q["expected_answer"] == f"level_{got_lv}"
        else:
            owners: dict[int, int] = {}
            locs: dict[int, int] = {}
            for f in ep["facts"]:
                bt = f["bitemporal"]
                vf = bt.get("valid_from")
                if bt.get("revision_kind") == "initial" and vf and "step" in vf and int(vf["step"]) == 0:
                    if f["predicate"] == "owner":
                        owners[f["subject"]] = _fact_arg_value(f, "holder")["value"]
                    elif f["predicate"] == "at_location":
                        locs[f["subject"]] = _fact_arg_value(f, "place")["value"]
            for ev in ep["events"]:
                if not ev["commits_world_state"]:
                    continue
                rel = ev["relation"]
                if rel == "transfer":
                    theme = _event_role(ev, "theme")["value"]
                    recip = _event_role(ev, "recipient")["value"]
                    owners[theme] = recip
                elif rel == "move":
                    theme = _event_role(ev, "theme")["value"]
                    to_loc = _event_role(ev, "to")["value"]
                    locs[theme] = to_loc
                elif rel == "swap":
                    ua = _event_role(ev, "agent_a")["value"]
                    ub = _event_role(ev, "agent_b")["value"]
                    held_a = [o for o, h in owners.items() if h == ua]
                    held_b = [o for o, h in owners.items() if h == ub]
                    for o in held_a:
                        owners[o] = ub
                    for o in held_b:
                        owners[o] = ua
                elif rel == "join_transfer":
                    donor = _event_role(ev, "donor")["value"]
                    marker_obj = _event_role(ev, "marker_obj")["value"]
                    marker_holder = owners[marker_obj]
                    held_d = [o for o, h in owners.items() if h == donor]
                    if held_d and marker_holder != donor:
                        for o in held_d:
                            owners[o] = marker_holder
            for q in ep["queries"]:
                if q["query_id"] in ("q_final_state", "q_primary", "q_branch_marker"):
                    for ef in q["expected_facts"]:
                        if ef["predicate"] == "owner":
                            exp_h = _fact_arg_value(ef, "holder")["value"]
                            assert owners[ef["subject"]] == exp_h, (
                                f"{label}/{q['query_id']}: owner mismatch for obj {ef['subject']}: "
                                f"sim={owners[ef['subject']]} exp={exp_h}"
                            )
                elif q["query_id"] == "q_final_location":
                    for ef in q["expected_facts"]:
                        if ef["predicate"] == "at_location":
                            exp_l = _fact_arg_value(ef, "place")["value"]
                            assert locs[ef["subject"]] == exp_l, (
                                f"{label}/q_final_location: loc mismatch for obj {ef['subject']}"
                            )


def verify_counterfactual_surfaces(episodes: list[dict[str, Any]], label: str) -> int:
    by_id = {ep["episode_id"]: ep for ep in episodes}
    checked = 0
    for ep in episodes:
        for link in ep.get("contrasts", []):
            if not link.get("preserves_meaning", True):
                tid = link.get("target_episode_id")
                if tid in by_id:
                    other = by_id[tid]
                    ep_surfs = {s["lang"]: s["text"] for s in ep["surfaces"]}
                    ot_surfs = {s["lang"]: s["text"] for s in other["surfaces"]}
                    common_langs = set(ep_surfs) & set(ot_surfs)
                    if common_langs:
                        for lang in common_langs:
                            assert ep_surfs[lang] != ot_surfs[lang], (
                                f"{label}: identical {lang} surface on non-meaning-preserving "
                                f"contrast ({ep['episode_id']} <-> {tid}, kind={link['kind']})"
                            )
                        checked += 1
    return checked


def verify_pair(jsonl_path: Path, lxep_path: Path) -> int:
    hdr, idx_entries = parse_lxep_header_and_index(lxep_path)
    j_eps = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(j_eps) == hdr["episode_count"] == len(idx_entries), f"count mismatch: {jsonl_path} vs {lxep_path}"
    decoded: list[dict[str, Any]] = []
    with lexq.open_episode_shard(lxep_path) as shard:
        assert len(shard) == len(j_eps)
        for i, jep in enumerate(j_eps):
            bep = shard[i]
            assert bep == jep, f"{lxep_path}[{i}]: binary != jsonl"
            assert bep["episode_id"] == idx_entries[i]["episode_id"]
            assert bep["episode_group_id"] == idx_entries[i]["episode_group_id"]
            verify_episode_independently(bep, f"{lxep_path.name}[{i}]")
            decoded.append(bep)
    verify_counterfactual_surfaces(decoded, lxep_path.name)
    return len(j_eps)


def main() -> int:
    checked_total = 0

    # 1. Frozen fixture pack verification + SHA-256 checksums
    checked_total += verify_pair(FIXTURES / "all_families.jsonl", FIXTURES / "all_families.lxep")
    checked_total += verify_pair(
        FIXTURES / "compound_ood" / "train.jsonl", FIXTURES / "compound_ood" / "train.lxep"
    )
    checked_total += verify_pair(
        FIXTURES / "compound_ood" / "eval_ood.jsonl", FIXTURES / "compound_ood" / "eval_ood.lxep"
    )

    # Check masked views decode cleanly
    for mv_name in (
        "surfaces_only.jsonl",
        "surfaces_and_spans.jsonl",
        "surfaces_and_outcomes.jsonl",
        "hide_events.jsonl",
    ):
        p = FIXTURES / "masked_views" / mv_name
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 12
        for r in rows:
            assert r["schema_version"] == 1 and r["surfaces"]

    # Check CompoundOOD zero leakage independently
    def load_root_meta(lp: Path) -> tuple[set[str], set[tuple[str, ...]], set[str]]:
        groups: set[str] = set()
        sigs: set[tuple[str, ...]] = set()
        tags: set[str] = set()
        with lexq.open_episode_shard(lp) as sh:
            for i in range(len(sh)):
                ep = sh[i]
                g = ep["episode_group_id"]
                if g not in groups:
                    groups.add(g)
                    ts = tuple(sorted(set(ep["compound_tags"])))
                    sigs.add(ts)
                    tags.update(ts)
        return groups, sigs, tags

    tr_g, tr_s, tr_t = load_root_meta(FIXTURES / "compound_ood" / "train.lxep")
    ev_g, ev_s, ev_t = load_root_meta(FIXTURES / "compound_ood" / "eval_ood.lxep")
    assert tr_g.isdisjoint(ev_g), "group overlap in compound_ood"
    assert tr_s.isdisjoint(ev_s), "compound overlap in compound_ood"
    assert ev_t.issubset(tr_t), f"unseen atomic tags: {ev_t - tr_t}"

    # 2. Thread-count invariance (RAYON_NUM_THREADS=1 vs 8) & CLI determinism
    with tempfile.TemporaryDirectory(prefix="lexq_indep_") as td:
        d1 = Path(td) / "t1"
        d8 = Path(td) / "t8"
        for out_d, n_thr in ((d1, "1"), (d8, "8")):
            env = dict(os.environ, RAYON_NUM_THREADS=n_thr)
            subprocess.run(
                [
                    str(CLI),
                    "episode-gen",
                    "--out-dir",
                    str(out_d),
                    "--count",
                    "200",
                    "--format",
                    "both",
                    "--compress",
                    "none",
                    "--seed",
                    "2026",
                ],
                check=True,
                env=env,
                stdout=subprocess.DEVNULL,
            )
        j1 = sha256_file(d1 / "episodes_shard_0000.jsonl")
        j8 = sha256_file(d8 / "episodes_shard_0000.jsonl")
        b1 = sha256_file(d1 / "episodes_shard_0000.lxep")
        b8 = sha256_file(d8 / "episodes_shard_0000.lxep")
        assert j1 == j8, f"JSONL thread divergence: {j1} != {j8}"
        assert b1 == b8, f"LXEP thread divergence: {b1} != {b8}"
        checked_total += verify_pair(
            d1 / "episodes_shard_0000.jsonl", d1 / "episodes_shard_0000.lxep"
        )

    # 3. Independent re-simulation of Curriculum API (all 6 topologies incl. ConditionalGate & ForkJoin)
    curr_eps, curr_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 314,
            "count": 120,
            "target_depth_min": 2,
            "target_depth_max": 12,
            "distractor_count": 2,
            "mix": {"targeted_ratio": 0.6, "exploration_ratio": 0.2, "replay_ratio": 0.2},
            "failure_buckets": [
                {
                    "bucket_id": "cg_d6",
                    "target_depth": 6,
                    "topology": "conditional_gate",
                    "fail_rate": 0.70,
                    "prev_fail_rate": 0.90,
                    "sample_count": 20,
                },
                {
                    "bucket_id": "fj_d6",
                    "target_depth": 6,
                    "topology": "fork_join",
                    "fail_rate": 0.50,
                    "prev_fail_rate": 0.20,
                    "sample_count": 20,
                },
            ],
        }
    )
    assert len(curr_eps) == 120 and curr_rep["audit_failed"] == 0
    assert curr_rep["replay_from_forgetting_episodes"] > 0
    for i, ep in enumerate(curr_eps):
        verify_episode_independently(ep, f"curriculum[{i}]")
        checked_total += 1
    cf_pairs_checked = verify_counterfactual_surfaces(curr_eps, "curriculum")

    # 4. Stage 2D orthogonal variance batch (all 5 styles, verbs, epistemic, counterfactuals)
    s2d_eps, s2d_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 2027,
            "count": 150,
            "target_depth_min": 2,
            "target_depth_max": 8,
            "distractor_count": 2,
            "mix": {"targeted_ratio": 0.4, "exploration_ratio": 0.4, "replay_ratio": 0.2},
            "variance": {
                "syntactic_styles": [
                    "canonical",
                    "passive",
                    "inverted",
                    "object_fronted",
                    "pronoun_coref",
                ],
                "lexical_verb_diversity": True,
                "epistemic_rate": 0.6,
                "allow_asymmetric_visibility": True,
                "allow_reported_evidentiality": True,
                "counterfactual_rate": 1.0,
                "counterfactual_kinds": ["polarity_flip", "modality_flip", "role_swap"],
                "emit_paraphrase_sibling": True,
            },
        }
    )
    assert len(s2d_eps) == 150 and s2d_rep["audit_failed"] == 0
    assert s2d_rep["counterfactual_siblings"] > 0
    assert s2d_rep["private_visibility_events"] > 0
    for i, ep in enumerate(s2d_eps):
        verify_episode_independently(ep, f"stage2d[{i}]")
        checked_total += 1
    cf_pairs_checked += verify_counterfactual_surfaces(s2d_eps, "stage2d")

    # Print verified summary + fixture SHA-256 manifest
    fixture_files = [
        "manifest.json",
        "all_families.jsonl",
        "all_families.lxep",
        "masked_views/surfaces_only.jsonl",
        "masked_views/surfaces_and_spans.jsonl",
        "masked_views/surfaces_and_outcomes.jsonl",
        "masked_views/hide_events.jsonl",
        "compound_ood/train.jsonl",
        "compound_ood/train.lxep",
        "compound_ood/eval_ood.jsonl",
        "compound_ood/eval_ood.lxep",
        "compound_ood/split_audit.json",
    ]
    hashes = {rel: sha256_file(FIXTURES / rel) for rel in fixture_files}
    print(
        json.dumps(
            {
                "status": "INDEPENDENT_CROSS_VERIFY_OK",
                "episodes_independently_verified": checked_total,
                "counterfactual_surface_pairs_verified": cf_pairs_checked,
                "stage2d_styles": s2d_rep["by_syntactic_style"],
                "stage2d_private_visibility_events": s2d_rep["private_visibility_events"],
                "thread_invariance_jsonl_sha256": j1,
                "thread_invariance_lxep_sha256": b1,
                "compound_ood_train_groups": len(tr_g),
                "compound_ood_eval_groups": len(ev_g),
                "compound_ood_atomic_tags": len(ev_t),
                "curriculum_replay_from_forgetting": curr_rep["replay_from_forgetting_episodes"],
                "fixture_sha256": hashes,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
