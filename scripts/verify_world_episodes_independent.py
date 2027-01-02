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

import collections
import hashlib
import json
import math
import os
import random
import re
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


def _parse_iso_ymd(raw: Any) -> tuple[int, int, int] | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    neg = False
    if s[0] == "-":
        neg = True
        s = s[1:]
    elif s[0] == "+":
        s = s[1:]
    parts = s.split("-")
    if not (1 <= len(parts) <= 3):
        return None
    year_s = parts[0]
    if not year_s or not year_s.isascii() or not year_s.isdigit():
        return None
    year = int(year_s)
    if neg:
        year = -year
    if year == 0:
        return None
    month = 0
    if len(parts) >= 2:
        m_s = parts[1]
        if not m_s or not m_s.isascii() or not m_s.isdigit():
            return None
        month = int(m_s)
        if not (1 <= month <= 12):
            return None
    day = 0
    if len(parts) == 3:
        d_s = parts[2]
        if not d_s or not d_s.isascii() or not d_s.isdigit():
            return None
        day = int(d_s)
        if not (1 <= day <= 31):
            return None
    return (year, month, day)


def _tp_cmp(a: dict[str, Any], b: dict[str, Any]) -> int | None:
    if "step" in a and "step" in b:
        va, vb = int(a["step"]), int(b["step"])
        return -1 if va < vb else (1 if va > vb else 0)
    sa = a.get("iso") if "iso" in a else a.get("iso_date")
    sb = b.get("iso") if "iso" in b else b.get("iso_date")
    if sa is not None and sb is not None:
        pa = _parse_iso_ymd(sa)
        pb = _parse_iso_ymd(sb)
        if pa is None or pb is None:
            return None
        return -1 if pa < pb else (1 if pa > pb else 0)
    return None


def _self_check_iso_tp_cmp() -> None:
    assert _tp_cmp({"iso": "-0500"}, {"iso": "-0440"}) == -1
    assert _tp_cmp({"iso": "-0440"}, {"iso": "1984"}) == -1
    assert _tp_cmp({"iso": "-0500-01-01"}, {"iso": "-0440-12-31"}) == -1
    assert _tp_cmp({"iso": "-0440-03-15"}, {"iso": "-0440-03-15"}) == 0
    assert _tp_cmp({"iso": "-0440-03-16"}, {"iso": "-0440-03-15"}) == 1
    assert _tp_cmp({"iso_date": "-0500"}, {"iso": "-0440"}) == -1
    assert _tp_cmp({"iso": "0000-01-01"}, {"iso": "0001-01-01"}) is None
    assert _tp_cmp({"iso": "-0000"}, {"iso": "0001"}) is None
    assert _in_half_open({"iso": "-0500"}, {"iso": "1984"}, {"iso": "-0440"}) is True
    assert _in_half_open({"iso": "-0500"}, {"iso": "-0440"}, {"iso": "-0440"}) is False
    assert _in_half_open({"iso": "-0500"}, {"iso": "-0440"}, {"iso": "-0600"}) is False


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
                    req_a_r = _event_role(ev, "req_a")
                    req_b_r = _event_role(ev, "req_b")
                    tl_r = _event_role(ev, "target_level")
                    if req_a_r is not None and req_b_r is not None and tl_r is not None:
                        fires = levels.get(ga) == int(req_a_r["value"]) and levels.get(gb) == int(req_b_r["value"])
                        assert fires == ev["commits_world_state"], f"{label}: cond_join commit mismatch"
                        if fires:
                            levels[tgt] = int(tl_r["value"])
                    elif ev["commits_world_state"]:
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
                elif q["kind"]["kind"] == "agent_belief" and ep["domain_id"] == "lexq.world.dag_controlled":
                    obs_id = q["kind"]["holder_entity_id"]
                    obs_owners: dict[int, int] = {}
                    for f in ep["facts"]:
                        bt = f["bitemporal"]
                        vf = bt.get("valid_from")
                        if (
                            f["predicate"] == "owner"
                            and bt.get("revision_kind") == "initial"
                            and vf
                            and "step" in vf
                            and int(vf["step"]) == 0
                        ):
                            obs_owners[f["subject"]] = _fact_arg_value(f, "holder")["value"]
                    for ev in ep["events"]:
                        if not ev["commits_world_state"]:
                            continue
                        vis = ev["visibility"]
                        if vis["kind"] == "global" or (vis["kind"] == "agents" and obs_id in vis["ids"]):
                            if ev["relation"] == "swap":
                                ua = _event_role(ev, "agent_a")["value"]
                                ub = _event_role(ev, "agent_b")["value"]
                                ha = [o for o, h in obs_owners.items() if h == ua]
                                hb = [o for o, h in obs_owners.items() if h == ub]
                                for o in ha:
                                    obs_owners[o] = ub
                                for o in hb:
                                    obs_owners[o] = ua
                    ef = q["expected_facts"][0]
                    exp_h = _fact_arg_value(ef, "holder")["value"]
                    assert obs_owners[ef["subject"]] == exp_h, (
                        f"{label}/q_agent_belief: mismatch sim={obs_owners[ef['subject']]} exp={exp_h}"
                    )
                    if q.get("expected_answer") is not None:
                        ent_nm = next(e["canonical"] for e in ep["entities"] if e["id"] == exp_h)
                        assert q["expected_answer"] == ent_nm


def _indep_primary_outcome(ep: dict[str, Any]) -> str | None:
    if ep["domain_id"] not in ("lexq.world.dag_controlled", "lexq.world.compositional"):
        return ep["queries"][0].get("expected_answer") if ep.get("queries") else None
    ent_name = {e["id"]: e["canonical"] for e in ep["entities"]}
    is_cond = any(f["predicate"] == "gate_level" for f in ep["facts"])
    if is_cond:
        levels: dict[int, int] = {}
        for f in ep["facts"]:
            if f["predicate"] == "gate_level" and f["bitemporal"].get("revision_kind") == "initial":
                lv = _fact_arg_value(f, "level")
                if lv and lv["type"] == "int":
                    levels[f["subject"]] = int(lv["value"])
        for ev in ep["events"]:
            rel = ev["relation"]
            if rel == "cond_transition":
                g = _event_role(ev, "gate")["value"]
                exp = int(_event_role(ev, "expected")["value"])
                nxt = int(_event_role(ev, "next")["value"])
                if levels.get(g) == exp:
                    levels[g] = nxt
            elif rel == "cond_join":
                req_a_r = _event_role(ev, "req_a")
                req_b_r = _event_role(ev, "req_b")
                tl_r = _event_role(ev, "target_level")
                ga = _event_role(ev, "gate_a")["value"]
                gb = _event_role(ev, "gate_b")["value"]
                tgt = _event_role(ev, "target")["value"]
                if req_a_r is not None and req_b_r is not None and tl_r is not None:
                    if levels.get(ga) == int(req_a_r["value"]) and levels.get(gb) == int(req_b_r["value"]):
                        levels[tgt] = int(tl_r["value"])
                elif ev["commits_world_state"]:
                    levels[tgt] = 1
        subj = ep["queries"][0]["expected_facts"][0]["subject"]
        return f"level_{levels[subj]}"
    owners: dict[int, int] = {}
    for f in ep["facts"]:
        bt = f["bitemporal"]
        vf = bt.get("valid_from")
        if bt.get("revision_kind") == "initial" and vf and "step" in vf and int(vf["step"]) == 0:
            if f["predicate"] == "owner":
                owners[f["subject"]] = _fact_arg_value(f, "holder")["value"]
    for ev in ep["events"]:
        if not ev["commits_world_state"]:
            continue
        rel = ev["relation"]
        if rel == "swap":
            ua = _event_role(ev, "agent_a")["value"]
            ub = _event_role(ev, "agent_b")["value"]
            ha = [o for o, h in owners.items() if h == ua]
            hb = [o for o, h in owners.items() if h == ub]
            for o in ha:
                owners[o] = ub
            for o in hb:
                owners[o] = ua
        elif rel == "join_transfer":
            donor = _event_role(ev, "donor")["value"]
            marker_obj = _event_role(ev, "marker_obj")["value"]
            mh = owners[marker_obj]
            hd = [o for o, h in owners.items() if h == donor]
            if hd and mh != donor:
                for o in hd:
                    owners[o] = mh
    subj = ep["queries"][0]["expected_facts"][0]["subject"]
    return ent_name[owners[subj]]


def _bow_counter(text: str) -> collections.Counter[str]:
    return collections.Counter(re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", text.lower()))


def verify_fresh_batch_invariants(
    episodes: list[dict[str, Any]], label: str, *, check_init_fact_spans: bool = True
) -> None:
    by_id = {ep["episode_id"]: ep for ep in episodes}
    bad_common_apos = re.compile(r"\b[a-zçğıöşü]+'[a-zçğıöşü]+")
    bad_gen = re.compile(r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)'nin\b")
    bad_dat = re.compile(r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)'e\b")
    vowels = set("aeıioöuüAEIİOÖUÜ")
    back_vowels = set("aıouAIOU")

    bad_en_inv = re.compile(r"\bwere (?:swapped|traded|exchanged|switched|bartered) the items\b")
    bad_tr_pas_hyp = (
        "takas edebilir",
        "değiş tokuş yapabilir",
        "karşılıklı değiştirebilir",
        "birbirine devredebilir",
        "karşılıklı aktarabilir",
    )
    by_grp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        by_grp[ep["episode_group_id"]].append(ep)
        # 0. Bilingual surface + question_tr completeness on ALL fresh episodes
        langs = {s["lang"] for s in ep["surfaces"]}
        assert "en" in langs and "tr" in langs, f"{label}: missing EN or TR surface on {ep['domain_id']}"
        for q in ep["queries"]:
            assert q.get("question_tr") is not None, f"{label}: missing question_tr on {q['query_id']}"
            if ep["domain_id"] == "lexq.world.dag_controlled":
                assert q.get("expected_answer") is not None, f"{label}: missing expected_answer on {q['query_id']}"
        # 1. Grammar sanity checks
        en_surf = next(s for s in ep["surfaces"] if s["lang"] == "en")
        tr_surf = next(s for s in ep["surfaces"] if s["lang"] == "tr")
        assert not bad_en_inv.search(en_surf["text"]), f"{label}: ungrammatical EN inverted: {en_surf['text']}"
        stags = set(en_surf.get("style_tags", []))
        if stags & {"passive", "inverted"}:
            for bad in bad_tr_pas_hyp:
                assert bad not in tr_surf["text"], f"{label}: active hyp verb {bad!r} in TR passive/inverted"
        if "pro_drop" in stags:
            assert "onunla birbirine" not in tr_surf["text"] and "onunla karşılıklı" not in tr_surf["text"], (
                f"{label}: reciprocal verb in TR pro_drop: {tr_surf['text']}"
            )
        if ep["domain_id"] != "lexq.world.dag_controlled":
            assert "içinde" not in tr_surf["text"] and "içine" not in tr_surf["text"], (
                f"{label}: unnatural Turkish locative in {ep['domain_id']}: {tr_surf['text']}"
            )
        # 2. Zero dangling contrast links
        for link in ep.get("contrasts", []):
            assert link["target_episode_id"] in by_id, (
                f"{label}: dangling ContrastLink {ep['episode_id']} -> {link['target_episode_id']}"
            )
            # RoleSwap visibility.ids must match actual swap participants
            if link.get("kind") == "role_swap" and ep["domain_id"] == "lexq.world.dag_controlled":
                for ev in ep["events"]:
                    if ev["relation"] == "swap" and ev["visibility"]["kind"] == "agents":
                        ua = _event_role(ev, "agent_a")["value"]
                        ub = _event_role(ev, "agent_b")["value"]
                        assert set(ev["visibility"]["ids"]) == {ua, ub}, (
                            f"{label}: RoleSwap visibility mismatch {ev['visibility']['ids']} != {{{ua},{ub}}}"
                        )
        # 2. Exact word-boundary & non-duplicate pronoun spans
        for surf in ep["surfaces"]:
            raw = surf["text"].encode("utf-8")
            seen_pr: set[tuple[int, int]] = set()
            for sp in surf["spans"]:
                if sp["mention_kind"] == "pronoun":
                    bs, be = sp["byte_start"], sp["byte_end"]
                    assert (bs, be) not in seen_pr, f"{label}: duplicate pronoun span {(bs, be)}"
                    seen_pr.add((bs, be))
                    before = raw[:bs].decode("utf-8")[-1:] if bs > 0 else " "
                    after = raw[be:].decode("utf-8")[:1] if be < len(raw) else " "
                    assert not before.isalpha() and not after.isalpha(), (
                        f"{label}: mid-word pronoun span {raw[bs:be].decode('utf-8')!r} in {surf['lang']}"
                    )
            # 2b. Zero missing SpanTarget::Event spans across every surface
            ev_ids = {ev["id"] for ev in ep["events"]}
            sp_eids = {
                sp["target"]["id"] for sp in surf["spans"] if sp["target"].get("kind") == "event"
            }
            assert ev_ids.issubset(sp_eids), (
                f"{label}: missing Event spans on {surf['surface_id']}: {sorted(ev_ids - sp_eids)}"
            )
            # 2c. 100% step=0 SpanTarget::Fact span coverage on dag_controlled worlds
            if check_init_fact_spans and ep["domain_id"] == "lexq.world.dag_controlled":
                init_fids = {
                    f["id"]
                    for f in ep["facts"]
                    if f["bitemporal"].get("revision_kind") == "initial"
                    and f["bitemporal"].get("valid_from") == {"step": 0}
                    and f["predicate"] in ("owner", "gate_level")
                }
                sp_fids = {
                    sp["target"]["id"] for sp in surf["spans"] if sp["target"].get("kind") == "fact"
                }
                assert init_fids.issubset(sp_fids), (
                    f"{label}: missing step=0 Fact spans on {surf['surface_id']}: {sorted(init_fids - sp_fids)}"
                )
            # 3. Turkish morphology sanity
            if surf["lang"] == "tr":
                txt = surf["text"]
                silent_e_front = {
                    "alice", "grace", "beatrice", "maurice", "chase", "claire",
                    "kate", "jane", "jake", "blake", "steve", "dave", "george",
                }
                assert not bad_common_apos.search(txt), f"{label}: bogus TR common-noun apostrophe in {txt!r}"
                for nm in bad_gen.findall(txt):
                    assert nm[-1].lower() in ("e", "i") and nm.lower() not in silent_e_front, (
                        f"{label}: wrong TR genitive {nm}'nin"
                    )
                for nm in bad_dat.findall(txt):
                    if nm.lower() in silent_e_front:
                        continue
                    last_ch = nm[-1].lower()
                    last_v = next((c for c in reversed(nm) if c in vowels), "e")
                    assert last_ch not in vowels and last_v not in back_vowels, (
                        f"{label}: wrong TR dative {nm}'e"
                    )
    # 4. Zero q_mid_state query-count leak inside equifinal groups
    for gid, grp in by_grp.items():
        if any(any(q["query_id"] == "q_mid_state" for q in e["queries"]) for e in grp):
            for e in grp:
                assert any(q["query_id"] == "q_mid_state" for q in e["queries"]), (
                    f"{label}: q_mid_state missing on sibling {e['episode_id']} in group {gid}"
                )


def verify_counterfactual_surfaces(
    episodes: list[dict[str, Any]], label: str, check_semantics: bool = False
) -> int:
    by_id = {ep["episode_id"]: ep for ep in episodes}
    checked = 0
    for ep in episodes:
        for link in ep.get("contrasts", []):
            tid = link.get("target_episode_id")
            if tid not in by_id:
                continue
            other = by_id[tid]
            axes = set(link.get("changed_axes", []))
            if link.get("preserves_meaning", True) and check_semantics:
                if link.get("kind") == "paraphrase":
                    for fld in ("entities", "facts", "events", "observations", "beliefs", "queries", "compound_tags"):
                        assert ep[fld] == other[fld], f"{label}: paraphrase mutated {fld}"
                continue
            if not link.get("preserves_meaning", True):
                ep_surfs = {s["lang"]: s["text"] for s in ep["surfaces"]}
                ot_surfs = {s["lang"]: s["text"] for s in other["surfaces"]}
                common_langs = set(ep_surfs) & set(ot_surfs)
                if common_langs:
                    for lang in common_langs:
                        assert ep_surfs[lang] != ot_surfs[lang], (
                            f"{label}: identical {lang} surface on non-meaning-preserving "
                            f"contrast ({ep['episode_id']} <-> {tid}, kind={link['kind']})"
                        )
                    if check_semantics:
                        o1 = _indep_primary_outcome(ep)
                        o2 = _indep_primary_outcome(other)
                        if "equifinal_same_answer" in axes:
                            assert o1 == o2, f"{label}: equifinal outcomes differed: {o1} vs {o2}"
                            m1 = next(q for q in ep["queries"] if q["query_id"] == "q_mid_state")
                            m2 = next(q for q in other["queries"] if q["query_id"] == "q_mid_state")
                            assert m1["expected_answer"] != m2["expected_answer"], (
                                f"{label}: equifinal q_mid_state did not differ"
                            )
                        else:
                            assert o1 != o2, (
                                f"{label}: non-meaning-preserving contrast {link['kind']} "
                                f"did not change simulated outcome ({o1} == {o2})"
                            )
                        if "bow_invariant" in axes:
                            for lang in common_langs:
                                assert _bow_counter(ep_surfs[lang]) == _bow_counter(ot_surfs[lang]), (
                                    f"{label}: order-permutation {lang} BoW mismatch"
                                )
                    checked += 1
    return checked


def run_shortcut_audit_gate() -> dict[str, Any]:
    eps, rep = lexq.generate_curriculum_episodes(
        {
            "seed": 9001,
            "count": 1200,
            "target_depth_min": 2,
            "target_depth_max": 8,
            "distractor_count": 2,
            "mix": {"targeted_ratio": 0.0, "exploration_ratio": 1.0, "replay_ratio": 0.0},
            "variance": {
                "syntactic_styles": [
                    "canonical",
                    "passive",
                    "inverted",
                    "object_fronted",
                    "pronoun_coref",
                    "pro_drop",
                ],
                "lexical_verb_diversity": True,
                "pronoun_coref_rate": 0.2,
                "emit_paraphrase_sibling": True,
                "epistemic_rate": 0.5,
                "allow_asymmetric_visibility": True,
                "allow_reported_evidentiality": True,
                "counterfactual_rate": 1.0,
                "counterfactual_kinds": ["polarity_flip", "modality_flip", "role_swap"],
                "emit_order_permutation_sibling": True,
                "emit_equifinal_sibling": True,
            },
        }
    )
    assert rep["audit_failed"] == 0
    for i, ep in enumerate(eps):
        verify_episode_independently(ep, f"shortcut_audit[{i}]")
    verify_fresh_batch_invariants(eps, "shortcut_audit")
    verify_counterfactual_surfaces(eps, "shortcut_audit", check_semantics=True)

    # Zero magic "99" in ConditionalGate
    for ep in eps:
        if "conditional_gate" in ep["compound_tags"]:
            for s in ep["surfaces"]:
                assert "level 99" not in s["text"] and "seviye 99" not in s["text"]

    # Strict group-split 80/20
    gids = sorted({ep["episode_group_id"] for ep in eps})
    rng = random.Random(42)
    rng.shuffle(gids)
    tr_g = set(gids[: int(0.8 * len(gids))])
    te_g = set(gids[int(0.8 * len(gids)) :])

    def train_logreg(X_tr, y_tr, epochs=15, lr=0.4, l2=1e-4):
        w: dict[str, float] = collections.defaultdict(float)
        b = 0.0
        idxs = list(range(len(X_tr)))
        r = random.Random(123)
        for ep_i in range(epochs):
            r.shuffle(idxs)
            slr = lr / (1.0 + 0.15 * ep_i)
            for i in idxs:
                feats = X_tr[i]
                z = max(-30.0, min(30.0, b + sum(w[k] * v for k, v in feats.items())))
                err = (1.0 / (1.0 + math.exp(-z))) - y_tr[i]
                b -= slr * err
                for k, v in feats.items():
                    w[k] -= slr * (err * v + l2 * w[k])
        return w, b

    def eval_logreg(w, b, X_te, y_te) -> float:
        ok = sum(
            1 for x, y in zip(X_te, y_te) if (1 if (b + sum(w[k] * v for k, v in x.items())) >= 0 else 0) == y
        )
        return ok / max(1, len(y_te))

    def bow_feats(text: str) -> dict[str, float]:
        toks = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", text.lower())
        f: dict[str, float] = {}
        for t in toks:
            f["w:" + t] = f.get("w:" + t, 0.0) + 1.0
        for i in range(len(toks) - 1):
            bg = "b:" + toks[i] + "_" + toks[i + 1]
            f[bg] = f.get(bg, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in f.values())) or 1.0
        return {k: v / norm for k, v in f.items()}

    def len_pos_feats(text: str) -> dict[str, float]:
        sents = [x.strip() for x in re.split(r"[.!?]+", text) if x.strip()]
        words = text.split()
        nums = re.findall(r"\d+", text)
        max_num = max((int(x) for x in nums), default=0)
        return {
            "char_len": len(text) / 1000.0,
            "word_len": len(words) / 200.0,
            "sent_cnt": len(sents) / 20.0,
            "avg_sent_len": (len(words) / max(1, len(sents))) / 30.0,
            "max_num": max_num / 100.0,
            "last_sent_len": (len(sents[-1]) if sents else 0) / 200.0,
        }

    # A. ConditionalGate shortcut checks (dedicated n=600 batch to avoid n_te=40 sampling noise)
    cg_eps, cg_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 9001,
            "count": 600,
            "topologies": ["conditional_gate"],
            "target_depth_min": 2,
            "target_depth_max": 8,
            "distractor_count": 2,
            "mix": {"targeted_ratio": 0.0, "exploration_ratio": 1.0, "replay_ratio": 0.0},
            "variance": {
                "syntactic_styles": [
                    "canonical",
                    "passive",
                    "inverted",
                    "object_fronted",
                    "pronoun_coref",
                    "pro_drop",
                ],
                "lexical_verb_diversity": True,
                "pronoun_coref_rate": 0.0,
                "emit_paraphrase_sibling": True,
                "epistemic_rate": 0.0,
                "counterfactual_rate": 1.0,
                "emit_order_permutation_sibling": True,
            },
        }
    )
    assert cg_rep["audit_failed"] == 0
    for i, ep in enumerate(cg_eps):
        verify_episode_independently(ep, f"cg_shortcut[{i}]")
    verify_fresh_batch_invariants(cg_eps, "cg_shortcut")
    verify_counterfactual_surfaces(cg_eps, "cg_shortcut", check_semantics=True)
    cg_gids = sorted({ep["episode_group_id"] for ep in cg_eps})
    cg_rng = random.Random(42)
    cg_rng.shuffle(cg_gids)
    cg_tr_g = set(cg_gids[: int(0.8 * len(cg_gids))])
    cg_te_g = set(cg_gids[int(0.8 * len(cg_gids)) :])
    cg_tr = [e for e in cg_eps if e["episode_group_id"] in cg_tr_g]
    cg_te = [e for e in cg_eps if e["episode_group_id"] in cg_te_g]
    y_tr = [0 if e["queries"][0]["expected_answer"] == "level_0" else 1 for e in cg_tr]
    y_te = [0 if e["queries"][0]["expected_answer"] == "level_0" else 1 for e in cg_te]
    cg_maj = max(sum(y_te), len(y_te) - sum(y_te)) / max(1, len(y_te))
    en_of = lambda e: next(s["text"] for s in e["surfaces"] if s["lang"] == "en")
    tr_of = lambda e: next(s["text"] for s in e["surfaces"] if s["lang"] == "tr")

    def c4_feats(text: str) -> dict[str, float]:
        s = " " + text.lower() + " "
        f: dict[str, float] = {}
        for i in range(len(s) - 3):
            g = s[i : i + 4]
            f[g] = f.get(g, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in f.values())) or 1.0
        return {k: v / norm for k, v in f.items()}

    w_lp, b_lp = train_logreg([len_pos_feats(en_of(e)) for e in cg_tr], y_tr)
    cg_len_acc = eval_logreg(w_lp, b_lp, [len_pos_feats(en_of(e)) for e in cg_te], y_te)
    w_bw, b_bw = train_logreg([bow_feats(en_of(e)) for e in cg_tr], y_tr)
    cg_bow_acc = eval_logreg(w_bw, b_bw, [bow_feats(en_of(e)) for e in cg_te], y_te)
    w_bwt, b_bwt = train_logreg([bow_feats(tr_of(e)) for e in cg_tr], y_tr)
    cg_tr_bow_acc = eval_logreg(w_bwt, b_bwt, [bow_feats(tr_of(e)) for e in cg_te], y_te)
    w_c4t, b_c4t = train_logreg([c4_feats(tr_of(e)) for e in cg_tr], y_tr)
    cg_tr_c4_acc = eval_logreg(w_c4t, b_c4t, [c4_feats(tr_of(e)) for e in cg_te], y_te)

    # A2. ConditionalGate roots-only (cf=0) must include BOTH level_0 and fired level_*
    cg_roots, _ = lexq.generate_curriculum_episodes(
        {
            "seed": 11,
            "count": 80,
            "topologies": ["conditional_gate"],
            "target_depth_min": 2,
            "target_depth_max": 6,
            "distractor_count": 2,
            "variance": {"counterfactual_rate": 0.0},
        }
    )
    cg_root_vals = {e["queries"][0]["expected_answer"] for e in cg_roots}
    assert "level_0" in cg_root_vals and len(cg_root_vals) >= 2, (
        f"cf=0 ConditionalGate collapsed to {cg_root_vals}"
    )

    # B2. Swap/Join anti_recency_tail_swaps at d=0 must hit equilibrium (no positive AND no inverse shortcut)
    ar_eps, _ = lexq.generate_curriculum_episodes(
        {
            "seed": 9003,
            "count": 400,
            "topologies": ["linear_chain", "cycle_return", "nested_epistemic"],
            "target_depth_min": 2,
            "target_depth_max": 6,
            "distractor_count": 0,
            "mix": {"targeted_ratio": 0.0, "exploration_ratio": 1.0, "replay_ratio": 0.0},
            "variance": {"counterfactual_rate": 0.0, "anti_recency_tail_swaps": True},
        }
    )
    en_of_ar = lambda e: next(s["text"] for s in e["surfaces"] if s["lang"] == "en")
    ar_hits = 0
    ar_tot = 0
    ar_pick_ok = 0
    ar_elim_ok = 0
    ar_elim_tot = 0
    ar_rows: list[tuple[dict[str, Any], set[str]]] = []
    for ep in ar_eps:
        sws = [ev for ev in ep["events"] if ev["relation"] == "swap" and ev["commits_world_state"]]
        if not sws:
            continue
        ua = _event_role(sws[-1], "agent_a")["value"]
        ub = _event_role(sws[-1], "agent_b")["value"]
        last_nms = {en["canonical"] for en in ep["entities"] if en["id"] in (ua, ub)}
        ans = ep["queries"][0]["expected_answer"]
        if ans in last_nms:
            ar_hits += 1
        ar_tot += 1
        # Uniform random pick among last-swap actors (expected value = P(ans in last) / 2)
        last_list = sorted(last_nms)
        if last_list[int(ep["episode_id"]) % len(last_list)] == ans:
            ar_pick_ok += 1
        # Inverse-recency classifier: eliminate last-swap actors, pick among remaining person entities
        rem = sorted(
            en["canonical"]
            for en in ep["entities"]
            if en["kind"] == "person" and en["canonical"] not in last_nms
        )
        if rem:
            if rem[int(ep["episode_id"]) % len(rem)] == ans:
                ar_elim_ok += 1
            ar_elim_tot += 1
        ar_rows.append((ep, last_nms))
    ar_last_swap_rate = ar_hits / max(1, ar_tot)
    ar_pick_last_acc = ar_pick_ok / max(1, ar_tot)
    ar_elim_last_acc = ar_elim_ok / max(1, ar_elim_tot)

    def ar_cand_feats(ep, p, last_nms):
        text = en_of_ar(ep)
        name = p["canonical"]
        all_names = [x["canonical"] for x in ep["entities"] if x["kind"] == "person"]
        step_sents = [s.strip() for s in text.split(". ") if s.strip() and not s.strip().startswith("Initially")]
        occ = [m.start() for m in re.finditer(r"\b" + re.escape(name) + r"\b", text)]
        slot_last = 0
        for st in step_sents:
            found = sorted((m.start(), nm) for nm in all_names for m in [re.search(r"\b" + re.escape(nm) + r"\b", st)] if m)
            nms = [nm for _, nm in found]
            if name in nms:
                slot_last = nms.index(name) + 1
        in_last = 1.0 if name in last_nms else 0.0
        return {
            "in_last": in_last,
            "not_in_last": 1.0 - in_last,
            "last_pos": (occ[-1] / max(1, len(text))) if occ else -1.0,
            "cnt": len(occ) / 10.0,
            "slot2": 1.0 if slot_last == 2 else 0.0,
        }

    ar_split = int(0.8 * len(ar_rows))
    X_art, y_art = [], []
    for ep, lnms in ar_rows[:ar_split]:
        ans = ep["queries"][0]["expected_answer"]
        for p in ep["entities"]:
            if p["kind"] == "person":
                X_art.append(ar_cand_feats(ep, p, lnms))
                y_art.append(1 if p["canonical"] == ans else 0)
    w_ar, b_ar = train_logreg(X_art, y_art, epochs=15, lr=0.35)
    ar_lin_ok = 0
    for ep, lnms in ar_rows[ar_split:]:
        ps = [p for p in ep["entities"] if p["kind"] == "person"]
        pred = max(ps, key=lambda p: b_ar + sum(w_ar[k] * v for k, v in ar_cand_feats(ep, p, lnms).items()))["canonical"]
        if pred == ep["queries"][0]["expected_answer"]:
            ar_lin_ok += 1
    ar_linear_ranker_acc = ar_lin_ok / max(1, len(ar_rows) - ar_split)

    assert 0.35 <= ar_last_swap_rate <= 0.65, (
        f"anti_recency last-swap rate out of equilibrium [0.35, 0.65]: {ar_last_swap_rate}"
    )
    assert ar_pick_last_acc <= 0.35, f"anti_recency pick_last_acc too high: {ar_pick_last_acc}"
    assert ar_elim_last_acc <= 0.38, f"anti_recency elim_last_acc too high: {ar_elim_last_acc}"
    assert ar_linear_ranker_acc <= 0.50, (
        f"anti_recency linear_ranker_acc too high: {ar_linear_ranker_acc} (w={dict(w_ar)})"
    )

    # B3. Position/slot linear candidate ranker (d=2) across all 5 swap topologies
    def cand_feats(ep, p):
        text = en_of(ep)
        name = p["canonical"]
        all_names = [x["canonical"] for x in ep["entities"] if x["kind"] == "person"]
        step_sents = [s.strip() for s in text.split(". ") if s.strip() and not s.strip().startswith("Initially")]
        occ = [m.start() for m in re.finditer(r"\b" + re.escape(name) + r"\b", text)]
        last_step = -1; slot_last = 0; c1 = 0; c2 = 0
        for si, st in enumerate(step_sents):
            found = sorted((m.start(), nm) for nm in all_names for m in [re.search(r"\b" + re.escape(nm) + r"\b", st)] if m)
            nms = [nm for _, nm in found]
            if name in nms:
                rk = nms.index(name) + 1
                last_step = si; slot_last = rk
                if rk == 1: c1 += 1
                elif rk == 2: c2 += 1
        return {
            "last_pos": (occ[-1] / max(1, len(text))) if occ else -1.0,
            "cnt": len(occ) / 10.0,
            "last_step": (last_step + 1) / max(1, len(step_sents)),
            "slot2_last": 1.0 if slot_last == 2 else 0.0,
            "c2_c1": (c2 - c1) / 10.0,
        }

    pos_slot_accs: dict[str, float] = {}
    for topo in ("linear_chain", "cycle_return", "nested_epistemic", "fork_join", "branching_tree"):
        t_tr = [e for e in eps if e["episode_group_id"] in tr_g and topo in e["compound_tags"]]
        t_te = [e for e in eps if e["episode_group_id"] in te_g and topo in e["compound_tags"]]
        X_pt, y_pt = [], []
        for e in t_tr:
            ans = e["queries"][0]["expected_answer"]
            for p in e["entities"]:
                if p["kind"] == "person":
                    X_pt.append(cand_feats(e, p))
                    y_pt.append(1 if p["canonical"] == ans else 0)
        w_p, b_p = train_logreg(X_pt, y_pt, epochs=12, lr=0.3)
        ok_p = 0
        for e in t_te:
            ps = [p for p in e["entities"] if p["kind"] == "person"]
            pred = max(ps, key=lambda p: b_p + sum(w_p[k] * v for k, v in cand_feats(e, p).items()))["canonical"]
            if pred == e["queries"][0]["expected_answer"]:
                ok_p += 1
        pos_slot_accs[topo] = round(ok_p / max(1, len(t_te)), 4)
        assert pos_slot_accs[topo] <= 0.45, f"pos/slot shortcut too high on {topo}: {pos_slot_accs[topo]}"

    # D. Full 6-topology equifinal coverage check
    eq_topos = set()
    for e in eps:
        if any("equifinal_same_answer" in c.get("changed_axes", []) for c in e["contrasts"]):
            for t in ("linear_chain", "cycle_return", "nested_epistemic", "fork_join", "branching_tree", "conditional_gate"):
                if t in e["compound_tags"]:
                    eq_topos.add(t)
    assert len(eq_topos) == 6, f"expected equifinal on all 6 topologies, got {sorted(eq_topos)}"

    # B. Order-blind Swap/Join degree shortcut check (distractor=0)
    nd_eps, _ = lexq.generate_curriculum_episodes(
        {
            "seed": 9002,
            "count": 400,
            "target_depth_min": 2,
            "target_depth_max": 8,
            "distractor_count": 0,
            "mix": {"targeted_ratio": 0.0, "exploration_ratio": 1.0, "replay_ratio": 0.0},
            "variance": {"syntactic_styles": ["canonical"], "counterfactual_rate": 0.0},
        }
    )
    deg_ok = 0
    deg_tot = 0
    for ep in nd_eps:
        if "conditional_gate" in ep["compound_tags"]:
            continue
        deg: collections.Counter[int] = collections.Counter()
        donors: set[int] = set()
        for ev in ep["events"]:
            if ev["relation"] == "swap" and ev["commits_world_state"]:
                deg[_event_role(ev, "agent_a")["value"]] -= 1
                deg[_event_role(ev, "agent_b")["value"]] += 1
            elif ev["relation"] == "join_transfer":
                donors.add(_event_role(ev, "donor")["value"])
        cands = [e for e in ep["entities"] if e["kind"] == "person" and e["id"] not in donors]
        pred = max(cands, key=lambda e: deg[e["id"]])["canonical"]
        if pred == ep["queries"][0]["expected_answer"]:
            deg_ok += 1
        deg_tot += 1
    deg_acc = deg_ok / max(1, deg_tot)

    # C. Order-permutation exact BoW check
    by_id = {e["episode_id"]: e for e in eps}
    ord_pairs = []
    for e in eps:
        for c in e["contrasts"]:
            if "bow_invariant" in c.get("changed_axes", []) and c["target_episode_id"] in by_id:
                if int(e["episode_id"]) < int(c["target_episode_id"]):
                    ord_pairs.append((e, by_id[c["target_episode_id"]]))
    assert len(ord_pairs) > 0, "expected order-permutation pairs in shortcut audit"
    ord_bow_identical = sum(
        1 for a, b in ord_pairs if _bow_counter(en_of(a)) == _bow_counter(en_of(b))
    )
    ord_bow_acc = 0.5  # identical BoW mathematically forces random-chance 0.50!
    assert ord_bow_identical == len(ord_pairs)

    return {
        "cg_majority": round(cg_maj, 4),
        "cg_len_pos_acc": round(cg_len_acc, 4),
        "cg_bow_acc": round(cg_bow_acc, 4),
        "cg_tr_bow_acc": round(cg_tr_bow_acc, 4),
        "cg_tr_c4_acc": round(cg_tr_c4_acc, 4),
        "cg_roots_only_values": sorted(cg_root_vals),
        "swap_order_blind_degree_acc": round(deg_acc, 4),
        "anti_recency_d0_last_swap_rate": round(ar_last_swap_rate, 4),
        "anti_recency_d0_pick_last_acc": round(ar_pick_last_acc, 4),
        "anti_recency_d0_elim_last_acc": round(ar_elim_last_acc, 4),
        "anti_recency_d0_linear_ranker_acc": round(ar_linear_ranker_acc, 4),
        "anti_recency_d0_w_in_last": round(w_ar["in_last"], 4),
        "pos_slot_ranker_d2": pos_slot_accs,
        "equifinal_topologies_covered": sorted(eq_topos),
        "order_perm_pairs": len(ord_pairs),
        "order_perm_bow_identical": ord_bow_identical,
        "order_perm_bow_acc": ord_bow_acc,
        "stage2d_audit_styles": rep["by_syntactic_style"],
        "order_permutation_siblings": rep["order_permutation_siblings"],
        "equifinal_siblings": rep["equifinal_siblings"],
    }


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
    _self_check_iso_tp_cmp()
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

    # 1b. Clean versioned Stage 2D fixture pack (ALL-episode sibling sig overlap == 0)
    s2d_fx = ROOT / "fixtures" / "world_episode_stage2d_v1"
    assert s2d_fx.is_dir(), f"missing Stage 2D fixture pack: {s2d_fx}"
    checked_total += verify_pair(s2d_fx / "all_families.jsonl", s2d_fx / "all_families.lxep")
    checked_total += verify_pair(
        s2d_fx / "stage2d_curriculum.jsonl", s2d_fx / "stage2d_curriculum.lxep"
    )
    checked_total += verify_pair(
        s2d_fx / "compound_ood" / "train.jsonl", s2d_fx / "compound_ood" / "train.lxep"
    )
    checked_total += verify_pair(
        s2d_fx / "compound_ood" / "eval_ood.jsonl", s2d_fx / "compound_ood" / "eval_ood.lxep"
    )
    s2d_curr_rows = [
        json.loads(ln)
        for ln in (s2d_fx / "stage2d_curriculum.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    verify_fresh_batch_invariants(
        s2d_curr_rows, "stage2d_fixture_curriculum", check_init_fact_spans=False
    )
    verify_counterfactual_surfaces(s2d_curr_rows, "stage2d_fixture_curriculum", check_semantics=True)

    for mv_name in (
        "surfaces_only.jsonl",
        "surfaces_and_spans.jsonl",
        "surfaces_and_outcomes.jsonl",
        "hide_events.jsonl",
    ):
        p = s2d_fx / "masked_views" / mv_name
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 12
        for r in rows:
            assert r["schema_version"] == 1 and r["surfaces"]

    def load_all_ep_meta(lp: Path) -> tuple[set[str], set[tuple[str, ...]], set[str]]:
        groups: set[str] = set()
        sigs: set[tuple[str, ...]] = set()
        tags: set[str] = set()
        with lexq.open_episode_shard(lp) as sh:
            for i in range(len(sh)):
                ep = sh[i]
                groups.add(ep["episode_group_id"])
                ts = tuple(sorted(set(ep["compound_tags"])))
                sigs.add(ts)
                tags.update(ts)
        return groups, sigs, tags

    s2_tr_g, s2_tr_s, s2_tr_t = load_all_ep_meta(s2d_fx / "compound_ood" / "train.lxep")
    s2_ev_g, s2_ev_s, s2_ev_t = load_all_ep_meta(s2d_fx / "compound_ood" / "eval_ood.lxep")
    assert s2_tr_g.isdisjoint(s2_ev_g), "group overlap in stage2d compound_ood"
    assert s2_tr_s.isdisjoint(s2_ev_s), (
        f"ALL-episode sibling sig overlap in stage2d compound_ood: {s2_tr_s & s2_ev_s}"
    )
    assert s2_ev_t.issubset(s2_tr_t), f"unseen atomic tags in stage2d: {s2_ev_t - s2_tr_t}"

    # 1c. Clean versioned Stage 2D v2 fixture pack (0 missing Event spans, step=0 Fact spans, multiword, opening/query diversity)
    s2v2_fx = ROOT / "fixtures" / "world_episode_stage2d_v2"
    assert s2v2_fx.is_dir(), f"missing Stage 2D v2 fixture pack: {s2v2_fx}"
    v2_manifest = json.loads((s2v2_fx / "manifest.json").read_text(encoding="utf-8"))
    assert v2_manifest["pack_version"] == "stage2d_v2"
    assert v2_manifest["all_episode_compound_overlap"] == 0
    assert "curriculum_spec" in v2_manifest and "variance" in v2_manifest["curriculum_spec"]
    for rel_stem in ("all_families", "stage2d_curriculum", "compound_ood/train", "compound_ood/eval_ood"):
        checked_total += verify_pair(s2v2_fx / f"{rel_stem}.jsonl", s2v2_fx / f"{rel_stem}.lxep")
        rows_v2 = [
            json.loads(ln)
            for ln in (s2v2_fx / f"{rel_stem}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        verify_fresh_batch_invariants(rows_v2, f"stage2d_v2_{rel_stem}")
        if rel_stem == "stage2d_curriculum":
            verify_counterfactual_surfaces(rows_v2, "stage2d_v2_curriculum", check_semantics=True)
            assert any(
                ent["kind"] == "person" and ent["canonical"].startswith("Dr. ")
                for e in rows_v2
                for ent in e["entities"]
            ), "expected Dr. titled actor in stage2d_v2"
            assert any(
                ent["kind"] in ("object", "gate") and len(ent["canonical"].split()) == 3
                for e in rows_v2
                for ent in e["entities"]
            ), "expected 3-word object in stage2d_v2"
            assert any(
                ent["kind"] in ("object", "gate") and len(ent["canonical"].split()) == 1
                for e in rows_v2
                for ent in e["entities"]
            ), "expected 1-word object in stage2d_v2"
            q_starts = {
                " ".join(q["question_en"].split()[:3])
                for e in rows_v2
                for q in e["queries"]
                if q["query_id"] == "q_primary"
            }
            assert len(q_starts) >= 4, f"low q_primary diversity in stage2d_v2: {q_starts}"
            # 100% full-text sentence coverage by Event + Fact spans (0 uncovered note sentences!)
            # AND canonical/inflected SpanTarget::Entity spans present
            entity_non_pronoun = 0
            vis_pats = set()
            evid_pats = set()
            bt_pats = set()
            er_pats = set()
            for e in rows_v2:
                for s in e["surfaces"]:
                    raw_len = len(s["text"].encode("utf-8"))
                    covered = sorted(
                        (sp["byte_start"], sp["byte_end"])
                        for sp in s["spans"]
                        if sp["target"]["kind"] in ("event", "fact")
                    )
                    # Merge overlapping Fact spans (e.g. CompositionalWorld owner+loc)
                    merged: list[list[int]] = []
                    for bs, be in covered:
                        if merged and bs <= merged[-1][1]:
                            merged[-1][1] = max(merged[-1][1], be)
                        else:
                            merged.append([bs, be])
                    cov_bytes = sum(be - bs for bs, be in merged)
                    assert raw_len - cov_bytes <= max(0, len(merged) - 1), (
                        f"stage2d_v2 uncovered sentence bytes on ep {e['episode_id']} {s['surface_id']}: "
                        f"raw={raw_len} cov={cov_bytes} segs={len(merged)}"
                    )
                    for sp in s["spans"]:
                        if sp["target"]["kind"] == "entity" and sp["mention_kind"] in ("canonical", "inflected"):
                            entity_non_pronoun += 1
                    if s["lang"] == "en":
                        txt = s["text"]
                        for pat in ("privately seen only by", "observed exclusively by", "in private view of", "witnessed only by"):
                            if pat in txt:
                                vis_pats.add(pat)
                        for pat in ("According to a report,", "As a log states,", "Reportedly,", "Per an external memo,"):
                            if pat in txt:
                                evid_pats.add(pat)
                        for pat in ("was corrected from", "calibration log revised", "recorded figure for", "staff amended"):
                            if pat in txt:
                                bt_pats.add(pat)
                        for pat in ("external report", "outside dispatch", "third-party log", "filed bulletin", "outside sources disagreed", "conflicting claims", "independent memos"):
                            if pat in txt.lower():
                                er_pats.add(pat)
                # TR q_agent_belief genitive check
                for q in e["queries"]:
                    if q["query_id"] == "q_agent_belief":
                        qt = q.get("question_tr") or ""
                        for phrase in (" görüşüne göre", " tahminine göre"):
                            if phrase in qt:
                                prev_tok = qt.split(phrase)[0].split()[-1]
                                assert "'" in prev_tok, f"missing TR genitive in q_agent_belief: {qt}"
            assert entity_non_pronoun > 0, "expected canonical/inflected Entity spans in stage2d_v2"
            assert len(vis_pats) >= 2, f"expected >=2 visibility templates, got {vis_pats}"
            assert len(evid_pats) >= 2, f"expected >=2 evidential templates, got {evid_pats}"
            assert len(bt_pats) >= 2, f"expected >=2 bitemporal templates, got {bt_pats}"
            assert len(er_pats) >= 2, f"expected >=2 external-report templates, got {er_pats}"
        elif rel_stem in ("all_families", "compound_ood/train", "compound_ood/eval_ood"):
            # Verify step=0 Fact spans exist on observer & compositional worlds in stage2d_v2
            for e in rows_v2:
                if e["domain_id"] in ("lexq.world.compositional", "lexq.epistemic.observer"):
                    init_fids = {
                        f["id"] for f in e["facts"]
                        if f["bitemporal"].get("revision_kind") == "initial"
                        and f["bitemporal"].get("valid_from") == {"step": 0}
                        and f["predicate"] != "reading_val"
                    }
                    for s in e["surfaces"]:
                        sf = {sp["target"]["id"] for sp in s["spans"] if sp["target"]["kind"] == "fact"}
                        assert init_fids.issubset(sf), (
                            f"stage2d_v2 {rel_stem} missing step=0 Fact spans on {e['domain_id']}: {init_fids - sf}"
                        )

    for mv_name in (
        "surfaces_only.jsonl",
        "surfaces_and_spans.jsonl",
        "surfaces_and_outcomes.jsonl",
        "hide_events.jsonl",
    ):
        p = s2v2_fx / "masked_views" / mv_name
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 12
        for r in rows:
            assert r["schema_version"] == 1 and r["surfaces"]

    v2_tr_g, v2_tr_s, v2_tr_t = load_all_ep_meta(s2v2_fx / "compound_ood" / "train.lxep")
    v2_ev_g, v2_ev_s, v2_ev_t = load_all_ep_meta(s2v2_fx / "compound_ood" / "eval_ood.lxep")
    assert v2_tr_g.isdisjoint(v2_ev_g), "group overlap in stage2d_v2 compound_ood"
    assert v2_tr_s.isdisjoint(v2_ev_s), (
        f"ALL-episode sibling sig overlap in stage2d_v2 compound_ood: {v2_tr_s & v2_ev_s}"
    )
    assert v2_ev_t.issubset(v2_tr_t), f"unseen atomic tags in stage2d_v2: {v2_ev_t - v2_tr_t}"

    # Verify explicit 0.0 non-event distractor rates suppress all notes & prefixes
    z_eps, z_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 777,
            "count": 60,
            "target_depth_min": 2,
            "target_depth_max": 5,
            "mix": {"targeted_ratio": 0.0, "exploration_ratio": 1.0, "replay_ratio": 0.0},
            "variance": {
                "epistemic_rate": 0.8,
                "allow_reported_evidentiality": True,
                "bitemporal_note_rate": 0.0,
                "external_report_rate": 0.0,
                "evidential_prefix_rate": 0.0,
            },
        }
    )
    assert z_rep["audit_failed"] == 0
    for ep in z_eps:
        en_t = next(s["text"] for s in ep["surfaces"] if s["lang"] == "en")
        tr_t = next(s["text"] for s in ep["surfaces"] if s["lang"] == "tr")
        assert "was corrected from" not in en_t and "değerine düzeltildi" not in tr_t
        assert "external report" not in en_t.lower() and "dış rapor" not in tr_t.lower()
        assert "According to a report" not in en_t and "Bir rapora göre" not in tr_t
        assert "As a log states" not in en_t and "Reportedly," not in en_t and "Per an external memo" not in en_t
        assert "calibration log revised" not in en_t and "recorded figure for" not in en_t and "staff amended" not in en_t
        assert "outside dispatch" not in en_t.lower() and "third-party log" not in en_t.lower() and "filed bulletin" not in en_t.lower()
        assert "outside sources disagreed" not in en_t.lower() and "conflicting claims" not in en_t.lower() and "independent memos" not in en_t.lower()

    # Verify masked_view(SURFACES_AND_SPANS) preserves spans AND passes audit_episode
    mv_span_eps, _ = lexq.generate_curriculum_episodes(
        {"seed": 2028, "count": 8, "view_mask": "surfaces_and_spans"}
    )
    for mep in mv_span_eps:
        aud = lexq.audit_episode(mep)
        assert aud["ok"] is True, f"masked SURFACES_AND_SPANS failed audit: {aud}"
        assert any(sp["target"]["kind"] == "event" for sp in mep["surfaces"][0]["spans"])
        assert any(sp["target"]["kind"] == "fact" for sp in mep["surfaces"][0]["spans"])
        assert any(sp["target"]["kind"] == "entity" for sp in mep["surfaces"][0]["spans"])

    # Verify orthogonal entity_name_overlap_rate (0.0 -> 0 collisions, 0.5 -> >0 collisions)
    def _obj_overlap(a: str, b: str) -> bool:
        al, bl = a.lower(), b.lower()
        if al == bl or al in bl or bl in al:
            return True
        ah, bh = al.split()[-1], bl.split()[-1]
        return bool(ah) and ah == bh

    no_ovl_eps, _ = lexq.generate_curriculum_episodes(
        {"seed": 5150, "count": 60, "target_depth_min": 2, "target_depth_max": 4,
         "variance": {"multiword_entity_rate": 0.6, "entity_name_overlap_rate": 0.0, "counterfactual_rate": 0.0}}
    )
    for ep in no_ovl_eps:
        objs = [e["canonical"] for e in ep["entities"] if e["kind"] in ("object", "gate")]
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                assert not _obj_overlap(objs[i], objs[j]), f"unexpected overlap {objs[i]!r} vs {objs[j]!r}"

    ovl_eps, _ = lexq.generate_curriculum_episodes(
        {"seed": 5150, "count": 60, "target_depth_min": 2, "target_depth_max": 4,
         "variance": {"multiword_entity_rate": 0.6, "entity_name_overlap_rate": 0.5, "counterfactual_rate": 0.0}}
    )
    ovl_cnt = sum(
        1 for ep in ovl_eps
        for objs in [[e["canonical"] for e in ep["entities"] if e["kind"] in ("object", "gate")]]
        for i in range(len(objs)) for j in range(i + 1, len(objs))
        if _obj_overlap(objs[i], objs[j])
    )
    assert ovl_cnt > 0, "expected controlled overlaps when entity_name_overlap_rate=0.5"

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
        fresh_200 = [
            json.loads(ln)
            for ln in (d1 / "episodes_shard_0000.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        verify_fresh_batch_invariants(fresh_200, "thread_invariance_200")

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
    verify_fresh_batch_invariants(curr_eps, "curriculum")
    cf_pairs_checked = verify_counterfactual_surfaces(curr_eps, "curriculum", check_semantics=True)

    # 4. Stage 2D orthogonal variance batch (all 6 styles, verbs, epistemic, counterfactuals, minimal pairs)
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
                    "pro_drop",
                ],
                "lexical_verb_diversity": True,
                "epistemic_rate": 0.6,
                "allow_asymmetric_visibility": True,
                "allow_reported_evidentiality": True,
                "counterfactual_rate": 1.0,
                "counterfactual_kinds": ["polarity_flip", "modality_flip", "role_swap"],
                "emit_paraphrase_sibling": True,
                "emit_order_permutation_sibling": True,
                "emit_equifinal_sibling": True,
            },
        }
    )
    assert len(s2d_eps) == 150 and s2d_rep["audit_failed"] == 0
    assert s2d_rep["counterfactual_siblings"] > 0
    assert s2d_rep["private_visibility_events"] > 0
    for i, ep in enumerate(s2d_eps):
        verify_episode_independently(ep, f"stage2d[{i}]")
        checked_total += 1
    verify_fresh_batch_invariants(s2d_eps, "stage2d")
    cf_pairs_checked += verify_counterfactual_surfaces(s2d_eps, "stage2d", check_semantics=True)

    # 5. Truncation safety check (count=10 with multi-sibling groups)
    t10_eps, t10_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 100,
            "count": 10,
            "target_depth_min": 3,
            "target_depth_max": 3,
            "variance": {
                "counterfactual_rate": 1.0,
                "emit_paraphrase_sibling": True,
                "emit_order_permutation_sibling": True,
                "emit_equifinal_sibling": True,
            },
        }
    )
    assert len(t10_eps) == 10 and t10_rep["audit_failed"] == 0
    verify_fresh_batch_invariants(t10_eps, "trunc10")

    # 6. Permanent AFLite-style Shortcut Audit Gate
    shortcut_report = run_shortcut_audit_gate()
    assert shortcut_report["swap_order_blind_degree_acc"] <= 0.35, (
        f"Swap order-blind degree shortcut too high: {shortcut_report}"
    )
    assert shortcut_report["cg_len_pos_acc"] <= shortcut_report["cg_majority"] + 0.08, (
        f"ConditionalGate length/pos shortcut too high: {shortcut_report}"
    )
    assert shortcut_report["cg_bow_acc"] <= shortcut_report["cg_majority"] + 0.12, (
        f"ConditionalGate BoW shortcut too high: {shortcut_report}"
    )
    assert shortcut_report["cg_tr_bow_acc"] <= shortcut_report["cg_majority"] + 0.12, (
        f"ConditionalGate TR BoW shortcut too high: {shortcut_report}"
    )
    assert shortcut_report["cg_tr_c4_acc"] <= shortcut_report["cg_majority"] + 0.12, (
        f"ConditionalGate TR Char4 shortcut too high: {shortcut_report}"
    )
    assert shortcut_report["order_perm_bow_acc"] <= 0.55, (
        f"Order-permutation BoW shortcut too high: {shortcut_report}"
    )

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
    stage2d_files = fixture_files + ["stage2d_curriculum.jsonl", "stage2d_curriculum.lxep"]
    s2d_hashes = {rel: sha256_file(s2d_fx / rel) for rel in stage2d_files}
    s2v2_hashes = {rel: sha256_file(s2v2_fx / rel) for rel in stage2d_files}
    print(
        json.dumps(
            {
                "status": "INDEPENDENT_CROSS_VERIFY_OK",
                "episodes_independently_verified": checked_total,
                "counterfactual_surface_pairs_verified": cf_pairs_checked,
                "stage2d_styles": s2d_rep["by_syntactic_style"],
                "stage2d_private_visibility_events": s2d_rep["private_visibility_events"],
                "shortcut_audit_gate": shortcut_report,
                "thread_invariance_jsonl_sha256": j1,
                "thread_invariance_lxep_sha256": b1,
                "compound_ood_train_groups": len(tr_g),
                "compound_ood_eval_groups": len(ev_g),
                "compound_ood_atomic_tags": len(ev_t),
                "stage2d_ood_all_ep_overlap": len(s2_tr_s & s2_ev_s),
                "stage2d_ood_train_groups": len(s2_tr_g),
                "stage2d_ood_eval_groups": len(s2_ev_g),
                "stage2d_ood_atomic_tags": len(s2_ev_t),
                "stage2d_v2_ood_all_ep_overlap": len(v2_tr_s & v2_ev_s),
                "stage2d_v2_ood_train_groups": len(v2_tr_g),
                "stage2d_v2_ood_eval_groups": len(v2_ev_g),
                "stage2d_v2_ood_atomic_tags": len(v2_ev_t),
                "curriculum_replay_from_forgetting": curr_rep["replay_from_forgetting_episodes"],
                "fixture_sha256": hashes,
                "stage2d_fixture_sha256": s2d_hashes,
                "stage2d_v2_fixture_sha256": s2v2_hashes,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
