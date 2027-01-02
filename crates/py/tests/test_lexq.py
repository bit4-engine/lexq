from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import lexq
from lexq.rlvr import RLVRCurriculumLoop, RolloutItem
from lexq.tutor import MasteryExamSession, TutorRewardConfig


def test_anti_hack_verifier_and_prm_canaries() -> None:
    samples = lexq.generate_samples(
        count=4,
        seed=2026,
        domain="logic",
        mode="rlvr",
        curriculum="easy",
        families=["drt_transitive_order"],
    )
    assert len(samples) == 4
    s = samples[0]

    # Gold passes cleanly with full reward.
    gold = lexq.compute_grpo_reward(s["response"], s["verifier_spec"], s["steps"])
    assert gold["outcome_ok"] is True
    assert gold["format_ok"] is True
    assert gold["reward"] >= 0.99

    # <think> tag hard-fails to 0.0.
    r_think = lexq.compute_grpo_reward(
        "<think>leak</think>" + s["response"], s["verifier_spec"], s["steps"]
    )
    assert r_think["format_ok"] is False and r_think["reward"] == 0.0

    # JSON-escaped \u003cthink\u003e hard-fails to 0.0.
    json_sample = lexq.generate_samples(
        count=1,
        seed=2027,
        domain="logic",
        mode="rlvr",
        families=["constraint_strict_json"],
    )[0]
    r_esc = lexq.compute_grpo_reward(
        '{"bad":"\\u003cthink\\u003ehack\\u003c/think\\u003e"}',
        json_sample["verifier_spec"],
        None,
    )
    assert r_esc["format_ok"] is False and r_esc["reward"] == 0.0

    # Direct-output JSON gold earns 1.0 effective PRM and >= 0.99 reward.
    r_json_gold = lexq.compute_grpo_reward(
        json_sample["response"], json_sample["verifier_spec"], None
    )
    assert r_json_gold["outcome_ok"] is True and r_json_gold["prm_score"] == 1.0

    # 1-step PRM on multi-step spec gets 0.0 PRM and <= 0.02 wrong-outcome reward.
    r_one = lexq.compute_grpo_reward(
        "Final answer: bogus", s["verifier_spec"], ["State: bogus"]
    )
    assert r_one["outcome_ok"] is False
    assert r_one["prm_score"] == 0.0
    assert r_one["reward"] <= 0.02

    # Off-pillar RAG spam on P1 gets 0.0 PRM and <= 0.02 reward.
    r_spam = lexq.compute_grpo_reward(
        "Check: compare Source A and Source B on year.",
        s["verifier_spec"],
        [
            "Check: compare Source A and Source B on year.",
            "Check: Source A states 2006; Source B states 1984.",
        ],
    )
    assert r_spam["outcome_ok"] is False
    assert r_spam["prm_score"] == 0.0
    assert r_spam["reward"] <= 0.02


def test_curriculum_tiers_families_and_split_isolation() -> None:
    easy = lexq.generate_samples(
        count=16, seed=11, domain="logic", mode="rlvr", curriculum="easy", tiers=[1, 2]
    )
    assert len(easy) == 16
    assert all(x["difficulty_tier"] in (1, 2) for x in easy)

    st0 = lexq.generate_samples(
        count=12, seed=12, domain="logic", mode="pretrain", curriculum="stage0"
    )
    assert len(st0) == 12
    assert all(x["family"] != "drt_unsolvable_trap" for x in st0)

    fams = [
        "drt_transitive_order",
        "drt_entity_state",
        "drt_schedule_grid",
        "constraint_strict_json",
        "constraint_multi_rule",
    ]
    tr = lexq.generate_samples(
        count=60, seed=101, domain="logic", mode="pretrain", families=fams, split="train"
    )
    ev = lexq.generate_samples(
        count=60, seed=102, domain="logic", mode="rlvr", families=fams, split="eval"
    )
    tr_skins = {x["template_id"] for x in tr}
    ev_skins = {x["template_id"] for x in ev}
    assert tr_skins.isdisjoint(ev_skins), f"split overlap: {tr_skins & ev_skins}"


def test_pretrain_stream_and_audit_dataset() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="lexq_py_audit_"))
    try:
        man = lexq.generate_stream(
            out_dir=str(tmp / "s0"),
            target_tokens=8000,
            shard_tokens=50000,
            seed=77,
            domain="logic",
            format="textbook",
            mode="pretrain",
            curriculum="stage0",
            compress="zstd",
            split="train",
        )
        assert man["total_samples"] > 0
        assert len(man["verify_shards"]) == len(man["shards"])
        shard_path = tmp / "s0" / man["shards"][0]
        rep = lexq.audit_dataset(str(shard_path), mode="pretrain")
        assert rep["failed_records"] == 0
        assert rep["forbidden_tag_count"] == 0
        assert rep["non_en_count"] == 0
        assert rep["duplicate_prompt_count"] == 0
        assert rep["passed_records"] == man["total_samples"]

        bad_txt = tmp / "tampered.txt"
        bad_txt.write_text(
            "Problem:\nTest\n\nSolution:\n<think>oops</think>Final answer: 1\n",
            encoding="utf-8",
        )
        bad_rep = lexq.audit_dataset(str(bad_txt), mode="pretrain")
        assert bad_rep["failed_records"] > 0
        assert bad_rep["forbidden_tag_count"] > 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mastery_exam_distill_gating_and_rlvr_loop() -> None:
    item = lexq.generate_samples(
        count=1,
        seed=42,
        domain="logic",
        mode="rlvr",
        curriculum="easy",
        families=["drt_transitive_order"],
    )[0]

    # Symmetric fail scaling for K=10.
    assert abs(TutorRewardConfig(drill_count=10).per_drill_fail() - (-0.07)) < 1e-12

    # Clean first try scores +1.00 and commits immediately.
    clean = MasteryExamSession(item, seed=2026)
    c_out = clean.submit_initial(item["response"], item["steps"])
    assert c_out.status == "PASSED_CLEAN"
    assert abs(clean.episode_reward - 1.0) < 1e-9
    assert len(clean.distill_records) == 1

    # Missing steps on Turn 2 must fail retry on non-direct specs.
    s_no_steps = MasteryExamSession(
        item, reward_cfg=TutorRewardConfig(drill_count=2, max_remediation_rounds=1), seed=7
    )
    assert s_no_steps.submit_initial("Final answer: wrong").status == "NEEDS_TUTOR"
    assert s_no_steps.submit_tutor_retry(item["response"], steps=None).status == "FAILED_TUTOR_RETRY"
    assert len(s_no_steps.distill_records) == 0

    # Pending distill stays hidden until PASSED_MASTERY.
    sess = MasteryExamSession(
        item, reward_cfg=TutorRewardConfig(drill_count=2, max_remediation_rounds=1), seed=77
    )
    t1 = sess.submit_initial("Final answer: bogus", steps=["State: bogus"])
    assert t1.status == "NEEDS_TUTOR"
    assert t1.coach_hint is not None and t1.coach_hint["answer_leaked"] is False
    t2 = sess.submit_tutor_retry(item["response"], steps=item["steps"])
    assert t2.status == "MASTERY_DRILL"
    assert len(sess.distill_records) == 0
    for idx, dq in enumerate(t2.drill_questions):
        out = sess.submit_drill_answer(idx, dq["response"], steps=dq["steps"])
    assert out.status == "PASSED_MASTERY"
    assert len(sess.distill_records) == 3
    assert all(r.verifier_spec is not None and len(r.steps) >= 2 for r in sess.distill_records)

    # Failed max rounds clears pending distill.
    s_fail = MasteryExamSession(
        item, reward_cfg=TutorRewardConfig(drill_count=2, max_remediation_rounds=1), seed=78
    )
    s_fail.submit_initial("Final answer: bogus", steps=["State: bogus"])
    t2f = s_fail.submit_tutor_retry(item["response"], steps=item["steps"])
    s_fail.submit_drill_answer(0, t2f.drill_questions[0]["response"], steps=t2f.drill_questions[0]["steps"])
    assert s_fail.submit_drill_answer(1, "Final answer: wrong", steps=["State: bogus"]).status == "FAILED_MAX_ROUNDS"
    assert len(s_fail.distill_records) == 0

    # Empty response with verifier_spec must still be counted as a failure.
    loop = RLVRCurriculumLoop(batch_size=4)
    loop.record_outcomes(
        [
            RolloutItem(
                family="drt_transitive_order",
                domain="logic",
                response="",
                verifier_spec=item["verifier_spec"],
            )
        ]
    )
    assert loop.failed_rules["drt_transitive_order"] == 1
    hard = lexq.mine_hard_examples(failed_rules={"drt_transitive_order": 100000}, count=4)
    assert len(hard) == 4

    # Direct-spec MasteryExamSession (StrictJsonSchema & ConstraintBundle) must pass without steps.
    for fam in ("constraint_strict_json", "constraint_multi_rule"):
        direct_item = lexq.generate_samples(
            count=1, seed=2028, domain="logic", mode="rlvr", families=[fam]
        )[0]
        direct_clean = MasteryExamSession(direct_item, seed=2028)
        d_out = direct_clean.submit_initial(direct_item["response"], steps=None)
        assert d_out.status == "PASSED_CLEAN", f"direct clean failed for {fam}: {d_out}"
        assert len(direct_clean.distill_records) == 1

        direct_sess = MasteryExamSession(
            direct_item, reward_cfg=TutorRewardConfig(drill_count=2, max_remediation_rounds=1), seed=2029
        )
        t1d = direct_sess.submit_initial("invalid direct output", steps=None)
        assert t1d.status == "NEEDS_TUTOR"
        t2d = direct_sess.submit_tutor_retry(direct_item["response"], steps=None)
        assert t2d.status == "MASTERY_DRILL"
        for d_idx, dq in enumerate(t2d.drill_questions):
            d_res = direct_sess.submit_drill_answer(d_idx, dq["response"], steps=None)
        assert d_res.status == "PASSED_MASTERY"
        assert len(direct_sess.distill_records) == 3

    # MasteryExamSession lang="tr" + RLVRCurriculumLoop lang="tr"
    tr_item = lexq.generate_samples(
        count=1, seed=88, domain="logic", mode="rlvr", families=["drt_transitive_order"], lang="tr"
    )[0]
    tr_sess = MasteryExamSession(
        tr_item, reward_cfg=TutorRewardConfig(drill_count=2, max_remediation_rounds=1), seed=89, lang="tr"
    )
    tr_t1 = tr_sess.submit_initial("Son cevap: yanlış", steps=["Durum: yanlış"])
    assert tr_t1.status == "NEEDS_TUTOR"
    tr_t2 = tr_sess.submit_tutor_retry(tr_item["response"], steps=tr_item["steps"])
    assert tr_t2.status == "MASTERY_DRILL"
    assert len(tr_t2.drill_questions) == 2
    for d_idx, dq in enumerate(tr_t2.drill_questions):
        tr_out = tr_sess.submit_drill_answer(d_idx, dq["response"], steps=dq["steps"])
    assert tr_out.status == "PASSED_MASTERY"

    tr_loop = RLVRCurriculumLoop(batch_size=4, lang="tr")
    tr_loop.record_outcomes(
        [
            RolloutItem(
                family="drt_transitive_order",
                domain="logic",
                response="Son cevap: yanlış",
                verifier_spec=tr_item["verifier_spec"],
                steps=["Durum: yanlış"],
            )
        ]
    )
    assert tr_loop.failed_rules["drt_transitive_order"] == 1
    tr_hard = tr_loop.sample_hard_batch()
    assert len(tr_hard) == 4
    assert all(
        lexq.compute_grpo_reward(x["response"], x["verifier_spec"], x["steps"], lang="tr")["outcome_ok"]
        for x in tr_hard
    )


def test_cross_topic_lessons_and_audit() -> None:
    import subprocess

    cli = Path("target/release/lexq-cli")
    if not cli.exists():
        return
    tmp = Path(tempfile.mkdtemp(prefix="lexq_py_lessons_"))
    try:
        pack_path = tmp / "pack.bin"
        subprocess.run(
            [
                str(cli),
                "ingest",
                "--out",
                str(pack_path),
                "--wikidata",
                "tests/fixtures/wikidata_mini.jsonl.zst",
                "--wiki-leads",
                "tests/fixtures/wiki_leads_mini.jsonl.zst",
                "--wiki-sections",
                "--wordnet",
                "tests/fixtures/wordnet_mini",
                "--kaikki",
                "tests/fixtures/kaikki_mini.jsonl.zst",
                "--conceptnet",
                "tests/fixtures/conceptnet_mini.csv.gz",
            ],
            check=True,
            capture_output=True,
        )
        lessons = lexq.generate_lessons(str(pack_path), count=4, seed=99)
        assert len(lessons) > 0
        assert all(len(l["bridges"]) >= 2 and l["check_count"] >= 1 for l in lessons)

        out_dir = tmp / "lessons"
        man = lexq.generate_lesson_stream(
            out_dir=str(out_dir),
            pack_path=str(pack_path),
            target_tokens=6000,
            shard_tokens=50000,
            seed=99,
            compress="zstd",
        )
        assert man["total_lessons"] > 0 and man["total_checks"] > 0
        rep = lexq.audit_dataset(str(out_dir / man["shards"][0]), mode="pretrain")
        assert rep["failed_records"] == 0
        assert rep["forbidden_tag_count"] == 0
        assert rep["non_en_count"] == 0
        assert rep["duplicate_prompt_count"] == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_multilingual_tr_and_bilingual_bridge() -> None:
    import subprocess

    cli = Path("target/release/lexq-cli")
    if not cli.exists():
        return
    tr_p1 = lexq.generate_samples(
        count=6, seed=77, domain="logic", mode="rlvr", families=["drt_transitive_order"], lang="tr"
    )
    assert len(tr_p1) == 6
    rw = lexq.compute_grpo_reward(tr_p1[0]["response"], tr_p1[0]["verifier_spec"], tr_p1[0]["steps"], lang="tr")
    assert rw["outcome_ok"] is True and rw["format_ok"] is True and rw["reward"] >= 0.99

    hint = lexq.diagnose_and_coach("Son cevap: yanlış", tr_p1[0]["verifier_spec"], lang="tr")
    assert hint["needs_coaching"] is True and hint["answer_leaked"] is False

    tr_p2 = lexq.generate_samples(
        count=4, seed=78, domain="ling", mode="rlvr", families=["syntax_isomorphism"], lang="tr"
    )
    assert len(tr_p2) == 4 and all(x["verified"] is True for x in tr_p2)

    tmp = Path(tempfile.mkdtemp(prefix="lexq_py_tr_"))
    try:
        wd_tr = tmp / "wd_tr.jsonl"
        wd_tr.write_text(
            '{"id":"Q43","labels":{"tr":{"value":"Türkiye"}},"sitelinks":{"trwiki":{"title":"Türkiye"}},"sitelinks_count":200,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q6256"}}}}],"P36":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q404"}}}}]}}\n'
            '{"id":"Q404","labels":{"tr":{"value":"Ankara"}},"sitelinks":{"trwiki":{"title":"Ankara"}},"sitelinks_count":120,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}],"P17":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q43"}}}}]}}\n',
            encoding="utf-8",
        )
        wd_en = tmp / "wd_en.jsonl"
        wd_en.write_text(
            '{"id":"Q43","labels":{"en":{"value":"Turkey"}},"sitelinks":{"enwiki":{"title":"Turkey"}},"sitelinks_count":200,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q6256"}}}}]}}\n'
            '{"id":"Q404","labels":{"en":{"value":"Ankara"}},"sitelinks":{"enwiki":{"title":"Ankara"}},"sitelinks_count":120,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}]}}\n',
            encoding="utf-8",
        )
        pack_tr = tmp / "pack_tr.bin"
        pack_en = tmp / "pack_en.bin"
        subprocess.run(
            [str(cli), "ingest", "--lang", "tr", "--wikidata", str(wd_tr), "--out", str(pack_tr)],
            check=True, capture_output=True,
        )
        subprocess.run(
            [str(cli), "ingest", "--lang", "en", "--wikidata", str(wd_en), "--out", str(pack_en)],
            check=True, capture_output=True,
        )
        lessons = lexq.generate_lessons(
            str(pack_tr), count=2, seed=99, lang="tr", bridge_pack_path=str(pack_en)
        )
        assert len(lessons) > 0
        assert any("cross_lingual_qid_bridge" in l["bridges"] for l in lessons)

        out_dir = tmp / "tr_lessons"
        man = lexq.generate_lesson_stream(
            out_dir=str(out_dir), pack_path=str(pack_tr), target_tokens=2000,
            shard_tokens=50000, seed=99, lang="tr", bridge_pack_path=str(pack_en),
        )
        rep = lexq.audit_dataset(str(out_dir / man["shards"][0]), mode="pretrain", lang="tr")
        assert rep["failed_records"] == 0 and rep["duplicate_prompt_count"] == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_world_episodes_lxep_mmap_audit_iso_and_twin_probe() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="lexq_py_ep_"))
    try:
        eps = lexq.generate_episodes(count=24, seed=2026, include_contrasts=True)
        assert len(eps) == 24
        for ep in eps:
            audit = lexq.audit_episode(ep)
            assert audit["ok"] is True, f"episode audit failed: {audit}"

        lxep_path = tmp / "episodes_shard_0000.lxep"
        meta = lexq.write_episode_shard(str(lxep_path), count=24, seed=2026, include_contrasts=True)
        assert meta["count"] == 24 and lxep_path.exists()

        with lexq.open_episode_shard(lxep_path) as shard:
            assert len(shard) == 24
            assert shard.header["format_version"] == 1
            for i, orig in enumerate(eps):
                ent = shard.index_entry(i)
                assert ent["episode_id"] == orig["episode_id"]
                assert ent["episode_group_id"] == orig["episode_group_id"]
                with shard.raw_record_view(i) as mv:
                    assert isinstance(mv, memoryview) and len(mv) == ent["record_len"]
                assert shard[i] == orig
            gid = eps[0]["episode_group_id"]
            g_idxs = shard.group_indices(gid)
            assert 0 in g_idxs and len(g_idxs) >= 1

        # Anchored alpha-equivalence: anonymous renumbering passes, anchored swap fails, epistemic conflation fails
        base_bitemp = {
            "valid_from": {"step": 0},
            "valid_until": None,
            "recorded_from": {"step": 0},
            "recorded_until": None,
            "supersedes_fact_id": None,
            "revision_kind": "initial",
        }
        gold_entities = [
            {"id": 0, "kind": "person", "anchor": "anchored", "canonical": "Ahmet", "aliases": [], "external_ref": "p:0"},
            {"id": 1, "kind": "person", "anchor": "anchored", "canonical": "Mehmet", "aliases": [], "external_ref": "p:1"},
            {"id": 10, "kind": "object", "anchor": "anonymous", "canonical": "b1", "aliases": [], "external_ref": None},
            {"id": 11, "kind": "object", "anchor": "anonymous", "canonical": "b2", "aliases": [], "external_ref": None},
        ]
        gold_facts = [
            {"id": 1, "predicate": "owner", "subject": 10, "args": [{"name": "holder", "value": {"type": "entity", "value": 0}}, {"name": "color", "value": {"type": "str", "value": "red"}}], "polarity": "positive", "modality": "actual", "tense": "past", "evidentiality": "direct", "epistemic": "synthetic_world_truth", "source_reliability": "synthetic_oracle", "source_id": None, "bitemporal": base_bitemp},
            {"id": 2, "predicate": "owner", "subject": 11, "args": [{"name": "holder", "value": {"type": "entity", "value": 1}}, {"name": "color", "value": {"type": "str", "value": "blue"}}], "polarity": "positive", "modality": "actual", "tense": "past", "evidentiality": "direct", "epistemic": "synthetic_world_truth", "source_reliability": "synthetic_oracle", "source_id": None, "bitemporal": base_bitemp},
        ]
        pred_entities = [gold_entities[0], gold_entities[1], {**gold_entities[2], "id": 99}, {**gold_entities[3], "id": 42}]
        pred_facts_ok = [{**gold_facts[0], "subject": 99}, {**gold_facts[1], "subject": 42}]
        assert lexq.verify_semantic_state(gold_entities, gold_facts, pred_entities, pred_facts_ok)["matched"] is True

        pred_facts_swap = [
            {**gold_facts[0], "subject": 99, "args": [{"name": "holder", "value": {"type": "entity", "value": 1}}, {"name": "color", "value": {"type": "str", "value": "red"}}]},
            {**gold_facts[1], "subject": 42, "args": [{"name": "holder", "value": {"type": "entity", "value": 0}}, {"name": "color", "value": {"type": "str", "value": "blue"}}]},
        ]
        assert lexq.verify_semantic_state(gold_entities, gold_facts, pred_entities, pred_facts_swap)["matched"] is False

        pred_facts_epi = [{**pred_facts_ok[0], "epistemic": "source_supported_claim"}, pred_facts_ok[1]]
        r_epi = lexq.verify_semantic_state(gold_entities, gold_facts, pred_entities, pred_facts_epi)
        assert r_epi["matched"] is False and r_epi["epistemic_mismatches"] >= 1

        # Twin probe strict scoring
        tp_fail = lexq.score_twin_probe(True, [{"episode_id": "2", "kind": "role_swap", "matched_own_gold": False, "matched_orig_gold": True}])
        assert tp_fail["strict_twin_pass"] is False and tp_fail["counterfactual_frozen_on_orig"] == 1
        tp_ok = lexq.score_twin_probe(True, [
            {"episode_id": "2", "kind": "paraphrase", "matched_own_gold": True, "matched_orig_gold": True},
            {"episode_id": "3", "kind": "role_swap", "matched_own_gold": True, "matched_orig_gold": False},
        ])
        assert tp_ok["strict_twin_pass"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_world_episode_fixture_pack_integrity() -> None:
    fx = Path(__file__).resolve().parents[3] / "fixtures" / "world_episode_v1"
    assert fx.is_dir(), f"fixture pack missing: {fx}"

    all_jsonl = [json.loads(line) for line in (fx / "all_families.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    with lexq.open_episode_shard(fx / "all_families.lxep") as shard:
        assert len(shard) == len(all_jsonl) == 48
        for i, j_ep in enumerate(all_jsonl):
            assert shard[i] == j_ep
            assert lexq.audit_episode(j_ep)["ok"] is True

    # Verify masked views exist and redact requested fields
    surf_only = [json.loads(l) for l in (fx / "masked_views" / "surfaces_only.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(surf_only) == 12
    assert all(not e["facts"] and not e["events"] and not e["queries"] for e in surf_only)

    # Verify true Compound OOD split invariants from disk
    def load_roots(p: Path) -> tuple[set[str], set[tuple[str, ...]], set[str]]:
        groups: set[str] = set()
        sigs: set[tuple[str, ...]] = set()
        tags: set[str] = set()
        with lexq.open_episode_shard(p) as sh:
            for i in range(len(sh)):
                ep = sh[i]
                assert lexq.audit_episode(ep)["ok"] is True
                gid = ep["episode_group_id"]
                if gid not in groups:
                    groups.add(gid)
                    t_sorted = tuple(sorted(set(ep["compound_tags"])))
                    sigs.add(t_sorted)
                    tags.update(t_sorted)
        return groups, sigs, tags

    tr_g, tr_s, tr_t = load_roots(fx / "compound_ood" / "train.lxep")
    ev_g, ev_s, ev_t = load_roots(fx / "compound_ood" / "eval_ood.lxep")
    assert tr_g.isdisjoint(ev_g), "group overlap in compound_ood fixture"
    assert tr_s.isdisjoint(ev_s), "compound signature overlap in compound_ood fixture"
    assert ev_t.issubset(tr_t), f"unseen atomic tags in eval_ood: {ev_t - tr_t}"

    # Verify clean versioned Stage 2D fixture pack (zero ALL-episode sibling sig overlap)
    s2d = Path(__file__).resolve().parents[3] / "fixtures" / "world_episode_stage2d_v1"
    assert s2d.is_dir(), f"stage2d fixture pack missing: {s2d}"
    s2d_manifest = json.loads((s2d / "manifest.json").read_text(encoding="utf-8"))
    assert s2d_manifest["pack_version"] == "stage2d_v1"
    assert s2d_manifest["all_episode_compound_overlap"] == 0
    for stem in ("all_families", "stage2d_curriculum"):
        j_rows = [json.loads(line) for line in (s2d / f"{stem}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        with lexq.open_episode_shard(s2d / f"{stem}.lxep") as sh:
            assert len(sh) == len(j_rows)
            for i, j_ep in enumerate(j_rows):
                assert sh[i] == j_ep
                assert lexq.audit_episode(j_ep)["ok"] is True
                for ev in j_ep["events"]:
                    vis = ev["visibility"]
                    if vis["kind"] == "agents":
                        assert isinstance(vis.get("ids"), list) and len(vis["ids"]) > 0

    def load_all_sigs(p: Path) -> tuple[set[str], set[tuple[str, ...]], set[str]]:
        groups: set[str] = set()
        sigs: set[tuple[str, ...]] = set()
        tags: set[str] = set()
        with lexq.open_episode_shard(p) as sh:
            for i in range(len(sh)):
                ep = sh[i]
                assert lexq.audit_episode(ep)["ok"] is True
                groups.add(ep["episode_group_id"])
                t_sorted = tuple(sorted(set(ep["compound_tags"])))
                sigs.add(t_sorted)
                tags.update(t_sorted)
        return groups, sigs, tags

    s2_tr_g, s2_tr_s, s2_tr_t = load_all_sigs(s2d / "compound_ood" / "train.lxep")
    s2_ev_g, s2_ev_s, s2_ev_t = load_all_sigs(s2d / "compound_ood" / "eval_ood.lxep")
    assert s2_tr_g.isdisjoint(s2_ev_g), "group overlap in stage2d compound_ood"
    assert s2_tr_s.isdisjoint(s2_ev_s), "ALL-episode compound sig overlap in stage2d compound_ood"
    assert s2_ev_t.issubset(s2_tr_t), f"unseen atomic tags in stage2d eval_ood: {s2_ev_t - s2_tr_t}"


def test_curriculum_api_controlled_depth_and_eval_isolation() -> None:
    spec = {
        "seed": 77,
        "count": 40,
        "target_depth_min": 2,
        "target_depth_max": 8,
        "distractor_count": 2,
        "mix": {"targeted_ratio": 0.6, "exploration_ratio": 0.2, "replay_ratio": 0.2},
        "failure_buckets": [
            {
                "bucket_id": "d8_fj",
                "target_depth": 8,
                "topology": "fork_join",
                "required_phenomena": ["state_relay_swap"],
                "fail_rate": 0.85,
                "prev_fail_rate": 0.95,
                "sample_count": 20,
                "frozen_on_orig_rate": 0.4,
            }
        ],
    }
    eps, rep = lexq.generate_curriculum_episodes(spec)
    assert len(eps) == 40
    assert rep["total_episodes"] == 40
    assert rep["audit_failed"] == 0
    assert rep["targeted_episodes"] > 0 and rep["exploration_episodes"] > 0 and rep["replay_episodes"] > 0
    for ep in eps:
        assert ep["domain_id"] == "lexq.world.dag_controlled"
        assert lexq.audit_episode(ep)["ok"] is True

    # Edge cases: count=0, invalid view_mask, view_mask=surfaces_only, telemetry fields
    assert "max_single_bucket_share" in rep
    assert "by_bucket_targeted" in rep and "by_bucket_replay" in rep
    z_eps, z_rep = lexq.generate_curriculum_episodes({"count": 0})
    assert z_eps == [] and z_rep["total_episodes"] == 0
    m_eps, _ = lexq.generate_curriculum_episodes({"seed": 5, "count": 4, "view_mask": "surfaces_only"})
    assert len(m_eps) == 4 and all(not e["facts"] and not e["events"] and e["surfaces"] for e in m_eps)
    try:
        lexq.generate_curriculum_episodes({"view_mask": "invalid_mask"})
        raise AssertionError("expected ValueError for invalid view_mask")
    except ValueError:
        pass

    # Stage 2D orthogonal variance controls: counterfactual twins must NEVER share EN/TR text
    # and visibility.kind == "agents" must always expose non-empty visibility["ids"]
    v_eps, v_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 2027,
            "count": 60,
            "target_depth_min": 3,
            "target_depth_max": 5,
            "distractor_count": 1,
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
                "counterfactual_rate": 1.0,
                "counterfactual_kinds": ["polarity_flip", "modality_flip", "role_swap"],
                "emit_paraphrase_sibling": True,
                "emit_order_permutation_sibling": True,
                "emit_equifinal_sibling": True,
            },
        }
    )
    assert v_rep["audit_failed"] == 0
    assert v_rep["counterfactual_siblings"] > 0
    assert v_rep["order_permutation_siblings"] > 0
    assert v_rep["private_visibility_events"] > 0
    assert len(v_rep["by_syntactic_style"]) >= 4
    by_id = {ep["episode_id"]: ep for ep in v_eps}
    saw_private = False
    for ep in v_eps:
        for ev in ep["events"]:
            vis = ev["visibility"]
            if vis["kind"] == "agents":
                saw_private = True
                assert isinstance(vis.get("ids"), list) and len(vis["ids"]) > 0
        for link in ep["contrasts"]:
            assert link["target_episode_id"] in by_id, "dangling ContrastLink in Stage 2D!"
            if not link["preserves_meaning"]:
                other = by_id[link["target_episode_id"]]
                for lang in ("en", "tr"):
                    t1 = next(s["text"] for s in ep["surfaces"] if s["lang"] == lang)
                    t2 = next(s["text"] for s in other["surfaces"] if s["lang"] == lang)
                    assert t1 != t2, f"identical {lang} counterfactual surface in Stage 2D!"
                if "bow_invariant" in link.get("changed_axes", []):
                    import collections, re
                    assert ep["queries"][0]["expected_answer"] != other["queries"][0]["expected_answer"]
                    for lang in ("en", "tr"):
                        t1 = next(s["text"] for s in ep["surfaces"] if s["lang"] == lang)
                        t2 = next(s["text"] for s in other["surfaces"] if s["lang"] == lang)
                        b1 = collections.Counter(re.findall(r"\w+", t1.lower()))
                        b2 = collections.Counter(re.findall(r"\w+", t2.lower()))
                        assert b1 == b2, f"order-perm {lang} BoW mismatch!"
                elif "equifinal_same_answer" in link.get("changed_axes", []):
                    assert ep["queries"][0]["expected_answer"] == other["queries"][0]["expected_answer"]
                    m1 = next(q for q in ep["queries"] if q["query_id"] == "q_mid_state")
                    m2 = next(q for q in other["queries"] if q["query_id"] == "q_mid_state")
                    assert m1["expected_answer"] != m2["expected_answer"]
    assert saw_private, "expected private visibility.agents events"

    # Truncation safety check (count=10 with multi-sibling groups)
    t_eps, t_rep = lexq.generate_curriculum_episodes(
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
    assert len(t_eps) == 10 and t_rep["audit_failed"] == 0
    t_ids = {ep["episode_id"] for ep in t_eps}
    assert all(c["target_episode_id"] in t_ids for ep in t_eps for c in ep["contrasts"])

    # Anti-recency tail swaps + explicit cond_join roles + bilingual auxiliary queries
    ar_eps, ar_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 404,
            "count": 80,
            "target_depth_min": 2,
            "target_depth_max": 4,
            "distractor_count": 0,
            "variance": {
                "syntactic_styles": ["canonical", "passive", "inverted", "object_fronted", "pronoun_coref", "pro_drop"],
                "anti_recency_tail_swaps": True,
                "counterfactual_rate": 1.0,
                "emit_order_permutation_sibling": True,
                "emit_equifinal_sibling": True,
            },
        }
    )
    assert ar_rep["audit_failed"] == 0
    for ep in ar_eps:
        for ev in ep["events"]:
            if ev["relation"] == "cond_join":
                rn = {r["name"] for r in ev["roles"]}
                assert {"req_a", "req_b", "target_level"}.issubset(rn)
        for q in ep["queries"]:
            assert q.get("question_tr") is not None
            assert q.get("expected_answer") is not None

    # Stage 2D v2 fixture pack integrity (0 missing Event spans, explicit curriculum_spec, 0 sibling leak)
    s2v2 = Path(__file__).resolve().parents[3] / "fixtures" / "world_episode_stage2d_v2"
    assert s2v2.is_dir(), f"stage2d_v2 fixture pack missing: {s2v2}"
    v2_manifest = json.loads((s2v2 / "manifest.json").read_text(encoding="utf-8"))
    assert v2_manifest["pack_version"] == "stage2d_v2"
    assert v2_manifest["all_episode_compound_overlap"] == 0
    assert "curriculum_spec" in v2_manifest and "variance" in v2_manifest["curriculum_spec"]
    for stem in ("all_families", "stage2d_curriculum", "compound_ood/train", "compound_ood/eval_ood"):
        with lexq.open_episode_shard(s2v2 / f"{stem}.lxep") as sh:
            for i in range(len(sh)):
                ep = sh[i]
                assert lexq.audit_episode(ep)["ok"] is True
                ev_ids = {ev["id"] for ev in ep["events"]}
                for surf in ep["surfaces"]:
                    sp_eids = {sp["target"]["id"] for sp in surf["spans"] if sp["target"].get("kind") == "event"}
                    assert ev_ids.issubset(sp_eids), f"missing event spans in {stem}[{i}]/{surf['surface_id']}"

    # Python API round-trip of all 6 new Stage 2D v2 variance flags (0.0 suppresses non-event distractors)
    v2_eps, v2_rep = lexq.generate_curriculum_episodes(
        {
            "seed": 2028,
            "count": 40,
            "target_depth_min": 2,
            "target_depth_max": 4,
            "mix": {"targeted_ratio": 0.0, "exploration_ratio": 1.0, "replay_ratio": 0.0},
            "variance": {
                "opening_style_diversity": True,
                "multiword_entity_rate": 0.5,
                "query_paraphrase_diversity": True,
                "epistemic_rate": 0.5,
                "bitemporal_note_rate": 0.0,
                "external_report_rate": 0.0,
                "evidential_prefix_rate": 0.0,
            },
        }
    )
    assert len(v2_eps) == 40 and v2_rep["audit_failed"] == 0
    for ep in v2_eps:
        en = next(s["text"] for s in ep["surfaces"] if s["lang"] == "en")
        assert "was corrected from" not in en and "external report" not in en.lower() and "According to a report" not in en
    mv_eps, _ = lexq.generate_curriculum_episodes({"seed": 2028, "count": 4, "view_mask": "surfaces_and_spans"})
    for mep in mv_eps:
        assert lexq.audit_episode(mep)["ok"] is True
        assert any(sp["target"]["kind"] == "event" for sp in mep["surfaces"][0]["spans"])
        assert any(sp["target"]["kind"] == "fact" for sp in mep["surfaces"][0]["spans"])


def test_python_wrappers_tr_parity_and_error_handling() -> None:
    import struct
    import subprocess

    # 1. compute_grpo_reward(..., lang="tr") parity: format trap, NoProgress, <2 steps, first_error_step, "||" steps
    tr_s = lexq.generate_samples(
        count=2, seed=314, domain="logic", mode="rlvr", families=["drt_transitive_order"], lang="tr"
    )[0]
    gold_tr = lexq.compute_grpo_reward(tr_s["response"], tr_s["verifier_spec"], tr_s["steps"], lang="tr")
    assert "first_error_step" in gold_tr
    assert gold_tr["first_error_step"] is None
    assert gold_tr["prm_score"] >= 0.99

    think_tr = lexq.compute_grpo_reward(
        "<think>gizli</think>" + tr_s["response"], tr_s["verifier_spec"], tr_s["steps"], lang="tr"
    )
    assert think_tr["format_ok"] is False
    assert think_tr["reward"] == 0.0
    assert think_tr["prm_score"] == 0.0
    assert "first_error_step" in think_tr

    one_step_tr = lexq.compute_grpo_reward(
        tr_s["response"], tr_s["verifier_spec"], ["Durum: eksik"], lang="tr"
    )
    assert one_step_tr["prm_score"] == 0.0
    assert "first_error_step" in one_step_tr

    noprog_tr = lexq.compute_grpo_reward(
        "Son cevap: yanlış",
        tr_s["verifier_spec"],
        ["Kontrol: aynı bilgi", "Kontrol: aynı bilgi"],
        lang="tr",
    )
    assert noprog_tr["prm_score"] == 0.0
    assert noprog_tr["reward"] <= 0.02
    assert noprog_tr["first_error_step"] is not None

    # Direct C-ABI check for "||" step strings and NULL steps_json in *_lang_json
    joined_b = "||".join(tr_s["steps"]).encode("utf-8")
    spec_b = json.dumps(tr_s["verifier_spec"], separators=(",", ":")).encode("utf-8")
    prm_pipe = json.loads(
        lexq._take_str(lexq._LIB.lexq_score_prm_lang_json(joined_b, spec_b, b"tr"))
    )
    assert prm_pipe["overall_score"] >= 0.9
    prm_null = json.loads(
        lexq._take_str(lexq._LIB.lexq_score_prm_lang_json(None, spec_b, b"tr"))
    )
    assert prm_null["overall_score"] == 0.0
    grpo_pipe = json.loads(
        lexq._take_str(
            lexq._LIB.lexq_compute_grpo_reward_lang_json(
                tr_s["response"].encode("utf-8"), spec_b, joined_b, b"tr"
            )
        )
    )
    assert grpo_pipe["outcome_ok"] is True and grpo_pipe["prm_score"] >= 0.9
    assert "first_error_step" in grpo_pipe
    coach_pipe = json.loads(
        lexq._take_str(
            lexq._LIB.lexq_diagnose_and_coach_lang_json(
                "Son cevap: yanlış".encode("utf-8"), joined_b, spec_b, b"tr"
            )
        )
    )
    assert coach_pipe["needs_coaching"] is True

    # 2. score_prm, verify_batch, generate_drill, filter_dataset (EN + TR), and pack_info
    en_s = lexq.generate_samples(
        count=2, seed=315, domain="logic", mode="rlvr", families=["drt_transitive_order"], lang="en"
    )
    prm_en = lexq.score_prm(en_s[0]["steps"], en_s[0]["verifier_spec"], lang="en")
    assert prm_en["overall_score"] >= 0.9
    prm_tr = lexq.score_prm(tr_s["steps"], tr_s["verifier_spec"], lang="tr")
    assert prm_tr["overall_score"] >= 0.9

    batch_en = lexq.verify_batch(
        [
            {"response": en_s[0]["response"], "verifier_spec": en_s[0]["verifier_spec"], "steps": en_s[0]["steps"]},
            {"response": "Final answer: wrong", "verifier_spec": en_s[1]["verifier_spec"], "steps": ["State: bad"]},
        ],
        lang="en",
    )
    assert len(batch_en) == 2 and batch_en[0]["outcome_ok"] is True and batch_en[1]["outcome_ok"] is False

    batch_tr = lexq.verify_batch(
        [
            {"response": tr_s["response"], "verifier_spec": tr_s["verifier_spec"], "steps": tr_s["steps"]},
            {"response": "Son cevap: yanlış", "verifier_spec": tr_s["verifier_spec"], "steps": ["Durum: yanlış"]},
        ],
        lang="tr",
    )
    assert len(batch_tr) == 2 and batch_tr[0]["outcome_ok"] is True and batch_tr[1]["outcome_ok"] is False

    drills_tr = lexq.generate_drill(
        family="drt_transitive_order", tier=2, count=3, seed=55, lang="tr"
    )
    assert len(drills_tr) == 3
    assert all(
        d["verified"] is True
        and "Son cevap:" in d["response"]
        and lexq.compute_grpo_reward(d["response"], d["verifier_spec"], d["steps"], lang="tr")["outcome_ok"]
        for d in drills_tr
    )

    tmp = Path(tempfile.mkdtemp(prefix="lexq_py_wrap_"))
    try:
        in_tr = tmp / "tr_in.jsonl"
        pass_tr = tmp / "tr_pass.jsonl"
        rej_tr = tmp / "tr_rej.jsonl"
        bad_tr = dict(tr_s)
        bad_tr["response"] = "Son cevap: yanlış"
        bad_tr["steps"] = ["Durum: yanlış"]
        in_tr.write_text(
            json.dumps(tr_s, ensure_ascii=False) + "\n" + json.dumps(bad_tr, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        f_rep = lexq.filter_dataset(
            str(in_tr), str(pass_tr), out_reject=str(rej_tr), min_prm=0.85, lang="tr"
        )
        assert f_rep["total_records"] == 2
        assert f_rep["passed_records"] == 1
        assert f_rep["rejected_records"] == 1
        assert pass_tr.exists() and rej_tr.exists()

        cli = Path("target/release/lexq-cli")
        if cli.exists():
            pack_path = tmp / "mini_pack.bin"
            subprocess.run(
                [
                    str(cli),
                    "ingest",
                    "--out",
                    str(pack_path),
                    "--wikidata",
                    "tests/fixtures/wikidata_mini.jsonl.zst",
                ],
                check=True,
                capture_output=True,
            )
            info = lexq.pack_info(str(pack_path))
            assert info["entity_count"] > 0

        # 3. EpisodeShard strict header/bounds/corrupt validation
        lxep_path = tmp / "valid.lxep"
        lexq.write_episode_shard(str(lxep_path), count=2, seed=2026)
        raw_bytes = bytearray(lxep_path.read_bytes())

        # Truncated (<64B)
        trunc_p = tmp / "trunc.lxep"
        trunc_p.write_bytes(raw_bytes[:32])
        try:
            lexq.open_episode_shard(trunc_p)
            raise AssertionError("expected ValueError for truncated shard")
        except ValueError:
            pass

        # Bad schema_ver, index_off, payload_off, payload_len mismatch
        for label, offset, fmt, bad_val in [
            ("schema_ver", 8, "<H", 2),
            ("index_off", 24, "<Q", 128),
            ("payload_off", 32, "<Q", 999),
            ("payload_len", 40, "<Q", 123456),
        ]:
            mut = bytearray(raw_bytes)
            struct.pack_into(fmt, mut, offset, bad_val)
            p = tmp / f"bad_{label}.lxep"
            p.write_bytes(mut)
            try:
                lexq.open_episode_shard(p)
                raise AssertionError(f"expected ValueError for {label}")
            except ValueError:
                pass

        # OOB record offset+len inside index entry
        mut_oob = bytearray(raw_bytes)
        struct.pack_into("<I", mut_oob, 64 + 32, 999_999)
        oob_p = tmp / "oob_rec.lxep"
        oob_p.write_bytes(mut_oob)
        with lexq.open_episode_shard(oob_p) as sh_oob:
            try:
                _ = sh_oob[0]
                raise AssertionError("expected ValueError for OOB record")
            except ValueError:
                pass

        # Corrupt record payload bytes -> __getitem__ raises ValueError instead of returning {"error": ...}
        mut_corrupt = bytearray(raw_bytes)
        pay_off = struct.unpack_from("<Q", mut_corrupt, 32)[0]
        mut_corrupt[pay_off] ^= 0xFF
        mut_corrupt[pay_off + 1] ^= 0xFF
        corrupt_p = tmp / "corrupt_rec.lxep"
        corrupt_p.write_bytes(mut_corrupt)
        with lexq.open_episode_shard(corrupt_p) as sh_c:
            try:
                _ = sh_c[0]
                raise AssertionError("expected ValueError for corrupt record payload")
            except ValueError:
                pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 4. C-ABI error propagation across wrappers (never return raw {"error": ...})
    error_calls = [
        lambda: lexq.verify_response("ok", "{bad_json", lang="en"),
        lambda: lexq.verify_response("ok", tr_s["verifier_spec"], lang="xx"),
        lambda: lexq.verify_batch([{"response": "ok"}], lang="en"),
        lambda: lexq.verify_batch([], lang="xx"),
        lambda: lexq.score_prm(["a"], spec="{bad_json", lang="en"),
        lambda: lexq.compute_grpo_reward("ok", "{bad_json"),
        lambda: lexq.audit_dataset("/nonexistent_lexq_path_12345.jsonl"),
        lambda: lexq.filter_dataset("/nonexistent_lexq_path_12345.jsonl", "/tmp/unused_pass.jsonl"),
        lambda: lexq.pack_info("/nonexistent_lexq_pack_12345.bin"),
        lambda: lexq.diagnose_and_coach("ok", "{bad_json"),
        lambda: lexq.generate_samples(count=1, domain="invalid_domain"),
        lambda: lexq.generate_stream("/tmp/unused_out", domain="invalid_domain"),
        lambda: lexq.generate_drill(family="invalid_family"),
        lambda: lexq.mine_hard_examples(lang="xx"),
        lambda: lexq.generate_lessons("/nonexistent_lexq_pack_12345.bin"),
        lambda: lexq.generate_lesson_stream("/tmp/unused_out", "/nonexistent_lexq_pack_12345.bin"),
        lambda: lexq.audit_episode("{bad_json"),
        lambda: lexq.score_twin_probe(True, [{"kind": "invalid_kind"}]),
        lambda: lexq.generate_curriculum_episodes({"view_mask": "invalid_mask"}),
    ]
    for idx, call in enumerate(error_calls):
        try:
            call()
            raise AssertionError(f"error_calls[{idx}] did not raise an exception")
        except (ValueError, RuntimeError):
            pass

    # Also test verify_semantic_state direct C-ABI error via wrapper-compatible bad payload
    bad_iso = json.loads(
        lexq._take_str(lexq._LIB.lexq_verify_semantic_iso_json(b"{bad_json"))
    )
    try:
        lexq._raise_if_cabi_error(bad_iso)
        raise AssertionError("expected error from _raise_if_cabi_error")
    except ValueError:
        pass


if __name__ == "__main__":
    os.environ.setdefault(
        "LEXQ_LIB_PATH",
        os.path.abspath("target/release/liblexq_py.dylib"),
    )
    for fn in (
        test_anti_hack_verifier_and_prm_canaries,
        test_curriculum_tiers_families_and_split_isolation,
        test_pretrain_stream_and_audit_dataset,
        test_mastery_exam_distill_gating_and_rlvr_loop,
        test_cross_topic_lessons_and_audit,
        test_multilingual_tr_and_bilingual_bridge,
        test_world_episodes_lxep_mmap_audit_iso_and_twin_probe,
        test_world_episode_fixture_pack_integrity,
        test_curriculum_api_controlled_depth_and_eval_isolation,
        test_python_wrappers_tr_parity_and_error_handling,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL_PYTHON_TESTS_OK")
