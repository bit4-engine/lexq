# `WorldEpisode` Stage 2D v2 Fixture Pack (`world_episode_stage2d_v2`)

Clean, versioned, audited reference pack addressing all 5 findings from the Stage 2D 7-stage oracle audit while keeping both `fixtures/world_episode_v1/` and `fixtures/world_episode_stage2d_v1/` **100% frozen and untouched**.

## New Guarantees in `stage2d_v2`

- **0 missing `SpanTarget::Event` spans across ALL families & siblings:** Every `transfer` (`converse`, `role_swap`, `polarity_flip`, `coref`) and `order_before` (`unsat_core`) sibling now emits full `SpanTarget::Event`, entity, and role byte spans on both EN and TR surfaces.
- **Balanced `step=0` openings + explicit `SpanTarget::Fact(fid)` spans:** `opening_style_diversity: true` rotates initial `owner` and `gate_level` sentences across 6 agent-fronted & object-fronted/passive styles (EN + TR), each anchored by a verbatim `SpanTarget::Fact(fid)` byte span (no `". "` splitting required even with `"Dr. Selin"`).
- **Variable-length / multiword entities & orthogonal overlap axis:** `multiword_entity_rate: 0.45` introduces titled 2-word actors (`Dr. Selin`, `Captain Burak` / `Kaptan Burak`, etc.) plus 1-word and 3-word objects with clean Turkish case suffixes. `entity_name_overlap_rate: 0.15` independently controls realistic substring/shared-head-noun disambiguation pairs (`0.0` guarantees zero collisions).
- **100% sentence + entity span coverage & masked-view audit parity:** Every opening sentence (`step=0` in `dag_controlled`, `CompositionalWorld`, and `MultiAgentObserver`), dynamic event, **and** non-event note (`bitemporal_note`, `external_report`) carries verbatim `SpanTarget::Fact` / `Event` / `SourceEvidence` spans plus canonical/inflected `SpanTarget::Entity` spans. `masked_view(SURFACES_AND_SPANS)` preserves all span supervision while passing `audit_world_episode`.
- **Diversified overlays & TR grammar:** Visibility clauses, evidential prefixes, bitemporal notes, and external reports each rotate across 3–4 EN/TR templates (preserving `order_perm` BoW identity); `q_agent_belief` uses proper Turkish genitives (`"Bruno'nun görüşüne göre"`, `"Kaptan Melis'in tahminine göre"`).
- **Query paraphrase diversity:** `query_paraphrase_diversity: true` rotates `final_state`, `agent_belief`, `bitemporal_as_of` (preserving exact numeric step tokens), and `epistemic_status` questions across 4–6 EN and TR paraphrases.
- **Exact parity with `generate_curriculum_episodes`:** `manifest.json` records the full `curriculum_spec` including explicit `bitemporal_note_rate: 0.25`, `external_report_rate: 0.25`, and `evidential_prefix_rate: 0.30`.
- **Zero sibling signature leakage:** `group_overlap == 0`, `compound_overlap == 0`, and `all_episode_compound_overlap == 0`.

## Regenerate

```bash
lexq-cli episode-fixture-pack --stage2d-v2 --out-dir ./fixtures/world_episode_stage2d_v2 --seed 2028
```

See [WORLD_EPISODE_INTEGRATION_SPEC.md](../../docs/WORLD_EPISODE_INTEGRATION_SPEC.md) and [MAYA_INTEGRATION_HANDOFF.md](../../docs/MAYA_INTEGRATION_HANDOFF.md).
