use std::fs;
use std::path::PathBuf;

use bytemuck::bytes_of;
use xxhash_rust::xxh3::xxh3_64;

use lexq_core::pack::schema::{PackHeader, SectionEntry};
use lexq_core::{KnowledgePack, PackError};
use lexq_ingest::{IngestConfig, run_ingest};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/fixtures")
}

fn temp_pack_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("lexq_test_{}_{}.bin", std::process::id(), name))
}

#[test]
fn test_m2_ingest_and_pack_open() {
    let out = temp_pack_path("valid");
    let _ = fs::remove_file(&out);

    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(fixtures_dir().join("wiki_leads_mini.jsonl.zst")),
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert!(stats.entity_count >= 20);
    assert!(stats.claim_count >= 40);
    assert_eq!(stats.wiki_doc_count, 10);
    assert!(stats.wiki_sent_count >= 25);

    let pack = KnowledgePack::open(&out).unwrap();
    assert_eq!(pack.entities().len() as u64, stats.entity_count);
    assert_eq!(pack.wiki_docs().len() as u64, stats.wiki_doc_count);

    let _ = fs::remove_file(&out);
    let _ = fs::remove_file(out.with_file_name("pack_stats.json"));
}

#[test]
fn test_m3_full_5source_ingest_and_flags() {
    let out = temp_pack_path("m3_full");
    let _ = fs::remove_file(&out);

    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(fixtures_dir().join("wiki_leads_mini.jsonl.zst")),
        wordnet_dir: Some(fixtures_dir().join("wordnet_mini")),
        kaikki_path: Some(fixtures_dir().join("kaikki_mini.jsonl.zst")),
        conceptnet_path: Some(fixtures_dir().join("conceptnet_mini.csv.gz")),
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert!(stats.wn_synset_count >= 18);
    assert!(stats.kaikki_entry_count >= 12);
    assert_eq!(stats.cn_edge_count, 10); // 12 raw rows minus 1 non-EN & 1 low-weight

    let pack = KnowledgePack::open(&out).unwrap();
    assert_eq!(pack.wn_synsets().len() as u64, stats.wn_synset_count);
    assert_eq!(pack.kaikki_entries().len() as u64, stats.kaikki_entry_count);
    assert_eq!(pack.cn_edges().len() as u64, stats.cn_edge_count);

    let _ = fs::remove_file(&out);
    let _ = fs::remove_file(out.with_file_name("pack_stats.json"));
}

fn resign_pack_payload(bytes: &mut [u8]) {
    let sum = xxh3_64(&bytes[128..]);
    let mut hdr: PackHeader = *bytemuck::from_bytes(&bytes[..128]);
    hdr.payload_xxh3_64 = sum;
    bytes[..128].copy_from_slice(bytes_of(&hdr));
}

#[test]
fn test_pack_corruption_matrix_zero_panics() {
    let valid_path = temp_pack_path("corrupt_base");
    let cfg = IngestConfig {
        out_path: valid_path.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(fixtures_dir().join("wiki_leads_mini.jsonl.zst")),
        ..IngestConfig::default()
    };
    run_ingest(&cfg).unwrap();
    let orig = fs::read(&valid_path).unwrap();

    // 1. Truncated < 128 B
    let p_trunc = temp_pack_path("trunc");
    fs::write(&p_trunc, &orig[..64]).unwrap();
    assert_eq!(KnowledgePack::open(&p_trunc).unwrap_err(), PackError::TooSmall);
    let _ = fs::remove_file(&p_trunc);

    // 2. Bad magic
    let mut bad_magic = orig.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    let p = temp_pack_path("bad_magic");
    fs::write(&p, &bad_magic).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::BadMagic);
    let _ = fs::remove_file(&p);

    // 3. Unsupported version
    let mut bad_ver = orig.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    let p = temp_pack_path("bad_ver");
    fs::write(&p, &bad_ver).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::UnsupportedVersion);
    let _ = fs::remove_file(&p);

    // 4. Wrong endian
    let mut bad_end = orig.clone();
    bad_end[8..12].copy_from_slice(&0x0403_0201u32.to_le_bytes());
    let p = temp_pack_path("bad_end");
    fs::write(&p, &bad_end).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::UnsupportedEndianness);
    let _ = fs::remove_file(&p);

    // 5. Checksum mismatch
    let mut bad_sum = orig.clone();
    let last = bad_sum.len() - 1;
    bad_sum[last] ^= 0xFF;
    let p = temp_pack_path("bad_sum");
    fs::write(&p, &bad_sum).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::ChecksumMismatch);
    let _ = fs::remove_file(&p);

    // 6. Overlapping sections (re-signed so validation reaches section checks)
    let mut overlap = orig.clone();
    let mut sec1: SectionEntry = *bytemuck::from_bytes(&overlap[128 + 32..128 + 64]);
    let sec0: SectionEntry = *bytemuck::from_bytes(&overlap[128..128 + 32]);
    sec1.offset = ((sec0.offset + 8) / 8) * 8; // overlaps StringArena while staying 8-byte aligned
    overlap[128 + 32..128 + 64].copy_from_slice(bytes_of(&sec1));
    resign_pack_payload(&mut overlap);
    let p = temp_pack_path("overlap");
    fs::write(&p, &overlap).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::OverlappingSections);
    let _ = fs::remove_file(&p);

    // 7. Misaligned section (re-signed)
    let mut misalign = orig.clone();
    let mut sec1: SectionEntry = *bytemuck::from_bytes(&misalign[128 + 32..128 + 64]);
    sec1.offset += 1;
    misalign[128 + 32..128 + 64].copy_from_slice(bytes_of(&sec1));
    resign_pack_payload(&mut misalign);
    let p = temp_pack_path("misalign");
    fs::write(&p, &misalign).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::AlignmentMismatch);
    let _ = fs::remove_file(&p);

    // 8. Invalid UTF-8 in StringArena (re-signed)
    let mut bad_utf8 = orig.clone();
    let sec0: SectionEntry = *bytemuck::from_bytes(&bad_utf8[128..128 + 32]);
    // Corrupt inside StringArena (after byte 0 sentinel)
    let arena_off = sec0.offset as usize + 2;
    bad_utf8[arena_off] = 0xFF;
    resign_pack_payload(&mut bad_utf8);
    let p = temp_pack_path("bad_utf8");
    fs::write(&p, &bad_utf8).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::InvalidUtf8);
    let _ = fs::remove_file(&p);

    // 9. Out-of-bounds CSR range (re-signed)
    let mut bad_csr = orig.clone();
    let sec1: SectionEntry = *bytemuck::from_bytes(&bad_csr[128 + 32..128 + 64]);
    let ent0_off = sec1.offset as usize;
    // alias_start is at offset 16 inside EntityRec (u32) -> set to huge value
    bad_csr[ent0_off + 16..ent0_off + 20].copy_from_slice(&999_999u32.to_le_bytes());
    resign_pack_payload(&mut bad_csr);
    let p = temp_pack_path("bad_csr");
    fs::write(&p, &bad_csr).unwrap();
    assert_eq!(KnowledgePack::open(&p).unwrap_err(), PackError::InvalidCsrRange);
    let _ = fs::remove_file(&p);

    let _ = fs::remove_file(&valid_path);
    let _ = fs::remove_file(valid_path.with_file_name("pack_stats.json"));
}

#[test]
fn test_mediawiki_xml_bz2_ingest() {
    use std::io::Write;
    let xml_bz2_path = std::env::temp_dir().join(format!(
        "lexq_test_wiki_{}.xml.bz2",
        std::process::id()
    ));
    let out = temp_pack_path("xml_bz2");
    let _ = fs::remove_file(&xml_bz2_path);
    let _ = fs::remove_file(&out);

    let sample_xml = concat!(
        "<mediawiki>\n",
        "  <page>\n",
        "    <title>Ada Lovelace</title>\n",
        "    <ns>0</ns>\n",
        "    <id>9001</id>\n",
        "    <revision>\n",
        "      <text xml:space=\"preserve\">'''Augusta Ada King, Countess of Lovelace''' (1815&amp;ndash;1852) was an [[English people|English]] mathematician and writer, chiefly known for her work on [[Charles Babbage]]'s proposed mechanical general-purpose computer, the [[Analytical Engine]]. She was the first to recognise that the machine had applications beyond pure calculation, and to have published the first algorithm intended to be carried out by such a machine. As a result, she is often regarded as the first computer programmer in history &lt;ref&gt;Ref note&lt;/ref&gt; and wrote extensive notes on computation theory, mathematical tables, symbolic manipulation, music synthesis, and scientific notation for future engineers across Europe. Her correspondence with Babbage remains one of the foundational primary sources in the early history of computing and formal algorithmic reasoning.\n\n== Early life ==\nLater section text ignored.</text>\n",
        "    </revision>\n",
        "  </page>\n",
        "  <page>\n",
        "    <title>Talk:Ada Lovelace</title>\n",
        "    <ns>1</ns>\n",
        "    <id>9002</id>\n",
        "    <revision><text>Non-main namespace must be skipped.</text></revision>\n",
        "  </page>\n",
        "</mediawiki>\n"
    );

    {
        let f = fs::File::create(&xml_bz2_path).unwrap();
        let mut enc = bzip2::write::BzEncoder::new(f, bzip2::Compression::fast());
        enc.write_all(sample_xml.as_bytes()).unwrap();
        enc.finish().unwrap();
    }

    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(xml_bz2_path.clone()),
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert_eq!(stats.wiki_doc_count, 1);

    let pack = KnowledgePack::open(&out).unwrap();
    let doc = &pack.wiki_docs()[0];
    let title = pack.str_at(doc.title);
    assert_eq!(title, "Ada Lovelace");
    let first_sent = pack.str_at(pack.wiki_sents()[doc.sent_start as usize].text);
    assert!(first_sent.contains("English mathematician"));
    assert!(!first_sent.contains("<ref>"));

    let _ = fs::remove_file(&xml_bz2_path);
    let _ = fs::remove_file(&out);
    let _ = fs::remove_file(out.with_file_name("pack_stats.json"));
}

#[test]
fn test_wikidata_topk_and_strict_enwiki_filter() {
    let jsonl_path = std::env::temp_dir().join(format!(
        "lexq_test_topk_{}.jsonl",
        std::process::id()
    ));
    let out = temp_pack_path("topk");
    let _ = fs::remove_file(&jsonl_path);
    let _ = fs::remove_file(&out);

    // 1. High sitelinks (100) WITHOUT enwiki -> MUST be rejected (strict AND rule)
    // 2. Has enwiki BUT sitelinks = 5 < min_sitelinks (20) -> MUST be rejected
    // 3..6. Valid enwiki + sitelinks >= 20, highest sitelinks appearing LAST in stream (Top-K test)
    let lines = [
        r#"{"id":"Q10","labels":{"en":{"value":"NoEnwikiItem"}},"sitelinks":{"frwiki":{"title":"NoEnwiki"},"dewiki":{"title":"NoEnwiki"},"eswiki":{"title":"NoEnwiki"}},"sitelinks_count":100,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5"}}}}]}}"#,
        r#"{"id":"Q11","labels":{"en":{"value":"LowSitelinksItem"}},"sitelinks":{"enwiki":{"title":"LowSitelinksItem"}},"sitelinks_count":5,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5"}}}}]}}"#,
        r#"{"id":"Q20","labels":{"en":{"value":"MediumAlpha"}},"sitelinks":{"enwiki":{"title":"MediumAlpha"}},"sitelinks_count":25,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5"}}}}]}}"#,
        r#"{"id":"Q21","labels":{"en":{"value":"MediumBeta"}},"sitelinks":{"enwiki":{"title":"MediumBeta"}},"sitelinks_count":30,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5"}}}}]}}"#,
        r#"{"id":"Q22","labels":{"en":{"value":"TopGamma"}},"sitelinks":{"enwiki":{"title":"TopGamma"}},"sitelinks_count":180,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5"}}}}]}}"#,
        r#"{"id":"Q23","labels":{"en":{"value":"TopDelta"}},"sitelinks":{"enwiki":{"title":"TopDelta"}},"sitelinks_count":150,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q5"}}}}]}}"#,
    ];
    fs::write(&jsonl_path, lines.join("\n")).unwrap();

    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(jsonl_path.clone()),
        min_sitelinks: 20,
        max_entities: 2,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert_eq!(stats.entity_count, 2);

    let pack = KnowledgePack::open(&out).unwrap();
    let qids: Vec<u64> = pack.entities().iter().map(|e| e.qid_num).collect();
    // Q22 (180) and Q23 (150) must win despite appearing after Q20/Q21, sorted ascending by QID
    assert_eq!(qids, vec![22, 23]);

    let _ = fs::remove_file(&jsonl_path);
    let _ = fs::remove_file(&out);
    let _ = fs::remove_file(out.with_file_name("pack_stats.json"));
}

#[test]
fn test_wiki_lead_utf8_multibyte_boundary_zero_panic() {
    // Place multi-byte '×' (U+00D7, 2 bytes) and '—' (U+2014, 3 bytes) right across byte 1800
    for pad in 1796..=1803 {
        let mut s = "A simple declarative English sentence. ".repeat(48);
        if s.len() > pad {
            s.truncate(pad);
        } else {
            while s.len() < pad {
                s.push('a');
            }
        }
        s.push('×');
        s.push_str(" Extra sentence reaching past 1800 bytes — end.");
        let _ = lexq_ingest::wiki::clean_wiki_lead(&s);
    }

    // BUG A7: Nested [[File:... [[inner]] ...]] must strip completely without dangling ']]'
    let nested = concat!(
        "[[File:Eiffel_Tower.jpg|thumb|View of [[Paris]] seen from the [[Seine]] in 1889]] ",
        "The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars in Paris, France. ",
        "Constructed between 1887 and 1889, it served as the entrance centerpiece of the 1889 World Fair and remains an iconic cultural monument visited by millions each year."
    );
    let cleaned = lexq_ingest::wiki::clean_wiki_lead(nested).unwrap();
    assert!(!cleaned.contains("]]"), "dangling brackets left: {cleaned}");
    assert!(!cleaned.contains("View of"), "caption leaked: {cleaned}");
}

#[test]
fn test_phase2_ingest_quality_and_telemetry() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("lexq_p2_ingest_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);

    // 1. Unclosed `<` math symbol and abbreviation preservation in wiki cleaner
    let clean_math = lexq_ingest::wiki::clean_wiki_lead(
        "Dr. Jane Smith showed that x < 5 holds across U.S. mountain test stations, e.g. Denver Station Alpha and Cheyenne Ridge. Further field surveys in central Ohio confirmed identical pressure behavior across multiple seasonal calibration runs.",
    )
    .unwrap();
    assert!(clean_math.contains("x < 5"), "lost '< 5': {clean_math}");
    let sents = lexq_ingest::wiki::split_sentences_for_pack(&clean_math);
    assert_eq!(sents.len(), 2, "abbreviation split unexpectedly: {sents:?}");

    // 2. Long >16 KB Infobox XML + Wikidata deprecated/functional dedup + unmapped unit drop + Kaikki form-of drop
    let wd_path = dir.join("wd.jsonl");
    let wd_lines = [
        // Two functional P1082 claims (one deprecated, two normal/preferred), one unmapped unit P2046, plus duplicate QID
        r#"{"id":"Q501","label":"Testland","entity_type":"Q3624078","sitelinks_count":50,"claims":{"P1082":[{"rank":"deprecated","mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+100","unit":"1"}}}},{"rank":"normal","mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+500","unit":"1"}}}},{"rank":"preferred","mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+750","unit":"1"}}}}],"P2046":[{"rank":"normal","mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+99","unit":"http://www.wikidata.org/entity/Q99999999"}}}}]}}"#,
        r#"{"id":"Q501","label":"Testland","entity_type":"Q3624078","sitelinks_count":80,"claims":{"P1082":[{"rank":"preferred","mainsnak":{"datavalue":{"type":"quantity","value":{"amount":"+750","unit":"1"}}}}]}}"#,
    ];
    fs::write(&wd_path, wd_lines.join("\n")).unwrap();

    let pad_box = format!("{{{{Infobox country\n{}\n}}}}", "| note = extra info line\n".repeat(900));
    let xml_bz2 = dir.join("long.xml.bz2");
    let xml_doc = format!(
        "<mediawiki>\n  <page>\n    <title>Testland</title>\n    <ns>0</ns>\n    <id>1</id>\n    <revision>\n      <text xml:space=\"preserve\">{pad_box}\nTestland is a coastal country situated along the northern bay with mild summers and cool winters throughout every season. Its capital harbor serves regional trade routes and scientific stations across the peninsula year round.</text>\n    </revision>\n  </page>\n</mediawiki>\n"
    );
    {
        let f = fs::File::create(&xml_bz2).unwrap();
        let mut enc = bzip2::write::BzEncoder::new(f, bzip2::Compression::fast());
        enc.write_all(xml_doc.as_bytes()).unwrap();
        enc.finish().unwrap();
    }

    let kk_path = dir.join("kk.jsonl");
    let kk_lines = [
        r#"{"lang_code":"en","word":"cats","pos":"noun","senses":[{"tags":["form-of"],"glosses":["plural of cat"]}]}"#,
        r#"{"lang_code":"en","word":"compass","pos":"noun","senses":[{"glosses":["Magnetic instrument showing north."]}]}"#,
    ];
    fs::write(&kk_path, kk_lines.join("\n")).unwrap();

    let out_pack = dir.join("pack.bin");
    let cfg = IngestConfig {
        out_path: out_pack.clone(),
        wikidata_path: Some(wd_path),
        wiki_leads_path: Some(xml_bz2),
        kaikki_path: Some(kk_path),
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert_eq!(stats.entity_count, 1); // Q501 deduplicated
    assert_eq!(stats.claim_count, 1); // Only preferred P1082 kept; unmapped P2046 dropped
    assert_eq!(stats.wiki_doc_count, 1); // >16KB infobox survived
    assert_eq!(stats.dropped_deprecated_claims, 1);
    assert_eq!(stats.dropped_functional_dups, 1);
    assert_eq!(stats.dropped_unmapped_units, 1);
    assert_eq!(stats.kaikki_entry_count, 1); // form-of "cats" dropped
    assert_eq!(stats.dropped_kaikki_form_of, 1);

    let pack = KnowledgePack::open(&out_pack).unwrap();
    assert_eq!(pack.claims()[0].val_a, 750);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_wiki_multi_section_ingest_and_paragraph_flags() {
    use lexq_core::pack::schema::WIKI_SENT_FLAG_PARA_START;
    use std::io::Write;

    let dir = std::env::temp_dir().join(format!("lexq_multisec_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let xml_bz2 = dir.join("multi.xml.bz2");
    let out_pack = dir.join("pack.bin");

    let xml_doc = concat!(
        "<mediawiki>\n",
        "  <page>\n",
        "    <title>Marie Curie</title>\n",
        "    <ns>0</ns>\n",
        "    <id>4201</id>\n",
        "    <revision>\n",
        "      <text xml:space=\"preserve\">'''Marie Curie''' was a Polish and naturalized-French physicist and chemist who conducted pioneering research on radioactivity. She was the first woman to win a [[Nobel Prize]] and remains the only person to win the prize in two different scientific fields.\n\n",
        "== Early career ==\n",
        "In Paris she studied physics and mathematics under demanding laboratory conditions while developing careful measurement techniques for uranium rays. Her systematic experiments with Pierre Curie led directly to the isolation of polonium and radium from pitchblende ore.\n\n",
        "{| class=\"wikitable\"\n",
        "| Year || Discovery || Lab Note\n",
        "|-\n",
        "| 1898 || Polonium || TABLE_MUST_BE_STRIPPED\n",
        "|}\n\n",
        "== Scientific legacy ==\n",
        "During the First World War she established mobile radiography units that brought diagnostic imaging close to field hospitals across France. Her notebooks continue to be studied by historians of physics and chemistry around the world.\n\n",
        "== References ==\n",
        "REF_MUST_BE_EXCLUDED citation placeholder line that should never appear inside the compiled knowledge pack.\n\n",
        "== External links ==\n",
        "EXT_LINK_MUST_BE_EXCLUDED archival portal text.\n",
        "</text>\n",
        "    </revision>\n",
        "  </page>\n",
        "</mediawiki>\n"
    );
    {
        let f = fs::File::create(&xml_bz2).unwrap();
        let mut enc = bzip2::write::BzEncoder::new(f, bzip2::Compression::fast());
        enc.write_all(xml_doc.as_bytes()).unwrap();
        enc.finish().unwrap();
    }

    let cfg = IngestConfig {
        out_path: out_pack.clone(),
        wikidata_path: Some(fixtures_dir().join("wikidata_mini.jsonl.zst")),
        wiki_leads_path: Some(xml_bz2),
        max_wiki_bytes: 4800,
        include_wiki_sections: true,
        min_sitelinks: 3,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert_eq!(stats.wiki_doc_count, 1);

    let pack = KnowledgePack::open(&out_pack).unwrap();
    let doc = &pack.wiki_docs()[0];
    let sents = pack.doc_sents(doc);
    let para_starts = sents
        .iter()
        .filter(|s| (s.flags & WIKI_SENT_FLAG_PARA_START) != 0)
        .count();
    assert!(para_starts >= 2, "expected >= 2 paragraph breaks, got {para_starts}");

    let full_text: String = sents
        .iter()
        .map(|s| pack.str_at(s.text))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(full_text.contains("radioactivity"));
    assert!(full_text.contains("pitchblende ore"));
    assert!(full_text.contains("mobile radiography units"));
    assert!(!full_text.contains("TABLE_MUST_BE_STRIPPED"));
    assert!(!full_text.contains("== Early career =="));
    assert!(!full_text.contains("REF_MUST_BE_EXCLUDED"));
    assert!(!full_text.contains("EXT_LINK_MUST_BE_EXCLUDED"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_tr_multilingual_ingest_and_pack_lang() {
    use lexq_core::Lang;
    use lexq_core::pack::schema::FLAG_LANG_TR;

    let dir = std::env::temp_dir().join(format!("lexq_tr_ingest_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);

    let wd = dir.join("wd_tr.jsonl");
    fs::write(
        &wd,
        concat!(
            r#"{"id":"Q404","labels":{"tr":{"value":"Ankara"}},"aliases":{"tr":[{"value":"Angora"}]},"sitelinks":{"trwiki":{"title":"Ankara"}},"sitelinks_count":80,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q515"}}}}],"P17":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q43"}}}}]}}"#,
            "\n",
            r#"{"id":"Q43","labels":{"tr":{"value":"Türkiye"}},"sitelinks":{"trwiki":{"title":"Türkiye"}},"sitelinks_count":200,"claims":{"P31":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q6256"}}}}],"P36":[{"mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q404"}}}}],"P571":[{"mainsnak":{"datavalue":{"type":"time","value":{"time":"+1923-10-29T00:00:00Z","precision":11}}}}]}}"#,
            "\n"
        ),
    )
    .unwrap();

    let wiki = dir.join("trwiki.jsonl");
    fs::write(
        &wiki,
        concat!(
            r#"{"title":"Ankara","page_id":101,"qid":"Q404","text":"Ankara, Türkiye'nin başkenti ve en kalabalık ikinci şehridir. Anadolu'nun merkezinde yer alan kent tarihi, kültürel ve idari kurumlarıyla öne çıkar. Cumhuriyet'in ilanıyla birlikte hızlı bir kentsel gelişim süreci başlamıştır.\n\n== Tarihçe ==\nAnkara tarih boyunca farklı uygarlıklara ev sahipliği yapmıştır ve modern ulaşım ağlarının kavşak noktasıdır.\n\n== Kaynakça ==\nEXCLUDED_TR_REF kaynak satırı pakete girmemelidir."}"#,
            "\n"
        ),
    )
    .unwrap();

    let kk = dir.join("kk_tr.jsonl");
    fs::write(
        &kk,
        concat!(
            r#"{"lang_code":"tr","word":"hazırla","pos":"verb","senses":[{"glosses":["Bir şeyi kullanıma veya sunuma uygun duruma getirmek."]}]}"#,
            "\n",
            r#"{"lang_code":"tr","word":"pusula","pos":"noun","senses":[{"glosses":["Manyetik iğnesiyle yön bulmaya yarayan araç."]}]}"#,
            "\n"
        ),
    )
    .unwrap();

    let cn = dir.join("cn_tr.tsv");
    fs::write(
        &cn,
        "/a/1\t/r/UsedFor\t/c/tr/pusula\t/c/tr/yön bulma\t{\"weight\":2.0}\n",
    )
    .unwrap();

    let out = dir.join("pack_tr.bin");
    let cfg = IngestConfig {
        out_path: out.clone(),
        wikidata_path: Some(wd),
        wiki_leads_path: Some(wiki),
        kaikki_path: Some(kk),
        conceptnet_path: Some(cn),
        min_sitelinks: 3,
        max_wiki_bytes: 4800,
        include_wiki_sections: true,
        lang: Lang::Tr,
        ..IngestConfig::default()
    };
    let stats = run_ingest(&cfg).unwrap();
    assert_eq!(stats.entity_count, 2);
    assert_eq!(stats.wiki_doc_count, 1);
    assert_eq!(stats.kaikki_entry_count, 2);
    assert_eq!(stats.cn_edge_count, 1);

    let pack = KnowledgePack::open(&out).unwrap();
    assert_eq!(pack.pack_lang(), Lang::Tr);
    assert!((pack.header().flags & FLAG_LANG_TR) != 0);
    assert!(pack.pack_info_json().contains("\"lang\":\"tr\""));
    let doc_text: String = pack
        .doc_sents(&pack.wiki_docs()[0])
        .iter()
        .map(|s| pack.str_at(s.text))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(doc_text.contains("başkenti"));
    assert!(!doc_text.contains("EXCLUDED_TR_REF"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_wiki_tr_capitalized_abbreviations_do_not_split() {
    let tr_text = concat!(
        "Anadolu tarihi incelendiğinde, Örn. Ankara ve İzmir antik çağdan beri yerleşim görmüştür. ",
        "Bu yerleşimler M.Ö. 500 yılında ticaret yollarının kesişim noktası olmuştur. ",
        "Daha sonra M.S. 120 yılında bölgedeki kent ağları genişlemiştir."
    );
    let sents = lexq_ingest::wiki::split_sentences_for_pack(tr_text);
    assert_eq!(sents.len(), 3, "TR abbreviations split mid-sentence: {sents:?}");
    assert!(sents[0].contains("Örn. Ankara"));
    assert!(sents[1].contains("M.Ö. 500"));
    assert!(sents[2].contains("M.S. 120"));

    // UTF-8 multi-byte preceding char + Turkish single-letter initial safety
    let utf8_tr = "Tarihi belgelerde ağa. İkinci cümle burada devam ediyor.";
    let sents_utf8 = lexq_ingest::wiki::split_sentences_for_pack(utf8_tr);
    assert_eq!(sents_utf8.len(), 2, "ağa. must split cleanly: {sents_utf8:?}");

    let tr_initial = "Araştırmacı Ş. Yılmaz bu alandaki ilk kapsamlı derlemeyi hazırladı. Çalışma büyük ilgi gördü.";
    let sents_init = lexq_ingest::wiki::split_sentences_for_pack(tr_initial);
    assert_eq!(sents_init.len(), 2, "Ş. initial must not split: {sents_init:?}");
}
