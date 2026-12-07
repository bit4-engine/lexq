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
