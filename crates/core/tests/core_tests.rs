use lexq_core::pack::ClaimRec;
use lexq_core::units::{parse_decimal_rational, parse_unit, to_si_rational};
use lexq_core::{
    DateError, SplitMix64, completed_years, count_sentences_bytes, count_words_bytes,
    days_from_civil, has_forbidden_tag, indefinite_article, is_valid_en_text, prompt_fingerprint,
};

#[test]
fn test_splitmix64_determinism() {
    let mut a = SplitMix64::from_coords(2026, 3, 42, 0);
    let mut b = SplitMix64::from_coords(2026, 3, 42, 0);
    let mut c = SplitMix64::from_coords(2026, 3, 42, 1);
    let seq_a: Vec<u64> = (0..10).map(|_| a.gen_range_u64(100)).collect();
    let seq_b: Vec<u64> = (0..10).map(|_| b.gen_range_u64(100)).collect();
    let seq_c: Vec<u64> = (0..10).map(|_| c.gen_range_u64(100)).collect();
    assert_eq!(seq_a, seq_b);
    assert_ne!(seq_a, seq_c);
    assert!(seq_a.iter().all(|&x| x < 100));
}

#[test]
fn test_prompt_fingerprint_ws_collapse_and_case() {
    let h1 = prompt_fingerprint("  Hello   World\n\tNext  ");
    let h2 = prompt_fingerprint("Hello World Next");
    let h3 = prompt_fingerprint("hello world next");
    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
}

#[test]
fn test_en_allowlist_and_forbidden_tags() {
    assert!(is_valid_en_text("Zürich and José paid €12 — ok…".as_bytes()));
    assert!(!is_valid_en_text("Hello 世界".as_bytes()));
    assert!(!is_valid_en_text("Hello 😀".as_bytes()));
    assert!(!is_valid_en_text("See &amp; more".as_bytes()));
    assert!(!is_valid_en_text("Link [[Paris]]".as_bytes()));
    assert!(!is_valid_en_text("Cite <ref>x</ref>".as_bytes()));

    assert!(has_forbidden_tag(b"Wait <think>hmm</think>"));
    assert!(has_forbidden_tag(b"WAIT <THINKING>"));
    assert!(has_forbidden_tag(b"Answer \\boxed{42}"));
    assert!(has_forbidden_tag(b"Answer \\boxed 42"));
    assert!(!has_forbidden_tag(b"Final answer: 42"));
}

#[test]
fn test_word_and_sentence_counting_rules() {
    // Em/en-dashes split words; hyphens, apostrophes, decimals stay 1 word; pure punct ignored
    assert_eq!(count_words_bytes("Paris—Lyon".as_bytes()), 2);
    assert_eq!(count_words_bytes("Paris–Lyon".as_bytes()), 2);
    assert_eq!(count_words_bytes("well-known don't 3.14 1,250 -- ...".as_bytes()), 4);
    assert_eq!(count_words_bytes("well - known".as_bytes()), 2);

    // Sentence counting excludes decimals, closed abbreviations, multi-period acronyms, initials
    assert_eq!(
        count_sentences_bytes(b"Dr. Smith visited the U.S. at 9 a.m. on Jan. 5, 2026."),
        1
    );
    assert_eq!(
        count_sentences_bytes(b"J. K. Rowling wrote v0.1 notes. That was e.g. clear! Next?"),
        3
    );
    assert_eq!(count_sentences_bytes(b"First sentence... Second! Trailing words"), 3);
    assert_eq!(count_sentences_bytes(b"..."), 0);
}

#[test]
fn test_bce_hinnant_calendar_and_claim_packing() {
    assert_eq!(days_from_civil(0, 1, 1), Err(DateError::ZeroYearForbidden));
    let d_1bce = days_from_civil(-1, 1, 1).unwrap();
    let d_1ce = days_from_civil(1, 1, 1).unwrap();
    assert_eq!(d_1ce - d_1bce, 366);
    assert_eq!(completed_years((-1, 1, 1), (1, 1, 1)).unwrap(), 1);
    assert_eq!(completed_years((1867, 11, 7), (1903, 11, 6)).unwrap(), 35);
    assert_eq!(completed_years((1867, 11, 7), (1903, 11, 7)).unwrap(), 36);

    let packed = ClaimRec::pack_date_iso(-44, 3, 15);
    assert_eq!(ClaimRec::unpack_date_iso(packed), (-44, 3, 15));
}

#[test]
fn test_exact_rational_units() {
    let f = to_si_rational(32, 1, parse_unit("degF").unwrap()).unwrap();
    let c = to_si_rational(0, 1, parse_unit("degC").unwrap()).unwrap();
    let (k_n, k_d) = parse_decimal_rational("273.15").unwrap();
    let k = to_si_rational(k_n, k_d, parse_unit("K").unwrap()).unwrap();
    assert_eq!(f, c);
    assert_eq!(c, k);

    let short_ton = to_si_rational(1, 1, parse_unit("ton").unwrap()).unwrap();
    let metric_tonne = to_si_rational(1, 1, parse_unit("tonne").unwrap()).unwrap();
    let long_ton = to_si_rational(1, 1, parse_unit("long_ton").unwrap()).unwrap();
    assert!(short_ton.le_same_dim(metric_tonne).unwrap());
    assert!(metric_tonne.le_same_dim(long_ton).unwrap());
}

#[test]
fn test_indefinite_article() {
    assert_eq!(indefinite_article("hour", None), "an");
    assert_eq!(indefinite_article("university", None), "a");
    assert_eq!(indefinite_article("FBI", None), "an");
    assert_eq!(indefinite_article("apple", None), "an");
    assert_eq!(indefinite_article("book", None), "a");
}
