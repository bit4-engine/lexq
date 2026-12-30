use lexq_core::pack::ClaimRec;
use lexq_core::units::{parse_decimal_rational, parse_unit, scale_only_to_si_rational, to_si_rational};
use lexq_core::{
    DateError, SplitMix64, completed_years, contains_word_bounded_folded,
    contains_word_bounded_str, count_sentences_bytes, count_words_bytes, days_from_civil,
    find_word_bounded_unique, fold_latin_to_ascii_lower, has_forbidden_tag, indefinite_article,
    is_valid_en_text, norm_xxh3_64, prompt_fingerprint,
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
    assert_eq!(indefinite_article("Éclair", None), "an");
    assert_eq!(indefinite_article("İstanbul", None), "an");
    assert_eq!(indefinite_article("Österreich", None), "an");
    assert_eq!(indefinite_article("Łódź", None), "a");
    assert_eq!(indefinite_article("Škoda", None), "a");
}

#[test]
fn test_latin_extended_a_folding_boundaries_and_anti_swamp() {
    // 1. Short proper nouns and EN prose with Latin-1 + Latin Extended-A diacritics pass
    for proper in [
        "München",
        "François",
        "København",
        "Łódź",
        "Dvořák",
        "Erdoğan",
        "Zürich",
        "Škoda",
        "Wrocław",
        "İstanbul",
        "Łódź, Wrocław, Gdańsk",
        "Antonín Dvořák",
    ] {
        assert!(is_valid_en_text(proper.as_bytes()), "failed proper noun: {proper}");
    }
    let en_prose = "Antonín Dvořák composed symphonies while visiting Łódź, Zürich, København, and München.";
    assert!(is_valid_en_text(en_prose.as_bytes()));

    // 1b. Scientific & SI unit symbols pass EN allowlist cleanly
    for si in ["12 m²", "5 m³", "470 Ω", "15 µm", "15 μg", "20 °C", "±0.5"] {
        assert!(is_valid_en_text(si.as_bytes()), "failed SI unit text: {si}");
    }

    // 2. Dense non-English paragraphs (>16% non-ASCII Latin with >= 64 letters) & non-Latin scripts fail
    let dense_pl = "Łódź i Wrocław są dużymi miastami gdzie żółć źdźbła łączy się z gęśą jaźnią w każdej części.";
    assert!(!is_valid_en_text(dense_pl.as_bytes()));
    let dense_tr = "İstanbul, Erdoğan ve Çığlık ile Öğün Şölen Güneş Bütün Düşünce Özgürlük Çeşitleri Oluşturur.";
    assert!(!is_valid_en_text(dense_tr.as_bytes()));
    assert!(!is_valid_en_text("Привет Москва".as_bytes()));
    assert!(!is_valid_en_text("مرحبا القاهرة".as_bytes()));

    // 3. Complete Latin diacritic & ligature folding
    assert_eq!(fold_latin_to_ascii_lower("Łódź"), "lodz");
    assert_eq!(fold_latin_to_ascii_lower("Dvořák"), "dvorak");
    assert_eq!(fold_latin_to_ascii_lower("Erdoğan"), "erdogan");
    assert_eq!(fold_latin_to_ascii_lower("İstanbul"), "istanbul");
    assert_eq!(fold_latin_to_ascii_lower("København"), "kobenhavn");
    assert_eq!(fold_latin_to_ascii_lower("Straße"), "strasse");
    assert_eq!(fold_latin_to_ascii_lower("Ægir"), "aegir");
    assert_eq!(fold_latin_to_ascii_lower("Œuvre"), "oeuvre");
    assert_eq!(fold_latin_to_ascii_lower("Þór"), "thor");

    // 4. Unicode word-boundary safety (multi-byte continuation bytes never act as delimiters)
    assert!(!contains_word_bounded_str("Łódź", "d"));
    assert!(!contains_word_bounded_str("Zürich", "r"));
    assert!(contains_word_bounded_str("The city of Łódź is in Poland.", "Łódź"));
    assert!(contains_word_bounded_folded("The city of Łódź is in Poland.", "Lodz"));
    assert_eq!(find_word_bounded_unique("Born in Łódź in 1920.", "d"), None);
    assert!(find_word_bounded_unique("Born in Łódź in 1920.", "Łódź").is_some());

    // 5. Alias normalization hashing folds diacritics while keeping ASCII unchanged
    assert_eq!(norm_xxh3_64("Łódź"), norm_xxh3_64("Lodz"));
    assert_eq!(norm_xxh3_64("Zürich"), norm_xxh3_64("Zurich"));
    assert_eq!(norm_xxh3_64("Dvořák"), norm_xxh3_64("dvorak"));
}

#[test]
fn test_phase1_core_units_text_and_decimals() {
    // Latin Extended-A U+017F and extended HTML/Wiki artifact filtering
    assert!(is_valid_en_text("ſingle".as_bytes()));
    assert_eq!(fold_latin_to_ascii_lower("ſingle"), "single");
    for bad in [
        "1815&ndash;1852",
        "Wait&mdash;what",
        "x &lt; y",
        "'''bold'''",
        "Fact <ref name=\"a\">x</ref>",
        "{| class=\"wikitable\"",
    ] {
        assert!(!is_valid_en_text(bad.as_bytes()), "should reject wiki/html leak: {bad}");
    }

    // Expanded SI units (Omega, A, mol, cd, Hz, V, cm^2, mm^2, cm^3, mm^3)
    for (u_str, expected_canon) in [
        ("Ω", "Ω"),
        ("Ω", "Ω"),
        ("ohm", "Ω"),
        ("kΩ", "kΩ"),
        ("A", "A"),
        ("mA", "mA"),
        ("mol", "mol"),
        ("cd", "cd"),
        ("Hz", "Hz"),
        ("MHz", "MHz"),
        ("V", "V"),
        ("cm²", "cm^2"),
        ("mm²", "mm^2"),
        ("cm³", "cm^3"),
        ("mm³", "mm^3"),
    ] {
        let u = parse_unit(u_str).unwrap_or_else(|e| panic!("failed parsing unit {u_str}: {e:?}"));
        assert_eq!(u.canonical, expected_canon);
    }

    // scale_only_to_si_rational does NOT add +273.15 K offset for degC/degF tolerances
    let deg_c = parse_unit("degC").unwrap();
    let tol_c = scale_only_to_si_rational(1, 1, deg_c).unwrap();
    assert_eq!((tol_c.num, tol_c.den), (1, 1));
    let deg_f = parse_unit("degF").unwrap();
    let tol_f = scale_only_to_si_rational(9, 1, deg_f).unwrap();
    assert_eq!((tol_f.num, tol_f.den), (5, 1));

    // Scientific notation and strict thousands-comma validation
    assert_eq!(parse_decimal_rational("1.5e6").unwrap(), (1_500_000, 1));
    assert_eq!(parse_decimal_rational("2.5E-3").unwrap(), (1, 400));
    assert_eq!(parse_decimal_rational("1,250.5").unwrap(), (2501, 2));
    assert!(parse_decimal_rational("1,2,3").is_err());
    assert!(parse_decimal_rational(",500").is_err());
    assert!(parse_decimal_rational("1.2,3").is_err());
}

#[test]
fn test_lang_tr_text_and_morphology() {
    use lexq_core::tr_morph::{
        tr_ablative, tr_accusative, tr_active_past, tr_dative, tr_genitive, tr_locative,
        tr_passive_past, tr_plural, tr_strip_proper_suffix,
    };
    use lexq_core::{Lang, is_valid_text, tr_to_lowercase};

    assert_eq!(Lang::parse("tr"), Some(Lang::Tr));
    assert_eq!(Lang::parse("türkçe"), Some(Lang::Tr));
    assert_eq!(Lang::parse("en"), Some(Lang::En));
    assert_eq!(tr_to_lowercase("İSTANBUL IŞIK ÇĞÖŞÜ"), "istanbul ışık çğöşü");

    let dense_tr = "İstanbul'un güçlü ışığı çağdaş ölçüm yöntemleriyle değerlendirildi, çünkü çeşitli şehirlerdeki öğrencilerin çalışması önem taşır; ₺250 bütçe ayrıldı.";
    assert!(is_valid_text(dense_tr.as_bytes(), Lang::Tr));
    assert!(!is_valid_text("Merhaba 世界".as_bytes(), Lang::Tr));
    assert!(!is_valid_text("Bağlantı [[Ankara]]".as_bytes(), Lang::Tr));

    assert_eq!(tr_genitive("Ankara", true), "Ankara'nın");
    assert_eq!(tr_genitive("İstanbul", true), "İstanbul'un");
    assert_eq!(tr_genitive("İzmir", true), "İzmir'in");
    assert_eq!(tr_genitive("1923", true), "1923'ün");

    assert_eq!(tr_locative("Ankara", true), "Ankara'da");
    assert_eq!(tr_locative("Paris", true), "Paris'te");
    assert_eq!(tr_locative("1923", true), "1923'te");
    assert_eq!(tr_locative("1920", true), "1920'de");
    assert_eq!(tr_locative("2000", true), "2000'de");

    assert_eq!(tr_ablative("Ankara", true), "Ankara'dan");
    assert_eq!(tr_ablative("Paris", true), "Paris'ten");
    assert_eq!(tr_dative("Ankara", true), "Ankara'ya");
    assert_eq!(tr_dative("İstanbul", true), "İstanbul'a");
    assert_eq!(tr_dative("İzmir", true), "İzmir'e");

    assert_eq!(tr_accusative("Ankara", true), "Ankara'yı");
    assert_eq!(tr_accusative("İstanbul", true), "İstanbul'u");
    assert_eq!(tr_accusative("kitap", false), "kitabı");
    assert_eq!(tr_accusative("ekmek", false), "ekmeği");
    assert_eq!(tr_plural("elma"), "elmalar");
    assert_eq!(tr_plural("ev"), "evler");

    assert_eq!(tr_active_past("kes"), "kesti");
    assert_eq!(tr_active_past("hazırla"), "hazırladı");
    assert_eq!(tr_active_past("ölç"), "ölçtü");
    assert_eq!(tr_active_past("kontrol et"), "kontrol etti");

    assert_eq!(tr_passive_past("kes"), "kesildi");
    assert_eq!(tr_passive_past("hazırla"), "hazırlandı");
    assert_eq!(tr_passive_past("onar"), "onarıldı");
    assert_eq!(tr_passive_past("ölç"), "ölçüldü");
    assert_eq!(tr_passive_past("kontrol et"), "kontrol edildi");

    assert_eq!(tr_strip_proper_suffix("Ankara'da"), "Ankara");
    assert_eq!(tr_strip_proper_suffix("1923'te"), "1923");
    assert_eq!(tr_strip_proper_suffix("İstanbul'un"), "İstanbul");
    assert_eq!(tr_strip_proper_suffix("O'Connor"), "O'Connor");
}

#[test]
fn test_tr_morph_multiword_loanwords_and_actors() {
    use lexq_core::tr_morph::{
        tr_ablative, tr_accusative, tr_comitative, tr_dative, tr_genitive, tr_locative,
    };

    let obj_cases = [
        ("kırmızı kitap", "kırmızı kitabı"),
        ("pirinç anahtar", "pirinç anahtarı"),
        ("cam şişe", "cam şişeyi"),
        ("gümüş sikke", "gümüş sikkeyi"),
        ("mühürlü mektup", "mühürlü mektubu"),
        ("ahşap pusula", "ahşap pusulayı"),
        ("bakır yüzük", "bakır yüzüğü"),
        ("katlanmış harita", "katlanmış haritayı"),
        ("mavi defter", "mavi defteri"),
        ("çelik saat", "çelik saati"),
        ("kehribar mercek", "kehribar merceği"),
        ("toprak lamba", "toprak lambayı"),
        ("yeşim jeton", "yeşim jetonu"),
        ("demir fener", "demir feneri"),
        ("ipek kese", "ipek keseyi"),
        ("meşe flüt", "meşe flütü"),
    ];
    for (stem, expected) in obj_cases {
        let got = tr_accusative(stem, false);
        assert_eq!(got, expected, "tr_accusative({stem})");
        assert!(!got.contains('\''), "common noun must not have apostrophe: {got}");
    }
    assert_eq!(tr_genitive("çelik saat", false), "çelik saatin");
    assert_eq!(tr_dative("çelik saat", false), "çelik saate");
    assert_eq!(tr_locative("çelik saat", false), "çelik saatte");

    let actor_cases = [
        ("Ahmet", "Ahmet'in", "Ahmet'e", "Ahmet'ten", "Ahmet'te", "Ahmet'le"),
        ("Ayşe", "Ayşe'nin", "Ayşe'ye", "Ayşe'den", "Ayşe'de", "Ayşe'yle"),
        ("Can", "Can'ın", "Can'a", "Can'dan", "Can'da", "Can'la"),
        ("Yusuf", "Yusuf'un", "Yusuf'a", "Yusuf'tan", "Yusuf'ta", "Yusuf'la"),
        ("Ömer", "Ömer'in", "Ömer'e", "Ömer'den", "Ömer'de", "Ömer'le"),
        ("Tarık", "Tarık'ın", "Tarık'a", "Tarık'tan", "Tarık'ta", "Tarık'la"),
        ("İrem", "İrem'in", "İrem'e", "İrem'den", "İrem'de", "İrem'le"),
        ("Bruno", "Bruno'nun", "Bruno'ya", "Bruno'dan", "Bruno'da", "Bruno'yla"),
        ("Ece", "Ece'nin", "Ece'ye", "Ece'den", "Ece'de", "Ece'yle"),
        ("Arda", "Arda'nın", "Arda'ya", "Arda'dan", "Arda'da", "Arda'yla"),
        ("Burak", "Burak'ın", "Burak'a", "Burak'tan", "Burak'ta", "Burak'la"),
        ("Defne", "Defne'nin", "Defne'ye", "Defne'den", "Defne'de", "Defne'yle"),
        ("Kaan", "Kaan'ın", "Kaan'a", "Kaan'dan", "Kaan'da", "Kaan'la"),
        ("Sena", "Sena'nın", "Sena'ya", "Sena'dan", "Sena'da", "Sena'yla"),
        ("Alice", "Alice'in", "Alice'e", "Alice'ten", "Alice'te", "Alice'le"),
        ("Grace", "Grace'in", "Grace'e", "Grace'ten", "Grace'te", "Grace'le"),
        ("Felix", "Felix'in", "Felix'e", "Felix'ten", "Felix'te", "Felix'le"),
    ];
    for (name, gen_exp, dat, abl, loc, com) in actor_cases {
        assert_eq!(tr_genitive(name, true), gen_exp, "gen({name})");
        assert_eq!(tr_dative(name, true), dat, "dat({name})");
        assert_eq!(tr_ablative(name, true), abl, "abl({name})");
        assert_eq!(tr_locative(name, true), loc, "loc({name})");
        assert_eq!(tr_comitative(name, true), com, "com({name})");
    }

    let loc_cases = [
        ("kütüphane", "kütüphanede", "kütüphaneye"),
        ("atölye", "atölyede", "atölyeye"),
        ("arşiv", "arşivde", "arşive"),
        ("istasyon", "istasyonda", "istasyona"),
        ("kasa odası", "kasa odasında", "kasa odasına"),
        ("teras", "terasta", "terasa"),
        ("sığınak", "sığınakta", "sığınağa"),
        ("ek bina", "ek binada", "ek binaya"),
    ];
    for (loc, exp_in, exp_to) in loc_cases {
        assert_eq!(tr_locative(loc, false), exp_in, "loc_in({loc})");
        assert_eq!(tr_dative(loc, false), exp_to, "loc_to({loc})");
    }
}
