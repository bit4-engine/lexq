//! Deterministic, zero-dependency Turkish morphology helpers for natural
//! agglutinative suffixation (4-way vowel harmony, Fıstıkçı Şahap consonant
//! assimilation, buffer consonants `y`/`n`/`s`, spoken year/digit endings,
//! common-noun softening, active/passive past conjugation, and safe proper-noun
//! suffix stripping).

use crate::text::tr_to_lowercase;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrVowelClass {
    /// `a`, `ı`, `â`
    BackUnrounded,
    /// `o`, `u`, `û`
    BackRounded,
    /// `e`, `i`, `î`
    FrontUnrounded,
    /// `ö`, `ü`
    FrontRounded,
}

impl TrVowelClass {
    #[inline]
    pub const fn is_front(self) -> bool {
        matches!(self, Self::FrontUnrounded | Self::FrontRounded)
    }

    #[inline]
    pub const fn low_vowel(self) -> char {
        if self.is_front() { 'e' } else { 'a' }
    }

    #[inline]
    pub const fn high_vowel(self) -> char {
        match self {
            Self::BackUnrounded => 'ı',
            Self::BackRounded => 'u',
            Self::FrontUnrounded => 'i',
            Self::FrontRounded => 'ü',
        }
    }
}

#[inline]
const fn is_voiceless_consonant(ch: char) -> bool {
    matches!(ch, 'f' | 's' | 't' | 'k' | 'ç' | 'ş' | 'h' | 'p' | 'x')
}

#[inline]
const fn vowel_class_of(ch: char) -> Option<TrVowelClass> {
    match ch {
        'a' | 'ı' | 'â' => Some(TrVowelClass::BackUnrounded),
        'o' | 'u' | 'û' => Some(TrVowelClass::BackRounded),
        'e' | 'i' | 'î' => Some(TrVowelClass::FrontUnrounded),
        'ö' | 'ü' => Some(TrVowelClass::FrontRounded),
        _ => None,
    }
}

/// Classifies the final spoken syllable of a Turkish word, proper noun, or numeral.
/// Returns `(vowel_class, ends_with_vowel, ends_with_voiceless_consonant)`.
pub fn classify_final_phonology(word: &str) -> (TrVowelClass, bool, bool) {
    let trimmed = word.trim();
    if trimmed.is_empty() {
        return (TrVowelClass::FrontUnrounded, false, false);
    }

    // Handle trailing decimal/integer digits using Turkish spoken number endings.
    if let Some(last_ch) = trimmed.chars().next_back()
        && last_ch.is_ascii_digit()
    {
        let digits: String = trimmed
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        return classify_digits_phonology(&digits);
    }

    let lower = tr_to_lowercase(trimmed);
    let last_word = lower.split_whitespace().last().unwrap_or(lower.as_str());

    // Spoken Turkish phonology for foreign proper nouns with silent final 'e' or '-x' (/ks/).
    match last_word {
        "alice" | "beatrice" | "maurice" | "grace" | "chase" | "kate" | "jake" | "blake" => {
            return (TrVowelClass::FrontUnrounded, false, true);
        }
        "bruce" | "luke" => return (TrVowelClass::BackRounded, false, true),
        "mike" => return (TrVowelClass::BackUnrounded, false, true),
        "claire" | "jane" | "steve" | "dave" | "george" => {
            return (TrVowelClass::FrontUnrounded, false, false);
        }
        "charles" | "james" => return (TrVowelClass::FrontUnrounded, false, true),
        "felix" | "alex" => return (TrVowelClass::FrontUnrounded, false, true),
        "max" => return (TrVowelClass::BackUnrounded, false, true),
        _ => {}
    }

    let last_alpha = last_word.chars().rev().find(|c| c.is_alphabetic());
    let ends_vowel = last_alpha.is_some_and(|c| vowel_class_of(c).is_some());
    let ends_voiceless = last_alpha.is_some_and(is_voiceless_consonant);

    // Palatalized Turkish loanword harmony exceptions whose final syllable triggers front harmony.
    let vc = match last_word {
        "saat" | "hayal" | "kalp" | "harf" | "dikkat" | "hakikat" | "sadakat" | "seyahat" => {
            TrVowelClass::FrontUnrounded
        }
        "rol" | "alkol" | "sembol" | "gol" | "petrol" | "kontrol" => TrVowelClass::FrontRounded,
        _ => lower
            .chars()
            .rev()
            .find_map(vowel_class_of)
            .unwrap_or(TrVowelClass::FrontUnrounded),
    };
    (vc, ends_vowel, ends_voiceless)
}

fn classify_digits_phonology(digits: &str) -> (TrVowelClass, bool, bool) {
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        // "sıfır"
        return (TrVowelClass::BackUnrounded, false, false);
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    match last {
        b'1' => (TrVowelClass::FrontUnrounded, false, false), // bir
        b'2' => (TrVowelClass::FrontUnrounded, true, false),  // iki
        b'3' => (TrVowelClass::FrontRounded, false, true),    // üç
        b'4' => (TrVowelClass::FrontRounded, false, true),    // dört
        b'5' => (TrVowelClass::FrontUnrounded, false, true),  // beş
        b'6' => (TrVowelClass::BackUnrounded, true, false),   // altı
        b'7' => (TrVowelClass::FrontUnrounded, true, false),  // yedi
        b'8' => (TrVowelClass::FrontUnrounded, false, false), // sekiz
        b'9' => (TrVowelClass::BackRounded, false, false),    // dokuz
        b'0' => {
            let trailing_zeros = trimmed.bytes().rev().take_while(|&b| b == b'0').count();
            if trailing_zeros >= 6 {
                // milyon / milyar
                (TrVowelClass::BackRounded, false, false)
            } else if trailing_zeros >= 3 {
                // bin
                (TrVowelClass::FrontUnrounded, false, false)
            } else if trailing_zeros == 2 {
                // yüz
                (TrVowelClass::FrontRounded, false, false)
            } else {
                // tens digit: 10..90
                match trimmed.as_bytes()[trimmed.len() - 2] {
                    b'1' => (TrVowelClass::BackRounded, false, false),   // on
                    b'2' => (TrVowelClass::FrontUnrounded, true, false), // yirmi
                    b'3' => (TrVowelClass::BackRounded, false, false),   // otuz
                    b'4' => (TrVowelClass::BackUnrounded, false, true),  // kırk
                    b'5' => (TrVowelClass::FrontUnrounded, true, false), // elli
                    b'6' => (TrVowelClass::BackUnrounded, false, true),  // altmış
                    b'7' => (TrVowelClass::FrontUnrounded, false, true), // yetmiş
                    b'8' => (TrVowelClass::BackUnrounded, false, false), // seksen
                    b'9' => (TrVowelClass::BackUnrounded, false, false), // doksan
                    _ => (TrVowelClass::BackRounded, false, false),
                }
            }
        }
        _ => (TrVowelClass::FrontUnrounded, false, false),
    }
}

#[inline]
fn count_vowels(lower: &str) -> usize {
    lower.chars().filter(|&c| vowel_class_of(c).is_some()).count()
}

/// Applies Turkish consonant softening (`k->ğ`, `p->b`, `ç->c`, `t->d`) for multi-syllable
/// common nouns taking a vowel-initial suffix. Proper nouns never soften in spelling.
fn soften_final_consonant(word: &str, proper: bool) -> String {
    if proper {
        return word.to_owned();
    }
    let lower = tr_to_lowercase(word);
    let last_word = lower.split_whitespace().last().unwrap_or(lower.as_str());
    if count_vowels(last_word) < 2 {
        return word.to_owned();
    }
    // Common non-softening loanwords and `-t`/`-k` nouns in Turkish.
    const NO_SOFTEN: &[&str] = &[
        "saat", "hayat", "sanat", "devlet", "millet", "hukuk", "ahlak", "evrak", "merak",
        "emlak", "ittifak", "blok", "sepet", "bilet", "paket", "ceket", "tablet", "roket",
        "şerit", "anket", "etiket", "dikkat", "hakikat", "sadakat", "seyahat", "rozet",
        "kaset", "palet",
    ];
    if NO_SOFTEN.contains(&last_word) {
        return word.to_owned();
    }
    let mut chars: Vec<char> = word.chars().collect();
    if let Some(last) = chars.last_mut() {
        let rep = match *last {
            'k' => Some('ğ'),
            'p' => Some('b'),
            'ç' => Some('c'),
            't' => Some('d'),
            _ => None,
        };
        if let Some(r) = rep {
            *last = r;
        }
    }
    chars.into_iter().collect()
}

#[inline]
fn append_sep(out: &mut String, proper: bool) {
    if proper {
        out.push('\'');
    }
}

/// Genitive (`-nın/-nin/-nun/-nün` or `-ın/-in/-un/-ün`).
/// Examples: `Ankara -> Ankara'nın`, `İstanbul -> İstanbul'un`, `İzmir -> İzmir'in`, `1923 -> 1923'ün`.
pub fn tr_genitive(word: &str, proper: bool) -> String {
    let base = word.trim();
    if base.is_empty() {
        return String::new();
    }
    let (vc, ends_vowel, _) = classify_final_phonology(base);
    let mut out = if !ends_vowel {
        soften_final_consonant(base, proper)
    } else {
        base.to_owned()
    };
    append_sep(&mut out, proper);
    if ends_vowel {
        out.push('n');
    }
    out.push(vc.high_vowel());
    out.push('n');
    out
}

/// Returns `true` when a multi-word common noun ends in a 3rd-person possessive suffix
/// (e.g. `kasa odası`, `toplantı salonu`, `ana bina` excluded) requiring buffer `n` before
/// locative/dative/ablative suffixes (`kasa odasında`, `kasa odasına`, `kasa odasından`).
#[inline]
fn needs_possessive_n_buffer(word: &str, proper: bool) -> bool {
    if proper {
        return false;
    }
    let lower = tr_to_lowercase(word);
    let mut parts = lower.split_whitespace();
    let Some(first) = parts.next() else {
        return false;
    };
    let Some(last) = parts.last() else {
        return false;
    };
    let _ = first;
    matches!(
        last,
        "odası" | "salonu" | "binası" | "alanı" | "bölümü" | "kapısı" | "deposu" | "merkezi"
    )
}

/// Locative (`-da/-de/-ta/-te`, or `-nda/-nde` after 3rd-person possessive compounds).
/// Examples: `Ankara -> Ankara'da`, `Paris -> Paris'te`, `1923 -> 1923'te`, `kasa odası -> kasa odasında`.
pub fn tr_locative(word: &str, proper: bool) -> String {
    let base = word.trim();
    if base.is_empty() {
        return String::new();
    }
    let (vc, _, ends_voiceless) = classify_final_phonology(base);
    let mut out = base.to_owned();
    append_sep(&mut out, proper);
    if needs_possessive_n_buffer(base, proper) {
        out.push('n');
        out.push('d');
    } else {
        out.push(if ends_voiceless { 't' } else { 'd' });
    }
    out.push(vc.low_vowel());
    out
}

/// Ablative (`-dan/-den/-tan/-ten`).
/// Examples: `Ankara -> Ankara'dan`, `Paris -> Paris'ten`, `1923 -> 1923'ten`.
pub fn tr_ablative(word: &str, proper: bool) -> String {
    let mut out = tr_locative(word, proper);
    if !out.is_empty() {
        out.push('n');
    }
    out
}

/// Dative (`-ya/-ye`, `-a/-e`, or `-na/-ne` after 3rd-person possessive compounds).
/// Examples: `Ankara -> Ankara'ya`, `İstanbul -> İstanbul'a`, `kasa odası -> kasa odasına`.
pub fn tr_dative(word: &str, proper: bool) -> String {
    let base = word.trim();
    if base.is_empty() {
        return String::new();
    }
    let (vc, ends_vowel, _) = classify_final_phonology(base);
    let mut out = if !ends_vowel {
        soften_final_consonant(base, proper)
    } else {
        base.to_owned()
    };
    append_sep(&mut out, proper);
    if needs_possessive_n_buffer(base, proper) {
        out.push('n');
    } else if ends_vowel {
        out.push('y');
    }
    out.push(vc.low_vowel());
    out
}

/// Accusative (`-yı/-yi/-yu/-yü` or `-ı/-i/-u/-ü`).
/// Examples: `Ankara -> Ankara'yı`, `İstanbul -> İstanbul'u`, `kitap -> kitabı`, `ekmek -> ekmeği`.
pub fn tr_accusative(word: &str, proper: bool) -> String {
    let base = word.trim();
    if base.is_empty() {
        return String::new();
    }
    let (vc, ends_vowel, _) = classify_final_phonology(base);
    let mut out = if !ends_vowel {
        soften_final_consonant(base, proper)
    } else {
        base.to_owned()
    };
    append_sep(&mut out, proper);
    if ends_vowel {
        out.push('y');
    }
    out.push(vc.high_vowel());
    out
}

/// Comitative/instrumental (`-la/-le` or `-yla/-yle`).
/// Examples: `Ahmet -> Ahmet'le`, `Ayşe -> Ayşe'yle`, `Can -> Can'la`, `kitap -> kitapla`, `şişe -> şişeyle`.
pub fn tr_comitative(word: &str, proper: bool) -> String {
    let base = word.trim();
    if base.is_empty() {
        return String::new();
    }
    let (vc, ends_vowel, _) = classify_final_phonology(base);
    let mut out = base.to_owned();
    append_sep(&mut out, proper);
    if ends_vowel {
        out.push('y');
    }
    out.push('l');
    out.push(vc.low_vowel());
    out
}

/// Plural (`-lar/-ler`).
pub fn tr_plural(word: &str) -> String {
    let base = word.trim();
    if base.is_empty() {
        return String::new();
    }
    let (vc, _, _) = classify_final_phonology(base);
    let mut out = base.to_owned();
    out.push('l');
    out.push(vc.low_vowel());
    out.push('r');
    out
}

/// Active simple past (3rd person singular `-dı/-di/-du/-dü/-tı/-ti/-tu/-tü`).
pub fn tr_active_past(verb_stem: &str) -> String {
    let stem = verb_stem.trim();
    if stem.is_empty() {
        return String::new();
    }
    let (vc, _, ends_voiceless) = classify_final_phonology(stem);
    let mut out = stem.to_owned();
    out.push(if ends_voiceless { 't' } else { 'd' });
    out.push(vc.high_vowel());
    out
}

/// Passive simple past (3rd person singular) for curated action-transitive Turkish stems,
/// with vowel-harmony fallback for stems not listed explicitly.
pub fn tr_passive_past(verb_stem: &str) -> String {
    let stem = verb_stem.trim();
    if stem.is_empty() {
        return String::new();
    }
    let low = tr_to_lowercase(stem);
    let exact = match low.as_str() {
        "kes" => Some("kesildi"),
        "hazırla" => Some("hazırlandı"),
        "onar" => Some("onarıldı"),
        "incele" => Some("incelendi"),
        "temizle" => Some("temizlendi"),
        "taşı" => Some("taşındı"),
        "ölç" => Some("ölçüldü"),
        "boya" => Some("boyandı"),
        "yaz" => Some("yazıldı"),
        "çiz" => Some("çizildi"),
        "topla" => Some("toplandı"),
        "paketle" => Some("paketlendi"),
        "düzenle" => Some("düzenlendi"),
        "kaydet" => Some("kaydedildi"),
        "kontrol et" => Some("kontrol edildi"),
        "test et" => Some("test edildi"),
        "inşa et" => Some("inşa edildi"),
        "tamir et" => Some("tamir edildi"),
        "pişir" => Some("pişirildi"),
        "dik" => Some("dikildi"),
        "sür" => Some("sürüldü"),
        "kur" => Some("kuruldu"),
        "aç" => Some("açıldı"),
        "kapat" => Some("kapatıldı"),
        "gönder" => Some("gönderildi"),
        "oku" => Some("okundu"),
        "üret" => Some("üretildi"),
        "işle" => Some("işlendi"),
        "tasarla" => Some("tasarlandı"),
        "güncelle" => Some("güncellendi"),
        "yıka" => Some("yıkandı"),
        "sırala" => Some("sıralandı"),
        "imzala" => Some("imzalandı"),
        "kopyala" => Some("kopyalandı"),
        "işaretle" => Some("işaretlendi"),
        "arşivle" => Some("arşivlendi"),
        "filtrele" => Some("filtrelendi"),
        "etiketle" => Some("etiketlendi"),
        "mühürle" => Some("mühürlendi"),
        "doğrula" => Some("doğrulandı"),
        _ => None,
    };
    if let Some(form) = exact {
        return form.to_owned();
    }
    if let Some(prefix) = stem.strip_suffix(" et") {
        return format!("{prefix} edildi");
    }
    let (vc, ends_vowel, _) = classify_final_phonology(stem);
    let mut out = if !ends_vowel {
        soften_final_consonant(stem, false)
    } else {
        stem.to_owned()
    };
    let last_ch = tr_to_lowercase(stem).chars().next_back();
    if ends_vowel {
        out.push('n');
    } else if last_ch == Some('l') {
        out.push(vc.high_vowel());
        out.push('n');
    } else {
        out.push(vc.high_vowel());
        out.push('l');
    }
    out.push('d');
    out.push(vc.high_vowel());
    out
}

/// Strips a Turkish case suffix attached via apostrophe (`'` or `’`) to a proper noun or numeral.
/// Returns the original slice untouched when the suffix is not a known Turkish case ending.
pub fn tr_strip_proper_suffix(s: &str) -> &str {
    let trimmed = s.trim();
    let split_pos = trimmed.rfind('\'').or_else(|| trimmed.rfind('’'));
    let Some(idx) = split_pos else {
        return trimmed;
    };
    let sep_len = trimmed[idx..].chars().next().map(char::len_utf8).unwrap_or(1);
    let stem = trimmed[..idx].trim_end();
    let suffix = tr_to_lowercase(trimmed[idx + sep_len..].trim());
    if stem.is_empty() {
        return trimmed;
    }
    const KNOWN_SUFFIXES: &[&str] = &[
        "da", "de", "ta", "te", "dan", "den", "tan", "ten", "nın", "nin", "nun", "nün", "ın",
        "in", "un", "ün", "ya", "ye", "a", "e", "yı", "yi", "yu", "yü", "ı", "i", "u", "ü",
        "la", "le", "yla", "yle", "daki", "deki", "taki", "teki",
    ];
    if KNOWN_SUFFIXES.contains(&suffix.as_str()) {
        stem
    } else {
        trimmed
    }
}
