use core::hash::Hasher;
use xxhash_rust::xxh3::Xxh3;

#[derive(Default)]
pub struct IdentityHasher {
    value: u64,
}

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.value
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() == 8 {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(bytes);
            self.value = u64::from_ne_bytes(arr);
        } else {
            let mut h = 0u64;
            for &b in bytes {
                h = h.rotate_left(7) ^ (b as u64);
            }
            self.value = h;
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.value = i;
    }
}

/// Zero-allocation streaming `xxh3_64` fingerprint of a prompt:
/// trims outer ASCII whitespace, collapses inner ASCII whitespace runs to single `b' '`,
/// preserves case and punctuation, and feeds `[u8; 256]` stack chunks into `Xxh3`.
pub fn prompt_fingerprint(prompt: &str) -> u64 {
    let bytes = prompt.as_bytes();
    let mut start = 0usize;
    let mut end = bytes.len();
    while start < end && is_ascii_ws(bytes[start]) {
        start += 1;
    }
    while end > start && is_ascii_ws(bytes[end - 1]) {
        end -= 1;
    }

    let mut hasher = Xxh3::new();
    let mut buf = [0u8; 256];
    let mut len = 0usize;
    let mut in_ws = false;

    for &b in &bytes[start..end] {
        if is_ascii_ws(b) {
            if !in_ws {
                in_ws = true;
                buf[len] = b' ';
                len += 1;
                if len == buf.len() {
                    hasher.update(&buf);
                    len = 0;
                }
            }
        } else {
            in_ws = false;
            buf[len] = b;
            len += 1;
            if len == buf.len() {
                hasher.update(&buf);
                len = 0;
            }
        }
    }
    if len > 0 {
        hasher.update(&buf[..len]);
    }
    hasher.digest()
}

/// Latin-diacritic-folded, lowercased, and ASCII-whitespace-collapsed `xxh3_64` used for aliases & normalization.
/// Pure ASCII inputs produce hashes identical byte-for-byte to ASCII lowercasing.
pub fn norm_xxh3_64(text: &str) -> u64 {
    let trimmed = text.trim_matches(|c: char| c.is_ascii_whitespace());

    let mut hasher = Xxh3::new();
    let mut buf = [0u8; 256];
    let mut len = 0usize;
    let mut in_ws = false;

    let mut push_slice = |bytes: &[u8]| {
        for &b in bytes {
            buf[len] = b;
            len += 1;
            if len == buf.len() {
                hasher.update(&buf);
                len = 0;
            }
        }
    };

    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            if !in_ws {
                in_ws = true;
                push_slice(b" ");
            }
            continue;
        }
        in_ws = false;
        if ch.is_ascii() {
            push_slice(&[ch as u8].map(|b| b.to_ascii_lowercase()));
        } else if let Some(rep) = crate::text::fold_latin_char(ch) {
            push_slice(rep.as_bytes());
        } else {
            let mut tmp = [0u8; 4];
            let enc = ch.encode_utf8(&mut tmp);
            push_slice(enc.as_bytes());
        }
    }
    if len > 0 {
        hasher.update(&buf[..len]);
    }
    hasher.digest()
}

#[inline]
const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}
