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

/// Lowercased + ASCII-whitespace-collapsed `xxh3_64` used for aliases & normalization.
pub fn norm_xxh3_64(text: &str) -> u64 {
    let bytes = text.as_bytes();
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
            buf[len] = b.to_ascii_lowercase();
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

#[inline]
const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}
