// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Castagnoli CRC32C (`Slicing-by-8` 8 KiB L1 LUT), FIPS 180-4 SHA-256,
//! RFC 2104 HMAC-SHA256, and constant-time equality (`0` unsafe, `0` OS I/O, `0` external crates).

use core::hint::black_box;

/// Reflected Castagnoli polynomial (`0x1EDC6F41` bit-reversed).
const CRC32C_POLY_REFLECTED: u32 = 0x82F6_3B78;

const fn build_crc32c_tables_8() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY_REFLECTED;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        t += 1;
    }
    tables
}

/// Compile-time `8 KiB` Slicing-by-8 Castagnoli CRC32C lookup tables.
const CRC32C_TABLES_8: [[u32; 256]; 8] = build_crc32c_tables_8();

/// Reference 1-byte-at-a-time Castagnoli CRC32C update retained for bit-exact parity auditing.
#[must_use]
pub fn crc32c_update_scalar_1b(prev_crc: u32, bytes: &[u8]) -> u32 {
    let mut crc = !prev_crc;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLES_8[0][idx];
    }
    !crc
}

/// Incremental Castagnoli CRC32C update starting from a previous finalized CRC (`0` initially),
/// accelerated via Safe Rust `Slicing-by-8` parallel table lookups.
#[must_use]
pub fn crc32c_update(prev_crc: u32, bytes: &[u8]) -> u32 {
    let mut crc = !prev_crc;
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();

    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32C_TABLES_8[7][(lo & 0xFF) as usize]
            ^ CRC32C_TABLES_8[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES_8[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES_8[4][(lo >> 24) as usize]
            ^ CRC32C_TABLES_8[3][(hi & 0xFF) as usize]
            ^ CRC32C_TABLES_8[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES_8[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES_8[0][(hi >> 24) as usize];
    }

    for &b in rem {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLES_8[0][idx];
    }
    !crc
}

/// Pure-Rust Castagnoli CRC32C checksum.
#[must_use]
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_update(0, bytes)
}

/// FIPS 180-4 SHA-256 initial hash values.
const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// FIPS 180-4 SHA-256 round constants.
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Streaming pure-Rust SHA-256 hasher (zero heap allocation, `u128` bit-count safe).
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len_bytes: u128,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len_bytes: 0,
        }
    }

    /// Total bits ingested so far without `>= 2 EiB` `u64` wraparound.
    #[must_use]
    pub const fn total_bits(&self) -> u128 {
        self.total_len_bytes << 3
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len_bytes = self.total_len_bytes.saturating_add(data.len() as u128);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            compress_block(&mut self.state, &block);
            self.buf_len = 0;
            data = &data[need..];
        }

        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("slice length >= 64");
            compress_block(&mut self.state, block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[must_use]
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len_u128 = self.total_len_bytes << 3;
        let bit_len_be64 = (bit_len_u128 as u64).to_be_bytes();
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress_block(&mut self.state, &block);
            self.buf = [0u8; 64];
            self.buf_len = 0;
        } else {
            self.buf[self.buf_len..56].fill(0);
        }

        self.buf[56..64].copy_from_slice(&bit_len_be64);
        let block = self.buf;
        compress_block(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let o = i * 4;
        w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Pure-Rust SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
}

/// Pure-Rust RFC 2104 HMAC-SHA256.
#[must_use]
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Constant-time byte-slice equality comparison (resistant to timing side-channels).
#[must_use]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= black_box(x ^ y);
    }
    black_box(diff) == 0
}

/// Lowercase hexadecimal encoding helper for digests and nonces.
#[must_use]
pub fn to_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Convenience SHA-256 hex digest.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    to_hex_lower(&sha256(bytes))
}

/// Convenience HMAC-SHA256 hex digest.
#[must_use]
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    to_hex_lower(&hmac_sha256(key, msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc32c_standard_vectors_and_slicing_by_8_bit_exact_parity() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        let inc = crc32c_update(crc32c(b"1234"), b"56789");
        assert_eq!(inc, 0xE306_9283);

        // Exhaustive length & alignment parity against 1-byte reference implementation
        let mut buf = vec![0u8; 4099];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for b in &mut buf {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng >> 56) as u8;
        }
        for len in 0..=265 {
            let slice = &buf[..len];
            assert_eq!(
                crc32c(slice),
                crc32c_update_scalar_1b(0, slice),
                "CRC32C mismatch at len={len}"
            );
        }
        assert_eq!(crc32c(&buf), crc32c_update_scalar_1b(0, &buf));
        for split in [0usize, 1, 7, 8, 9, 63, 64, 65, 2048, 4098] {
            let chained = crc32c_update(crc32c(&buf[..split]), &buf[split..]);
            assert_eq!(chained, crc32c(&buf), "chained CRC32C mismatch at split={split}");
        }
    }

    #[test]
    fn test_sha256_nist_vectors_and_multi_block_zero_copy() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Multi-block streaming vs single-shot equivalence
        let payload = vec![b'a'; 1000];
        let mut streaming = Sha256::new();
        streaming.update(&payload[..13]);
        streaming.update(&payload[13..200]);
        streaming.update(&payload[200..]);
        assert_eq!(streaming.total_bits(), 8000);
        assert_eq!(
            to_hex_lower(&streaming.finalize()),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
    }

    #[test]
    fn test_hmac_sha256_rfc4231_vectors() {
        let key1 = [0x0bu8; 20];
        assert_eq!(
            hmac_sha256_hex(&key1, b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        let key6 = [0xaau8; 131];
        assert_eq!(
            hmac_sha256_hex(&key6, b"Test Using Larger Than Block-Size Key - Hash Key First"),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn test_ct_eq() {
        assert!(ct_eq(b"saebyeok", b"saebyeok"));
        assert!(!ct_eq(b"saebyeok", b"saebyeol"));
        assert!(!ct_eq(b"saebyeok", b"saebyeo"));
        assert!(ct_eq(b"", b""));
    }
}
