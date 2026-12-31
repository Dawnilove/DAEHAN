// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust RFC 1950 zlib + Adler-32 + RFC 1951 DEFLATE (`stored(00)`, `fixed(01)`,
//! `dynamic(10)` Huffman) inflater with decompression-bomb guards (`0` unsafe, `0` OS I/O,
//! `0` external crates).

/// Hard ceiling on inflated PNG scanline bytes (`4096 * (1 + 4096 * 4)` = `67,112,960 B`).
pub const MAX_PNG_DECOMPRESSED_BYTES: usize = 4096 * (1 + 4096 * 4);
const BOMB_RATIO_CHECK_THRESHOLD_BYTES: usize = 256 * 1024;
const MAX_PNG_COMPRESSION_RATIO: usize = 512;

/// Compute RFC 1950 Adler-32 checksum over `data`.
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn refill(&mut self, needed: u32) {
        while self.bit_count < needed && self.pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.pos]) << self.bit_count;
            self.pos += 1;
            self.bit_count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.refill(n);
        if self.bit_count < n {
            return Err("unexpected EOF in DEFLATE bitstream".to_owned());
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_count & 7;
        self.bit_buf >>= drop_bits;
        self.bit_count -= drop_bits;
    }

    fn read_aligned_u16_le(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn read_aligned_bytes(&mut self, n: usize, dst: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let mut rem = n;
        while rem > 0 && self.bit_count >= 8 {
            dst.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            rem -= 1;
        }
        if rem > 0 {
            let end = self
                .pos
                .checked_add(rem)
                .ok_or_else(|| "DEFLATE stored block overflow".to_owned())?;
            if end > self.data.len() {
                return Err("truncated DEFLATE stored block".to_owned());
            }
            dst.extend_from_slice(&self.data[self.pos..end]);
            self.pos = end;
        }
        Ok(())
    }

    fn bytes_consumed(&self) -> usize {
        self.pos.saturating_sub((self.bit_count / 8) as usize)
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err(format!("invalid Huffman code length {len} > 15"));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
                max_bits = max_bits.max(usize::from(len));
            }
        }
        if max_bits == 0 {
            return Err("empty Huffman tree".to_owned());
        }
        let mut left: i32 = 1;
        for bits in 1..=max_bits {
            left = (left << 1) - i32::from(counts[bits]);
            if left < 0 {
                return Err("oversubscribed Huffman tree".to_owned());
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=max_bits {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let b = usize::from(len);
                symbols[offsets[b]] = sym as u16;
                offsets[b] += 1;
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..=self.max_bits {
            code |= reader.read_bits(1)? as i32;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in DEFLATE stream".to_owned())
    }
}

fn check_inflate_limits(out_len: usize, max_out: usize, compressed_len: usize) -> Result<(), String> {
    if out_len > max_out || out_len > MAX_PNG_DECOMPRESSED_BYTES {
        return Err(format!(
            "zlib inflate exceeds maximum allowed output size ({out_len} > {max_out})"
        ));
    }
    if out_len > BOMB_RATIO_CHECK_THRESHOLD_BYTES
        && out_len > compressed_len.max(1).saturating_mul(MAX_PNG_COMPRESSION_RATIO)
    {
        return Err(format!(
            "zlib decompression bomb rejected (inflated {out_len} B from {compressed_len} B)"
        ));
    }
    Ok(())
}

fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    litlen: &HuffmanTree,
    dist: Option<&HuffmanTree>,
    out: &mut Vec<u8>,
    max_out: usize,
    compressed_len: usize,
) -> Result<(), String> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = litlen.decode(reader)?;
        if sym < 256 {
            check_inflate_limits(out.len() + 1, max_out, compressed_len)?;
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let l_idx = usize::from(sym - 257);
            let length = usize::from(LEN_BASE[l_idx])
                + reader.read_bits(u32::from(LEN_EXTRA[l_idx]))? as usize;
            let dist_tree =
                dist.ok_or_else(|| "missing distance tree in DEFLATE block".to_owned())?;
            let d_sym = dist_tree.decode(reader)?;
            if d_sym >= 30 {
                return Err(format!("invalid DEFLATE distance symbol {d_sym}"));
            }
            let d_idx = usize::from(d_sym);
            let distance = usize::from(DIST_BASE[d_idx])
                + reader.read_bits(u32::from(DIST_EXTRA[d_idx]))? as usize;
            if distance == 0 || distance > out.len() {
                return Err(format!(
                    "DEFLATE back-reference distance {distance} exceeds output len {}",
                    out.len()
                ));
            }
            check_inflate_limits(out.len().saturating_add(length), max_out, compressed_len)?;
            for _ in 0..length {
                let b = out[out.len() - distance];
                out.push(b);
            }
        } else {
            return Err(format!("invalid DEFLATE lit/len symbol {sym}"));
        }
    }
}

/// Inflate an RFC 1950 zlib stream containing RFC 1951 stored/fixed/dynamic DEFLATE blocks,
/// verifying Adler-32 and enforcing `expected_len` + decompression-bomb ceilings fail-closed.
pub fn inflate_zlib(zlib_bytes: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if zlib_bytes.len() < 6 {
        return Err("truncated zlib stream (< 6 bytes)".to_owned());
    }
    let cmf = zlib_bytes[0];
    let flg = zlib_bytes[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return Err(format!("unsupported zlib CMF 0x{cmf:02X}"));
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("invalid zlib header FCHECK checksum".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib preset dictionary (FDICT) unsupported".to_owned());
    }
    if expected_len > MAX_PNG_DECOMPRESSED_BYTES {
        return Err(format!(
            "zlib expected raw byte count {expected_len} exceeds ceiling {MAX_PNG_DECOMPRESSED_BYTES}"
        ));
    }

    let deflate_slice = &zlib_bytes[2..zlib_bytes.len() - 4];
    let compressed_len = deflate_slice.len();
    let mut reader = BitReader::new(deflate_slice);
    let mut out = Vec::with_capacity(expected_len.min(1024 * 1024));

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let len = reader.read_aligned_u16_le()?;
                let nlen = reader.read_aligned_u16_le()?;
                if len != !nlen {
                    return Err("invalid DEFLATE stored block LEN/NLEN complement".to_owned());
                }
                check_inflate_limits(
                    out.len().saturating_add(usize::from(len)),
                    expected_len,
                    compressed_len,
                )?;
                reader.read_aligned_bytes(usize::from(len), &mut out)?;
            }
            1 => {
                let mut lit_lens = [0u8; 288];
                lit_lens[0..=143].fill(8);
                lit_lens[144..=255].fill(9);
                lit_lens[256..=279].fill(7);
                lit_lens[280..=287].fill(8);
                let dist_lens = [5u8; 32];
                let lit_tree = HuffmanTree::from_lengths(&lit_lens)?;
                let dist_tree = HuffmanTree::from_lengths(&dist_lens)?;
                decode_huffman_block(
                    &mut reader,
                    &lit_tree,
                    Some(&dist_tree),
                    &mut out,
                    expected_len,
                    compressed_len,
                )?;
            }
            2 => {
                const CL_ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let hlit = reader.read_bits(5)? as usize + 257;
                let hdist = reader.read_bits(5)? as usize + 1;
                let hclen = reader.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("dynamic Huffman HLIT/HDIST out of RFC 1951 bounds".to_owned());
                }
                let mut cl_lens = [0u8; 19];
                for &idx in &CL_ORDER[..hclen] {
                    cl_lens[idx] = reader.read_bits(3)? as u8;
                }
                let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                let total_codes = hlit + hdist;
                let mut all_lens = Vec::with_capacity(total_codes);
                while all_lens.len() < total_codes {
                    let sym = cl_tree.decode(&mut reader)?;
                    match sym {
                        0..=15 => all_lens.push(sym as u8),
                        16 => {
                            let prev = *all_lens
                                .last()
                                .ok_or_else(|| "DEFLATE repeat-prev code at index 0".to_owned())?;
                            let repeat = reader.read_bits(2)? as usize + 3;
                            if all_lens.len() + repeat > total_codes {
                                return Err("DEFLATE dynamic code length overflow".to_owned());
                            }
                            all_lens.extend(std::iter::repeat_n(prev, repeat));
                        }
                        17 => {
                            let repeat = reader.read_bits(3)? as usize + 3;
                            if all_lens.len() + repeat > total_codes {
                                return Err("DEFLATE dynamic zero-run overflow".to_owned());
                            }
                            all_lens.extend(std::iter::repeat_n(0u8, repeat));
                        }
                        18 => {
                            let repeat = reader.read_bits(7)? as usize + 11;
                            if all_lens.len() + repeat > total_codes {
                                return Err("DEFLATE dynamic long zero-run overflow".to_owned());
                            }
                            all_lens.extend(std::iter::repeat_n(0u8, repeat));
                        }
                        _ => return Err(format!("invalid DEFLATE code-length symbol {sym}")),
                    }
                }
                if all_lens[256] == 0 {
                    return Err("dynamic Huffman tree missing end-of-block symbol 256".to_owned());
                }
                let lit_tree = HuffmanTree::from_lengths(&all_lens[..hlit])?;
                let dist_slice = &all_lens[hlit..total_codes];
                let dist_tree = if dist_slice.iter().any(|&v| v > 0) {
                    Some(HuffmanTree::from_lengths(dist_slice)?)
                } else {
                    None
                };
                decode_huffman_block(
                    &mut reader,
                    &lit_tree,
                    dist_tree.as_ref(),
                    &mut out,
                    expected_len,
                    compressed_len,
                )?;
            }
            _ => return Err(format!("invalid DEFLATE block type {btype}")),
        }
        if bfinal != 0 {
            break;
        }
    }

    let consumed = reader.bytes_consumed();
    let adler_off = 2 + consumed;
    if adler_off + 4 > zlib_bytes.len() {
        return Err("truncated zlib Adler-32 trailer".to_owned());
    }
    let expected_adler = u32::from_be_bytes([
        zlib_bytes[adler_off],
        zlib_bytes[adler_off + 1],
        zlib_bytes[adler_off + 2],
        zlib_bytes[adler_off + 3],
    ]);
    let actual_adler = adler32(&out);
    if actual_adler != expected_adler {
        return Err(format!(
            "zlib Adler-32 mismatch (expected 0x{expected_adler:08X}, actual 0x{actual_adler:08X})"
        ));
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) struct TestBitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

#[cfg(test)]
impl TestBitWriter {
    pub(crate) fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }
    pub(crate) fn push_bits(&mut self, val: u32, n: u32) {
        self.buf |= u64::from(val) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }
    pub(crate) fn push_rev_bits(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.push_bits((val >> i) & 1, 1);
        }
    }
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
        }
        self.out
    }
}

#[cfg(test)]
pub(crate) fn encode_fixed_huffman_zlib_for_test(raw: &[u8]) -> Vec<u8> {
    let mut bw = TestBitWriter::new();
    bw.push_bits(1, 1);
    bw.push_bits(1, 2);
    for &b in raw {
        if b <= 143 {
            bw.push_rev_bits(0x30 + u32::from(b), 8);
        } else {
            bw.push_rev_bits(0x190 + u32::from(b - 144), 9);
        }
    }
    bw.push_rev_bits(0, 7);
    let mut zlib = vec![0x78, 0x01];
    zlib.extend_from_slice(&bw.finish());
    zlib.extend_from_slice(&adler32(raw).to_be_bytes());
    zlib
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deflate_dynamic_huffman_and_bomb_guard() {
        let mut bw = TestBitWriter::new();
        bw.push_bits(1, 1);
        bw.push_bits(2, 2);
        bw.push_bits(0, 5);
        bw.push_bits(0, 5);
        bw.push_bits(15, 4);
        let mut cl_bits = [0u32; 19];
        cl_bits[1] = 2;
        cl_bits[2] = 2;
        cl_bits[3] = 2;
        cl_bits[17] = 2;
        for &b in &cl_bits {
            bw.push_bits(b, 3);
        }
        bw.push_rev_bits(0b01, 2);
        bw.push_rev_bits(0b11, 2);
        bw.push_bits(127, 7);
        bw.push_rev_bits(0b11, 2);
        bw.push_bits(106, 7);
        bw.push_rev_bits(0b01, 2);
        bw.push_rev_bits(0b00, 2);
        bw.push_bits(0, 1);
        bw.push_bits(0, 1);
        bw.push_bits(0, 1);
        bw.push_bits(1, 1);
        let mut dyn_zlib = vec![0x78, 0x01];
        dyn_zlib.extend_from_slice(&bw.finish());
        dyn_zlib.extend_from_slice(&adler32(&[0u8, 0, 0]).to_be_bytes());
        assert_eq!(
            inflate_zlib(&dyn_zlib, 3).expect("dynamic inflate"),
            vec![0, 0, 0]
        );

        let mut bomb_bw = TestBitWriter::new();
        bomb_bw.push_bits(1, 1);
        bomb_bw.push_bits(1, 2);
        bomb_bw.push_rev_bits(0x30, 8);
        for _ in 0..1200 {
            bomb_bw.push_rev_bits(0xC5, 8);
            bomb_bw.push_rev_bits(0, 5);
        }
        bomb_bw.push_rev_bits(0, 7);
        let mut bomb_zlib = vec![0x78, 0x01];
        bomb_zlib.extend_from_slice(&bomb_bw.finish());
        bomb_zlib.extend_from_slice(&0u32.to_be_bytes());
        assert!(inflate_zlib(&bomb_zlib, 1024 * 1024).is_err());

        let mut bad_adler = dyn_zlib;
        let last = bad_adler.len() - 1;
        bad_adler[last] ^= 0xFF;
        assert!(inflate_zlib(&bad_adler, 3).is_err());
    }
}
