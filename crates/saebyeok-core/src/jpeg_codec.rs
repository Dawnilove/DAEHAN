// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Baseline DCT JPEG (`ITU-T T.81` `SOF0` + `JFIF`) decoder and encoder
//! (`0` unsafe, `0` OS I/O, `0` external crates):
//! - `SOI`/`EOI`, `APPn`/`COM` skipping, 8/16-bit `DQT`, canonical MSB-first `DHT` with 8-bit `O(1)` LUT
//! - `SOF0` YCbCr `4:4:4`, `4:2:0`, `4:2:2`, `4:4:0` & 1-channel Grayscale (`1..=4096` pre-alloc guard)
//! - `DRI` / `RST0..=RST7` restart markers and `SOS` `0xFF 0x00` byte-stuffing entropy reader
//! - Separable even/odd butterfly 8x8 2D IDCT & JFIF Q16 YCbCr -> RGB24 conversion
//! - Explicit fail-closed rejection on Progressive DCT (`SOF2`) and malformed streams

use crate::image_codec::MAX_CODEC_IMAGE_DIM;

/// 2-byte JPEG Start-of-Image signature (`0xFF 0xD8`).
pub const JPEG_SOI_MAGIC: [u8; 2] = [0xFF, 0xD8];

/// Zig-zag scan index (`0..64`) -> row-major natural `8x8` DCT coefficient index (`row * 8 + col`).
const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const C_INV_2SQRT2: f32 = 0.353_553_38; // 0.5 * cos(4*pi/16) = 1 / (2*sqrt(2))
const C1: f32 = 0.490_392_63; // 0.5 * cos(1*pi/16)
const C2: f32 = 0.461_939_75; // 0.5 * cos(2*pi/16)
const C3: f32 = 0.415_734_8; // 0.5 * cos(3*pi/16)
const C5: f32 = 0.277_785_12; // 0.5 * cos(5*pi/16)
const C6: f32 = 0.191_341_71; // 0.5 * cos(6*pi/16)
const C7: f32 = 0.097_545_16; // 0.5 * cos(7*pi/16)

#[inline]
fn idct_1d_8(f: [f32; 8]) -> [f32; 8] {
    if f[1] == 0.0
        && f[2] == 0.0
        && f[3] == 0.0
        && f[4] == 0.0
        && f[5] == 0.0
        && f[6] == 0.0
        && f[7] == 0.0
    {
        let dc = f[0] * C_INV_2SQRT2;
        return [dc; 8];
    }
    let t0 = f[0] * C_INV_2SQRT2;
    let t4 = f[4] * C_INV_2SQRT2;
    let p0 = t0 + t4;
    let p1 = t0 - t4;
    let q0 = C2 * f[2] + C6 * f[6];
    let q1 = C6 * f[2] - C2 * f[6];
    let e0 = p0 + q0;
    let e1 = p1 + q1;
    let e2 = p1 - q1;
    let e3 = p0 - q0;

    let o0 = C1 * f[1] + C3 * f[3] + C5 * f[5] + C7 * f[7];
    let o1 = C3 * f[1] - C7 * f[3] - C1 * f[5] - C5 * f[7];
    let o2 = C5 * f[1] - C1 * f[3] + C7 * f[5] + C3 * f[7];
    let o3 = C7 * f[1] - C5 * f[3] + C3 * f[5] - C1 * f[7];

    [
        e0 + o0,
        e1 + o1,
        e2 + o2,
        e3 + o3,
        e3 - o3,
        e2 - o2,
        e1 - o1,
        e0 - o0,
    ]
}

fn idct_8x8_to_u8(coeffs: &[i32; 64], out_block: &mut [u8; 64]) {
    let mut tmp = [[0.0f32; 8]; 8];
    for r in 0..8 {
        let base = r * 8;
        let row_in = [
            coeffs[base] as f32,
            coeffs[base + 1] as f32,
            coeffs[base + 2] as f32,
            coeffs[base + 3] as f32,
            coeffs[base + 4] as f32,
            coeffs[base + 5] as f32,
            coeffs[base + 6] as f32,
            coeffs[base + 7] as f32,
        ];
        tmp[r] = idct_1d_8(row_in);
    }
    for c in 0..8 {
        let col_in = [
            tmp[0][c], tmp[1][c], tmp[2][c], tmp[3][c], tmp[4][c], tmp[5][c], tmp[6][c], tmp[7][c],
        ];
        let col_out = idct_1d_8(col_in);
        for r in 0..8 {
            out_block[r * 8 + c] = (col_out[r] + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[derive(Clone)]
struct JpegHuffmanTable {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_offset: [i32; 17],
    symbols: Vec<u8>,
    /// Fast 8-bit MSB lookup: `(symbol, code_bit_len)`; `code_bit_len == 0` means `> 8` bits.
    fast_lut: [(u8, u8); 256],
}

impl JpegHuffmanTable {
    fn from_counts_and_symbols(counts_1_to_16: &[u8; 16], syms: &[u8]) -> Result<Self, String> {
        let mut min_code = [-1i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut fast_lut = [(0u8, 0u8); 256];

        let mut code: u32 = 0;
        let mut idx = 0usize;
        for bits in 1..=16 {
            let cnt = usize::from(counts_1_to_16[bits - 1]);
            if cnt > 0 {
                // In ITU-T T.81 Annex C, the all-ones code point at each bit depth is reserved
                // (`code + cnt < (1 << bits)`, or `<= (1 << bits)` for degenerate full trees).
                if code.saturating_add(cnt as u32) > (1u32 << bits) {
                    return Err("oversubscribed JPEG DHT Huffman table".to_owned());
                }
                min_code[bits] = code as i32;
                max_code[bits] = (code + (cnt as u32) - 1) as i32;
                val_offset[bits] = (idx as i32) - (code as i32);
                if bits <= 8 {
                    let pad = 8 - bits;
                    for k in 0..cnt {
                        let c = (code + (k as u32)) as usize;
                        let sym = syms[idx + k];
                        let base = c << pad;
                        for fill in 0..(1usize << pad) {
                            fast_lut[base + fill] = (sym, bits as u8);
                        }
                    }
                }
                code += cnt as u32;
                idx += cnt;
            }
            code <<= 1;
        }
        Ok(Self {
            min_code,
            max_code,
            val_offset,
            symbols: syms.to_vec(),
            fast_lut,
        })
    }
}

struct EntropyBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
    hit_marker: Option<u8>,
}

impl<'a> EntropyBitReader<'a> {
    fn new(data: &'a [u8], start_pos: usize) -> Self {
        Self {
            data,
            pos: start_pos,
            bit_buf: 0,
            bit_count: 0,
            hit_marker: None,
        }
    }

    fn refill(&mut self, min_bits: u32) -> Result<(), String> {
        while self.bit_count < min_bits && self.hit_marker.is_none() {
            if self.pos >= self.data.len() {
                break;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b != 0xFF {
                self.bit_buf = (self.bit_buf << 8) | u64::from(b);
                self.bit_count += 8;
            } else {
                // Skip repeated 0xFF fill bytes if any
                while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                    self.pos += 1;
                }
                if self.pos >= self.data.len() {
                    return Err("truncated 0xFF escape in JPEG entropy stream".to_owned());
                }
                let next = self.data[self.pos];
                if next == 0x00 {
                    // 0xFF 0x00 byte stuffing -> literal 0xFF data byte
                    self.pos += 1;
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_count += 8;
                } else {
                    // Encountered a real marker (`0xFF <next>`): back up to the `0xFF` byte
                    // and halt further byte ingestion until the marker is explicitly consumed.
                    self.pos -= 1;
                    self.hit_marker = Some(next);
                    break;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.refill(n)?;
        if self.bit_count < n {
            return Err("unexpected end of JPEG entropy scan data".to_owned());
        }
        self.bit_count -= n;
        let val = ((self.bit_buf >> self.bit_count) & ((1u64 << n) - 1)) as u32;
        Ok(val)
    }

    #[inline]
    fn decode_huffman(&mut self, tbl: &JpegHuffmanTable) -> Result<u8, String> {
        self.refill(16)?;
        if self.bit_count >= 8 {
            let peek8 = ((self.bit_buf >> (self.bit_count - 8)) & 0xFF) as usize;
            let (sym, len) = tbl.fast_lut[peek8];
            if len > 0 {
                self.bit_count -= u32::from(len);
                return Ok(sym);
            }
        }
        let mut code: i32 = 0;
        for bits in 1..=16 {
            let bit = self.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let max_c = tbl.max_code[bits];
            if max_c >= 0 && code <= max_c && code >= tbl.min_code[bits] {
                let sym_idx = (code + tbl.val_offset[bits]) as usize;
                return Ok(tbl.symbols[sym_idx]);
            }
        }
        Err("invalid Huffman code in JPEG scan".to_owned())
    }

    fn consume_restart_marker(&mut self, expected_rst: u8) -> Result<(), String> {
        self.bit_buf = 0;
        self.bit_count = 0;
        self.hit_marker = None;
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("missing expected JPEG RSTm restart marker".to_owned());
        }
        let marker = self.data[self.pos];
        self.pos += 1;
        if !(0xD0..=0xD7).contains(&marker) || (marker - 0xD0) != expected_rst {
            return Err(format!(
                "JPEG restart marker mismatch: got 0xFF{marker:02X}, expected RST{expected_rst}"
            ));
        }
        Ok(())
    }
}

#[inline]
fn receive_extend(raw_bits: u32, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let half = 1i32 << (size - 1);
    let v = raw_bits as i32;
    if v < half {
        v - ((1i32 << size) - 1)
    } else {
        v
    }
}

fn decode_block_8x8(
    reader: &mut EntropyBitReader<'_>,
    dc_tbl: &JpegHuffmanTable,
    ac_tbl: &JpegHuffmanTable,
    qtable: &[i32; 64],
    dc_pred: &mut i32,
    out_pixels: &mut [u8; 64],
) -> Result<(), String> {
    let mut coeffs = [0i32; 64];
    let dc_cat = reader.decode_huffman(dc_tbl)?;
    if dc_cat > 11 {
        return Err(format!("invalid Baseline JPEG DC category {dc_cat} > 11"));
    }
    let dc_bits = reader.read_bits(u32::from(dc_cat))?;
    let dc_diff = receive_extend(dc_bits, u32::from(dc_cat));
    *dc_pred = dc_pred.wrapping_add(dc_diff);
    coeffs[0] = dc_pred.saturating_mul(qtable[0]);

    let mut k = 1usize;
    while k < 64 {
        let rs = reader.decode_huffman(ac_tbl)?;
        if rs == 0x00 {
            break;
        }
        if rs == 0xF0 {
            k += 16;
            if k > 64 {
                return Err("JPEG ZRL run overflows 64 DCT coefficients".to_owned());
            }
            continue;
        }
        let run = usize::from(rs >> 4);
        let size = u32::from(rs & 0x0F);
        if size == 0 || size > 10 {
            return Err(format!("invalid Baseline JPEG AC symbol 0x{rs:02X}"));
        }
        k += run;
        if k >= 64 {
            return Err("JPEG AC zero-run overflows 64 DCT coefficients".to_owned());
        }
        let ac_bits = reader.read_bits(size)?;
        let ac_val = receive_extend(ac_bits, size);
        let nat_idx = ZIGZAG_TO_NATURAL[k];
        coeffs[nat_idx] = ac_val.saturating_mul(qtable[nat_idx]);
        k += 1;
    }

    idct_8x8_to_u8(&coeffs, out_pixels);
    Ok(())
}

#[derive(Clone, Copy)]
struct ComponentSpec {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qtable_id: usize,
    plane_w: usize,
}

#[inline]
fn ycbcr_to_rgb_pixel(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let yy = i32::from(y) << 16;
    let cbi = i32::from(cb) - 128;
    let cri = i32::from(cr) - 128;
    let r = ((yy + 91_881 * cri + 32_768) >> 16).clamp(0, 255) as u8;
    let g = ((yy - 22_554 * cbi - 46_802 * cri + 32_768) >> 16).clamp(0, 255) as u8;
    let b = ((yy + 116_130 * cbi + 32_768) >> 16).clamp(0, 255) as u8;
    [r, g, b]
}

/// Decode a pure-Rust Baseline DCT (`SOF0`) JFIF/JPEG byte slice (`4:4:4`, `4:2:0`, `4:2:2`,
/// `4:4:0`, or 1-channel Grayscale; `width <= 4096 && height <= 4096`) into `(width, height, rgb24)`.
///
/// Progressive DCT (`SOF2`) and malformed headers return an explicit `Err` fail-closed before
/// unbounded allocation.
pub fn decode_jpeg_to_rgb24(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 4 || bytes[0..2] != JPEG_SOI_MAGIC {
        return Err("invalid JPEG SOI header (expected 0xFFD8)".to_owned());
    }

    let mut pos = 2usize;
    let mut qtables: [Option<[i32; 64]>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<JpegHuffmanTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffmanTable>; 4] = [None, None, None, None];
    let mut restart_interval: usize = 0;

    let mut frame_dims: Option<(usize, usize, usize, usize)> = None; // (w, h, max_h, max_v)
    let mut components: Vec<ComponentSpec> = Vec::new();
    let mut planes: Vec<Vec<u8>> = Vec::new();
    let mut comp_decoded = [false; 3];
    let mut saw_eoi = false;

    while pos < bytes.len() {
        // Advance to next 0xFF marker prefix
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        match marker {
            0x00 | 0x01 | 0xD0..=0xD7 => continue,
            0xD8 => return Err("unexpected duplicate SOI marker inside JPEG".to_owned()),
            0xD9 => {
                saw_eoi = true;
                break;
            }
            0xC2 => {
                return Err(
                    "Progressive JPEG (SOF2) is unsupported; expected Baseline DCT (SOF0)"
                        .to_owned(),
                );
            }
            0xC1 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(format!(
                    "unsupported non-baseline JPEG SOF marker 0xFF{marker:02X}"
                ));
            }
            _ => {}
        }

        if pos + 2 > bytes.len() {
            return Err(format!(
                "truncated JPEG segment length for marker 0xFF{marker:02X}"
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(format!(
                "invalid JPEG segment length {seg_len} for marker 0xFF{marker:02X}"
            ));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xE0..=0xEF | 0xFE => {
                // APP0..APP15 (JFIF/Exif/ICC) and COM comment segments safely skipped
            }
            0xDD => {
                if seg.len() != 2 {
                    return Err("invalid JPEG DRI segment length".to_owned());
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xDB => {
                let mut cur = 0usize;
                while cur < seg.len() {
                    let pq_tq = seg[cur];
                    cur += 1;
                    let pq = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0F);
                    if pq > 1 || tq >= 4 {
                        return Err(format!("invalid JPEG DQT precision={pq} id={tq}"));
                    }
                    let elem_bytes = if pq == 0 { 1 } else { 2 };
                    if cur + 64 * elem_bytes > seg.len() {
                        return Err("truncated JPEG DQT quantization table".to_owned());
                    }
                    let mut qt = [0i32; 64];
                    for z in 0..64 {
                        let qv = if pq == 0 {
                            i32::from(seg[cur + z])
                        } else {
                            i32::from(u16::from_be_bytes([
                                seg[cur + 2 * z],
                                seg[cur + 2 * z + 1],
                            ]))
                        };
                        if qv <= 0 {
                            return Err("invalid zero quantization entry in JPEG DQT".to_owned());
                        }
                        qt[ZIGZAG_TO_NATURAL[z]] = qv;
                    }
                    cur += 64 * elem_bytes;
                    qtables[tq] = Some(qt);
                }
            }
            0xC4 => {
                let mut cur = 0usize;
                while cur < seg.len() {
                    if cur + 17 > seg.len() {
                        return Err("truncated JPEG DHT Huffman header".to_owned());
                    }
                    let tc_th = seg[cur];
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F);
                    if tc > 1 || th >= 4 {
                        return Err(format!("invalid JPEG DHT class={tc} id={th}"));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[cur + 1..cur + 17]);
                    cur += 17;
                    let total_syms: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    if total_syms > 256 || cur + total_syms > seg.len() {
                        return Err("invalid or truncated JPEG DHT symbol table".to_owned());
                    }
                    let tbl =
                        JpegHuffmanTable::from_counts_and_symbols(&counts, &seg[cur..cur + total_syms])?;
                    cur += total_syms;
                    if tc == 0 {
                        dc_tables[th] = Some(tbl);
                    } else {
                        ac_tables[th] = Some(tbl);
                    }
                }
            }
            0xC0 => {
                if frame_dims.is_some() {
                    return Err("duplicate JPEG SOF0 header".to_owned());
                }
                if seg.len() < 6 {
                    return Err("truncated JPEG SOF0 header".to_owned());
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!(
                        "unsupported JPEG sample precision {precision} (expected 8-bit)"
                    ));
                }
                let height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                let width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                if width == 0
                    || height == 0
                    || width > MAX_CODEC_IMAGE_DIM
                    || height > MAX_CODEC_IMAGE_DIM
                {
                    return Err(format!(
                        "JPEG dimensions {width}x{height} outside supported 1..={MAX_CODEC_IMAGE_DIM}"
                    ));
                }
                let nf = usize::from(seg[5]);
                if nf != 1 && nf != 3 {
                    return Err(format!(
                        "unsupported JPEG component count {nf} (expected 1 Grayscale or 3 YCbCr)"
                    ));
                }
                if seg.len() != 6 + 3 * nf {
                    return Err("JPEG SOF0 component descriptor length mismatch".to_owned());
                }

                let mut raw_specs = Vec::with_capacity(nf);
                let mut max_h = 1usize;
                let mut max_v = 1usize;
                for i in 0..nf {
                    let cid = seg[6 + 3 * i];
                    if raw_specs.iter().any(|&(prev_id, _, _, _)| prev_id == cid) {
                        return Err("duplicate component ID in JPEG SOF0".to_owned());
                    }
                    let hv = seg[7 + 3 * i];
                    let (mut hs, mut vs) = (usize::from(hv >> 4), usize::from(hv & 0x0F));
                    let tq = usize::from(seg[8 + 3 * i]);
                    if hs == 0 || hs > 2 || vs == 0 || vs > 2 || tq >= 4 {
                        return Err(format!(
                            "unsupported JPEG component sampling {hs}x{vs} or qtable {tq}"
                        ));
                    }
                    if nf == 1 {
                        hs = 1;
                        vs = 1;
                    }
                    max_h = max_h.max(hs);
                    max_v = max_v.max(vs);
                    raw_specs.push((cid, hs, vs, tq));
                }
                for &(_, hs, vs, _) in &raw_specs {
                    if max_h % hs != 0 || max_v % vs != 0 {
                        return Err("unsupported non-divisible JPEG chroma subsampling".to_owned());
                    }
                }
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcu_cols = width.div_ceil(mcu_w);
                let mcu_rows = height.div_ceil(mcu_h);

                for (cid, hs, vs, tq) in raw_specs {
                    let pw = mcu_cols * hs * 8;
                    let ph = mcu_rows * vs * 8;
                    components.push(ComponentSpec {
                        id: cid,
                        h_samp: hs,
                        v_samp: vs,
                        qtable_id: tq,
                        plane_w: pw,
                    });
                    planes.push(vec![128u8; pw * ph]);
                }
                frame_dims = Some((width, height, max_h, max_v));
            }
            0xDA => {
                let (width, height, max_h, max_v) =
                    frame_dims.ok_or_else(|| "JPEG SOS encountered before SOF0".to_owned())?;
                if seg.is_empty() {
                    return Err("truncated JPEG SOS header".to_owned());
                }
                let ns = usize::from(seg[0]);
                if (ns != components.len() && ns != 1) || seg.len() != 1 + 2 * ns + 3 {
                    return Err("invalid or unsupported JPEG SOS component count".to_owned());
                }
                let ss = seg[1 + 2 * ns];
                let se = seg[2 + 2 * ns];
                let ah_al = seg[3 + 2 * ns];
                if ss != 0 || se != 63 || ah_al != 0 {
                    return Err("non-baseline spectral selection in JPEG SOS".to_owned());
                }

                let mut scan_comps: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cs = seg[1 + 2 * i];
                    let td_ta = seg[2 + 2 * i];
                    let td = usize::from(td_ta >> 4);
                    let ta = usize::from(td_ta & 0x0F);
                    if td >= 4 || ta >= 4 {
                        return Err("JPEG SOS Huffman table index out of range".to_owned());
                    }
                    let c_idx = components
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or_else(|| format!("unknown component ID {cs} in JPEG SOS"))?;
                    if dc_tables[td].is_none()
                        || ac_tables[ta].is_none()
                        || qtables[components[c_idx].qtable_id].is_none()
                    {
                        return Err("missing DQT or DHT table referenced by JPEG SOS".to_owned());
                    }
                    scan_comps.push((c_idx, td, ta));
                }

                let mut reader = EntropyBitReader::new(bytes, pos);
                let mut dc_preds = [0i32; 3];
                let mut block_px = [0u8; 64];
                let mut expected_rst = 0u8;

                if ns == 1 {
                    let (c_idx, td, ta) = scan_comps[0];
                    let comp = components[c_idx];
                    let blocks_x = width.div_ceil(8 * (max_h / comp.h_samp));
                    let blocks_y = height.div_ceil(8 * (max_v / comp.v_samp));
                    let total_mcus = blocks_x * blocks_y;
                    let dc_t = dc_tables[td].as_ref().ok_or("missing DC table")?;
                    let ac_t = ac_tables[ta].as_ref().ok_or("missing AC table")?;
                    let qt = qtables[comp.qtable_id].as_ref().ok_or("missing QTable")?;
                    let mut mcu_idx = 0usize;
                    for by in 0..blocks_y {
                        for bx in 0..blocks_x {
                            decode_block_8x8(
                                &mut reader,
                                dc_t,
                                ac_t,
                                qt,
                                &mut dc_preds[0],
                                &mut block_px,
                            )?;
                            let plane = &mut planes[c_idx];
                            for r in 0..8 {
                                let dst_row = (by * 8 + r) * comp.plane_w + bx * 8;
                                plane[dst_row..dst_row + 8].copy_from_slice(&block_px[r * 8..r * 8 + 8]);
                            }
                            mcu_idx += 1;
                            if restart_interval > 0
                                && mcu_idx < total_mcus
                                && mcu_idx % restart_interval == 0
                            {
                                reader.consume_restart_marker(expected_rst)?;
                                expected_rst = (expected_rst + 1) & 7;
                                dc_preds = [0; 3];
                            }
                        }
                    }
                    comp_decoded[c_idx] = true;
                } else {
                    let mcu_cols = width.div_ceil(max_h * 8);
                    let mcu_rows = height.div_ceil(max_v * 8);
                    let total_mcus = mcu_cols * mcu_rows;
                    let mut mcu_idx = 0usize;
                    for my in 0..mcu_rows {
                        for mx in 0..mcu_cols {
                            for (s_slot, &(c_idx, td, ta)) in scan_comps.iter().enumerate() {
                                let comp = components[c_idx];
                                let dc_t = dc_tables[td].as_ref().ok_or("missing DC table")?;
                                let ac_t = ac_tables[ta].as_ref().ok_or("missing AC table")?;
                                let qt =
                                    qtables[comp.qtable_id].as_ref().ok_or("missing QTable")?;
                                for vy in 0..comp.v_samp {
                                    for hx in 0..comp.h_samp {
                                        decode_block_8x8(
                                            &mut reader,
                                            dc_t,
                                            ac_t,
                                            qt,
                                            &mut dc_preds[s_slot],
                                            &mut block_px,
                                        )?;
                                        let bx = mx * comp.h_samp + hx;
                                        let by = my * comp.v_samp + vy;
                                        let plane = &mut planes[c_idx];
                                        for r in 0..8 {
                                            let dst_row = (by * 8 + r) * comp.plane_w + bx * 8;
                                            plane[dst_row..dst_row + 8]
                                                .copy_from_slice(&block_px[r * 8..r * 8 + 8]);
                                        }
                                    }
                                }
                            }
                            mcu_idx += 1;
                            if restart_interval > 0
                                && mcu_idx < total_mcus
                                && mcu_idx % restart_interval == 0
                            {
                                reader.consume_restart_marker(expected_rst)?;
                                expected_rst = (expected_rst + 1) & 7;
                                dc_preds = [0; 3];
                            }
                        }
                    }
                    for &(c_idx, _, _) in &scan_comps {
                        comp_decoded[c_idx] = true;
                    }
                }
                pos = reader.pos;
            }
            _ => {}
        }
    }

    let (width, height, max_h, max_v) =
        frame_dims.ok_or_else(|| "JPEG stream missing SOF0 frame header".to_owned())?;
    if !saw_eoi {
        return Err("truncated JPEG stream (missing 0xFFD9 EOI marker)".to_owned());
    }
    for i in 0..components.len() {
        if !comp_decoded[i] {
            return Err("JPEG stream missing SOS scan data for declared component".to_owned());
        }
    }

    let mut rgb = vec![0u8; width * height * 3];
    if components.len() == 1 {
        let pw = components[0].plane_w;
        let y_plane = &planes[0];
        for y in 0..height {
            let row_off = y * pw;
            let dst_off = y * width * 3;
            for x in 0..width {
                let g = y_plane[row_off + x];
                rgb[dst_off + x * 3] = g;
                rgb[dst_off + x * 3 + 1] = g;
                rgb[dst_off + x * 3 + 2] = g;
            }
        }
    } else {
        let (c0, c1, c2) = (components[0], components[1], components[2]);
        let (y_plane, cb_plane, cr_plane) = (&planes[0], &planes[1], &planes[2]);
        let sample_plane_bilinear = |plane: &[u8], comp: ComponentSpec, x: usize, y: usize| -> u8 {
            let h_div = max_h / comp.h_samp;
            let v_div = max_v / comp.v_samp;
            if h_div == 1 && v_div == 1 {
                return plane[y * comp.plane_w + x];
            }
            let eff_cw = width.div_ceil(h_div);
            let eff_ch = height.div_ceil(v_div);
            let (cx0, cx1) = if h_div == 2 {
                let base = (x >> 1).min(eff_cw - 1);
                let neigh = if (x & 1) == 0 {
                    base.saturating_sub(1)
                } else {
                    (base + 1).min(eff_cw - 1)
                };
                (base, neigh)
            } else {
                let base = x.min(eff_cw - 1);
                (base, base)
            };
            let (cy0, cy1) = if v_div == 2 {
                let base = (y >> 1).min(eff_ch - 1);
                let neigh = if (y & 1) == 0 {
                    base.saturating_sub(1)
                } else {
                    (base + 1).min(eff_ch - 1)
                };
                (base, neigh)
            } else {
                let base = y.min(eff_ch - 1);
                (base, base)
            };
            let r0 = cy0 * comp.plane_w;
            let r1 = cy1 * comp.plane_w;
            let p00 = u32::from(plane[r0 + cx0]);
            let p01 = u32::from(plane[r0 + cx1]);
            let p10 = u32::from(plane[r1 + cx0]);
            let p11 = u32::from(plane[r1 + cx1]);
            ((9 * p00 + 3 * p01 + 3 * p10 + p11 + 8) >> 4) as u8
        };

        for y in 0..height {
            let dst_row = y * width * 3;
            for x in 0..width {
                let yy = sample_plane_bilinear(y_plane, c0, x, y);
                let cb = sample_plane_bilinear(cb_plane, c1, x, y);
                let cr = sample_plane_bilinear(cr_plane, c2, x, y);
                let px = ycbcr_to_rgb_pixel(yy, cb, cr);
                let dp = dst_row + x * 3;
                rgb[dp..dp + 3].copy_from_slice(&px);
            }
        }
    }
    Ok((width, height, rgb))
}

// ============================================================================
// Pure-Rust Baseline DCT JFIF 4:4:4 Encoder (Standard Annex K Tables)
// ============================================================================

const STD_LUMA_QTABLE_NATURAL: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_DC_LUMA_COUNTS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const STD_DC_LUMA_SYMS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const STD_AC_LUMA_COUNTS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const STD_AC_LUMA_SYMS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

fn build_huff_encode_lut(counts: &[u8; 16], syms: &[u8]) -> [(u16, u8); 256] {
    let mut lut = [(0u16, 0u8); 256];
    let mut code = 0u32;
    let mut idx = 0usize;
    for bits in 1..=16 {
        let cnt = usize::from(counts[bits - 1]);
        for _ in 0..cnt {
            lut[usize::from(syms[idx])] = (code as u16, bits as u8);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    lut
}

fn fdct_1d_8(s: [f32; 8]) -> [f32; 8] {
    let s07 = s[0] + s[7];
    let s16 = s[1] + s[6];
    let s25 = s[2] + s[5];
    let s34 = s[3] + s[4];
    let d07 = s[0] - s[7];
    let d16 = s[1] - s[6];
    let d25 = s[2] - s[5];
    let d34 = s[3] - s[4];

    let e0 = s07 + s34;
    let e3 = s07 - s34;
    let e1 = s16 + s25;
    let e2 = s16 - s25;

    let f0 = C_INV_2SQRT2 * (e0 + e1);
    let f4 = C_INV_2SQRT2 * (e0 - e1);
    let f2 = C2 * e3 + C6 * e2;
    let f6 = C6 * e3 - C2 * e2;

    let f1 = C1 * d07 + C3 * d16 + C5 * d25 + C7 * d34;
    let f3 = C3 * d07 - C7 * d16 - C1 * d25 - C5 * d34;
    let f5 = C5 * d07 - C1 * d16 + C7 * d25 + C3 * d34;
    let f7 = C7 * d07 - C5 * d16 + C3 * d25 - C1 * d34;

    [f0, f1, f2, f3, f4, f5, f6, f7]
}

fn fdct_8x8_quantize(pixels: &[u8; 64], qtable_nat: &[u8; 64]) -> [i32; 64] {
    let mut tmp = [[0.0f32; 8]; 8];
    for r in 0..8 {
        let b = r * 8;
        tmp[r] = fdct_1d_8([
            f32::from(pixels[b]) - 128.0,
            f32::from(pixels[b + 1]) - 128.0,
            f32::from(pixels[b + 2]) - 128.0,
            f32::from(pixels[b + 3]) - 128.0,
            f32::from(pixels[b + 4]) - 128.0,
            f32::from(pixels[b + 5]) - 128.0,
            f32::from(pixels[b + 6]) - 128.0,
            f32::from(pixels[b + 7]) - 128.0,
        ]);
    }
    let mut nat = [0i32; 64];
    for c in 0..8 {
        let col = fdct_1d_8([
            tmp[0][c], tmp[1][c], tmp[2][c], tmp[3][c], tmp[4][c], tmp[5][c], tmp[6][c], tmp[7][c],
        ]);
        for r in 0..8 {
            let idx = r * 8 + c;
            nat[idx] = (col[r] / f32::from(qtable_nat[idx])).round() as i32;
        }
    }
    let mut zz = [0i32; 64];
    for z in 0..64 {
        zz[z] = nat[ZIGZAG_TO_NATURAL[z]];
    }
    zz
}

struct EntropyBitWriter {
    out: Vec<u8>,
    bit_buf: u32,
    bit_count: u8,
}

impl EntropyBitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn push_bits(&mut self, bits: u16, len: u8) {
        if len == 0 {
            return;
        }
        let mask = (1u32 << len) - 1;
        self.bit_buf = (self.bit_buf << len) | (u32::from(bits) & mask);
        self.bit_count += len;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            let byte = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    #[cfg(test)]
    fn pad_and_emit_rst(&mut self, rst_idx: u8) {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.push_bits((1u16 << pad) - 1, pad);
        }
        self.out.push(0xFF);
        self.out.push(0xD0 + (rst_idx & 7));
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.push_bits((1u16 << pad) - 1, pad);
        }
        self.out
    }
}

#[inline]
fn magnitude_category_and_bits(v: i32) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let cat = (32 - abs_v.leading_zeros()) as u8;
    let bits = if v > 0 {
        abs_v as u16
    } else {
        (abs_v as u16) ^ ((1u16 << cat) - 1)
    };
    (cat, bits)
}

fn encode_block_zz(
    bw: &mut EntropyBitWriter,
    zz: &[i32; 64],
    dc_pred: &mut i32,
    dc_lut: &[(u16, u8); 256],
    ac_lut: &[(u16, u8); 256],
) {
    let diff = zz[0] - *dc_pred;
    *dc_pred = zz[0];
    let (dc_cat, dc_bits) = magnitude_category_and_bits(diff);
    let (hc, hl) = dc_lut[usize::from(dc_cat)];
    bw.push_bits(hc, hl);
    bw.push_bits(dc_bits, dc_cat);

    let mut zero_run = 0u8;
    for &coef in &zz[1..] {
        if coef == 0 {
            zero_run += 1;
        } else {
            while zero_run >= 16 {
                let (zc, zl) = ac_lut[0xF0];
                bw.push_bits(zc, zl);
                zero_run -= 16;
            }
            let (cat, bits) = magnitude_category_and_bits(coef);
            let sym = (zero_run << 4) | cat;
            let (ac, al) = ac_lut[usize::from(sym)];
            bw.push_bits(ac, al);
            bw.push_bits(bits, cat);
            zero_run = 0;
        }
    }
    if zero_run > 0 {
        let (ec, el) = ac_lut[0x00];
        bw.push_bits(ec, el);
    }
}

/// Encode raw row-major `RGB24` pixels into a standard JFIF Baseline DCT (`SOF0`, `4:4:4`) JPEG
/// (`quality` in `1..=100`, `0` unsafe, `0` external crates).
pub fn encode_baseline_jpeg_rgb24(
    width: usize,
    height: usize,
    rgb24: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > MAX_CODEC_IMAGE_DIM || height > MAX_CODEC_IMAGE_DIM {
        return Err(format!(
            "JPEG encode dimensions {width}x{height} outside 1..={MAX_CODEC_IMAGE_DIM}"
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "JPEG encode byte length overflow".to_owned())?;
    if rgb24.len() != expected {
        return Err(format!(
            "JPEG encode RGB24 length mismatch: got {}, expected {expected}",
            rgb24.len()
        ));
    }

    let q = quality.clamp(1, 100) as i32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut qtable_nat = [1u8; 64];
    for i in 0..64 {
        let v = (i32::from(STD_LUMA_QTABLE_NATURAL[i]) * scale + 50) / 100;
        qtable_nat[i] = v.clamp(1, 255) as u8;
    }

    let mut out = Vec::with_capacity(512 + expected / 2);
    out.extend_from_slice(&JPEG_SOI_MAGIC);

    // JFIF APP0
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);

    // DQT (table 0)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    for z in 0..64 {
        out.push(qtable_nat[ZIGZAG_TO_NATURAL[z]]);
    }

    // SOF0 (8-bit, 3 components Y=1, Cb=2, Cr=3, 4:4:4 1x1)
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);

    // DHT (DC table 0 + AC table 0)
    let dc_seg_len = 2 + 1 + 16 + STD_DC_LUMA_SYMS.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dc_seg_len as u16).to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&STD_DC_LUMA_COUNTS);
    out.extend_from_slice(&STD_DC_LUMA_SYMS);

    let ac_seg_len = 2 + 1 + 16 + STD_AC_LUMA_SYMS.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(ac_seg_len as u16).to_be_bytes());
    out.push(0x10);
    out.extend_from_slice(&STD_AC_LUMA_COUNTS);
    out.extend_from_slice(&STD_AC_LUMA_SYMS);

    // SOS
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 63, 0x00,
    ]);

    let dc_lut = build_huff_encode_lut(&STD_DC_LUMA_COUNTS, &STD_DC_LUMA_SYMS);
    let ac_lut = build_huff_encode_lut(&STD_AC_LUMA_COUNTS, &STD_AC_LUMA_SYMS);
    let mut bw = EntropyBitWriter::new();
    let mut dc_preds = [0i32; 3];
    let mcu_cols = width.div_ceil(8);
    let mcu_rows = height.div_ceil(8);

    let mut y_blk = [0u8; 64];
    let mut cb_blk = [0u8; 64];
    let mut cr_blk = [0u8; 64];

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            for r in 0..8 {
                let py = (my * 8 + r).min(height - 1);
                for c in 0..8 {
                    let px = (mx * 8 + c).min(width - 1);
                    let off = (py * width + px) * 3;
                    let (rf, gf, bf) = (
                        f32::from(rgb24[off]),
                        f32::from(rgb24[off + 1]),
                        f32::from(rgb24[off + 2]),
                    );
                    let yv = (0.299 * rf + 0.587 * gf + 0.114 * bf)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let cbv = (-0.168_736 * rf - 0.331_264 * gf + 0.5 * bf + 128.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let crv = (0.5 * rf - 0.418_688 * gf - 0.081_312 * bf + 128.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    y_blk[r * 8 + c] = yv;
                    cb_blk[r * 8 + c] = cbv;
                    cr_blk[r * 8 + c] = crv;
                }
            }
            let y_zz = fdct_8x8_quantize(&y_blk, &qtable_nat);
            let cb_zz = fdct_8x8_quantize(&cb_blk, &qtable_nat);
            let cr_zz = fdct_8x8_quantize(&cr_blk, &qtable_nat);
            encode_block_zz(&mut bw, &y_zz, &mut dc_preds[0], &dc_lut, &ac_lut);
            encode_block_zz(&mut bw, &cb_zz, &mut dc_preds[1], &dc_lut, &ac_lut);
            encode_block_zz(&mut bw, &cr_zz, &mut dc_preds[2], &dc_lut, &ac_lut);
        }
    }

    out.extend_from_slice(&bw.finish());
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_custom_subsampled_jpeg_for_test(
        width: usize,
        height: usize,
        rgb24: &[u8],
        y_hs: u8,
        y_vs: u8,
        grayscale: bool,
        dri: u16,
    ) -> Vec<u8> {
        let qtable_nat = [1u8; 64]; // lossless quant step = 1
        let mut out = Vec::new();
        out.extend_from_slice(&JPEG_SOI_MAGIC);
        out.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x06, b't', b'e', b's', b't']); // COM
        if dri > 0 {
            out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
            out.extend_from_slice(&dri.to_be_bytes());
        }
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);

        if grayscale {
            out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8]);
            out.extend_from_slice(&(height as u16).to_be_bytes());
            out.extend_from_slice(&(width as u16).to_be_bytes());
            out.extend_from_slice(&[1, 1, 0x11, 0]);
        } else {
            out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
            out.extend_from_slice(&(height as u16).to_be_bytes());
            out.extend_from_slice(&(width as u16).to_be_bytes());
            out.extend_from_slice(&[3, 1, (y_hs << 4) | y_vs, 0, 2, 0x11, 0, 3, 0x11, 0]);
        }

        let dc_seg_len = 2 + 1 + 16 + STD_DC_LUMA_SYMS.len();
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&(dc_seg_len as u16).to_be_bytes());
        out.push(0x00);
        out.extend_from_slice(&STD_DC_LUMA_COUNTS);
        out.extend_from_slice(&STD_DC_LUMA_SYMS);

        let ac_seg_len = 2 + 1 + 16 + STD_AC_LUMA_SYMS.len();
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&(ac_seg_len as u16).to_be_bytes());
        out.push(0x10);
        out.extend_from_slice(&STD_AC_LUMA_COUNTS);
        out.extend_from_slice(&STD_AC_LUMA_SYMS);

        if grayscale {
            out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 63, 0x00]);
        } else {
            out.extend_from_slice(&[
                0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 63, 0x00,
            ]);
        }

        let dc_lut = build_huff_encode_lut(&STD_DC_LUMA_COUNTS, &STD_DC_LUMA_SYMS);
        let ac_lut = build_huff_encode_lut(&STD_AC_LUMA_COUNTS, &STD_AC_LUMA_SYMS);
        let mut bw = EntropyBitWriter::new();
        let mut dc_preds = [0i32; 3];
        let hs = usize::from(if grayscale { 1 } else { y_hs });
        let vs = usize::from(if grayscale { 1 } else { y_vs });
        let mcu_cols = width.div_ceil(hs * 8);
        let mcu_rows = height.div_ceil(vs * 8);
        let total_mcus = mcu_cols * mcu_rows;
        let mut mcu_idx = 0usize;
        let mut rst_idx = 0u8;

        for my in 0..mcu_rows {
            for mx in 0..mcu_cols {
                for vy in 0..vs {
                    for hx in 0..hs {
                        let mut y_blk = [0u8; 64];
                        for r in 0..8 {
                            let py = ((my * vs + vy) * 8 + r).min(height - 1);
                            for c in 0..8 {
                                let px = ((mx * hs + hx) * 8 + c).min(width - 1);
                                let off = (py * width + px) * 3;
                                let (rf, gf, bf) = (
                                    f32::from(rgb24[off]),
                                    f32::from(rgb24[off + 1]),
                                    f32::from(rgb24[off + 2]),
                                );
                                y_blk[r * 8 + c] =
                                    (0.299 * rf + 0.587 * gf + 0.114 * bf).round().clamp(0.0, 255.0)
                                        as u8;
                            }
                        }
                        let zz = fdct_8x8_quantize(&y_blk, &qtable_nat);
                        encode_block_zz(&mut bw, &zz, &mut dc_preds[0], &dc_lut, &ac_lut);
                    }
                }
                if !grayscale {
                    let mut cb_blk = [128u8; 64];
                    let mut cr_blk = [128u8; 64];
                    for r in 0..8 {
                        for c in 0..8 {
                            let mut cb_acc = 0.0f32;
                            let mut cr_acc = 0.0f32;
                            for dy in 0..vs {
                                let py = (my * vs * 8 + r * vs + dy).min(height - 1);
                                for dx in 0..hs {
                                    let px = (mx * hs * 8 + c * hs + dx).min(width - 1);
                                    let off = (py * width + px) * 3;
                                    let (rf, gf, bf) = (
                                        f32::from(rgb24[off]),
                                        f32::from(rgb24[off + 1]),
                                        f32::from(rgb24[off + 2]),
                                    );
                                    cb_acc += -0.168_736 * rf - 0.331_264 * gf + 0.5 * bf + 128.0;
                                    cr_acc += 0.5 * rf - 0.418_688 * gf - 0.081_312 * bf + 128.0;
                                }
                            }
                            let inv_area = 1.0 / ((hs * vs) as f32);
                            cb_blk[r * 8 + c] = (cb_acc * inv_area).round().clamp(0.0, 255.0) as u8;
                            cr_blk[r * 8 + c] = (cr_acc * inv_area).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                    let cb_zz = fdct_8x8_quantize(&cb_blk, &qtable_nat);
                    let cr_zz = fdct_8x8_quantize(&cr_blk, &qtable_nat);
                    encode_block_zz(&mut bw, &cb_zz, &mut dc_preds[1], &dc_lut, &ac_lut);
                    encode_block_zz(&mut bw, &cr_zz, &mut dc_preds[2], &dc_lut, &ac_lut);
                }
                mcu_idx += 1;
                if dri > 0 && mcu_idx < total_mcus && mcu_idx % usize::from(dri) == 0 {
                    bw.pad_and_emit_rst(rst_idx);
                    rst_idx = (rst_idx + 1) & 7;
                    dc_preds = [0; 3];
                }
            }
        }
        out.extend_from_slice(&bw.finish());
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn test_idct_8x8_matches_f64_2d_cosine_oracle() {
        let mut coeffs = [0i32; 64];
        for (i, slot) in coeffs.iter_mut().enumerate() {
            *slot = ((i as i32 * 37 + 13) % 81) - 40;
        }
        coeffs[0] = 240;

        let mut fast_out = [0u8; 64];
        idct_8x8_to_u8(&coeffs, &mut fast_out);

        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0f64;
                for v in 0..8 {
                    let cv = if v == 0 {
                        core::f64::consts::FRAC_1_SQRT_2
                    } else {
                        1.0
                    };
                    for u in 0..8 {
                        let cu = if u == 0 {
                            core::f64::consts::FRAC_1_SQRT_2
                        } else {
                            1.0
                        };
                        let cos_u = (((2 * x + 1) * u) as f64 * core::f64::consts::PI / 16.0).cos();
                        let cos_v = (((2 * y + 1) * v) as f64 * core::f64::consts::PI / 16.0).cos();
                        sum += 0.25 * cu * cv * f64::from(coeffs[v * 8 + u]) * cos_u * cos_v;
                    }
                }
                let expected = (sum + 128.0).round().clamp(0.0, 255.0) as i32;
                let got = i32::from(fast_out[y * 8 + x]);
                assert!(
                    (got - expected).abs() <= 1,
                    "IDCT mismatch at ({x},{y}): got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn test_jpeg_444_420_422_grayscale_dri_stuffing_and_guards() {
        // Smooth gradient + high-frequency checkerboard triggers 0xFF 0x00 byte stuffing
        let (w, h) = (33usize, 19usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                rgb[off] = ((x * 255) / w) as u8;
                rgb[off + 1] = ((y * 255) / h) as u8;
                rgb[off + 2] = (((x + y) * 7) % 256) as u8;
            }
        }

        // 1. Standard JFIF 4:4:4 quality=95 roundtrip
        let jpg_444 = encode_baseline_jpeg_rgb24(w, h, &rgb, 95).expect("encode 4:4:4 JPEG");
        let (dw, dh, dec_444) = decode_jpeg_to_rgb24(&jpg_444).expect("decode 4:4:4 JPEG");
        assert_eq!((dw, dh), (w, h));
        let mean_abs_err_444: f64 = rgb
            .iter()
            .zip(dec_444.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / (rgb.len() as f64);
        assert!(
            mean_abs_err_444 < 2.5,
            "4:4:4 JPEG MAE too high: {mean_abs_err_444}"
        );

        // 2. 4:2:0 subsampling + DRI=2 restart markers (RST0..RST7 wraparound)
        let jpg_420 = encode_custom_subsampled_jpeg_for_test(w, h, &rgb, 2, 2, false, 2);
        let (dw2, dh2, dec_420) = decode_jpeg_to_rgb24(&jpg_420).expect("decode 4:2:0 + DRI JPEG");
        assert_eq!((dw2, dh2), (w, h));
        let mae_420: f64 = rgb
            .iter()
            .zip(dec_420.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / (rgb.len() as f64);
        assert!(mae_420 < 4.5, "4:2:0 JPEG MAE too high: {mae_420}");

        // 3. 4:2:2 horizontal subsampling
        let jpg_422 = encode_custom_subsampled_jpeg_for_test(w, h, &rgb, 2, 1, false, 0);
        let (dw3, dh3, dec_422) = decode_jpeg_to_rgb24(&jpg_422).expect("decode 4:2:2 JPEG");
        assert_eq!((dw3, dh3), (w, h));
        assert_eq!(dec_422.len(), w * h * 3);

        // 4. 1-channel Grayscale + DRI=3
        let mut gray_rgb = vec![0u8; 16 * 16 * 3];
        for i in 0..(16 * 16) {
            let v = (i as u8).wrapping_mul(17);
            gray_rgb[i * 3] = v;
            gray_rgb[i * 3 + 1] = v;
            gray_rgb[i * 3 + 2] = v;
        }
        let jpg_gray = encode_custom_subsampled_jpeg_for_test(16, 16, &gray_rgb, 1, 1, true, 3);
        let (_, _, dec_gray) = decode_jpeg_to_rgb24(&jpg_gray).expect("decode Grayscale JPEG");
        let max_gray_diff = gray_rgb
            .iter()
            .zip(dec_gray.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_gray_diff <= 2,
            "Grayscale Q=1 max diff {max_gray_diff} > 2"
        );

        // 5. Progressive SOF2 (0xFFC2) explicitly rejected fail-closed
        let prog = [
            0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x0B, 8, 0x00, 16, 0x00, 16, 1, 1, 0x11, 0, 0xFF, 0xD9,
        ];
        let err_prog = decode_jpeg_to_rgb24(&prog).unwrap_err();
        assert!(
            err_prog.contains("SOF2"),
            "expected explicit SOF2 rejection, got: {err_prog}"
        );

        // 6. Oversized > 4096x4096 SOF0 rejected fail-closed before allocation
        let huge = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x10, 0x01, 0x10, 0x01, 1, 1, 0x11, 0, 0xFF,
            0xD9,
        ];
        assert!(decode_jpeg_to_rgb24(&huge).is_err());
    }
}
