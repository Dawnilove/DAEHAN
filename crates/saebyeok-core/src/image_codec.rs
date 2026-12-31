// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust multimodal image codec (`0` unsafe, `0` OS I/O, `0` external crates):
//! - RFC 4648 Base64 encode/decode
//! - PNG encoder (stored DEFLATE + Adler-32 + IEEE CRC-32) & decoder (5 scanline unfilters,
//!   RGB8/RGBA8/Grayscale8, non-interlaced, `<= 4096x4096`, decompression-bomb guard)
//! - Baseline DCT JPEG (`SOF0` `4:4:4`/`4:2:0`/`4:2:2`/Grayscale, `DRI`, `0xFF00` stuffing, `<= 4096x4096`)
//! - 24/32-bit Windows BMP encoder/decoder including `BI_BITFIELDS` R/G/B masks & overlap guards
//! - Magic-sniffing [`decode_image_bytes`] and OpenAI Data-URI [`decode_data_uri_image`]

pub use crate::deflate::MAX_PNG_DECOMPRESSED_BYTES;
use crate::deflate::{adler32, inflate_zlib};
pub use crate::jpeg_codec::{decode_jpeg_to_rgb24, encode_baseline_jpeg_rgb24, JPEG_SOI_MAGIC};

/// Maximum width or height accepted by the PNG, JPEG, and BMP decoders (`4096x4096`).
pub const MAX_CODEC_IMAGE_DIM: usize = 4096;
/// 8-byte PNG file signature (`\x89PNG\r\n\x1a\n`).
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Pure-Rust RFC 4648 base64 decoder (`0` unsafe, `0` external crates, ignores ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            buf[count] = 0;
            count += 1;
        } else {
            if pad > 0 {
                return Err("invalid base64: non-padding character after '='".to_owned());
            }
            let v = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return Err(format!("invalid base64 byte 0x{b:02X}")),
            };
            buf[count] = v;
            count += 1;
        }
        if count == 4 {
            if pad > 2 {
                return Err("invalid base64 padding".to_owned());
            }
            let triple = (u32::from(buf[0]) << 18)
                | (u32::from(buf[1]) << 12)
                | (u32::from(buf[2]) << 6)
                | u32::from(buf[3]);
            out.push(((triple >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((triple >> 8) & 0xFF) as u8);
            }
            if pad == 0 {
                out.push((triple & 0xFF) as u8);
            }
            count = 0;
            pad = 0;
        }
    }
    if count != 0 {
        return Err("invalid base64 length (not a multiple of 4)".to_owned());
    }
    Ok(out)
}

/// Pure-Rust RFC 4648 standard base64 encoder (`0` unsafe, `0` external crates).
#[must_use]
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn png_crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    crc
}

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    !png_crc32_update(png_crc32_update(0xFFFF_FFFF, chunk_type), data)
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Encode raw row-major `RGB24` pixels as a valid non-interlaced 8-bit RGB PNG using stored
/// DEFLATE blocks, RFC 1950 Adler-32, and IEEE 802.3 chunk CRC-32 (`0` unsafe, `0` external crates).
#[must_use]
pub fn encode_png_rgb8(width: usize, height: usize, data: &[u8]) -> Vec<u8> {
    let row_bytes = width * 3;
    let mut raw = Vec::with_capacity(height * (1 + row_bytes));
    for y in 0..height {
        raw.push(0u8);
        let start = y * row_bytes;
        raw.extend_from_slice(&data[start..start + row_bytes]);
    }

    let num_blocks = raw.len().max(1).div_ceil(65_535);
    let mut zlib = Vec::with_capacity(2 + raw.len() + num_blocks * 5 + 4);
    zlib.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let chunks: Vec<&[u8]> = raw.chunks(65_535).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            zlib.push(u8::from(idx + 1 == chunks.len()));
            let len = chunk.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(chunk);
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;

    let mut png = Vec::with_capacity(8 + 25 + 12 + zlib.len() + 12);
    png.extend_from_slice(&PNG_SIGNATURE);
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

/// Decode a pure-Rust non-interlaced 8-bit PNG (`RGB8`, `RGBA8`, or `Grayscale8`,
/// `width <= 4096 && height <= 4096`, fail-closed CRC-32/Adler-32/bomb verification)
/// into `(width, height, rgb24)`.
pub fn decode_png_to_rgb24(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 8 || bytes[0..8] != PNG_SIGNATURE {
        return Err("invalid PNG signature".to_owned());
    }
    let mut pos = 8usize;
    let mut ihdr: Option<(usize, usize, u8)> = None;
    let mut idat = Vec::new();
    let mut saw_iend = false;

    while pos < bytes.len() {
        if pos + 12 > bytes.len() {
            return Err("truncated PNG chunk header".to_owned());
        }
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_owned())?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| "PNG chunk CRC overflow".to_owned())?;
        if crc_end > bytes.len() {
            return Err("truncated PNG chunk payload".to_owned());
        }
        let chunk_data = &bytes[data_start..data_end];
        let expected_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let actual_crc = png_crc32(&ctype, chunk_data);
        if actual_crc != expected_crc {
            return Err(format!(
                "PNG chunk CRC32 mismatch (expected 0x{expected_crc:08X}, actual 0x{actual_crc:08X})"
            ));
        }
        pos = crc_end;

        match &ctype {
            b"IHDR" => {
                if ihdr.is_some() || chunk_data.len() != 13 {
                    return Err("invalid or duplicate PNG IHDR chunk".to_owned());
                }
                let w = u32::from_be_bytes([
                    chunk_data[0],
                    chunk_data[1],
                    chunk_data[2],
                    chunk_data[3],
                ]) as usize;
                let h = u32::from_be_bytes([
                    chunk_data[4],
                    chunk_data[5],
                    chunk_data[6],
                    chunk_data[7],
                ]) as usize;
                let (bit_depth, color_type, compression, filter, interlace) = (
                    chunk_data[8],
                    chunk_data[9],
                    chunk_data[10],
                    chunk_data[11],
                    chunk_data[12],
                );
                if w == 0 || h == 0 || w > MAX_CODEC_IMAGE_DIM || h > MAX_CODEC_IMAGE_DIM {
                    return Err(format!(
                        "PNG dimensions {w}x{h} outside supported 1..={MAX_CODEC_IMAGE_DIM}"
                    ));
                }
                if bit_depth != 8 || !matches!(color_type, 0 | 2 | 6) {
                    return Err(format!(
                        "unsupported PNG bit_depth={bit_depth} color_type={color_type}"
                    ));
                }
                if compression != 0 || filter != 0 || interlace != 0 {
                    return Err(format!(
                        "unsupported PNG compression={compression} filter={filter} interlace={interlace}"
                    ));
                }
                ihdr = Some((w, h, color_type));
            }
            b"IDAT" => {
                if ihdr.is_none() || saw_iend {
                    return Err("PNG IDAT out of order".to_owned());
                }
                if idat.len().saturating_add(chunk_data.len()) > MAX_PNG_DECOMPRESSED_BYTES {
                    return Err("PNG IDAT stream exceeds maximum compressed ceiling".to_owned());
                }
                idat.extend_from_slice(chunk_data);
            }
            b"IEND" => {
                if !chunk_data.is_empty() {
                    return Err("non-empty PNG IEND chunk".to_owned());
                }
                saw_iend = true;
                break;
            }
            _ => {
                if ihdr.is_none() {
                    return Err("PNG missing leading IHDR chunk".to_owned());
                }
            }
        }
    }

    let (width, height, color_type) = ihdr.ok_or_else(|| "PNG missing IHDR".to_owned())?;
    if !saw_iend || idat.is_empty() {
        return Err("PNG missing IDAT or IEND chunk".to_owned());
    }
    let bpp: usize = match color_type {
        0 => 1,
        2 => 3,
        6 => 4,
        _ => unreachable!(),
    };
    let row_bytes = width
        .checked_mul(bpp)
        .ok_or_else(|| "PNG row stride overflow".to_owned())?;
    let expected_raw = height
        .checked_mul(row_bytes + 1)
        .ok_or_else(|| "PNG raw scanline byte overflow".to_owned())?;
    let raw = inflate_zlib(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(format!(
            "PNG inflated length mismatch: got {} B, expected {expected_raw} B",
            raw.len()
        ));
    }

    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    let mut rgb = Vec::with_capacity(width * height * 3);

    for y in 0..height {
        let line = &raw[y * (row_bytes + 1)..(y + 1) * (row_bytes + 1)];
        let src = &line[1..];
        match line[0] {
            0 => cur_row.copy_from_slice(src),
            1 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    cur_row[i] = src[i].wrapping_add(a);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    cur_row[i] = src[i].wrapping_add(prev_row[i]);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    cur_row[i] =
                        src[i].wrapping_add(((u16::from(a) + u16::from(prev_row[i])) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    let b = prev_row[i];
                    let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
                    cur_row[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => return Err(format!("invalid PNG scanline filter type {other}")),
        }
        match color_type {
            2 => rgb.extend_from_slice(&cur_row),
            6 => {
                for px in cur_row.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
            }
            0 => {
                for &g in &cur_row {
                    rgb.extend_from_slice(&[g, g, g]);
                }
            }
            _ => unreachable!(),
        }
        core::mem::swap(&mut prev_row, &mut cur_row);
    }

    Ok((width, height, rgb))
}

/// Encode raw row-major `RGB24` pixels to uncompressed 24-bit BGR Windows BMP bytes (bottom-up, 4-byte padded rows).
#[must_use]
pub fn encode_bmp_24(width: usize, height: usize, data: &[u8]) -> Vec<u8> {
    let row_bytes = width * 3;
    let stride = (row_bytes + 3) & !3;
    let pixel_bytes = stride * height;
    let file_size = 54 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let pad = stride - row_bytes;
    for y in (0..height).rev() {
        let row_start = y * width * 3;
        for x in 0..width {
            let p = row_start + x * 3;
            out.extend_from_slice(&[data[p + 2], data[p + 1], data[p]]);
        }
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    out
}

/// Decode an uncompressed 24-bit BGR or 32-bit BGRA / `BI_BITFIELDS` Windows BMP image (`0` external crates)
/// into `(width, height, rgb24)`.
pub fn decode_bmp_to_rgb24(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err("invalid BMP header (expected 'BM' magic and >= 54 bytes)".to_owned());
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
    let header_end = 14usize
        .checked_add(dib_size)
        .ok_or_else(|| "BMP DIB header size overflow".to_owned())?;
    if dib_size < 40 || bytes.len() < header_end {
        return Err(format!("unsupported BMP DIB header size {dib_size}"));
    }
    if pixel_offset < header_end {
        return Err(format!(
            "invalid BMP pixel_offset {pixel_offset} overlaps header (14 + dib_size = {header_end})"
        ));
    }
    let raw_w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if raw_w <= 0 || raw_h == 0 || planes != 1 {
        return Err(format!(
            "invalid BMP geometry w={raw_w} h={raw_h} planes={planes}"
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "unsupported BMP bit depth {bpp} (expected 24 or 32)"
        ));
    }
    if compression != 0 && !(bpp == 32 && compression == 3) {
        return Err(format!("unsupported BMP compression {compression}"));
    }
    let width = raw_w as usize;
    let top_down = raw_h < 0;
    let height = raw_h.unsigned_abs() as usize;
    if width > MAX_CODEC_IMAGE_DIM || height > MAX_CODEC_IMAGE_DIM {
        return Err(format!(
            "BMP dimensions {width}x{height} exceed maximum {MAX_CODEC_IMAGE_DIM}x{MAX_CODEC_IMAGE_DIM}"
        ));
    }
    let bitfields = if bpp == 32 && compression == 3 {
        if bytes.len() < 66 || pixel_offset < 66 {
            return Err(
                "invalid 32-bit BI_BITFIELDS BMP: pixel_offset/len < 66 (overlaps channel masks)"
                    .to_owned(),
            );
        }
        let r_mask = u32::from_le_bytes([bytes[54], bytes[55], bytes[56], bytes[57]]);
        let g_mask = u32::from_le_bytes([bytes[58], bytes[59], bytes[60], bytes[61]]);
        let b_mask = u32::from_le_bytes([bytes[62], bytes[63], bytes[64], bytes[65]]);
        if r_mask == 0 || g_mask == 0 || b_mask == 0 {
            return Err("invalid 32-bit BI_BITFIELDS BMP: zero channel mask".to_owned());
        }
        Some((r_mask, g_mask, b_mask))
    } else {
        None
    };
    let bytes_per_px = usize::from(bpp / 8);
    let row_bytes = width
        .checked_mul(bytes_per_px)
        .ok_or_else(|| "BMP row stride overflow".to_owned())?;
    let stride = (row_bytes + 3) & !3;
    let needed = stride
        .checked_mul(height)
        .and_then(|n| pixel_offset.checked_add(n))
        .ok_or_else(|| "BMP payload size overflow".to_owned())?;
    if needed > bytes.len() {
        return Err(format!(
            "truncated BMP payload: need {needed} B, have {} B",
            bytes.len()
        ));
    }
    let total = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "BMP RGB output overflow".to_owned())?;
    let mut data = vec![0u8; total];
    if let Some((r_mask, g_mask, b_mask)) = bitfields {
        let (r_sh, g_sh, b_sh) = (
            r_mask.trailing_zeros(),
            g_mask.trailing_zeros(),
            b_mask.trailing_zeros(),
        );
        let (r_max, g_max, b_max) = (r_mask >> r_sh, g_mask >> g_sh, b_mask >> b_sh);
        let extract = |px: u32, mask: u32, sh: u32, max_v: u32| -> u8 {
            let raw = (px & mask) >> sh;
            if max_v == 255 {
                raw as u8
            } else {
                (((u64::from(raw) * 255) + (u64::from(max_v) / 2)) / u64::from(max_v)).min(255)
                    as u8
            }
        };
        for row in 0..height {
            let src_row = if top_down { row } else { height - 1 - row };
            let src_off = pixel_offset + src_row * stride;
            let dst_off = row * width * 3;
            for x in 0..width {
                let sp = src_off + x * 4;
                let px = u32::from_le_bytes([bytes[sp], bytes[sp + 1], bytes[sp + 2], bytes[sp + 3]]);
                let dp = dst_off + x * 3;
                data[dp] = extract(px, r_mask, r_sh, r_max);
                data[dp + 1] = extract(px, g_mask, g_sh, g_max);
                data[dp + 2] = extract(px, b_mask, b_sh, b_max);
            }
        }
    } else {
        for row in 0..height {
            let src_row = if top_down { row } else { height - 1 - row };
            let src_off = pixel_offset + src_row * stride;
            let dst_off = row * width * 3;
            for x in 0..width {
                let sp = src_off + x * bytes_per_px;
                let dp = dst_off + x * 3;
                data[dp] = bytes[sp + 2];
                data[dp + 1] = bytes[sp + 1];
                data[dp + 2] = bytes[sp];
            }
        }
    }
    Ok((width, height, data))
}

/// Extract raw decoded payload bytes from an OpenAI-style `data:image/...;base64,<payload>` URI.
pub fn decode_data_uri_payload(uri: &str) -> Result<Vec<u8>, String> {
    let trimmed = uri.trim();
    let rest = trimmed
        .strip_prefix("data:")
        .ok_or_else(|| "image_url must start with 'data:' base64 URI".to_owned())?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data URI (missing ',' separator)".to_owned())?;
    if !meta.to_ascii_lowercase().contains(";base64") {
        return Err("only ';base64' image data URIs are supported".to_owned());
    }
    decode_base64(payload)
}

/// Auto-detect by magic header (`PNG`, `JPEG 0xFFD8`, `BMP`, or `PPM P6/P3`) and decode into `(width, height, rgb24)`.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() >= 8 && bytes[0..8] == PNG_SIGNATURE {
        decode_png_to_rgb24(bytes)
    } else if bytes.len() >= 2 && bytes[0..2] == JPEG_SOI_MAGIC {
        decode_jpeg_to_rgb24(bytes)
    } else if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        decode_bmp_to_rgb24(bytes)
    } else {
        let img = crate::vision::RgbImage::from_ppm_bytes(bytes)?;
        Ok((img.width, img.height, img.data))
    }
}

/// Decode an OpenAI-style `data:image/{png,jpeg,jpg,bmp,x-portable-pixmap};base64,<payload>` URI
/// natively into `(width, height, rgb24)` (`0` external crates).
pub fn decode_data_uri_image(uri: &str) -> Result<(usize, usize, Vec<u8>), String> {
    let trimmed = uri.trim();
    let rest = trimmed
        .strip_prefix("data:")
        .ok_or_else(|| "image_url must start with 'data:' base64 URI".to_owned())?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data URI (missing ',' separator)".to_owned())?;
    let meta_lower = meta.to_ascii_lowercase();
    if !meta_lower.contains(";base64") {
        return Err("only ';base64' image data URIs are supported".to_owned());
    }
    let mime = meta_lower.split(';').next().unwrap_or("").trim();
    let raw = decode_base64(payload)?;
    match mime {
        "image/png" => decode_png_to_rgb24(&raw),
        "image/jpeg" | "image/jpg" => decode_jpeg_to_rgb24(&raw),
        "image/bmp" | "image/x-ms-bmp" => decode_bmp_to_rgb24(&raw),
        "image/x-portable-pixmap" | "image/ppm" | "" | "application/octet-stream" => {
            decode_image_bytes(&raw)
        }
        other if other.starts_with("image/") => decode_image_bytes(&raw),
        other => Err(format!("unsupported data URI MIME type '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deflate::{encode_fixed_huffman_zlib_for_test, TestBitWriter};

    fn wrap_png(w: u32, h: u32, color_type: u8, zlib: &[u8]) -> Vec<u8> {
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&w.to_be_bytes());
        ihdr[4..8].copy_from_slice(&h.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = color_type;
        let mut png = Vec::new();
        png.extend_from_slice(&PNG_SIGNATURE);
        write_png_chunk(&mut png, b"IHDR", &ihdr);
        write_png_chunk(&mut png, b"IDAT", zlib);
        write_png_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn test_png_stored_fixed_dynamic_filters_color_types_and_bomb_guard() {
        let rgb = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 11, 22, 33, 44, 55, 66, 77, 88, 99,
        ];
        let png = encode_png_rgb8(3, 2, &rgb);
        assert_eq!(
            decode_png_to_rgb24(&png).expect("stored PNG"),
            (3, 2, rgb.clone())
        );
        let uri = format!("data:image/png;base64,{}", encode_base64(&png));
        assert_eq!(decode_data_uri_payload(&uri).expect("PNG data URI"), png);
        assert_eq!(
            decode_data_uri_image(&uri).expect("PNG data URI decode"),
            (3, 2, rgb)
        );

        let rows: [[u8; 6]; 5] = [
            [10, 20, 30, 40, 50, 60],
            [15, 25, 35, 55, 65, 75],
            [20, 30, 40, 60, 70, 80],
            [25, 35, 45, 70, 80, 90],
            [30, 40, 50, 85, 95, 105],
        ];
        let mut raw_filtered = Vec::new();
        for (y, row) in rows.iter().enumerate() {
            let prev = if y == 0 { &[0u8; 6] } else { &rows[y - 1] };
            let ftype = y as u8;
            raw_filtered.push(ftype);
            for i in 0..6 {
                let a = if i >= 3 { row[i - 3] } else { 0 };
                let b = prev[i];
                let c = if i >= 3 { prev[i - 3] } else { 0 };
                let pred = match ftype {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) >> 1) as u8,
                    _ => paeth_predictor(a, b, c),
                };
                raw_filtered.push(row[i].wrapping_sub(pred));
            }
        }
        let fixed_png = wrap_png(2, 5, 2, &encode_fixed_huffman_zlib_for_test(&raw_filtered));
        let dec_fixed = decode_png_to_rgb24(&fixed_png).expect("fixed 5-filter PNG");
        let expected_flat: Vec<u8> = rows.iter().flatten().copied().collect();
        assert_eq!(dec_fixed.2, expected_flat);

        let gray_png = wrap_png(2, 1, 0, &encode_fixed_huffman_zlib_for_test(&[0u8, 42, 99]));
        assert_eq!(
            decode_png_to_rgb24(&gray_png).expect("Gray8 PNG").2,
            vec![42, 42, 42, 99, 99, 99]
        );
        let rgba_raw = [0u8, 10, 20, 30, 255, 40, 50, 60, 128];
        let rgba_png = wrap_png(2, 1, 6, &encode_fixed_huffman_zlib_for_test(&rgba_raw));
        assert_eq!(
            decode_png_to_rgb24(&rgba_png).expect("RGBA8 PNG").2,
            vec![10, 20, 30, 40, 50, 60]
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
        assert!(decode_png_to_rgb24(&wrap_png(1024, 1024, 0, &bomb_zlib)).is_err());
        assert!(decode_png_to_rgb24(&wrap_png(4097, 1, 2, &bomb_zlib)).is_err());
    }

    #[test]
    fn test_jpeg_magic_and_data_uri_native_decode() {
        let rgb = vec![120u8; 8 * 8 * 3];
        let jpg = encode_baseline_jpeg_rgb24(8, 8, &rgb, 95).expect("encode jpeg");
        let (w, h, dec) = decode_image_bytes(&jpg).expect("auto-detect 0xFFD8 JPEG");
        assert_eq!((w, h), (8, 8));
        assert!(dec.iter().all(|&v| v.abs_diff(120) <= 2));

        let uri_jpeg = format!("data:image/jpeg;base64,{}", encode_base64(&jpg));
        let (uw, uh, udec) = decode_data_uri_image(&uri_jpeg).expect("data:image/jpeg URI");
        assert_eq!((uw, uh, udec), (w, h, dec));

        let uri_jpg = format!("data:image/jpg;base64,{}", encode_base64(&jpg));
        assert_eq!(
            decode_data_uri_image(&uri_jpg).expect("data:image/jpg URI").0,
            8
        );
    }

    #[test]
    fn test_base64_bmp_24_32_bitfields_and_overlap_guards() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("  YWJj\nZA== ").unwrap(), b"abcd");
        assert!(decode_base64("!!!").is_err());

        let rgb = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 11, 22, 33, 44, 55, 66, 77, 88, 99,
        ];
        let bmp = encode_bmp_24(3, 2, &rgb);
        assert_eq!(decode_bmp_to_rgb24(&bmp).expect("24-bit BMP"), (3, 2, rgb));
        let uri = format!("data:image/bmp;base64,{}", encode_base64(&bmp));
        assert_eq!(decode_data_uri_payload(&uri).expect("BMP data URI"), bmp);

        let pixel_offset = 66u32;
        let mut bf = Vec::new();
        bf.extend_from_slice(b"BM");
        bf.extend_from_slice(&(pixel_offset + 8).to_le_bytes());
        bf.extend_from_slice(&0u32.to_le_bytes());
        bf.extend_from_slice(&pixel_offset.to_le_bytes());
        bf.extend_from_slice(&40u32.to_le_bytes());
        bf.extend_from_slice(&2i32.to_le_bytes());
        bf.extend_from_slice(&(-1i32).to_le_bytes());
        bf.extend_from_slice(&1u16.to_le_bytes());
        bf.extend_from_slice(&32u16.to_le_bytes());
        bf.extend_from_slice(&3u32.to_le_bytes());
        bf.extend_from_slice(&8u32.to_le_bytes());
        bf.extend_from_slice(&2835u32.to_le_bytes());
        bf.extend_from_slice(&2835u32.to_le_bytes());
        bf.extend_from_slice(&0u32.to_le_bytes());
        bf.extend_from_slice(&0u32.to_le_bytes());
        bf.extend_from_slice(&0x0000_00FFu32.to_le_bytes());
        bf.extend_from_slice(&0x0000_FF00u32.to_le_bytes());
        bf.extend_from_slice(&0x00FF_0000u32.to_le_bytes());
        bf.extend_from_slice(&[10, 20, 30, 255, 200, 150, 50, 128]);
        assert_eq!(
            decode_bmp_to_rgb24(&bf).expect("32-bit BI_BITFIELDS").2,
            vec![10, 20, 30, 200, 150, 50]
        );

        let mut bad_off = bf.clone();
        bad_off[10..14].copy_from_slice(&40u32.to_le_bytes());
        assert!(decode_bmp_to_rgb24(&bad_off).is_err());
        let mut bad_mask_off = bf.clone();
        bad_mask_off[10..14].copy_from_slice(&54u32.to_le_bytes());
        assert!(decode_bmp_to_rgb24(&bad_mask_off).is_err());
        let mut bad_dim = bf;
        bad_dim[18..22].copy_from_slice(&4097i32.to_le_bytes());
        assert!(decode_bmp_to_rgb24(&bad_dim).is_err());
    }
}
