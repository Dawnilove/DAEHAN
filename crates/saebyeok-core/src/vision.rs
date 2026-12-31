// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `Qwen/Qwen3.6-35B-A3B` `Qwen3_5MoeVisionModel` (`27L ViT` + `2x2` `PatchMerger`)
//! `FP32` reference oracle, PNG / Baseline JPEG / BMP / PPM (`P6`/`P3`) + RGB24 image decoder
//! and preprocessor, bilinear `pos_embed` interpolation (`align_corners = true`), and axial 2D
//! Vision RoPE (`0` unsafe, `0` OS I/O, `0` external crates).

use crate::forward_oracle::matvec_f32;
pub use crate::image_codec::{decode_base64, encode_base64, MAX_CODEC_IMAGE_DIM};
use crate::math::SplitMix64;

/// Canonical ViT LayerNorm epsilon (`1e-6`).
pub const VISION_LAYERNORM_EPS: f32 = 1e-6;
/// Canonical ViT 2D axial RoPE frequency base (`10_000.0`).
pub const VISION_ROPE_THETA: f32 = 10_000.0;
/// Maximum supported PPM/raw vision width or height (`8,192` px) enforced BEFORE heap allocation (`P0-BUG-05`).
pub const MAX_VISION_IMAGE_DIM: usize = 8192;
/// Alias preserving `v3.6` symbol compatibility with `MAX_VISION_IMAGE_DIM`.
pub const MAX_PPM_IMAGE_DIM: usize = MAX_VISION_IMAGE_DIM;
/// Maximum supported PPM total pixel count (`64 MiPx` -> `192 MiB` RGB24) enforced before allocation.
pub const MAX_PPM_IMAGE_PIXELS: usize = 64 * 1024 * 1024;

const fn build_pixel_norm_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = ((i as f32) / 127.5) - 1.0;
        i += 1;
    }
    lut
}

const PIXEL_NORM_LUT: [f32; 256] = build_pixel_norm_lut();

/// Pure-Rust RGB24 image buffer (`width * height * 3` bytes, row-major `[H, W, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Construct a validated RGB24 image from raw interleaved bytes (`[R, G, B, ...]`).
    pub fn from_raw_rgb24(width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("RGB image dimensions must be non-zero".to_owned());
        }
        if width > MAX_VISION_IMAGE_DIM || height > MAX_VISION_IMAGE_DIM {
            return Err(format!(
                "RGB image dimensions {width}x{height} exceed limit {MAX_VISION_IMAGE_DIM}"
            ));
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| "RGB image size overflow".to_owned())?;
        if data.len() != expected {
            return Err(format!(
                "RGB24 byte length mismatch: got {}, expected {expected} ({width}x{height}x3)",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Generate a deterministic multi-frequency RGB24 test pattern (zero external files/deps).
    #[must_use]
    pub fn deterministic_test_pattern(width: usize, height: usize, seed: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let mut data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                let r = (((x * 255) / w.max(1)) as u32).wrapping_add(seed.wrapping_mul(17)) % 256;
                let g = (((y * 255) / h.max(1)) as u32).wrapping_add(seed.wrapping_mul(31)) % 256;
                let b = ((((x ^ y) * 19) as u32).wrapping_add(seed.wrapping_mul(53))) % 256;
                data[idx] = r as u8;
                data[idx + 1] = g as u8;
                data[idx + 2] = b as u8;
            }
        }
        Self {
            width: w,
            height: h,
            data,
        }
    }

    /// Parse a pure-Rust Netpbm PPM (`P6` binary or `P3` ASCII) image from raw bytes,
    /// validating dimension ceilings and remaining byte availability BEFORE allocating heap memory.
    pub fn from_ppm_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let next_token = |pos: &mut usize| -> Option<&[u8]> {
            while *pos < bytes.len() {
                let b = bytes[*pos];
                if b == b'#' {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                } else if b.is_ascii_whitespace() {
                    *pos += 1;
                } else {
                    break;
                }
            }
            if *pos >= bytes.len() {
                return None;
            }
            let start = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
                *pos += 1;
            }
            Some(&bytes[start..*pos])
        };

        let magic = next_token(&mut pos).ok_or_else(|| "empty PPM input".to_owned())?;
        let is_binary = match magic {
            b"P6" => true,
            b"P3" => false,
            _ => return Err("unsupported PPM magic (expected P6 or P3)".to_owned()),
        };

        let parse_usize = |tok: &[u8], label: &str| -> Result<usize, String> {
            core::str::from_utf8(tok)
                .map_err(|_| format!("invalid UTF-8 in PPM {label}"))?
                .parse::<usize>()
                .map_err(|e| format!("invalid PPM {label}: {e}"))
        };

        let w_tok = next_token(&mut pos).ok_or_else(|| "PPM missing width".to_owned())?;
        let h_tok = next_token(&mut pos).ok_or_else(|| "PPM missing height".to_owned())?;
        let max_tok = next_token(&mut pos).ok_or_else(|| "PPM missing maxval".to_owned())?;

        let width = parse_usize(w_tok, "width")?;
        let height = parse_usize(h_tok, "height")?;
        let maxval = parse_usize(max_tok, "maxval")?;
        if width == 0 || height == 0 || maxval == 0 || maxval > 65535 {
            return Err(format!(
                "invalid PPM geometry width={width} height={height} maxval={maxval}"
            ));
        }
        if width > MAX_VISION_IMAGE_DIM || height > MAX_VISION_IMAGE_DIM {
            return Err(format!(
                "PPM dimension exceeds limit ({width}x{height} > max {MAX_VISION_IMAGE_DIM})"
            ));
        }

        let total_pixels = width
            .checked_mul(height)
            .ok_or_else(|| "PPM image pixel count overflow".to_owned())?;
        if total_pixels > MAX_PPM_IMAGE_PIXELS {
            return Err(format!(
                "PPM pixel count {total_pixels} exceeds maximum {MAX_PPM_IMAGE_PIXELS}"
            ));
        }
        let total_samples = total_pixels
            .checked_mul(3)
            .ok_or_else(|| "PPM image dimensions overflow".to_owned())?;

        let data = if is_binary {
            if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
                return Err("PPM P6 missing single whitespace separator after maxval".to_owned());
            }
            pos += 1;
            if maxval <= 255 {
                if bytes.len().saturating_sub(pos) < total_samples {
                    return Err(format!(
                        "truncated PPM P6 payload: need {total_samples} B, have {} B",
                        bytes.len().saturating_sub(pos)
                    ));
                }
                let end = pos + total_samples;
                let mut buf = vec![0u8; total_samples];
                if maxval == 255 {
                    buf.copy_from_slice(&bytes[pos..end]);
                } else {
                    for (dst, &v) in buf.iter_mut().zip(bytes[pos..end].iter()) {
                        *dst = (((u32::from(v) * 255) + (maxval as u32 / 2)) / (maxval as u32))
                            .min(255) as u8;
                    }
                }
                buf
            } else {
                let raw_needed = total_samples
                    .checked_mul(2)
                    .ok_or_else(|| "PPM P6 16-bit byte length overflow".to_owned())?;
                if bytes.len().saturating_sub(pos) < raw_needed {
                    return Err("truncated 16-bit PPM P6 payload".to_owned());
                }
                let end = pos + raw_needed;
                let mut buf = vec![0u8; total_samples];
                for (dst, chunk) in buf.iter_mut().zip(bytes[pos..end].chunks_exact(2)) {
                    let v16 = u16::from_be_bytes([chunk[0], chunk[1]]) as u32;
                    *dst = ((v16 * 255 + (maxval as u32 / 2)) / (maxval as u32)).min(255) as u8;
                }
                buf
            }
        } else {
            let remaining = bytes.len().saturating_sub(pos);
            let min_ascii_bytes = total_samples.saturating_mul(2).saturating_sub(1);
            if remaining < min_ascii_bytes {
                return Err(format!(
                    "truncated PPM P3 ASCII payload: need >= {min_ascii_bytes} B, have {remaining} B"
                ));
            }
            let mut buf = vec![0u8; total_samples];
            for slot in &mut buf {
                let tok = next_token(&mut pos)
                    .ok_or_else(|| "truncated PPM P3 ASCII pixel stream".to_owned())?;
                let val = parse_usize(tok, "pixel sample")?;
                if val > maxval {
                    return Err(format!("PPM P3 sample {val} exceeds maxval {maxval}"));
                }
                *slot = if maxval == 255 {
                    val as u8
                } else {
                    (((val as u64 * 255) + (maxval as u64 / 2)) / (maxval as u64)).min(255) as u8
                };
            }
            buf
        };

        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Encode this image to compact `P6` binary PPM bytes.
    #[must_use]
    pub fn to_ppm_p6_bytes(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.data.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// Encode this RGB24 image as a pure-Rust non-interlaced 8-bit RGB PNG.
    #[must_use]
    pub fn to_png_rgb8_bytes(&self) -> Vec<u8> {
        crate::image_codec::encode_png_rgb8(self.width, self.height, &self.data)
    }

    /// Decode a pure-Rust non-interlaced 8-bit PNG (`RGB8`/`RGBA8`/`Grayscale8`, `<= 4096x4096`).
    pub fn from_png_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (width, height, data) = crate::image_codec::decode_png_to_rgb24(bytes)?;
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Encode this RGB24 image as a pure-Rust Baseline DCT (`SOF0`, `4:4:4`) JFIF JPEG.
    pub fn to_jpeg_bytes(&self, quality: u8) -> Result<Vec<u8>, String> {
        crate::jpeg_codec::encode_baseline_jpeg_rgb24(self.width, self.height, &self.data, quality)
    }

    /// Decode a pure-Rust Baseline DCT (`SOF0`, `4:4:4`/`4:2:0`/`4:2:2`/Grayscale, `<= 4096x4096`) JPEG.
    pub fn from_jpeg_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (width, height, data) = crate::jpeg_codec::decode_jpeg_to_rgb24(bytes)?;
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Encode this image to uncompressed 24-bit BGR Windows BMP bytes.
    #[must_use]
    pub fn to_bmp_24_bytes(&self) -> Vec<u8> {
        crate::image_codec::encode_bmp_24(self.width, self.height, &self.data)
    }

    /// Decode an uncompressed 24-bit BGR or 32-bit BGRA / `BI_BITFIELDS` Windows BMP image.
    pub fn from_bmp_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (width, height, data) = crate::image_codec::decode_bmp_to_rgb24(bytes)?;
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Auto-detect and decode PNG, Baseline JPEG (`0xFFD8`), `24`/`32`-bit BMP, or PPM (`P6`/`P3`) bytes.
    pub fn from_image_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (width, height, data) = crate::image_codec::decode_image_bytes(bytes)?;
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Decode an OpenAI-style `data:image/{png,jpeg,jpg,bmp,ppm,...};base64,<payload>` URI into [`RgbImage`].
    pub fn from_data_uri(uri: &str) -> Result<Self, String> {
        let (width, height, data) = crate::image_codec::decode_data_uri_image(uri)?;
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Bilinearly resize to `(target_w, target_h)` (`align_corners = false` pixel-center mapping)
    /// with hoisted X-axis interpolation coordinates.
    #[must_use]
    pub fn resize_bilinear(&self, target_w: usize, target_h: usize) -> Self {
        let tw = target_w.max(1);
        let th = target_h.max(1);
        if tw == self.width && th == self.height {
            return self.clone();
        }
        let mut out = vec![0u8; tw * th * 3];
        let sx = (self.width as f32) / (tw as f32);
        let sy = (self.height as f32) / (th as f32);
        let max_x = self.width.saturating_sub(1);
        let max_y = self.height.saturating_sub(1);

        let mut x_coords: Vec<(usize, usize, f32)> = Vec::with_capacity(tw);
        for tx in 0..tw {
            let src_x = ((tx as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x as f32);
            let x0 = (src_x.floor() as usize).min(max_x);
            let x1 = (x0 + 1).min(max_x);
            let wx = src_x - (x0 as f32);
            x_coords.push((x0 * 3, x1 * 3, wx));
        }

        let row_stride = self.width * 3;
        for ty in 0..th {
            let src_y = ((ty as f32 + 0.5) * sy - 0.5).clamp(0.0, max_y as f32);
            let y0 = (src_y.floor() as usize).min(max_y);
            let y1 = (y0 + 1).min(max_y);
            let wy = src_y - (y0 as f32);
            let r0 = y0 * row_stride;
            let r1 = y1 * row_stride;
            let dst_row = ty * tw * 3;

            for (tx, &(x0_3, x1_3, wx)) in x_coords.iter().enumerate() {
                let i00 = r0 + x0_3;
                let i01 = r0 + x1_3;
                let i10 = r1 + x0_3;
                let i11 = r1 + x1_3;
                let dst_i = dst_row + tx * 3;
                for c in 0..3 {
                    let v00 = f32::from(self.data[i00 + c]);
                    let v01 = f32::from(self.data[i01 + c]);
                    let v10 = f32::from(self.data[i10 + c]);
                    let v11 = f32::from(self.data[i11 + c]);
                    let top = v00 + (v01 - v00) * wx;
                    let bot = v10 + (v11 - v10) * wx;
                    let val = top + (bot - top) * wy;
                    out[dst_i + c] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self {
            width: tw,
            height: th,
            data: out,
        }
    }

    /// Ensure `(width, height)` are positive multiples of `factor = patch_size * spatial_merge_size`
    /// (`32` on Qwen3.6), resizing cleanly if needed while keeping exact dimensions when already aligned.
    #[must_use]
    pub fn align_to_patch_factor(&self, patch_size: usize, spatial_merge_size: usize) -> Self {
        let factor = (patch_size * spatial_merge_size).max(1);
        let tw = ((self.width + factor / 2) / factor).max(1) * factor;
        let th = ((self.height + factor / 2) / factor).max(1) * factor;
        self.resize_bilinear(tw, th)
    }
}

/// Extracted `2x2` spatial-merge-ordered normalized vision patches ready for `patch_embed.proj`.
#[derive(Debug, Clone)]
pub struct PreprocessedVisionPatches {
    /// Flattened patches `[seq_len, in_channels * temporal_patch_size * patch_size * patch_size]`.
    pub patches_f32: Vec<f32>,
    pub seq_len: usize,
    pub patch_dim: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

/// Normalize a still `RgbImage` via Qwen3.6 `image_mean=[0.5,0.5,0.5], image_std=[0.5,0.5,0.5]`
/// (`pixel_u8 / 127.5 - 1.0`) using a 256-entry compile-time LUT, duplicate across `temporal_patch_size`,
/// and extract patches in exact `2x2` spatial-merge block order.
pub fn preprocess_image_to_patches(
    image: &RgbImage,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
) -> Result<PreprocessedVisionPatches, String> {
    if patch_size == 0 || temporal_patch_size == 0 || spatial_merge_size == 0 {
        return Err(
            "vision patch_size/temporal_patch_size/spatial_merge_size must be > 0".to_owned(),
        );
    }
    let aligned = image.align_to_patch_factor(patch_size, spatial_merge_size);
    let grid_t = 1usize;
    let grid_h = aligned.height / patch_size;
    let grid_w = aligned.width / patch_size;
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    let seq_len = grid_t * grid_h * grid_w;
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let mut patches = vec![0.0f32; seq_len * patch_dim];

    let mut patch_idx = 0usize;
    for _t in 0..grid_t {
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..spatial_merge_size {
                    for mw in 0..spatial_merge_size {
                        let ph = bh * spatial_merge_size + mh;
                        let pw = bw * spatial_merge_size + mw;
                        let dst_base = patch_idx * patch_dim;
                        let mut k = 0usize;
                        for c in 0..3 {
                            for _tp in 0..temporal_patch_size {
                                for py in 0..patch_size {
                                    let img_y = ph * patch_size + py;
                                    let row_base = (img_y * aligned.width + pw * patch_size) * 3 + c;
                                    for px in 0..patch_size {
                                        let pix = aligned.data[row_base + px * 3];
                                        patches[dst_base + k] = PIXEL_NORM_LUT[usize::from(pix)];
                                        k += 1;
                                    }
                                }
                            }
                        }
                        patch_idx += 1;
                    }
                }
            }
        }
    }

    Ok(PreprocessedVisionPatches {
        patches_f32: patches,
        seq_len,
        patch_dim,
        grid_t,
        grid_h,
        grid_w,
        merged_h,
        merged_w,
    })
}

/// Pure `FP32` LayerNorm: `out[i] = (x[i] - mean) / sqrt(var + eps) * weight[i] + bias[i]`.
pub fn layer_norm_f32(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n, "layer_norm_f32: weight len mismatch");
    assert_eq!(bias.len(), n, "layer_norm_f32: bias len mismatch");
    assert_eq!(out.len(), n, "layer_norm_f32: out len mismatch");
    if n == 0 {
        return;
    }
    let nf = n as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / nf;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / nf;
    let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
    for i in 0..n {
        let norm = (f64::from(x[i]) - mean) * inv_std;
        out[i] = (norm as f32) * weight[i] + bias[i];
    }
}

/// PyTorch tanh-approximated GELU (`gelu_pytorch_tanh`).
#[inline]
#[must_use]
pub fn gelu_pytorch_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// High-accuracy `erf(x)` via Abramowitz-Stegun 7.1.26 (max error `< 1.5e-7`).
#[inline]
#[must_use]
pub fn erf_approx_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Exact `GELU` (`0.5 * x * (1.0 + erf(x / sqrt(2)))`) used in `Qwen3_5MoeVisionPatchMerger`.
#[inline]
#[must_use]
pub fn gelu_exact_f32(x: f32) -> f32 {
    const INV_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
    let xd = f64::from(x);
    (0.5 * xd * (1.0 + erf_approx_f64(xd * INV_SQRT_2))) as f32
}

/// Compute bilinearly interpolated (`align_corners = true`) `pos_embed` added in-place to
/// `hidden [seq_len, hidden_size]` ordered in `spatial_merge_size x spatial_merge_size` blocks.
#[allow(clippy::too_many_arguments)]
pub fn add_bilinear_pos_embed_f32(
    hidden: &mut [f32],
    pos_embed: &[f32],
    pos_grid_side: usize,
    hidden_size: usize,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
) {
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    let seq_len = grid_t * grid_h * grid_w;
    assert!(hidden.len() >= seq_len * hidden_size);
    assert!(pos_embed.len() >= pos_grid_side * pos_grid_side * hidden_size);

    let max_src = pos_grid_side.saturating_sub(1);
    let denom_h = grid_h.saturating_sub(1).max(1) as f32;
    let denom_w = grid_w.saturating_sub(1).max(1) as f32;

    let mut patch_idx = 0usize;
    for _t in 0..grid_t {
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..spatial_merge_size {
                    for mw in 0..spatial_merge_size {
                        let h = bh * spatial_merge_size + mh;
                        let w = bw * spatial_merge_size + mw;
                        let y = if grid_h <= 1 {
                            0.0
                        } else {
                            (h as f32) * (max_src as f32) / denom_h
                        };
                        let x = if grid_w <= 1 {
                            0.0
                        } else {
                            (w as f32) * (max_src as f32) / denom_w
                        };
                        let y0 = (y.floor() as usize).min(max_src);
                        let x0 = (x.floor() as usize).min(max_src);
                        let y1 = (y0 + 1).min(max_src);
                        let x1 = (x0 + 1).min(max_src);
                        let dy = y - (y0 as f32);
                        let dx = x - (x0 as f32);

                        let w00 = (1.0 - dy) * (1.0 - dx);
                        let w01 = (1.0 - dy) * dx;
                        let w10 = dy * (1.0 - dx);
                        let w11 = dy * dx;

                        let p00 = (y0 * pos_grid_side + x0) * hidden_size;
                        let p01 = (y0 * pos_grid_side + x1) * hidden_size;
                        let p10 = (y1 * pos_grid_side + x0) * hidden_size;
                        let p11 = (y1 * pos_grid_side + x1) * hidden_size;

                        let dst =
                            &mut hidden[patch_idx * hidden_size..(patch_idx + 1) * hidden_size];
                        for d in 0..hidden_size {
                            dst[d] += w00 * pos_embed[p00 + d]
                                + w01 * pos_embed[p01 + d]
                                + w10 * pos_embed[p10 + d]
                                + w11 * pos_embed[p11 + d];
                        }
                        patch_idx += 1;
                    }
                }
            }
        }
    }
}

/// Compute per-patch axial 2D Vision RoPE `cos` and `sin` tables (`[seq_len, head_dim / 2]`).
#[must_use]
pub fn compute_vision_2d_rope_cos_sin(
    head_dim: usize,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(head_dim >= 4 && head_dim % 4 == 0);
    let half = head_dim / 2;
    let quarter = half / 2;
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    let seq_len = grid_t * grid_h * grid_w;

    let mut inv_freq = vec![0.0f32; quarter];
    let spatial_f = half as f32;
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0 / theta.powf(((2 * i) as f32) / spatial_f);
    }

    let mut cos_tbl = vec![0.0f32; seq_len * half];
    let mut sin_tbl = vec![0.0f32; seq_len * half];

    let mut patch_idx = 0usize;
    for _t in 0..grid_t {
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..spatial_merge_size {
                    for mw in 0..spatial_merge_size {
                        let h = (bh * spatial_merge_size + mh) as f32;
                        let w = (bw * spatial_merge_size + mw) as f32;
                        let base = patch_idx * half;
                        for i in 0..quarter {
                            let (sh, ch) = (h * inv_freq[i]).sin_cos();
                            cos_tbl[base + i] = ch;
                            sin_tbl[base + i] = sh;
                            let (sw, cw) = (w * inv_freq[i]).sin_cos();
                            cos_tbl[base + quarter + i] = cw;
                            sin_tbl[base + quarter + i] = sw;
                        }
                        patch_idx += 1;
                    }
                }
            }
        }
    }
    (cos_tbl, sin_tbl)
}

/// Apply NeoX `rotate_half` 2D RoPE in-place to a single token's `[num_heads, head_dim]` tensor.
pub fn apply_vision_rope_token_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    cos_half: &[f32],
    sin_half: &[f32],
) {
    let half = head_dim / 2;
    assert!(vec.len() >= num_heads * head_dim);
    assert!(cos_half.len() >= half && sin_half.len() >= half);
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            let c = cos_half[i];
            let s = sin_half[i];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half] = x0 * s + x1 * c;
        }
    }
}

/// Topology configuration for [`VisionOracleWeights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionOracleConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub use_postshuffle_norm: bool,
}

impl VisionOracleConfig {
    /// Exact `Qwen/Qwen3.6-35B-A3B` `27L ViT` configuration.
    #[must_use]
    pub const fn qwen36_27l() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            out_hidden_size: 2048,
            num_position_embeddings: 2304,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            use_postshuffle_norm: false,
        }
    }

    /// Fail-closed validation guarding against zero divisors and invalid head/RoPE dimensions.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.num_heads == 0
            || self.hidden_size % self.num_heads != 0
            || self.intermediate_size == 0
            || self.out_hidden_size == 0
        {
            return Err("invalid VisionOracleConfig hidden_size/num_heads/out_hidden_size".to_owned());
        }
        let hd = self.hidden_size / self.num_heads;
        if hd < 4 || hd % 4 != 0 {
            return Err(format!(
                "VisionOracleConfig head_dim ({hd}) must be >= 4 and a multiple of 4"
            ));
        }
        if self.in_channels != 3
            || self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.spatial_merge_size == 0
        {
            return Err(
                "VisionOracleConfig requires in_channels == 3 and positive patch/merge dimensions"
                    .to_owned(),
            );
        }
        let side = self.pos_grid_side();
        if side == 0 || side.saturating_mul(side) > self.num_position_embeddings {
            return Err("VisionOracleConfig num_position_embeddings invalid".to_owned());
        }
        Ok(())
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        if self.num_heads == 0 {
            0
        } else {
            self.hidden_size / self.num_heads
        }
    }

    #[must_use]
    pub const fn patch_input_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    #[must_use]
    pub const fn merger_hidden_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    #[must_use]
    pub fn pos_grid_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }
}

/// Pure `FP32` weights for one ViT transformer block.
#[derive(Debug, Clone)]
pub struct VisionOracleBlockWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub attn_qkv_weight: Vec<f32>,
    pub attn_qkv_bias: Vec<f32>,
    pub attn_proj_weight: Vec<f32>,
    pub attn_proj_bias: Vec<f32>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub mlp_fc1_weight: Vec<f32>,
    pub mlp_fc1_bias: Vec<f32>,
    pub mlp_fc2_weight: Vec<f32>,
    pub mlp_fc2_bias: Vec<f32>,
}

/// Complete pure `FP32` reference weights for `Qwen3_5MoeVisionModel`.
#[derive(Debug, Clone)]
pub struct VisionOracleWeights {
    pub config: VisionOracleConfig,
    pub patch_embed_proj_weight: Vec<f32>,
    pub patch_embed_proj_bias: Vec<f32>,
    pub pos_embed_weight: Vec<f32>,
    pub blocks: Vec<VisionOracleBlockWeights>,
    pub merger_norm_weight: Vec<f32>,
    pub merger_norm_bias: Vec<f32>,
    pub merger_fc1_weight: Vec<f32>,
    pub merger_fc1_bias: Vec<f32>,
    pub merger_fc2_weight: Vec<f32>,
    pub merger_fc2_bias: Vec<f32>,
}

impl VisionOracleWeights {
    /// Deterministically synthesize well-conditioned `FP32` `Qwen3_5MoeVisionModel` weights.
    #[must_use]
    pub fn new_synthetic(config: VisionOracleConfig, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let out_h = config.out_hidden_size;
        let patch_in = config.patch_input_dim();
        let merge_h = config.merger_hidden_dim();

        let s_patch = 1.0 / (patch_in as f32).sqrt();
        let s_h = 1.0 / (h as f32).sqrt();
        let s_inter = 1.0 / (inter as f32).sqrt();
        let s_merge = 1.0 / (merge_h as f32).sqrt();

        let mut blocks = Vec::with_capacity(config.depth);
        for _ in 0..config.depth {
            blocks.push(VisionOracleBlockWeights {
                norm1_weight: rng.fill_around(h, 1.0, 0.1),
                norm1_bias: rng.fill_signed(h, 0.05),
                attn_qkv_weight: rng.fill_signed(3 * h * h, s_h),
                attn_qkv_bias: rng.fill_signed(3 * h, 0.05),
                attn_proj_weight: rng.fill_signed(h * h, s_h),
                attn_proj_bias: rng.fill_signed(h, 0.05),
                norm2_weight: rng.fill_around(h, 1.0, 0.1),
                norm2_bias: rng.fill_signed(h, 0.05),
                mlp_fc1_weight: rng.fill_signed(inter * h, s_h),
                mlp_fc1_bias: rng.fill_signed(inter, 0.05),
                mlp_fc2_weight: rng.fill_signed(h * inter, s_inter),
                mlp_fc2_bias: rng.fill_signed(h, 0.05),
            });
        }

        let merger_norm_dim = if config.use_postshuffle_norm {
            merge_h
        } else {
            h
        };
        Self {
            config,
            patch_embed_proj_weight: rng.fill_signed(h * patch_in, s_patch),
            patch_embed_proj_bias: rng.fill_signed(h, 0.05),
            pos_embed_weight: rng.fill_signed(config.num_position_embeddings * h, 0.1),
            blocks,
            merger_norm_weight: rng.fill_around(merger_norm_dim, 1.0, 0.1),
            merger_norm_bias: rng.fill_signed(merger_norm_dim, 0.05),
            merger_fc1_weight: rng.fill_signed(merge_h * merge_h, s_merge),
            merger_fc1_bias: rng.fill_signed(merge_h, 0.05),
            merger_fc2_weight: rng.fill_signed(out_h * merge_h, s_merge),
            merger_fc2_bias: rng.fill_signed(out_h, 0.05),
        }
    }
}

/// Output of [`forward_vision_oracle_f32`] (`[merged_tokens, out_hidden_size]`).
#[derive(Debug, Clone)]
pub struct VisionEncodedOutput {
    pub visual_embeds: Vec<f32>,
    pub merged_tokens: usize,
    pub out_hidden_size: usize,
    pub grid_t: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

/// Execute exact pure `FP32` `Qwen3_5MoeVisionModel` (`PatchEmbed` + bilinear `pos_embed` +
/// `depth` ViT blocks with 2D axial RoPE & `gelu_pytorch_tanh` + `2x2` `PatchMerger` with exact `GELU`).
pub fn forward_vision_oracle_f32(
    weights: &VisionOracleWeights,
    image: &RgbImage,
) -> Result<VisionEncodedOutput, String> {
    let cfg = weights.config;
    cfg.validate()?;
    if weights.blocks.len() != cfg.depth {
        return Err("VisionOracleWeights blocks length does not match config.depth".to_owned());
    }
    let prep = preprocess_image_to_patches(
        image,
        cfg.patch_size,
        cfg.temporal_patch_size,
        cfg.spatial_merge_size,
    )?;
    let seq_len = prep.seq_len;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let num_heads = cfg.num_heads;
    let head_dim = cfg.head_dim();
    let merge_sq = cfg.spatial_merge_size * cfg.spatial_merge_size;
    let merge_h = cfg.merger_hidden_dim();
    let out_h = cfg.out_hidden_size;

    let mut x = vec![0.0f32; seq_len * h];
    for t in 0..seq_len {
        let p_slice = &prep.patches_f32[t * prep.patch_dim..(t + 1) * prep.patch_dim];
        let x_slot = &mut x[t * h..(t + 1) * h];
        matvec_f32(
            &weights.patch_embed_proj_weight,
            p_slice,
            h,
            prep.patch_dim,
            x_slot,
        );
        for d in 0..h {
            x_slot[d] += weights.patch_embed_proj_bias[d];
        }
    }

    add_bilinear_pos_embed_f32(
        &mut x,
        &weights.pos_embed_weight,
        cfg.pos_grid_side(),
        h,
        prep.grid_t,
        prep.grid_h,
        prep.grid_w,
        cfg.spatial_merge_size,
    );

    let (cos_tbl, sin_tbl) = compute_vision_2d_rope_cos_sin(
        head_dim,
        prep.grid_t,
        prep.grid_h,
        prep.grid_w,
        cfg.spatial_merge_size,
        VISION_ROPE_THETA,
    );
    let half = head_dim / 2;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();

    let mut norm_buf = vec![0.0f32; h];
    let mut qkv_tmp = vec![0.0f32; 3 * h];
    let mut q_all = vec![0.0f32; seq_len * h];
    let mut k_all = vec![0.0f32; seq_len * h];
    let mut v_all = vec![0.0f32; seq_len * h];
    let mut attn_inner = vec![0.0f32; h];
    let mut attn_out = vec![0.0f32; h];
    let mut scores = vec![0.0f32; seq_len];
    let mut mlp_hid = vec![0.0f32; inter];
    let mut mlp_out = vec![0.0f32; h];

    for blk in &weights.blocks {
        for t in 0..seq_len {
            layer_norm_f32(
                &x[t * h..(t + 1) * h],
                &blk.norm1_weight,
                &blk.norm1_bias,
                VISION_LAYERNORM_EPS,
                &mut norm_buf,
            );
            matvec_f32(&blk.attn_qkv_weight, &norm_buf, 3 * h, h, &mut qkv_tmp);
            for i in 0..3 * h {
                qkv_tmp[i] += blk.attn_qkv_bias[i];
            }
            let q_tok = &mut q_all[t * h..(t + 1) * h];
            let k_tok = &mut k_all[t * h..(t + 1) * h];
            let v_tok = &mut v_all[t * h..(t + 1) * h];
            q_tok.copy_from_slice(&qkv_tmp[0..h]);
            k_tok.copy_from_slice(&qkv_tmp[h..2 * h]);
            v_tok.copy_from_slice(&qkv_tmp[2 * h..3 * h]);

            let c_slice = &cos_tbl[t * half..(t + 1) * half];
            let s_slice = &sin_tbl[t * half..(t + 1) * half];
            apply_vision_rope_token_inplace_f32(q_tok, num_heads, head_dim, c_slice, s_slice);
            apply_vision_rope_token_inplace_f32(k_tok, num_heads, head_dim, c_slice, s_slice);
        }

        for t in 0..seq_len {
            let q_tok = &q_all[t * h..(t + 1) * h];
            for hd in 0..num_heads {
                let q_hd = &q_tok[hd * head_dim..(hd + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for s_idx in 0..seq_len {
                    let k_hd = &k_all[s_idx * h + hd * head_dim..s_idx * h + (hd + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_hd[d] * k_hd[d];
                    }
                    let sc = dot * attn_scale;
                    scores[s_idx] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                for sc in &mut scores[..seq_len] {
                    let e = (*sc - max_s).exp();
                    *sc = e;
                    denom += e;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let out_hd = &mut attn_inner[hd * head_dim..(hd + 1) * head_dim];
                out_hd.fill(0.0);
                for s_idx in 0..seq_len {
                    let prob = scores[s_idx] * inv_denom;
                    let v_hd = &v_all[s_idx * h + hd * head_dim..s_idx * h + (hd + 1) * head_dim];
                    for d in 0..head_dim {
                        out_hd[d] += prob * v_hd[d];
                    }
                }
            }

            matvec_f32(&blk.attn_proj_weight, &attn_inner, h, h, &mut attn_out);
            let x_tok = &mut x[t * h..(t + 1) * h];
            for d in 0..h {
                x_tok[d] += attn_out[d] + blk.attn_proj_bias[d];
            }

            layer_norm_f32(
                x_tok,
                &blk.norm2_weight,
                &blk.norm2_bias,
                VISION_LAYERNORM_EPS,
                &mut norm_buf,
            );
            matvec_f32(&blk.mlp_fc1_weight, &norm_buf, inter, h, &mut mlp_hid);
            for i in 0..inter {
                mlp_hid[i] = gelu_pytorch_tanh_f32(mlp_hid[i] + blk.mlp_fc1_bias[i]);
            }
            matvec_f32(&blk.mlp_fc2_weight, &mlp_hid, h, inter, &mut mlp_out);
            for d in 0..h {
                x_tok[d] += mlp_out[d] + blk.mlp_fc2_bias[d];
            }
        }
    }

    let merged_tokens = seq_len / merge_sq;
    let mut normed_all = vec![0.0f32; seq_len * h];
    if !cfg.use_postshuffle_norm {
        for t in 0..seq_len {
            layer_norm_f32(
                &x[t * h..(t + 1) * h],
                &weights.merger_norm_weight,
                &weights.merger_norm_bias,
                VISION_LAYERNORM_EPS,
                &mut normed_all[t * h..(t + 1) * h],
            );
        }
    } else {
        for m in 0..merged_tokens {
            layer_norm_f32(
                &x[m * merge_h..(m + 1) * merge_h],
                &weights.merger_norm_weight,
                &weights.merger_norm_bias,
                VISION_LAYERNORM_EPS,
                &mut normed_all[m * merge_h..(m + 1) * merge_h],
            );
        }
    }

    let mut fc1_out = vec![0.0f32; merge_h];
    let mut visual_embeds = vec![0.0f32; merged_tokens * out_h];
    for m in 0..merged_tokens {
        let group_slice = &normed_all[m * merge_h..(m + 1) * merge_h];
        matvec_f32(
            &weights.merger_fc1_weight,
            group_slice,
            merge_h,
            merge_h,
            &mut fc1_out,
        );
        for i in 0..merge_h {
            fc1_out[i] = gelu_exact_f32(fc1_out[i] + weights.merger_fc1_bias[i]);
        }
        let dst = &mut visual_embeds[m * out_h..(m + 1) * out_h];
        matvec_f32(
            &weights.merger_fc2_weight,
            &fc1_out,
            out_h,
            merge_h,
            dst,
        );
        for d in 0..out_h {
            dst[d] += weights.merger_fc2_bias[d];
        }
    }

    Ok(VisionEncodedOutput {
        visual_embeds,
        merged_tokens,
        out_hidden_size: out_h,
        grid_t: prep.grid_t,
        merged_h: prep.merged_h,
        merged_w: prep.merged_w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward_oracle::{
        compute_mrope_cos_sin_f32, mrope_pair_axis, mrope_sections_for_half,
        partial_mrope_inplace_f32, partial_rope_inplace_f32, MROPE_SECTIONS_QWEN36,
    };

    #[test]
    fn test_ppm_png_jpeg_bmp_roundtrip_and_oom_dos_guard() {
        let img = RgbImage::deterministic_test_pattern(16, 16, 7);
        let p6 = img.to_ppm_p6_bytes();
        let dec6 = RgbImage::from_ppm_bytes(&p6).expect("decode P6");
        assert_eq!(dec6, img);

        let png = img.to_png_rgb8_bytes();
        assert_eq!(RgbImage::from_image_bytes(&png).expect("decode PNG"), img);

        let bmp = img.to_bmp_24_bytes();
        assert_eq!(RgbImage::from_image_bytes(&bmp).expect("decode BMP"), img);

        let jpg = img.to_jpeg_bytes(95).expect("encode JPEG");
        let dec_jpg = RgbImage::from_image_bytes(&jpg).expect("decode JPEG");
        assert_eq!((dec_jpg.width, dec_jpg.height), (16, 16));
        let jpg_uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpg));
        assert_eq!(
            RgbImage::from_data_uri(&jpg_uri).expect("decode JPEG data URI"),
            dec_jpg
        );

        // P0-BUG-05 regression: 22-byte forged PPM header claiming 8000x8000 or 65535x65535
        // MUST reject BEFORE allocating 192 MiB..12.8 GiB!
        assert!(RgbImage::from_ppm_bytes(b"P6\n65535 65535\n255\n\x00").is_err());
        assert!(RgbImage::from_ppm_bytes(b"P6\n4096 4096\n255\n\x00").is_err());
        assert!(RgbImage::from_ppm_bytes(b"P3\n4096 4096\n255\n0").is_err());

        let p3 = b"P3\n# comment\n2 2\n255\n255 0 0  0 255 0\n0 0 255  128 128 128\n";
        let dec3 = RgbImage::from_ppm_bytes(p3).expect("decode P3");
        assert_eq!(dec3.width, 2);
        assert_eq!(dec3.height, 2);
        assert_eq!(dec3.data[0..3], [255, 0, 0]);
        assert_eq!(dec3.data[9..12], [128, 128, 128]);

        let patches = preprocess_image_to_patches(&img, 4, 2, 2).expect("patches");
        assert_eq!(patches.grid_t, 1);
        assert_eq!(patches.grid_h, 4);
        assert_eq!(patches.grid_w, 4);
        assert_eq!(patches.merged_h, 2);
        assert_eq!(patches.merged_w, 2);
        assert_eq!(patches.seq_len, 16);
        assert_eq!(patches.patch_dim, 3 * 2 * 4 * 4);
        assert!(patches.patches_f32.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }

    #[test]
    fn test_mrope_11_11_10_axis_counts_and_1d_bit_identity() {
        let sections = mrope_sections_for_half(32);
        assert_eq!(sections, MROPE_SECTIONS_QWEN36);
        let mut counts = [0usize; 3];
        for pair in 0..32 {
            counts[mrope_pair_axis(pair, sections)] += 1;
        }
        assert_eq!(counts, [11, 11, 10]);

        let mut a: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut b = a.clone();
        partial_rope_inplace_f32(&mut a, 2, 128, 64, 17, 10_000_000.0);
        partial_mrope_inplace_f32(&mut b, 2, 128, 64, [17, 17, 17], 10_000_000.0);
        assert_eq!(a, b);

        let mut cos_a = [0.0f32; 32];
        let mut sin_a = [0.0f32; 32];
        let mut cos_b = [0.0f32; 32];
        let mut sin_b = [0.0f32; 32];
        compute_mrope_cos_sin_f32(64, [5, 6, 7], 10_000.0, &mut cos_a, &mut sin_a);
        compute_mrope_cos_sin_f32(64, [5, 5, 5], 10_000.0, &mut cos_b, &mut sin_b);
        assert_eq!(cos_a[0], cos_b[0]);
        assert_ne!(cos_a[1], cos_b[1]);
        assert_ne!(cos_a[2], cos_b[2]);
    }

    #[test]
    fn test_vision_oracle_27l_topology_forward_finite_and_zero_divisor_guard() {
        let cfg = VisionOracleConfig {
            depth: 27,
            hidden_size: 32,
            num_heads: 4,
            intermediate_size: 64,
            out_hidden_size: 48,
            num_position_embeddings: 16,
            in_channels: 3,
            patch_size: 4,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            use_postshuffle_norm: false,
        };
        let w = VisionOracleWeights::new_synthetic(cfg, 0x2026_03B);
        let img = RgbImage::deterministic_test_pattern(16, 16, 3);
        let out = forward_vision_oracle_f32(&w, &img).expect("27L oracle forward");
        assert_eq!(out.merged_tokens, 4);
        assert_eq!(out.out_hidden_size, 48);
        assert_eq!(out.visual_embeds.len(), 4 * 48);
        assert!(out.visual_embeds.iter().all(|v| v.is_finite()));

        // Zero num_heads must fail closed without panicking
        let mut bad_w = w.clone();
        bad_w.config.num_heads = 0;
        assert!(forward_vision_oracle_f32(&bad_w, &img).is_err());

        let mut cfg_post = cfg;
        cfg_post.depth = 2;
        cfg_post.use_postshuffle_norm = true;
        let mut w_post = VisionOracleWeights::new_synthetic(cfg_post, 0x2026_03C);
        assert_eq!(w_post.merger_norm_weight.len(), cfg_post.merger_hidden_dim());
        let out_post_a = forward_vision_oracle_f32(&w_post, &img).expect("postshuffle forward A");
        for v in &mut w_post.merger_norm_weight {
            *v *= 2.5;
        }
        let out_post_b = forward_vision_oracle_f32(&w_post, &img).expect("postshuffle forward B");
        assert_ne!(
            out_post_a.visual_embeds, out_post_b.visual_embeds,
            "use_postshuffle_norm=true must apply merger_norm rather than skipping it"
        );
    }
}
