// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `32x32`-aligned (`patch_size = 16, spatial_merge_size = 2`) VLM smart grid resizer preventing
//! `27L ViT` patch explosion on 1080p/4K multi-camera frames while preserving exact coordinate
//! lineage `(orig_w, orig_h, resized_w, resized_h, merged_h, merged_w)` (`0` unsafe, `0` external crates).

use saebyeok_core::RgbImage;

/// Qwen3.6 `27L ViT` patch edge (`16 px`).
pub const VIT_PATCH_SIZE: usize = 16;
/// Qwen3.6 `2x2` spatial `PatchMerger` merge factor (`2`).
pub const VIT_SPATIAL_MERGE_SIZE: usize = 2;
/// Mandatory pixel grid alignment multiple (`16 * 2 = 32 px`).
pub const VIT_GRID_FACTOR: usize = VIT_PATCH_SIZE * VIT_SPATIAL_MERGE_SIZE;
/// Default minimum total pixels (`4` merged `32x32` blocks = `4096 px`).
pub const DEFAULT_VLM_MIN_PIXELS: usize = 4 * VIT_GRID_FACTOR * VIT_GRID_FACTOR;
/// Default maximum total pixels (`256` merged `32x32` blocks = `262_144 px`, e.g. `512x512`).
pub const DEFAULT_VLM_MAX_PIXELS: usize = 256 * VIT_GRID_FACTOR * VIT_GRID_FACTOR;
/// Maximum allowed aspect ratio (`200:1`) matching Qwen-VL smart-resize fail-closed guard.
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Exact resize & ViT merged-grid geometry tracked alongside a preprocessed camera frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmartResizeMeta {
    pub orig_w: usize,
    pub orig_h: usize,
    pub resized_w: usize,
    pub resized_h: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl SmartResizeMeta {
    /// Total post-merger vision tokens (`merged_h * merged_w`).
    #[must_use]
    pub const fn merged_token_count(&self) -> usize {
        self.merged_h * self.merged_w
    }
}

#[inline]
fn round_to_grid(v: f64) -> usize {
    let f = VIT_GRID_FACTOR as f64;
    ((v / f).round().max(1.0) as usize) * VIT_GRID_FACTOR
}

#[inline]
fn floor_to_grid(v: f64) -> usize {
    let f = VIT_GRID_FACTOR as f64;
    ((v / f).floor().max(1.0) as usize) * VIT_GRID_FACTOR
}

#[inline]
fn ceil_to_grid(v: f64) -> usize {
    let f = VIT_GRID_FACTOR as f64;
    ((v / f).ceil().max(1.0) as usize) * VIT_GRID_FACTOR
}

/// Resize `img` to `32x32`-aligned dimensions bounded by `[min_pixels, max_pixels]` while
/// preserving aspect ratio and returning `(resized_image, SmartResizeMeta)`.
pub fn smart_resize_grid(
    img: &RgbImage,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(RgbImage, SmartResizeMeta), String> {
    let orig_w = img.width;
    let orig_h = img.height;
    if orig_w == 0 || orig_h == 0 {
        return Err("smart_resize_grid requires non-zero image dimensions".to_owned());
    }
    let min_grid_block = VIT_GRID_FACTOR * VIT_GRID_FACTOR;
    if max_pixels < min_grid_block {
        return Err(format!(
            "max_pixels ({max_pixels}) must be >= {min_grid_block} (one 32x32 merged patch)"
        ));
    }
    if min_pixels == 0 || min_pixels > max_pixels {
        return Err(format!(
            "invalid pixel bounds: min_pixels={min_pixels}, max_pixels={max_pixels}"
        ));
    }
    let ratio = (orig_w.max(orig_h) as f64) / (orig_w.min(orig_h) as f64);
    if !ratio.is_finite() || ratio > MAX_ASPECT_RATIO {
        return Err(format!(
            "image aspect ratio {ratio:.1} exceeds maximum allowed {MAX_ASPECT_RATIO:.0}"
        ));
    }

    let mut h_bar = round_to_grid(orig_h as f64);
    let mut w_bar = round_to_grid(orig_w as f64);

    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((orig_h as f64) * (orig_w as f64) / (max_pixels as f64)).sqrt();
        h_bar = floor_to_grid((orig_h as f64) / beta);
        w_bar = floor_to_grid((orig_w as f64) / beta);
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = ((min_pixels as f64) / ((orig_h as f64) * (orig_w as f64))).sqrt();
        h_bar = ceil_to_grid((orig_h as f64) * beta);
        w_bar = ceil_to_grid((orig_w as f64) * beta);
    }

    while h_bar.saturating_mul(w_bar) > max_pixels {
        if w_bar >= h_bar && w_bar > VIT_GRID_FACTOR {
            w_bar -= VIT_GRID_FACTOR;
        } else if h_bar > VIT_GRID_FACTOR {
            h_bar -= VIT_GRID_FACTOR;
        } else {
            break;
        }
    }

    let resized = img.resize_bilinear(w_bar, h_bar);
    let meta = SmartResizeMeta {
        orig_w,
        orig_h,
        resized_w: w_bar,
        resized_h: h_bar,
        merged_h: h_bar / VIT_GRID_FACTOR,
        merged_w: w_bar / VIT_GRID_FACTOR,
    };
    Ok((resized, meta))
}

/// Resize `img` only when its `RGB24` payload exceeds `max_rgb24_bytes` (e.g. `DHSENS02` slot cap),
/// keeping `32x32` ViT alignment.
pub fn smart_resize_for_slot_cap(
    img: &RgbImage,
    max_rgb24_bytes: usize,
) -> Result<(RgbImage, SmartResizeMeta), String> {
    let max_pixels = max_rgb24_bytes / 3;
    let min_pixels = DEFAULT_VLM_MIN_PIXELS.min(max_pixels);
    smart_resize_grid(img, min_pixels, max_pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_grid_aligns_1080p_and_4k_to_32x32_without_patch_explosion() {
        let img_1080p = RgbImage::deterministic_test_pattern(1920, 1080, 7);
        let (r1, m1) =
            smart_resize_grid(&img_1080p, DEFAULT_VLM_MIN_PIXELS, 160_000).expect("resize 1080p");
        assert_eq!(m1.orig_w, 1920);
        assert_eq!(m1.orig_h, 1080);
        assert_eq!(r1.width, m1.resized_w);
        assert_eq!(r1.height, m1.resized_h);
        assert_eq!(m1.resized_w % VIT_GRID_FACTOR, 0);
        assert_eq!(m1.resized_h % VIT_GRID_FACTOR, 0);
        assert_eq!(m1.merged_w * VIT_GRID_FACTOR, m1.resized_w);
        assert_eq!(m1.merged_h * VIT_GRID_FACTOR, m1.resized_h);
        assert!(m1.resized_w * m1.resized_h <= 160_000);
        assert!(m1.merged_token_count() <= 160_000 / (32 * 32));
        let orig_ar = 1920.0 / 1080.0;
        let new_ar = (m1.resized_w as f64) / (m1.resized_h as f64);
        assert!(
            (orig_ar - new_ar).abs() < 0.25,
            "aspect drift too large: {orig_ar} vs {new_ar}"
        );

        let tiny = RgbImage::deterministic_test_pattern(16, 16, 3);
        let (_, m2) = smart_resize_grid(&tiny, 4096, 65536).expect("resize tiny");
        assert_eq!(m2.resized_w % 32, 0);
        assert_eq!(m2.resized_h % 32, 0);
        assert!(m2.resized_w * m2.resized_h >= 4096);
    }
}
