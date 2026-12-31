// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure Qwen-VL `[0..1000]` normalized bounding-box (`[x1, y1, x2, y2]`) and point (`[x, y]`)
//! grounding parser and original-camera pixel coordinate unprojector (`0` unsafe, `0` external crates).

use saebyeok_core::{parse_json, JsonValue};

/// Pixel-space bounding box in original camera coordinates `(orig_w, orig_h)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelBbox {
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
}

/// Pixel-space point in original camera coordinates `(orig_w, orig_h)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelPoint {
    pub x: u32,
    pub y: u32,
}

/// Parsed Qwen-VL grounded bounding box retaining both `[0..1000]` and unprojected pixel coords.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundedBox {
    pub label: Option<String>,
    pub norm_bbox: [f32; 4],
    pub pixel_bbox: PixelBbox,
}

/// Parsed Qwen-VL grounded point retaining both `[0..1000]` and unprojected pixel coords.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundedPoint {
    pub label: Option<String>,
    pub norm_point: [f32; 2],
    pub pixel_point: PixelPoint,
}

fn validate_norm_coord(v: f32) -> Result<f32, String> {
    if !v.is_finite() || !(0.0..=1000.0).contains(&v) {
        return Err(format!("normalized Qwen-VL coordinate {v} outside [0, 1000]"));
    }
    Ok(v)
}

#[inline]
fn scale_norm_to_px(v: f32, dim: usize) -> u32 {
    let px = ((f64::from(v) / 1000.0) * (dim as f64)).round();
    px.clamp(0.0, dim as f64) as u32
}

/// Unproject a Qwen-VL `[0..1000]` normalized `[x1, y1, x2, y2]` box to original `(orig_w, orig_h)` pixels.
pub fn unproject_bbox_1000(
    norm: [f32; 4],
    orig_w: usize,
    orig_h: usize,
) -> Result<PixelBbox, String> {
    if orig_w == 0 || orig_h == 0 {
        return Err("orig_w and orig_h must be > 0".to_owned());
    }
    let x1_n = validate_norm_coord(norm[0])?;
    let y1_n = validate_norm_coord(norm[1])?;
    let x2_n = validate_norm_coord(norm[2])?;
    let y2_n = validate_norm_coord(norm[3])?;
    let (nx1, nx2) = if x1_n <= x2_n {
        (x1_n, x2_n)
    } else {
        (x2_n, x1_n)
    };
    let (ny1, ny2) = if y1_n <= y2_n {
        (y1_n, y2_n)
    } else {
        (y2_n, y1_n)
    };
    Ok(PixelBbox {
        x1: scale_norm_to_px(nx1, orig_w),
        y1: scale_norm_to_px(ny1, orig_h),
        x2: scale_norm_to_px(nx2, orig_w),
        y2: scale_norm_to_px(ny2, orig_h),
    })
}

/// Unproject a Qwen-VL `[0..1000]` normalized `[x, y]` point to original `(orig_w, orig_h)` pixels.
pub fn unproject_point_1000(
    norm: [f32; 2],
    orig_w: usize,
    orig_h: usize,
) -> Result<PixelPoint, String> {
    if orig_w == 0 || orig_h == 0 {
        return Err("orig_w and orig_h must be > 0".to_owned());
    }
    let x_n = validate_norm_coord(norm[0])?;
    let y_n = validate_norm_coord(norm[1])?;
    Ok(PixelPoint {
        x: scale_norm_to_px(x_n, orig_w),
        y: scale_norm_to_px(y_n, orig_h),
    })
}

fn json_f32_array<const N: usize>(val: &JsonValue) -> Option<[f32; N]> {
    let arr = val.as_array()?;
    if arr.len() != N {
        return None;
    }
    let mut out = [0.0f32; N];
    for (dst, item) in out.iter_mut().zip(arr.iter()) {
        let f = item.as_f64()? as f32;
        if !f.is_finite() {
            return None;
        }
        *dst = f;
    }
    Some(out)
}

fn collect_boxes_from_json(
    val: &JsonValue,
    orig_w: usize,
    orig_h: usize,
    out: &mut Vec<GroundedBox>,
) {
    match val {
        JsonValue::Array(items) => {
            if let Some(coords) = json_f32_array::<4>(val) {
                if let Ok(px) = unproject_bbox_1000(coords, orig_w, orig_h) {
                    out.push(GroundedBox {
                        label: None,
                        norm_bbox: coords,
                        pixel_bbox: px,
                    });
                }
                return;
            }
            for item in items {
                collect_boxes_from_json(item, orig_w, orig_h, out);
            }
        }
        JsonValue::Object(map) => {
            let label = map
                .get("label")
                .or_else(|| map.get("name"))
                .and_then(JsonValue::as_str)
                .map(str::to_owned);
            for key in ["bbox_2d", "bbox", "box_2d"] {
                if let Some(coords) = map.get(key).and_then(json_f32_array::<4>) {
                    if let Ok(px) = unproject_bbox_1000(coords, orig_w, orig_h) {
                        out.push(GroundedBox {
                            label: label.clone(),
                            norm_bbox: coords,
                            pixel_bbox: px,
                        });
                    }
                }
            }
            for (k, v) in map {
                if !matches!(k.as_str(), "bbox_2d" | "bbox" | "box_2d") {
                    collect_boxes_from_json(v, orig_w, orig_h, out);
                }
            }
        }
        _ => {}
    }
}

fn collect_points_from_json(
    val: &JsonValue,
    orig_w: usize,
    orig_h: usize,
    out: &mut Vec<GroundedPoint>,
) {
    match val {
        JsonValue::Array(items) => {
            if let Some(coords) = json_f32_array::<2>(val) {
                if let Ok(px) = unproject_point_1000(coords, orig_w, orig_h) {
                    out.push(GroundedPoint {
                        label: None,
                        norm_point: coords,
                        pixel_point: px,
                    });
                }
                return;
            }
            for item in items {
                collect_points_from_json(item, orig_w, orig_h, out);
            }
        }
        JsonValue::Object(map) => {
            let label = map
                .get("label")
                .or_else(|| map.get("name"))
                .and_then(JsonValue::as_str)
                .map(str::to_owned);
            for key in ["point_2d", "point", "coord"] {
                if let Some(coords) = map.get(key).and_then(json_f32_array::<2>) {
                    if let Ok(px) = unproject_point_1000(coords, orig_w, orig_h) {
                        out.push(GroundedPoint {
                            label: label.clone(),
                            norm_point: coords,
                            pixel_point: px,
                        });
                    }
                }
            }
            for (k, v) in map {
                if !matches!(k.as_str(), "point_2d" | "point" | "coord") {
                    collect_points_from_json(v, orig_w, orig_h, out);
                }
            }
        }
        _ => {}
    }
}

fn extract_embedded_json_values(text: &str) -> Vec<JsonValue> {
    if let Ok(v) = parse_json(text.trim()) {
        return vec![v];
    }
    let bytes = text.as_bytes();
    let mut vals = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let open = bytes[i];
        if open != b'{' && open != b'[' {
            i += 1;
            continue;
        }
        let close = if open == b'{' { b'}' } else { b']' };
        let (mut depth, mut in_str, mut esc, mut end_idx) = (0usize, false, false, None);
        let mut j = i;
        while j < bytes.len() {
            let b = bytes[j];
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == open {
                depth += 1;
            } else if b == close {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end_idx = Some(j + 1);
                    break;
                }
            }
            j += 1;
        }
        if let Some(end) = end_idx {
            if let Ok(v) = parse_json(&text[i..end]) {
                vals.push(v);
                i = end;
                continue;
            }
        }
        i += 1;
    }
    vals
}

fn parse_qwen_tag_boxes(text: &str, orig_w: usize, orig_h: usize, out: &mut Vec<GroundedBox>) {
    let mut rest = text;
    while let Some(start) = rest.find("<|box_start|>") {
        let after = &rest[start + "<|box_start|>".len()..];
        let Some(end) = after.find("<|box_end|>") else {
            break;
        };
        let inner = after[..end].trim();
        let nums: Vec<f32> = inner
            .split(|c: char| !(c.is_ascii_digit() || c == '.'))
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<f32>().ok())
            .collect();
        if nums.len() == 4 {
            let norm = [nums[0], nums[1], nums[2], nums[3]];
            if let Ok(px) = unproject_bbox_1000(norm, orig_w, orig_h) {
                out.push(GroundedBox {
                    label: None,
                    norm_bbox: norm,
                    pixel_bbox: px,
                });
            }
        }
        rest = &after[end + "<|box_end|>".len()..];
    }
}

/// Extract all Qwen-VL `[0..1000]` bounding boxes from `text` and unproject to `(orig_w, orig_h)`.
#[must_use]
pub fn parse_qwen_vl_grounding_boxes(
    text: &str,
    orig_w: usize,
    orig_h: usize,
) -> Vec<GroundedBox> {
    if orig_w == 0 || orig_h == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    parse_qwen_tag_boxes(text, orig_w, orig_h, &mut out);
    for val in extract_embedded_json_values(text) {
        collect_boxes_from_json(&val, orig_w, orig_h, &mut out);
    }
    out
}

/// Extract all Qwen-VL `[0..1000]` points from `text` and unproject to `(orig_w, orig_h)`.
#[must_use]
pub fn parse_qwen_vl_grounding_points(
    text: &str,
    orig_w: usize,
    orig_h: usize,
) -> Vec<GroundedPoint> {
    if orig_w == 0 || orig_h == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for val in extract_embedded_json_values(text) {
        collect_points_from_json(&val, orig_w, orig_h, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unprojects_qwen_vl_boxes_and_points_to_1080p_pixels() {
        let json_reply = r#"Detected targets: [{"bbox_2d":[100,250,600,750],"label":"red_cube"},{"point_2d":[500,500],"label":"grasp_center"}]"#;
        let boxes = parse_qwen_vl_grounding_boxes(json_reply, 1920, 1080);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].label.as_deref(), Some("red_cube"));
        assert_eq!(
            boxes[0].pixel_bbox,
            PixelBbox {
                x1: 192,
                y1: 270,
                x2: 1152,
                y2: 810
            }
        );

        let pts = parse_qwen_vl_grounding_points(json_reply, 1920, 1080);
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].label.as_deref(), Some("grasp_center"));
        assert_eq!(pts[0].pixel_point, PixelPoint { x: 960, y: 540 });

        let tag_reply = "Target at <|box_start|>(0,0),(1000,1000)<|box_end|>";
        let tag_boxes = parse_qwen_vl_grounding_boxes(tag_reply, 640, 480);
        assert_eq!(tag_boxes.len(), 1);
        assert_eq!(
            tag_boxes[0].pixel_bbox,
            PixelBbox {
                x1: 0,
                y1: 0,
                x2: 640,
                y2: 480
            }
        );

        assert!(unproject_bbox_1000([-1.0, 0.0, 500.0, 500.0], 640, 480).is_err());
        assert!(unproject_point_1000([1001.0, 500.0], 640, 480).is_err());
    }
}
