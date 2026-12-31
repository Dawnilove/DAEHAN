// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Common multimodal wire image parser shared across `/v1/chat/completions`, `/v1/messages`,
//! and `/v1/responses` (`#![forbid(unsafe_code)]`, `0` external crates):
//! - Supports `data:image/{png,jpeg,jpg,bmp,ppm,x-ms-bmp,x-portable-pixmap};base64,...`
//!   backed by pure-Rust `saebyeok-core` PNG, Baseline DCT JPEG (`SOF0`), BMP, and PPM decoders
//!   with strict MIME-to-magic-byte verification.
//! - Supports `sensory://<slot>` reading CRC32C-verified RGB24 frames from `DHSENS02`
//!   [`saebyeok_slab::MultiSlotSensoryRing`].
//! - Fails closed (`HTTP 400` `remote_image_url_forbidden`) on remote `http(s)://` URLs,
//!   engaged sensory kill-switch, or text-only models (`!supports_vision`).

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use saebyeok_contract::OpenAiErrorCode;
use saebyeok_core::{decode_base64, JsonValue, RgbImage};
use saebyeok_slab::{
    parse_sensory_uri, MultiSlotSensoryRing, SensoryRingError, DEFAULT_SENSORY_SLOT_NAMES,
    SENSORY_MAX_SLOT_PAYLOAD_BYTES, SENSORY_MULTI_MAX_SLOTS, SENSORY_MULTI_RING_MAGIC,
    SENSORY_MULTI_RING_VERSION,
};

/// Default filename for the co-located multi-slot sensory ring alongside `ipc.ring`.
pub const DEFAULT_MULTI_SENSORY_RING_FILENAME: &str = "sensory_multi.ring";
/// Default per-slot RGB24 payload capacity (`512 KiB`, e.g. `<= 416x416x3`).
pub const DEFAULT_MULTI_SENSORY_FRAME_CAPACITY: usize = 512 * 1024;

/// Canonical Qwen3.6 vision placeholder tokens inserted into message text per image.
pub const VISION_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
/// Hard Fail-Closed maximum decoded images permitted in a single HTTP inference request.
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Hard Fail-Closed HTTP body ceiling for authenticated multimodal requests (`32 MiB`).
pub const MAX_MULTIMODAL_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum raw decoded bytes accepted for a single Data-URI image (`8 MiB`).
pub const MAX_SINGLE_IMAGE_RAW_BYTES: usize = 8 * 1024 * 1024;
/// Maximum total pixels (`12 MP`) accepted for a single decoded wire image.
pub const MAX_SINGLE_IMAGE_PIXELS: usize = 12 * 1000 * 1000;

/// Self-contained fail-closed multimodal wire image decode error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireImageError {
    pub code: OpenAiErrorCode,
    pub wire_code_override: Option<&'static str>,
    pub http_status: u16,
    pub message: String,
}

impl WireImageError {
    #[must_use]
    pub fn new(code: OpenAiErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            wire_code_override: None,
            http_status: code.http_status(),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn with_wire_code(
        code: OpenAiErrorCode,
        http_status: u16,
        wire_code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            wire_code_override: Some(wire_code),
            http_status,
            message: message.into(),
        }
    }
}

/// Derive the co-located `<DIR>/sensory_multi.ring` path from an `--ipc-ring <DIR>/ipc.ring` path.
#[must_use]
pub fn derive_multi_sensory_ring_path(ipc_ring_path: &Path) -> PathBuf {
    let dir = ipc_ring_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    dir.join(DEFAULT_MULTI_SENSORY_RING_FILENAME)
}

fn probe_existing_dhsens02_geometry(path: &Path) -> Option<(usize, usize)> {
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; 24];
    f.read_exact(&mut hdr).ok()?;
    if hdr[0..8] != SENSORY_MULTI_RING_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let slot_count = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let slot_payload_cap = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    if ver != SENSORY_MULTI_RING_VERSION
        || slot_count == 0
        || slot_count > SENSORY_MULTI_MAX_SLOTS
        || slot_payload_cap == 0
        || slot_payload_cap > SENSORY_MAX_SLOT_PAYLOAD_BYTES
    {
        return None;
    }
    Some((slot_count, slot_payload_cap))
}

/// Open an existing `DHSENS02` multi-slot sensory ring by inspecting its 24-byte header geometry.
pub fn open_existing_dhsens02_auto(path: &Path) -> Result<MultiSlotSensoryRing, SensoryRingError> {
    let (slot_count, slot_payload_cap) = probe_existing_dhsens02_geometry(path).ok_or(
        SensoryRingError::InvalidHeader("uninitialized or corrupt DHSENS02 header"),
    )?;
    MultiSlotSensoryRing::open_existing(path, slot_count, slot_payload_cap)
}

/// Create or open the default `DHSENS02` multi-slot sensory ring (`ext`, `wrist`, `screen`, `ipc_0..ipc_7`).
pub fn create_or_open_default_dhsens02(
    path: &Path,
) -> Result<MultiSlotSensoryRing, SensoryRingError> {
    if let Some((slot_count, slot_payload_cap)) = probe_existing_dhsens02_geometry(path) {
        return MultiSlotSensoryRing::open_existing(path, slot_count, slot_payload_cap);
    }
    MultiSlotSensoryRing::create_or_open(
        path,
        &DEFAULT_SENSORY_SLOT_NAMES,
        DEFAULT_MULTI_SENSORY_FRAME_CAPACITY,
    )
}

/// Publish an [`RgbImage`] into a named `DHSENS02` slot.
pub fn publish_rgb_image_to_dhsens02(
    ring: &MultiSlotSensoryRing,
    slot_name: &str,
    img: &RgbImage,
    timestamp_ns: u64,
) -> Result<u64, SensoryRingError> {
    let w = u32::try_from(img.width).map_err(|_| SensoryRingError::DimensionMismatch {
        width: u32::MAX,
        height: 0,
        byte_len: img.data.len(),
    })?;
    let h = u32::try_from(img.height).map_err(|_| SensoryRingError::DimensionMismatch {
        width: w,
        height: u32::MAX,
        byte_len: img.data.len(),
    })?;
    ring.publish_rgb24(slot_name, w, h, &img.data, timestamp_ns)
}

/// Read and CRC32C-verify the latest [`RgbImage`] from a named `DHSENS02` slot.
pub fn read_rgb_image_from_dhsens02(
    ring: &MultiSlotSensoryRing,
    slot_name: &str,
) -> Result<(u64, RgbImage), SensoryRingError> {
    let snap = ring.read_rgb24(slot_name)?;
    let img = RgbImage::from_raw_rgb24(snap.width as usize, snap.height as usize, snap.rgb24)
        .map_err(|_| SensoryRingError::DimensionMismatch {
            width: snap.width,
            height: snap.height,
            byte_len: 0,
        })?;
    Ok((snap.seq, img))
}

/// Strictly allowlist pure-Rust image MIME types supported by `saebyeok-core::image_codec`
/// (`PNG`, Baseline `JPEG`, `BMP`, `PPM`).
#[must_use]
pub fn is_supported_image_mime(mime: &str) -> bool {
    matches!(
        mime.trim().to_ascii_lowercase().as_str(),
        "image/png"
            | "image/jpeg"
            | "image/jpg"
            | "image/bmp"
            | "image/ppm"
            | "image/x-ms-bmp"
            | "image/x-portable-pixmap"
    )
}

/// Fast pre-parse heuristic indicating whether an HTTP JSON payload carries multimodal image parts
/// (used strictly to gate the text vs `32 MiB` multimodal body ceiling after RBAC auth).
#[must_use]
pub fn body_hints_multimodal_image(body: &str) -> bool {
    body.contains("data:image/")
        || body.contains("sensory://")
        || body.contains("\"image_url\"")
        || body.contains("\"input_image\"")
        || (body.contains("\"source\"") && body.contains("\"media_type\""))
}

fn load_sensory_slot_image(
    slot_uri: &str,
    sensory_ring_path: Option<&Path>,
) -> Result<RgbImage, WireImageError> {
    let slot = parse_sensory_uri(slot_uri).ok_or_else(|| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("invalid sensory:// URI '{slot_uri}'"),
        )
    })?;
    let ring_path = sensory_ring_path.ok_or_else(|| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!(
                "sensory://{slot} requested but no multi-slot sensory ring path is configured"
            ),
        )
    })?;
    let ring = open_existing_dhsens02_auto(ring_path).map_err(|e| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("failed to open multi-slot sensory ring for sensory://{slot}: {e}"),
        )
    })?;
    let (_seq, img) = read_rgb_image_from_dhsens02(&ring, slot).map_err(|e| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("failed to read sensory://{slot}: {e}"),
        )
    })?;
    Ok(img)
}

fn decode_strict_mime_bytes(mime: &str, raw: &[u8]) -> Result<RgbImage, WireImageError> {
    if raw.is_empty() {
        return Err(WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            "empty image payload",
        ));
    }
    if raw.len() > MAX_SINGLE_IMAGE_RAW_BYTES {
        return Err(WireImageError::with_wire_code(
            OpenAiErrorCode::InvalidRequest,
            413,
            "image_too_large",
            format!(
                "decoded image size ({} B) exceeds {} B per-image limit",
                raw.len(),
                MAX_SINGLE_IMAGE_RAW_BYTES
            ),
        ));
    }
    let decoded = match mime {
        "image/png" => RgbImage::from_png_bytes(raw),
        "image/jpeg" | "image/jpg" => RgbImage::from_jpeg_bytes(raw),
        "image/bmp" | "image/x-ms-bmp" => RgbImage::from_bmp_bytes(raw),
        "image/ppm" | "image/x-portable-pixmap" => RgbImage::from_ppm_bytes(raw),
        _ => {
            return Err(WireImageError::with_wire_code(
                OpenAiErrorCode::UnsupportedModality,
                415,
                "unsupported_image_mime",
                format!(
                    "unsupported image MIME type '{mime}' (supported: image/png, image/jpeg, image/jpg, image/bmp, image/ppm)"
                ),
            ));
        }
    };
    let img = decoded.map_err(|e| {
        if e.contains("Progressive") || e.contains("SOF2") {
            WireImageError::with_wire_code(
                OpenAiErrorCode::UnsupportedModality,
                415,
                "progressive_jpeg_unsupported",
                format!("unsupported JPEG encoding (Baseline DCT SOF0 required): {e}"),
            )
        } else {
            WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                format!("invalid '{mime}' payload: {e}"),
            )
        }
    })?;
    if img.width.saturating_mul(img.height) > MAX_SINGLE_IMAGE_PIXELS {
        return Err(WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!(
                "image resolution {}x{} exceeds 12 MP ceiling",
                img.width, img.height
            ),
        ));
    }
    Ok(img)
}

/// Parse and decode a single OpenAI (`image_url` / `input_image`) URL string into [`RgbImage`].
/// Accepts strictly `data:image/{png,jpeg,jpg,bmp,ppm,x-ms-bmp,x-portable-pixmap};base64,...`
/// or `sensory://<slot>`.
pub fn decode_wire_image_url(
    raw_url: &str,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<RgbImage, WireImageError> {
    if !supports_vision {
        return Err(WireImageError::new(
            OpenAiErrorCode::UnsupportedModality,
            "image modality is not supported by active text-only model",
        ));
    }
    let trimmed = raw_url.trim();
    let low = trimmed.to_ascii_lowercase();
    if low.starts_with("http://") || low.starts_with("https://") {
        return Err(WireImageError::with_wire_code(
            OpenAiErrorCode::InvalidRequest,
            400,
            "remote_image_url_forbidden",
            "remote http(s):// image URLs are rejected fail-closed (remote_image_url_forbidden); use data:image/*;base64 or sensory://<slot>",
        ));
    }
    if trimmed.starts_with("sensory://") {
        return load_sensory_slot_image(trimmed, sensory_ring_path);
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or_else(|| {
            WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                "malformed image data URI (missing ',' separator)",
            )
        })?;
        let meta_lower = meta.to_ascii_lowercase();
        if !meta_lower.contains(";base64") {
            return Err(WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                "only ';base64' image data URIs are supported",
            ));
        }
        let mime = meta_lower.split(';').next().unwrap_or("").trim();
        if !is_supported_image_mime(mime) {
            return Err(WireImageError::with_wire_code(
                OpenAiErrorCode::UnsupportedModality,
                400,
                "unsupported_image_mime",
                format!(
                    "unsupported image MIME type '{mime}' (supported: image/png, image/jpeg, image/jpg, image/bmp, image/ppm)"
                ),
            ));
        }
        let raw = decode_base64(payload).map_err(|e| {
            WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                format!("invalid base64 image payload: {e}"),
            )
        })?;
        return decode_strict_mime_bytes(mime, &raw);
    }
    Err(WireImageError::new(
        OpenAiErrorCode::InvalidRequest,
        "unsupported image URL scheme (expected data:image/...;base64,... or sensory://<slot>)",
    ))
}

/// Parse and decode an Anthropic `/v1/messages` `{"type":"image","source":{...}}` content block.
pub fn decode_anthropic_image_block(
    block: &JsonValue,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<RgbImage, WireImageError> {
    if !supports_vision {
        return Err(WireImageError::new(
            OpenAiErrorCode::UnsupportedModality,
            "image modality is not supported by active text-only model",
        ));
    }
    let source = block.get("source").ok_or_else(|| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            "image block missing 'source' object",
        )
    })?;
    let src_type = source
        .get("type")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    match src_type {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    WireImageError::new(
                        OpenAiErrorCode::InvalidRequest,
                        "image source missing 'media_type'",
                    )
                })?;
            let mime = media_type.trim().to_ascii_lowercase();
            if !is_supported_image_mime(&mime) {
                return Err(WireImageError::with_wire_code(
                    OpenAiErrorCode::UnsupportedModality,
                    400,
                    "unsupported_image_mime",
                    format!(
                        "unsupported image media_type '{media_type}' (supported: image/png, image/jpeg, image/jpg, image/bmp, image/ppm)"
                    ),
                ));
            }
            let data = source
                .get("data")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    WireImageError::new(
                        OpenAiErrorCode::InvalidRequest,
                        "image source missing base64 'data'",
                    )
                })?;
            let uri = format!("data:{mime};base64,{data}");
            decode_wire_image_url(&uri, supports_vision, sensory_ring_path)
        }
        "sensory" => {
            let uri = if let Some(u) = source.get("url").and_then(JsonValue::as_str) {
                u.to_owned()
            } else if let Some(slot) = source.get("slot").and_then(JsonValue::as_str) {
                if slot.starts_with("sensory://") {
                    slot.to_owned()
                } else {
                    format!("sensory://{slot}")
                }
            } else {
                return Err(WireImageError::new(
                    OpenAiErrorCode::InvalidRequest,
                    "sensory image source missing 'slot' or 'url'",
                ));
            };
            decode_wire_image_url(&uri, supports_vision, sensory_ring_path)
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    WireImageError::new(
                        OpenAiErrorCode::InvalidRequest,
                        "image source missing 'url'",
                    )
                })?;
            if url.trim().starts_with("sensory://") {
                decode_wire_image_url(url, supports_vision, sensory_ring_path)
            } else {
                Err(WireImageError::with_wire_code(
                    OpenAiErrorCode::InvalidRequest,
                    400,
                    "remote_image_url_forbidden",
                    "remote image source.type 'url' is rejected fail-closed (remote_image_url_forbidden); use base64 or sensory://<slot>",
                ))
            }
        }
        other => Err(WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("unsupported Anthropic image source.type '{other}'"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_core::encode_base64;

    #[test]
    fn wire_image_parser_decodes_png_jpeg_bmp_ppm_sensory_and_rejects_remote_or_spoofed_mime() {
        let img = RgbImage::deterministic_test_pattern(8, 8, 17);
        let png_uri = format!("data:image/png;base64,{}", encode_base64(&img.to_png_rgb8_bytes()));
        assert_eq!(decode_wire_image_url(&png_uri, true, None).unwrap(), img);

        // Native pure-Rust Baseline JPEG (image/jpeg and image/jpg) round-trip!
        let solid = RgbImage::from_raw_rgb24(8, 8, vec![128u8; 8 * 8 * 3]).unwrap();
        let jpg_bytes = solid.to_jpeg_bytes(95).expect("encode baseline jpeg");
        let jpeg_uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpg_bytes));
        let dec_jpeg = decode_wire_image_url(&jpeg_uri, true, None).expect("decode image/jpeg");
        assert_eq!((dec_jpeg.width, dec_jpeg.height), (8, 8));
        assert!(dec_jpeg.data.iter().all(|&v| v.abs_diff(128) <= 2));

        let jpg_alias_uri = format!("data:image/jpg;base64,{}", encode_base64(&jpg_bytes));
        assert_eq!(
            decode_wire_image_url(&jpg_alias_uri, true, None)
                .expect("decode image/jpg")
                .width,
            8
        );

        let bmp_uri = format!(
            "data:image/x-ms-bmp;base64,{}",
            encode_base64(&img.to_bmp_24_bytes())
        );
        assert_eq!(decode_wire_image_url(&bmp_uri, true, None).unwrap(), img);

        let ppm_uri = format!(
            "data:image/x-portable-pixmap;base64,{}",
            encode_base64(&img.to_ppm_p6_bytes())
        );
        assert_eq!(decode_wire_image_url(&ppm_uri, true, None).unwrap(), img);

        // MIME spoofing (declaring image/jpeg for PNG magic bytes) MUST fail closed!
        let spoofed = format!(
            "data:image/jpeg;base64,{}",
            encode_base64(&img.to_png_rgb8_bytes())
        );
        assert!(decode_wire_image_url(&spoofed, true, None).is_err());

        // Text-only model fails closed (400 UnsupportedModality)
        let text_err = decode_wire_image_url(&jpeg_uri, false, None).unwrap_err();
        assert_eq!(text_err.http_status, 400);
        assert_eq!(text_err.code, OpenAiErrorCode::UnsupportedModality);

        // Remote HTTP(S) URL fails closed (400 remote_image_url_forbidden)
        let rem_err =
            decode_wire_image_url("https://example.com/cam.jpg", true, None).unwrap_err();
        assert_eq!(rem_err.http_status, 400);
        assert_eq!(rem_err.wire_code_override, Some("remote_image_url_forbidden"));

        // DHSENS02 sensory://<slot> zero-copy SHM round-trip + kill-switch rejection
        let tmp_ring = std::env::temp_dir().join(format!(
            "saebyeok_wire_dhsens02_{}.ring",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_ring);
        let ring = create_or_open_default_dhsens02(&tmp_ring).expect("create dhsens02");
        publish_rgb_image_to_dhsens02(&ring, "ext", &img, 123_456).expect("publish ext");
        let from_shm = decode_wire_image_url("sensory://ext", true, Some(&tmp_ring))
            .expect("decode sensory://ext");
        assert_eq!(from_shm, img);

        ring.engage_kill_switch();
        assert!(decode_wire_image_url("sensory://ext", true, Some(&tmp_ring)).is_err());
        let _ = std::fs::remove_file(&tmp_ring);
    }
}
