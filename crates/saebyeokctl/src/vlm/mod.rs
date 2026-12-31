// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multimodal VLM wire codecs (`PNG`, Baseline `JPEG`, `BMP`, `PPM`, `sensory://<slot>` `DHSENS02`),
//! `32x32`-aligned ViT smart grid resizer, and `[0..1000]` Qwen-VL coordinate grounding unprojector.

pub mod grounding;
pub mod resize_grid;
pub mod wire_images;

pub use grounding::{
    parse_qwen_vl_grounding_boxes, parse_qwen_vl_grounding_points, unproject_bbox_1000,
    unproject_point_1000, GroundedBox, GroundedPoint, PixelBbox, PixelPoint,
};
pub use resize_grid::{
    smart_resize_for_slot_cap, smart_resize_grid, SmartResizeMeta, DEFAULT_VLM_MAX_PIXELS,
    DEFAULT_VLM_MIN_PIXELS, VIT_GRID_FACTOR, VIT_PATCH_SIZE, VIT_SPATIAL_MERGE_SIZE,
};
pub use wire_images::{
    body_hints_multimodal_image, create_or_open_default_dhsens02, decode_anthropic_image_block,
    decode_wire_image_url, derive_multi_sensory_ring_path, is_supported_image_mime,
    open_existing_dhsens02_auto, publish_rgb_image_to_dhsens02, read_rgb_image_from_dhsens02,
    WireImageError, DEFAULT_MULTI_SENSORY_FRAME_CAPACITY, DEFAULT_MULTI_SENSORY_RING_FILENAME,
    MAX_IMAGES_PER_REQUEST, MAX_MULTIMODAL_BODY_BYTES, VISION_PLACEHOLDER,
};
