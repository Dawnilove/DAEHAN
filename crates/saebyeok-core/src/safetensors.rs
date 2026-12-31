// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `.safetensors` header/offset manifest audit and IEEE-754 `BF16` / `F16` / `F32`
//! bit-exact converters (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;
use std::collections::BTreeMap;

use crate::json_mini::{parse_json_strict_unique, JsonError, JsonValue};

/// Hard ceiling (`64 MiB`) on `.safetensors` JSON header byte length.
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Supported `.safetensors` tensor dtypes for header/offset auditing.
///
/// Floating-point decoding ([`decode_tensor_bytes_to_f32`]) accepts only `F32`, `F16`, and `BF16`,
/// failing closed on integer/boolean/`F64` dtypes so multimodal auxiliary tensors (`model.visual.*`,
/// `mtp.*`) can be audited cleanly without allowing non-float text-backbone weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetensorsDtype {
    F64,
    F32,
    F16,
    BF16,
    #[allow(non_camel_case_types)]
    F8_E4M3,
    #[allow(non_camel_case_types)]
    F8_E5M2,
    I64,
    I32,
    I16,
    I8,
    U8,
    BOOL,
}

impl SafetensorsDtype {
    #[must_use]
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name {
            "F64" => Some(Self::F64),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::F8_E4M3),
            "F8_E5M2" => Some(Self::F8_E5M2),
            "I64" => Some(Self::I64),
            "I32" => Some(Self::I32),
            "I16" => Some(Self::I16),
            "I8" => Some(Self::I8),
            "U8" => Some(Self::U8),
            "BOOL" => Some(Self::BOOL),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str_name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8_E4M3 => "F8_E4M3",
            Self::F8_E5M2 => "F8_E5M2",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::BOOL => "BOOL",
        }
    }

    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F8_E4M3 | Self::F8_E5M2 | Self::I8 | Self::U8 | Self::BOOL => 1,
        }
    }
}

/// Validated metadata entry for one tensor in a `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    pub name: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<usize>,
    pub data_offsets: (u64, u64),
}

impl SafetensorsTensorMeta {
    /// Checked total element count across `shape`.
    #[must_use]
    pub fn numel(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
    }

    /// Byte length (`end - begin`) in the data section.
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
}

/// Audited `.safetensors` header manifest with non-overlapping tensor byte ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsManifest {
    pub tensors: BTreeMap<String, SafetensorsTensorMeta>,
    pub data_section_byte_len: u64,
}

impl SafetensorsManifest {
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&SafetensorsTensorMeta> {
        self.tensors.get(name)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Fail-closed audit errors returned by `.safetensors` header/data parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorsError {
    HeaderTooLarge { len: u64, max: usize },
    EmptyHeader,
    InvalidUtf8,
    Json(JsonError),
    InvalidHeaderFormat(&'static str),
    UnsupportedDtype { tensor: String, dtype: String },
    ShapeOverflow { tensor: String },
    InvalidOffsets { tensor: String, begin: u64, end: u64, data_len: u64 },
    ByteLengthMismatch { tensor: String, expected: u64, actual: u64 },
    OverlappingOffsets { prev_tensor: String, prev_end: u64, tensor: String, begin: u64 },
    DecodeLengthMismatch { expected_bytes: usize, actual_bytes: usize },
    InvalidFp8ScaleLayout(&'static str),
    NonFiniteFp8Value { elem_index: u64, raw_byte: u8 },
    NonFiniteScaleValue { scale_index: usize },
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeaderTooLarge { len, max } => {
                write!(f, "safetensors header {len} B exceeds maximum {max} B")
            }
            Self::EmptyHeader => write!(f, "safetensors header is empty"),
            Self::InvalidUtf8 => write!(f, "safetensors header is not valid UTF-8"),
            Self::Json(err) => write!(f, "safetensors header JSON error: {err}"),
            Self::InvalidHeaderFormat(msg) => write!(f, "invalid safetensors header: {msg}"),
            Self::UnsupportedDtype { tensor, dtype } => {
                write!(f, "tensor '{tensor}' has unsupported dtype '{dtype}'")
            }
            Self::ShapeOverflow { tensor } => {
                write!(f, "tensor '{tensor}' shape/byte-length arithmetic overflow")
            }
            Self::InvalidOffsets {
                tensor,
                begin,
                end,
                data_len,
            } => write!(
                f,
                "tensor '{tensor}' offsets [{begin}, {end}) invalid for data section len {data_len}"
            ),
            Self::ByteLengthMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' offset byte length {actual} != expected {expected}"
            ),
            Self::OverlappingOffsets {
                prev_tensor,
                prev_end,
                tensor,
                begin,
            } => write!(
                f,
                "tensor '{tensor}' offset {begin} overlaps '{prev_tensor}' end {prev_end}"
            ),
            Self::DecodeLengthMismatch {
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "safetensors raw slice length {actual_bytes} B != expected {expected_bytes} B"
            ),
            Self::InvalidFp8ScaleLayout(msg) => {
                write!(f, "invalid FP8 scale layout: {msg}")
            }
            Self::NonFiniteFp8Value {
                elem_index,
                raw_byte,
            } => {
                write!(
                    f,
                    "non-finite F8_E4M3 NaN byte 0x{raw_byte:02X} at element {elem_index}"
                )
            }
            Self::NonFiniteScaleValue { scale_index } => {
                write!(
                    f,
                    "non-finite FP8 dequantization scale at index {scale_index}"
                )
            }
        }
    }
}

impl std::error::Error for SafetensorsError {}

impl From<JsonError> for SafetensorsError {
    fn from(value: JsonError) -> Self {
        Self::Json(value)
    }
}

/// Decode the leading 8-byte little-endian header length prefix of a `.safetensors` file
/// and enforce `1..=MAX_SAFETENSORS_HEADER_BYTES`.
pub fn parse_safetensors_header_prefix(prefix_8_bytes: &[u8; 8]) -> Result<usize, SafetensorsError> {
    let len_u64 = u64::from_le_bytes(*prefix_8_bytes);
    if len_u64 == 0 {
        return Err(SafetensorsError::EmptyHeader);
    }
    if len_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(SafetensorsError::HeaderTooLarge {
            len: len_u64,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }
    Ok(len_u64 as usize)
}

fn parse_strict_nonneg_u64(
    val: &JsonValue,
    err_msg: &'static str,
) -> Result<u64, SafetensorsError> {
    match val {
        JsonValue::Int(i) if *i >= 0 => Ok(*i as u64),
        JsonValue::Uint(u) => Ok(*u),
        _ => Err(SafetensorsError::InvalidHeaderFormat(err_msg)),
    }
}

/// Parse and strictly audit a `.safetensors` JSON header byte slice against `data_section_byte_len`.
///
/// Enforces:
/// - `1 <= header_json_bytes.len() <= 64 MiB`
/// - `"__metadata__"` ignored
/// - `dtype in {F64, F32, F16, BF16, I64, I32, I16, I8, U8, BOOL}`
/// - checked multiplication across `shape` and `dtype.elem_bytes()`
/// - `begin <= end <= data_section_byte_len` and `end - begin == expected_byte_len`
/// - zero overlapping `[begin, end)` intervals across all tensors
pub fn parse_safetensors_header_bytes(
    header_json_bytes: &[u8],
    data_section_byte_len: u64,
) -> Result<SafetensorsManifest, SafetensorsError> {
    if header_json_bytes.is_empty() {
        return Err(SafetensorsError::EmptyHeader);
    }
    if header_json_bytes.len() > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(SafetensorsError::HeaderTooLarge {
            len: header_json_bytes.len() as u64,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }

    let header_str =
        core::str::from_utf8(header_json_bytes).map_err(|_| SafetensorsError::InvalidUtf8)?;
    let root = parse_json_strict_unique(header_str)?;
    let obj = root
        .as_object()
        .ok_or(SafetensorsError::InvalidHeaderFormat(
            "top-level header must be a JSON object",
        ))?;

    let mut tensors = BTreeMap::new();
    let mut intervals: Vec<(u64, u64, &str)> = Vec::with_capacity(obj.len());

    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let entry = val
            .as_object()
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata entry must be a JSON object",
            ))?;

        let dtype_str = entry
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata missing string 'dtype'",
            ))?;
        let dtype = SafetensorsDtype::from_str_name(dtype_str).ok_or_else(|| {
            SafetensorsError::UnsupportedDtype {
                tensor: name.clone(),
                dtype: dtype_str.to_owned(),
            }
        })?;

        let shape_arr = entry
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata missing array 'shape'",
            ))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim_val in shape_arr {
            let dim_u64 = parse_strict_nonneg_u64(
                dim_val,
                "shape dimensions must be non-negative integers",
            )?;
            let dim = usize::try_from(dim_u64).map_err(|_| SafetensorsError::ShapeOverflow {
                tensor: name.clone(),
            })?;
            shape.push(dim);
        }

        let offsets_arr = entry
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata missing array 'data_offsets'",
            ))?;
        if offsets_arr.len() != 2 {
            return Err(SafetensorsError::InvalidHeaderFormat(
                "'data_offsets' must contain exactly 2 integers [begin, end]",
            ));
        }
        let begin = parse_strict_nonneg_u64(
            &offsets_arr[0],
            "data_offsets[0] must be non-negative integer",
        )?;
        let end = parse_strict_nonneg_u64(
            &offsets_arr[1],
            "data_offsets[1] must be non-negative integer",
        )?;

        let numel = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| SafetensorsError::ShapeOverflow {
                tensor: name.clone(),
            })?;
        let expected_bytes = numel
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| SafetensorsError::ShapeOverflow {
                tensor: name.clone(),
            })?;

        if begin > end || end > data_section_byte_len {
            return Err(SafetensorsError::InvalidOffsets {
                tensor: name.clone(),
                begin,
                end,
                data_len: data_section_byte_len,
            });
        }
        let actual_bytes = end - begin;
        if actual_bytes != expected_bytes {
            return Err(SafetensorsError::ByteLengthMismatch {
                tensor: name.clone(),
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }

        intervals.push((begin, end, name.as_str()));
        tensors.insert(
            name.clone(),
            SafetensorsTensorMeta {
                name: name.clone(),
                dtype,
                shape,
                data_offsets: (begin, end),
            },
        );
    }

    intervals.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for pair in intervals.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (cur_begin, _, cur_name) = pair[1];
        if cur_begin < prev_end {
            return Err(SafetensorsError::OverlappingOffsets {
                prev_tensor: prev_name.to_owned(),
                prev_end,
                tensor: cur_name.to_owned(),
                begin: cur_begin,
            });
        }
    }

    Ok(SafetensorsManifest {
        tensors,
        data_section_byte_len,
    })
}

/// Bit-exact little-endian `BF16` -> `F32` conversion.
#[inline]
#[must_use]
pub fn bf16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes)) << 16;
    f32::from_bits(bits)
}

/// IEEE-754 round-to-nearest-even `F32` -> little-endian `BF16` conversion
/// (preserving quiet NaN payload).
#[inline]
#[must_use]
pub fn f32_to_bf16_le(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    if value.is_nan() {
        let qnan = ((bits >> 16) as u16) | 0x0040;
        return qnan.to_le_bytes();
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    let rounded = bits.wrapping_add(rounding_bias);
    ((rounded >> 16) as u16).to_le_bytes()
}

/// Bit-exact IEEE-754 little-endian `F16` (binary16) -> `F32` (binary32) conversion,
/// handling zero, subnormals, normals, infinities, and quiet NaNs.
#[inline]
#[must_use]
pub fn f16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(bytes);
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);

    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Constant-time CLZ normalization (`frac` in `1..=0x03FF`, `leading_zeros` in `22..=31`).
            let shift = frac.leading_zeros() - 21;
            let mant = frac << shift;
            let norm_frac = (mant & 0x03FF) << 13;
            let norm_exp = (113u32 - shift) << 23;
            sign | norm_exp | norm_frac
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let norm_exp = (exp + (127 - 15)) << 23;
        let norm_frac = frac << 13;
        sign | norm_exp | norm_frac
    };
    f32::from_bits(f_bits)
}

/// Decode a raw little-endian tensor byte slice of `dtype` (`F32`, `F16`, or `BF16`) into `out`.
/// Rejects non-floating-point / `F64` dtypes fail-closed with [`SafetensorsError::UnsupportedDtype`].
pub fn decode_tensor_bytes_to_f32(
    dtype: SafetensorsDtype,
    raw: &[u8],
    out: &mut [f32],
) -> Result<(), SafetensorsError> {
    match dtype {
        SafetensorsDtype::F32 | SafetensorsDtype::F16 | SafetensorsDtype::BF16 => {}
        other => {
            return Err(SafetensorsError::UnsupportedDtype {
                tensor: "<decode_tensor_bytes_to_f32>".to_owned(),
                dtype: other.as_str_name().to_owned(),
            });
        }
    }

    let elem_bytes = dtype.elem_bytes() as usize;
    let expected_bytes =
        out.len()
            .checked_mul(elem_bytes)
            .ok_or(SafetensorsError::DecodeLengthMismatch {
                expected_bytes: usize::MAX,
                actual_bytes: raw.len(),
            })?;
    if raw.len() != expected_bytes {
        return Err(SafetensorsError::DecodeLengthMismatch {
            expected_bytes,
            actual_bytes: raw.len(),
        });
    }

    match dtype {
        SafetensorsDtype::F32 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        SafetensorsDtype::F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_le_to_f32([chunk[0], chunk[1]]);
            }
        }
        SafetensorsDtype::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_le_to_f32([chunk[0], chunk[1]]);
            }
        }
        SafetensorsDtype::F64
        | SafetensorsDtype::F8_E4M3
        | SafetensorsDtype::F8_E5M2
        | SafetensorsDtype::I64
        | SafetensorsDtype::I32
        | SafetensorsDtype::I16
        | SafetensorsDtype::I8
        | SafetensorsDtype::U8
        | SafetensorsDtype::BOOL => {
            return Err(SafetensorsError::UnsupportedDtype {
                tensor: "<decode_tensor_bytes_to_f32>".to_owned(),
                dtype: dtype.as_str_name().to_owned(),
            });
        }
    }
    Ok(())
}

const fn compute_fp8_e4m3_bits_one(byte: u8) -> u32 {
    let sign = ((byte >> 7) as u32) << 31;
    let exp = ((byte >> 3) & 0x0F) as u32;
    let mant = (byte & 0x07) as u32;

    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e_unbiased: i32 = 1 - 7; // -6
            while (m & 0x08) == 0 {
                m <<= 1;
                e_unbiased -= 1;
            }
            let f32_exp = ((127 + e_unbiased) as u32) << 23;
            let f32_frac = (m & 0x07) << 20;
            sign | f32_exp | f32_frac
        }
    } else if exp == 0x0F && mant == 0x07 {
        // OCP E4M3 (`e4m3fn`): `0x7F` and `0xFF` are the sole NaN encodings (no infinities;
        // `0x78..=0x7E` are normal finite values `256.0..=448.0`).
        sign | 0x7FC0_0000
    } else {
        let f32_exp = (exp + (127 - 7)) << 23;
        let f32_frac = mant << 20;
        sign | f32_exp | f32_frac
    }
}

const fn build_fp8_e4m3_lut_bits() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = compute_fp8_e4m3_bits_one(i as u8);
        i += 1;
    }
    lut
}

/// Compile-time 256-entry IEEE-754 `binary32` bit lookup table for OCP `FP8 E4M3` (`F8_E4M3` / `e4m3fn`).
///
/// - `0x00` / `0x80` -> `+0.0` / `-0.0`
/// - `0x01..=0x07` / `0x81..=0x87` -> exact subnormals `±(1..=7) * 2^-9`
/// - `0x78..=0x7E` / `0xF8..=0xFE` -> exact extended normals `±(256, 288, 320, 352, 384, 416, 448)`
/// - `0x7F` / `0xFF` -> canonical quiet `NaN` (`0x7FC0_0000` / `0xFFC0_0000`, rejected fail-closed)
pub const FP8_E4M3_LUT_BITS: [u32; 256] = build_fp8_e4m3_lut_bits();

/// Constant-time `0`-ULP OCP `FP8 E4M3` (`u8`) -> `f32` conversion via [`FP8_E4M3_LUT_BITS`].
#[inline]
#[must_use]
pub const fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    f32::from_bits(FP8_E4M3_LUT_BITS[byte as usize])
}

/// Alias preserving `v3.6` symbol compatibility (`fp8_e4m3fn_to_f32` == [`fp8_e4m3_to_f32`]).
#[inline]
#[must_use]
pub const fn fp8_e4m3fn_to_f32(byte: u8) -> f32 {
    fp8_e4m3_to_f32(byte)
}

const fn compute_fp8_e5m2_bits_one(byte: u8) -> u32 {
    let sign = ((byte >> 7) as u32) << 31;
    let exp = ((byte >> 2) & 0x1F) as u32;
    let mant = (byte & 0x03) as u32;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e_unbiased: i32 = 1 - 15; // -14
            while (m & 0x04) == 0 {
                m <<= 1;
                e_unbiased -= 1;
            }
            let f32_exp = ((127 + e_unbiased) as u32) << 23;
            let f32_frac = (m & 0x03) << 21;
            sign | f32_exp | f32_frac
        }
    } else if exp == 0x1F {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 21)
        }
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        let f32_frac = mant << 21;
        sign | f32_exp | f32_frac
    }
}

const fn build_fp8_e5m2_lut_bits() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = compute_fp8_e5m2_bits_one(i as u8);
        i += 1;
    }
    lut
}

/// Compile-time 256-entry IEEE-754 `binary32` bit lookup table for IEEE/OCP `FP8 E5M2`.
pub const FP8_E5M2_LUT_BITS: [u32; 256] = build_fp8_e5m2_lut_bits();

/// Constant-time `0`-ULP `FP8 E5M2` (`u8`) -> `f32` conversion via [`FP8_E5M2_LUT_BITS`].
#[inline]
#[must_use]
pub const fn fp8_e5m2_to_f32(byte: u8) -> f32 {
    f32::from_bits(FP8_E5M2_LUT_BITS[byte as usize])
}

/// Branchless 64-bit SWAR detector returning `true` iff any of the 8 bytes in `w` equals
/// an OCP `F8_E4M3` `NaN` code (`0x7F` or `0xFF`, i.e. `(b & 0x7F) == 0x7F`).
#[inline]
#[must_use]
pub const fn u64_has_fp8_e4m3_nan(w: u64) -> bool {
    (((w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x0101_0101_0101_0101)) & 0x8080_8080_8080_8080) != 0
}

#[inline]
fn validate_fp8_e4m3_no_nan_swar(
    src_span: &[u8],
    elem_offset_base: u64,
) -> Result<(), SafetensorsError> {
    let mut chunks = src_span.chunks_exact(8);
    let mut base = 0usize;
    for chunk in &mut chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        if u64_has_fp8_e4m3_nan(w) {
            for (j, &b) in chunk.iter().enumerate() {
                if (b & 0x7F) == 0x7F {
                    return Err(SafetensorsError::NonFiniteFp8Value {
                        elem_index: elem_offset_base + ((base + j) as u64),
                        raw_byte: b,
                    });
                }
            }
        }
        base += 8;
    }
    for (j, &b) in chunks.remainder().iter().enumerate() {
        if (b & 0x7F) == 0x7F {
            return Err(SafetensorsError::NonFiniteFp8Value {
                elem_index: elem_offset_base + ((base + j) as u64),
                raw_byte: b,
            });
        }
    }
    Ok(())
}

#[inline]
fn dequantize_fp8_e4m3_span_swar(
    src_span: &[u8],
    elem_offset_base: u64,
    scale: f32,
    dst_span: &mut [f32],
) -> Result<(), SafetensorsError> {
    validate_fp8_e4m3_no_nan_swar(src_span, elem_offset_base)?;
    for (&b, dst) in src_span.iter().zip(dst_span.iter_mut()) {
        *dst = fp8_e4m3_to_f32(b) * scale;
    }
    Ok(())
}

/// Legacy per-byte branching `F8_E4M3` scalar dequantizer retained strictly for parity & speedup benchmarking.
pub fn dequantize_fp8_e4m3_scalar_branching_reference(
    raw_fp8: &[u8],
    scale: f32,
    out: &mut [f32],
) -> Result<(), SafetensorsError> {
    if raw_fp8.len() != out.len() {
        return Err(SafetensorsError::DecodeLengthMismatch {
            expected_bytes: out.len(),
            actual_bytes: raw_fp8.len(),
        });
    }
    if !scale.is_finite() {
        return Err(SafetensorsError::NonFiniteScaleValue { scale_index: 0 });
    }
    for (i, (&b, dst)) in raw_fp8.iter().zip(out.iter_mut()).enumerate() {
        if (b & 0x7F) == 0x7F {
            return Err(SafetensorsError::NonFiniteFp8Value {
                elem_index: i as u64,
                raw_byte: b,
            });
        }
        *dst = fp8_e4m3_to_f32(b) * scale;
    }
    Ok(())
}

/// Scale tensor geometry governing `F8_E4M3` subrange dequantization (`SPEC-11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8ScaleLayout {
    /// Single shared scalar scale (`scales.len() == 1`), e.g. `Qwen4` shared `ngram_embedding.weight_scale`.
    PerTensorScalar,
    /// Per-row vector scale (`scales.len() == rows`) over `[rows, cols]`.
    PerRow { rows: usize, cols: usize },
    /// 2D block-scaled matrix `[rows, cols]` with `(block_r, block_c)` tiles
    /// (`scales.len() == rows.div_ceil(block_r) * cols.div_ceil(block_c)`).
    Block2D {
        rows: usize,
        cols: usize,
        block_r: usize,
        block_c: usize,
    },
    /// 3D block-scaled fused tensor `[outer, rows, cols]` (e.g. `[experts, out_dim, in_dim]`)
    /// with per-`outer` `(block_r, block_c)` tiles
    /// (`scales.len() == outer * rows.div_ceil(block_r) * cols.div_ceil(block_c)`).
    Block3D {
        outer: usize,
        rows: usize,
        cols: usize,
        block_r: usize,
        block_c: usize,
    },
}

impl Fp8ScaleLayout {
    /// Checked expected number of scale elements required by this layout.
    pub fn expected_scale_elems(&self) -> Result<usize, SafetensorsError> {
        match *self {
            Self::PerTensorScalar => Ok(1),
            Self::PerRow { rows, cols } => {
                if rows == 0 || cols == 0 {
                    return Err(SafetensorsError::InvalidFp8ScaleLayout(
                        "PerRow dimensions must be >= 1",
                    ));
                }
                Ok(rows)
            }
            Self::Block2D {
                rows,
                cols,
                block_r,
                block_c,
            } => {
                if rows == 0 || cols == 0 || block_r == 0 || block_c == 0 {
                    return Err(SafetensorsError::InvalidFp8ScaleLayout(
                        "Block2D dimensions and block sizes must be >= 1",
                    ));
                }
                let sr = rows.div_ceil(block_r);
                let sc = cols.div_ceil(block_c);
                sr.checked_mul(sc).ok_or(SafetensorsError::InvalidFp8ScaleLayout(
                    "Block2D scale grid size overflow",
                ))
            }
            Self::Block3D {
                outer,
                rows,
                cols,
                block_r,
                block_c,
            } => {
                if outer == 0 || rows == 0 || cols == 0 || block_r == 0 || block_c == 0 {
                    return Err(SafetensorsError::InvalidFp8ScaleLayout(
                        "Block3D dimensions and block sizes must be >= 1",
                    ));
                }
                let sr = rows.div_ceil(block_r);
                let sc = cols.div_ceil(block_c);
                outer
                    .checked_mul(sr)
                    .and_then(|v| v.checked_mul(sc))
                    .ok_or(SafetensorsError::InvalidFp8ScaleLayout(
                        "Block3D scale grid size overflow",
                    ))
            }
        }
    }

    /// Checked total weight element count (`None` for unbounded `PerTensorScalar`).
    pub fn total_weight_elems(&self) -> Result<Option<u64>, SafetensorsError> {
        match *self {
            Self::PerTensorScalar => Ok(None),
            Self::PerRow { rows, cols } => {
                if rows == 0 || cols == 0 {
                    return Err(SafetensorsError::InvalidFp8ScaleLayout(
                        "PerRow dimensions must be >= 1",
                    ));
                }
                let total = (rows as u64).checked_mul(cols as u64).ok_or(
                    SafetensorsError::InvalidFp8ScaleLayout("PerRow weight numel overflow"),
                )?;
                Ok(Some(total))
            }
            Self::Block2D {
                rows,
                cols,
                block_r,
                block_c,
            } => {
                if rows == 0 || cols == 0 || block_r == 0 || block_c == 0 {
                    return Err(SafetensorsError::InvalidFp8ScaleLayout(
                        "Block2D dimensions and block sizes must be >= 1",
                    ));
                }
                let total = (rows as u64).checked_mul(cols as u64).ok_or(
                    SafetensorsError::InvalidFp8ScaleLayout("Block2D weight numel overflow"),
                )?;
                Ok(Some(total))
            }
            Self::Block3D {
                outer,
                rows,
                cols,
                block_r,
                block_c,
            } => {
                if outer == 0 || rows == 0 || cols == 0 || block_r == 0 || block_c == 0 {
                    return Err(SafetensorsError::InvalidFp8ScaleLayout(
                        "Block3D dimensions and block sizes must be >= 1",
                    ));
                }
                let total = (outer as u64)
                    .checked_mul(rows as u64)
                    .and_then(|v| v.checked_mul(cols as u64))
                    .ok_or(SafetensorsError::InvalidFp8ScaleLayout(
                        "Block3D weight numel overflow",
                    ))?;
                Ok(Some(total))
            }
        }
    }
}

#[inline]
fn read_polymorphic_scale_f32(
    scale_dtype: SafetensorsDtype,
    scale_raw: &[u8],
    scale_index: usize,
) -> Result<f32, SafetensorsError> {
    let val = match scale_dtype {
        SafetensorsDtype::F32 => {
            let off = scale_index * 4;
            f32::from_le_bytes([
                scale_raw[off],
                scale_raw[off + 1],
                scale_raw[off + 2],
                scale_raw[off + 3],
            ])
        }
        SafetensorsDtype::BF16 => {
            let off = scale_index * 2;
            bf16_le_to_f32([scale_raw[off], scale_raw[off + 1]])
        }
        SafetensorsDtype::F16 => {
            let off = scale_index * 2;
            f16_le_to_f32([scale_raw[off], scale_raw[off + 1]])
        }
        other => {
            return Err(SafetensorsError::UnsupportedDtype {
                tensor: "<fp8_scale>".to_owned(),
                dtype: other.as_str_name().to_owned(),
            });
        }
    };
    if !val.is_finite() {
        return Err(SafetensorsError::NonFiniteScaleValue { scale_index });
    }
    Ok(val)
}

fn dequantize_fp8_e4m3_subrange_impl<F>(
    raw_fp8: &[u8],
    elem_offset: u64,
    layout: Fp8ScaleLayout,
    num_scale_elems: usize,
    mut fetch_scale: F,
    out: &mut [f32],
) -> Result<(), SafetensorsError>
where
    F: FnMut(usize) -> Result<f32, SafetensorsError>,
{
    if raw_fp8.len() != out.len() {
        return Err(SafetensorsError::DecodeLengthMismatch {
            expected_bytes: out.len(),
            actual_bytes: raw_fp8.len(),
        });
    }
    let expected_scales = layout.expected_scale_elems()?;
    if num_scale_elems != expected_scales {
        return Err(SafetensorsError::InvalidFp8ScaleLayout(
            "scale element count does not match Fp8ScaleLayout",
        ));
    }
    let end_elem = elem_offset
        .checked_add(out.len() as u64)
        .ok_or(SafetensorsError::InvalidFp8ScaleLayout(
            "subrange element offset overflow",
        ))?;
    if let Some(total_elems) = layout.total_weight_elems()? {
        if end_elem > total_elems {
            return Err(SafetensorsError::InvalidFp8ScaleLayout(
                "subrange exceeds tensor total element count",
            ));
        }
    }
    if out.is_empty() {
        return Ok(());
    }

    match layout {
        Fp8ScaleLayout::PerTensorScalar => {
            let scale = fetch_scale(0)?;
            dequantize_fp8_e4m3_span_swar(raw_fp8, elem_offset, scale, out)?;
        }
        Fp8ScaleLayout::PerRow { rows: _, cols } => {
            let start = usize::try_from(elem_offset).map_err(|_| {
                SafetensorsError::InvalidFp8ScaleLayout("elem_offset overflows usize")
            })?;
            let mut r = start / cols;
            let mut c = start % cols;
            let total = out.len();
            let mut pos = 0usize;
            while pos < total {
                let span = (cols - c).min(total - pos);
                let scale = fetch_scale(r)?;
                dequantize_fp8_e4m3_span_swar(
                    &raw_fp8[pos..pos + span],
                    elem_offset + (pos as u64),
                    scale,
                    &mut out[pos..pos + span],
                )?;
                pos += span;
                c += span;
                if c == cols {
                    c = 0;
                    r += 1;
                }
            }
        }
        Fp8ScaleLayout::Block2D {
            rows,
            cols,
            block_r,
            block_c,
        } => {
            let scale_cols = cols.div_ceil(block_c);
            let start = usize::try_from(elem_offset).map_err(|_| {
                SafetensorsError::InvalidFp8ScaleLayout("elem_offset overflows usize")
            })?;
            let mut r = start / cols;
            let mut c = start % cols;
            let mut br = r / block_r;
            let mut next_br_row = br.saturating_add(1).saturating_mul(block_r).min(rows);
            let mut bc = c / block_c;
            let mut block_col_end = bc.saturating_add(1).saturating_mul(block_c).min(cols);

            let total = out.len();
            let mut pos = 0usize;
            while pos < total {
                let span = (block_col_end - c).min(total - pos);
                let scale = fetch_scale(br * scale_cols + bc)?;
                dequantize_fp8_e4m3_span_swar(
                    &raw_fp8[pos..pos + span],
                    elem_offset + (pos as u64),
                    scale,
                    &mut out[pos..pos + span],
                )?;
                pos += span;
                c += span;
                if c == cols {
                    c = 0;
                    bc = 0;
                    block_col_end = block_c.min(cols);
                    r += 1;
                    if r == next_br_row && pos < total {
                        br += 1;
                        next_br_row = next_br_row.saturating_add(block_r).min(rows);
                    }
                } else if c == block_col_end {
                    bc += 1;
                    block_col_end = block_col_end.saturating_add(block_c).min(cols);
                }
            }
        }
        Fp8ScaleLayout::Block3D {
            outer: _,
            rows,
            cols,
            block_r,
            block_c,
        } => {
            let plane_elems = rows.checked_mul(cols).ok_or(
                SafetensorsError::InvalidFp8ScaleLayout("Block3D plane size overflow"),
            )?;
            let scale_rows = rows.div_ceil(block_r);
            let scale_cols = cols.div_ceil(block_c);
            let scale_plane = scale_rows * scale_cols;

            let start = usize::try_from(elem_offset).map_err(|_| {
                SafetensorsError::InvalidFp8ScaleLayout("elem_offset overflows usize")
            })?;
            let mut e = start / plane_elems;
            let rem = start % plane_elems;
            let mut r = rem / cols;
            let mut c = rem % cols;
            let mut br = r / block_r;
            let mut next_br_row = br.saturating_add(1).saturating_mul(block_r).min(rows);
            let mut bc = c / block_c;
            let mut block_col_end = bc.saturating_add(1).saturating_mul(block_c).min(cols);

            let total = out.len();
            let mut pos = 0usize;
            while pos < total {
                let span = (block_col_end - c).min(total - pos);
                let scale = fetch_scale(e * scale_plane + br * scale_cols + bc)?;
                dequantize_fp8_e4m3_span_swar(
                    &raw_fp8[pos..pos + span],
                    elem_offset + (pos as u64),
                    scale,
                    &mut out[pos..pos + span],
                )?;
                pos += span;
                c += span;
                if c == cols {
                    c = 0;
                    bc = 0;
                    block_col_end = block_c.min(cols);
                    r += 1;
                    if r == rows {
                        r = 0;
                        br = 0;
                        next_br_row = block_r.min(rows);
                        e += 1;
                    } else if r == next_br_row && pos < total {
                        br += 1;
                        next_br_row = next_br_row.saturating_add(block_r).min(rows);
                    }
                } else if c == block_col_end {
                    bc += 1;
                    block_col_end = block_col_end.saturating_add(block_c).min(cols);
                }
            }
        }
    }

    Ok(())
}

/// Dequantize an arbitrary flat element subrange `[elem_offset .. elem_offset + out.len())` of an
/// `F8_E4M3` tensor into `out` (`0 B` heap allocation, `0` divisions inside inner `block_c` spans),
/// accepting polymorphic little-endian `F32`, `BF16`, or `F16` scale bytes (`SPEC-11`).
///
/// Fails closed on `0x7F` / `0xFF` (`NaN`) weight bytes, non-finite scale values, unsupported scale
/// dtypes, or mismatched subrange/scale lengths.
pub fn dequantize_fp8_e4m3_subrange_to_f32(
    raw_fp8: &[u8],
    elem_offset: u64,
    layout: Fp8ScaleLayout,
    scale_dtype: SafetensorsDtype,
    scale_raw: &[u8],
    out: &mut [f32],
) -> Result<(), SafetensorsError> {
    match scale_dtype {
        SafetensorsDtype::F32 | SafetensorsDtype::BF16 | SafetensorsDtype::F16 => {}
        other => {
            return Err(SafetensorsError::UnsupportedDtype {
                tensor: "<fp8_scale>".to_owned(),
                dtype: other.as_str_name().to_owned(),
            });
        }
    }
    let scale_elem_bytes = scale_dtype.elem_bytes() as usize;
    let expected_scales = layout.expected_scale_elems()?;
    let expected_scale_bytes =
        expected_scales
            .checked_mul(scale_elem_bytes)
            .ok_or(SafetensorsError::InvalidFp8ScaleLayout(
                "scale byte length overflow",
            ))?;
    if scale_raw.len() != expected_scale_bytes {
        return Err(SafetensorsError::DecodeLengthMismatch {
            expected_bytes: expected_scale_bytes,
            actual_bytes: scale_raw.len(),
        });
    }
    dequantize_fp8_e4m3_subrange_impl(
        raw_fp8,
        elem_offset,
        layout,
        expected_scales,
        |idx| read_polymorphic_scale_f32(scale_dtype, scale_raw, idx),
        out,
    )
}

/// Dequantize an arbitrary flat element subrange `[elem_offset .. elem_offset + out.len())` of an
/// `F8_E4M3` tensor into `out` using pre-decoded `f32` scales (`0 B` heap allocation).
pub fn dequantize_fp8_e4m3_subrange_with_f32_scales(
    raw_fp8: &[u8],
    elem_offset: u64,
    layout: Fp8ScaleLayout,
    scales_f32: &[f32],
    out: &mut [f32],
) -> Result<(), SafetensorsError> {
    dequantize_fp8_e4m3_subrange_impl(
        raw_fp8,
        elem_offset,
        layout,
        scales_f32.len(),
        |idx| {
            let s = scales_f32[idx];
            if !s.is_finite() {
                return Err(SafetensorsError::NonFiniteScaleValue { scale_index: idx });
            }
            Ok(s)
        },
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_manifest_audit_and_guards() {
        let header = br#"{
            "__metadata__": {"format": "pt"},
            "embed.weight": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]},
            "norm.weight": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}
        }"#;
        let manifest = parse_safetensors_header_bytes(header, 24).expect("valid manifest");
        assert_eq!(manifest.len(), 2);
        let emb = manifest.get("embed.weight").expect("embed");
        assert_eq!(emb.dtype, SafetensorsDtype::BF16);
        assert_eq!(emb.shape, vec![4, 2]);
        assert_eq!(emb.numel(), Some(8));
        assert_eq!(emb.byte_len(), 16);

        // Overlapping intervals rejected
        let overlap = br#"{
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(overlap, 16),
            Err(SafetensorsError::OverlappingOffsets { .. })
        ));

        // Checked shape overflow rejected
        let overflow = br#"{
            "huge": {"dtype": "F32", "shape": [4294967296, 4294967296], "data_offsets": [0, 16]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(overflow, 16),
            Err(SafetensorsError::ShapeOverflow { .. })
        ));

        // Out-of-bounds offset rejected
        assert!(matches!(
            parse_safetensors_header_bytes(header, 20),
            Err(SafetensorsError::InvalidOffsets { .. })
        ));

        // Duplicate tensor key inside a single shard header must fail closed
        let dup_key = br#"{
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(dup_key, 16),
            Err(SafetensorsError::Json(_))
        ));

        // Header > 64 MiB prefix rejected
        let huge_prefix = ((MAX_SAFETENSORS_HEADER_BYTES as u64) + 1).to_le_bytes();
        assert!(matches!(
            parse_safetensors_header_prefix(&huge_prefix),
            Err(SafetensorsError::HeaderTooLarge { .. })
        ));

        // Float / exponential saturation in shape or data_offsets must fail closed
        let float_shape = br#"{
            "zero_huge": {"dtype": "F32", "shape": [0, 1e100], "data_offsets": [0, 0]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(float_shape, 16),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));

        let frac_shape = br#"{
            "f": {"dtype": "F32", "shape": [2.0], "data_offsets": [0, 8]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(frac_shape, 16),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));

        let neg_shape = br#"{
            "neg": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 0]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(neg_shape, 16),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));

        let float_offsets = br#"{
            "off": {"dtype": "F32", "shape": [2], "data_offsets": [0, 1e100]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(float_offsets, u64::MAX),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));
    }

    #[test]
    fn test_bf16_f16_f32_bit_exact_converters() {
        // BF16 round-trip + RNE rounding
        for &v in &[0.0f32, -0.0, 1.0, -3.5, 42.25, f32::INFINITY, f32::NEG_INFINITY] {
            let bf = f32_to_bf16_le(v);
            let back = bf16_le_to_f32(bf);
            assert_eq!(back.to_bits(), v.to_bits());
        }
        assert!(bf16_le_to_f32(f32_to_bf16_le(f32::NAN)).is_nan());

        // F16 exact special & subnormal values
        assert_eq!(f16_le_to_f32(0x0000u16.to_le_bytes()).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_le_to_f32(0x8000u16.to_le_bytes()).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_le_to_f32(0x3C00u16.to_le_bytes()), 1.0f32);
        assert_eq!(f16_le_to_f32(0xC000u16.to_le_bytes()), -2.0f32);
        assert_eq!(f16_le_to_f32(0x0001u16.to_le_bytes()), 2.0f32.powi(-24));
        assert_eq!(
            f16_le_to_f32(0x03FFu16.to_le_bytes()),
            1023.0f32 * 2.0f32.powi(-24)
        );
        assert!(f16_le_to_f32(0x7C00u16.to_le_bytes()).is_infinite());
        assert!(f16_le_to_f32(0xFC00u16.to_le_bytes()).is_infinite());
        assert!(f16_le_to_f32(0x7E00u16.to_le_bytes()).is_nan());

        // Exhaustive 65,536-value F16 CLZ vs while-loop bit-identity check
        for h in 0u16..=u16::MAX {
            let got = f16_le_to_f32(h.to_le_bytes());
            let sign = u32::from(h & 0x8000) << 16;
            let exp = u32::from((h >> 10) & 0x1F);
            let frac = u32::from(h & 0x03FF);
            let ref_bits = if exp == 0 {
                if frac == 0 {
                    sign
                } else {
                    let mut mant = frac;
                    let mut e: i32 = -14;
                    while (mant & 0x0400) == 0 {
                        mant <<= 1;
                        e -= 1;
                    }
                    sign | (((e + 127) as u32) << 23) | ((mant & 0x03FF) << 13)
                }
            } else if exp == 0x1F {
                if frac == 0 {
                    sign | 0x7F80_0000
                } else {
                    sign | 0x7FC0_0000 | (frac << 13)
                }
            } else {
                sign | ((exp + (127 - 15)) << 23) | (frac << 13)
            };
            assert_eq!(got.to_bits(), ref_bits, "f16 mismatch at 0x{h:04X}");
        }

        // SWAR NaN detector exhaustive lane check & F8_E5M2 check
        assert!(!u64_has_fp8_e4m3_nan(0x7EFE_0080_38B8_017E));
        for lane in 0..8 {
            for &nan_b in &[0x7Fu8, 0xFFu8] {
                let mut arr = [0x38u8; 8];
                arr[lane] = nan_b;
                assert!(u64_has_fp8_e4m3_nan(u64::from_le_bytes(arr)));
            }
        }
        assert_eq!(fp8_e5m2_to_f32(0x3C), 1.0);
        assert!(fp8_e5m2_to_f32(0x7C).is_infinite());
        assert!(fp8_e5m2_to_f32(0x7D).is_nan());
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);

        // Bulk decode_tensor_bytes_to_f32
        let raw_bf16: Vec<u8> = [1.5f32, -2.0, 0.25]
            .iter()
            .flat_map(|&x| f32_to_bf16_le(x))
            .collect();
        let mut out = [0.0f32; 3];
        decode_tensor_bytes_to_f32(SafetensorsDtype::BF16, &raw_bf16, &mut out)
            .expect("decode bf16");
        assert_eq!(out, [1.5, -2.0, 0.25]);
    }

    #[test]
    fn test_safetensors_non_float_auxiliary_dtypes_audit_and_decode_reject() {
        let header = br#"{
            "model.visual.pos_ids": {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]},
            "model.visual.grid": {"dtype": "I32", "shape": [2], "data_offsets": [16, 24]},
            "model.visual.idx16": {"dtype": "I16", "shape": [2], "data_offsets": [24, 28]},
            "model.visual.q8": {"dtype": "I8", "shape": [2], "data_offsets": [28, 30]},
            "model.visual.u8": {"dtype": "U8", "shape": [2], "data_offsets": [30, 32]},
            "model.visual.mask": {"dtype": "BOOL", "shape": [4], "data_offsets": [32, 36]},
            "mtp.scale_f64": {"dtype": "F64", "shape": [1], "data_offsets": [36, 44]},
            "model.language_model.norm.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [44, 48]}
        }"#;
        let manifest =
            parse_safetensors_header_bytes(header, 48).expect("auxiliary dtypes must audit cleanly");
        assert_eq!(manifest.len(), 8);
        assert_eq!(manifest.get("model.visual.pos_ids").unwrap().dtype, SafetensorsDtype::I64);
        assert_eq!(manifest.get("model.visual.grid").unwrap().dtype, SafetensorsDtype::I32);
        assert_eq!(manifest.get("model.visual.idx16").unwrap().dtype, SafetensorsDtype::I16);
        assert_eq!(manifest.get("model.visual.q8").unwrap().dtype, SafetensorsDtype::I8);
        assert_eq!(manifest.get("model.visual.u8").unwrap().dtype, SafetensorsDtype::U8);
        assert_eq!(manifest.get("model.visual.mask").unwrap().dtype, SafetensorsDtype::BOOL);
        assert_eq!(manifest.get("mtp.scale_f64").unwrap().dtype, SafetensorsDtype::F64);

        // Byte-length mismatch on integer/bool dtypes still fails closed!
        let bad_len = br#"{
            "model.visual.pos_ids": {"dtype": "I64", "shape": [2], "data_offsets": [0, 8]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(bad_len, 16),
            Err(SafetensorsError::ByteLengthMismatch {
                expected: 16,
                actual: 8,
                ..
            })
        ));

        // Decoding any non-float / F64 / unscaled F8_E4M3 dtype to f32 MUST fail closed with UnsupportedDtype!
        for dtype in [
            SafetensorsDtype::F64,
            SafetensorsDtype::F8_E4M3,
            SafetensorsDtype::I64,
            SafetensorsDtype::I32,
            SafetensorsDtype::I16,
            SafetensorsDtype::I8,
            SafetensorsDtype::U8,
            SafetensorsDtype::BOOL,
        ] {
            let raw = vec![0u8; dtype.elem_bytes() as usize];
            let mut out = [0.0f32; 1];
            assert!(
                matches!(
                    decode_tensor_bytes_to_f32(dtype, &raw, &mut out),
                    Err(SafetensorsError::UnsupportedDtype { .. })
                ),
                "dtype {dtype:?} must fail closed in decode_tensor_bytes_to_f32"
            );
        }
    }

    #[test]
    fn test_fp8_e4m3_exhaustive_256_bit_exact_oracle() {
        // Header audit must accept "F8_E4M3" with elem_bytes == 1
        assert_eq!(
            SafetensorsDtype::from_str_name("F8_E4M3"),
            Some(SafetensorsDtype::F8_E4M3)
        );
        assert_eq!(SafetensorsDtype::F8_E4M3.as_str_name(), "F8_E4M3");
        assert_eq!(SafetensorsDtype::F8_E4M3.elem_bytes(), 1);
        let hdr = br#"{
            "w": {"dtype": "F8_E4M3", "shape": [4, 8], "data_offsets": [0, 32]},
            "w_scale": {"dtype": "BF16", "shape": [1], "data_offsets": [32, 34]}
        }"#;
        let mf = parse_safetensors_header_bytes(hdr, 34).expect("audit F8_E4M3 manifest");
        assert_eq!(mf.get("w").expect("w").dtype, SafetensorsDtype::F8_E4M3);

        // Exhaustive 256-byte mathematical oracle (`0x00..=0xFF`, 0-ULP bit identity)
        for code in 0u16..=255 {
            let b = code as u8;
            let got = fp8_e4m3_to_f32(b);
            assert_eq!(got.to_bits(), FP8_E4M3_LUT_BITS[b as usize]);

            let sign_f64 = if (b & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
            let exp = (b >> 3) & 0x0F;
            let mant = b & 0x07;

            if exp == 0x0F && mant == 0x07 {
                assert!(b == 0x7F || b == 0xFF);
                assert!(got.is_nan(), "byte 0x{b:02X} must be NaN");
            } else if exp == 0 && mant == 0 {
                let expected_zero = if (b & 0x80) != 0 { -0.0f32 } else { 0.0f32 };
                assert_eq!(
                    got.to_bits(),
                    expected_zero.to_bits(),
                    "signed zero mismatch for 0x{b:02X}"
                );
            } else {
                let exact_f64 = if exp == 0 {
                    sign_f64 * (f64::from(mant) / 8.0) * 2.0f64.powi(-6)
                } else {
                    sign_f64 * (1.0 + f64::from(mant) / 8.0) * 2.0f64.powi(i32::from(exp) - 7)
                };
                let expected_f32 = exact_f64 as f32;
                assert!(got.is_finite(), "byte 0x{b:02X} must be finite");
                assert_eq!(
                    got.to_bits(),
                    expected_f32.to_bits(),
                    "0-ULP mismatch at byte 0x{b:02X}: got {got} vs expected {expected_f32}"
                );
            }
        }

        // Explicit OCP E4M3 extended normal range check (`0x78..=0x7E` -> `256.0..=448.0`, NOT Inf!)
        let expected_ext = [256.0f32, 288.0, 320.0, 352.0, 384.0, 416.0, 448.0];
        for (idx, &exp_val) in expected_ext.iter().enumerate() {
            let pos_b = 0x78u8 + (idx as u8);
            let neg_b = 0xF8u8 + (idx as u8);
            assert_eq!(fp8_e4m3_to_f32(pos_b).to_bits(), exp_val.to_bits());
            assert_eq!(fp8_e4m3_to_f32(neg_b).to_bits(), (-exp_val).to_bits());
        }
    }

    #[test]
    fn test_fp8_e4m3_subrange_stitching_2d_tail_3d_bit_exact() {
        // Deterministic finite FP8 byte generator (excludes 0x7F and 0xFF NaNs)
        let finite_byte = |idx: usize| -> u8 {
            let mut v = ((idx.wrapping_mul(131) ^ (idx >> 3).wrapping_mul(17)) & 0xFF) as u8;
            if (v & 0x7F) == 0x7F {
                v ^= 0x01;
            }
            v
        };

        // 1. PerTensorScalar with polymorphic BF16 (Qwen4 PLE `0x3BA8`), F16, and F32 scales
        let ple_bf16_raw = 0x3BA8u16.to_le_bytes(); // 0.005126953125
        let ple_scale_f32 = bf16_le_to_f32(ple_bf16_raw);
        let n_scalar = 1024usize;
        let raw_scalar: Vec<u8> = (0..n_scalar).map(finite_byte).collect();
        let oracle_scalar: Vec<f32> = raw_scalar
            .iter()
            .map(|&b| fp8_e4m3_to_f32(b) * ple_scale_f32)
            .collect();

        let mut stitched_bf16 = vec![0.0f32; n_scalar];
        let mut cursor = 0usize;
        for &step in &[1usize, 19, 128, 333, 543] {
            let end = (cursor + step).min(n_scalar);
            dequantize_fp8_e4m3_subrange_to_f32(
                &raw_scalar[cursor..end],
                cursor as u64,
                Fp8ScaleLayout::PerTensorScalar,
                SafetensorsDtype::BF16,
                &ple_bf16_raw,
                &mut stitched_bf16[cursor..end],
            )
            .expect("dequantize PerTensorScalar BF16");
            cursor = end;
        }
        assert_eq!(cursor, n_scalar);
        for i in 0..n_scalar {
            assert_eq!(stitched_bf16[i].to_bits(), oracle_scalar[i].to_bits());
        }

        // F16 scale polymorphism check (`0x3800` = 0.5f32)
        let f16_scale_raw = 0x3800u16.to_le_bytes();
        let mut out_f16_s = [0.0f32; 8];
        dequantize_fp8_e4m3_subrange_to_f32(
            &raw_scalar[..8],
            0,
            Fp8ScaleLayout::PerTensorScalar,
            SafetensorsDtype::F16,
            &f16_scale_raw,
            &mut out_f16_s,
        )
        .expect("dequantize PerTensorScalar F16");
        for i in 0..8 {
            assert_eq!(
                out_f16_s[i].to_bits(),
                (fp8_e4m3_to_f32(raw_scalar[i]) * 0.5f32).to_bits()
            );
        }

        // 2. Unaligned 2D tail `[300, 260]` with `128x128` blocks -> `[3, 3]` scales (`0 ULP`)
        let (rows2d, cols2d, br2d, bc2d) = (300usize, 260usize, 128usize, 128usize);
        let numel_2d = rows2d * cols2d;
        let raw_2d: Vec<u8> = (0..numel_2d).map(finite_byte).collect();
        let scales_2d: [f32; 9] = [
            0.015_625, 0.031_25, 0.0625, 0.125, 0.25, 0.007_812_5, 0.5, 0.003_906_25, 0.75,
        ];
        let scales_2d_bytes: Vec<u8> = scales_2d.iter().flat_map(|s| s.to_le_bytes()).collect();
        let layout_2d = Fp8ScaleLayout::Block2D {
            rows: rows2d,
            cols: cols2d,
            block_r: br2d,
            block_c: bc2d,
        };

        let mut oracle_2d = vec![0.0f32; numel_2d];
        for r in 0..rows2d {
            for c in 0..cols2d {
                let idx = r * cols2d + c;
                let s = scales_2d[(r / br2d) * 3 + (c / bc2d)];
                oracle_2d[idx] = fp8_e4m3_to_f32(raw_2d[idx]) * s;
            }
        }

        // Stitch across unaligned prime subrange sizes crossing block and row boundaries
        for &chunk_len in &[17usize, 127, 128, 259, 260, 261, 509, 4096] {
            let mut stitched = vec![0.0f32; numel_2d];
            let mut pos = 0usize;
            while pos < numel_2d {
                let end = (pos + chunk_len).min(numel_2d);
                dequantize_fp8_e4m3_subrange_to_f32(
                    &raw_2d[pos..end],
                    pos as u64,
                    layout_2d,
                    SafetensorsDtype::F32,
                    &scales_2d_bytes,
                    &mut stitched[pos..end],
                )
                .expect("2D subrange dequantize");
                pos = end;
            }
            for i in 0..numel_2d {
                assert_eq!(
                    stitched[i].to_bits(),
                    oracle_2d[i].to_bits(),
                    "2D 0-ULP mismatch at chunk_len={chunk_len}, elem={i}"
                );
            }
        }

        // 3. 3D Fused `[4, 256, 256]` (and unaligned `[3, 140, 130]`) with `128x128` blocks (`0 ULP`)
        for &(outer, rows, cols) in &[(4usize, 256usize, 256usize), (3usize, 140usize, 130usize)] {
            let sr = rows.div_ceil(128);
            let sc = cols.div_ceil(128);
            let numel_3d = outer * rows * cols;
            let raw_3d: Vec<u8> = (0..numel_3d).map(|i| finite_byte(i + 77)).collect();
            let scales_3d: Vec<f32> = (0..(outer * sr * sc))
                .map(|k| 0.0025f32 * ((k + 1) as f32))
                .collect();
            let scales_3d_bf16: Vec<u8> = scales_3d
                .iter()
                .flat_map(|&s| f32_to_bf16_le(s))
                .collect();
            let layout_3d = Fp8ScaleLayout::Block3D {
                outer,
                rows,
                cols,
                block_r: 128,
                block_c: 128,
            };

            let mut oracle_3d = vec![0.0f32; numel_3d];
            for e in 0..outer {
                for r in 0..rows {
                    for c in 0..cols {
                        let idx = (e * rows + r) * cols + c;
                        let s_idx = e * (sr * sc) + (r / 128) * sc + (c / 128);
                        let s_bf = bf16_le_to_f32([
                            scales_3d_bf16[s_idx * 2],
                            scales_3d_bf16[s_idx * 2 + 1],
                        ]);
                        oracle_3d[idx] = fp8_e4m3_to_f32(raw_3d[idx]) * s_bf;
                    }
                }
            }

            let mut stitched_3d = vec![0.0f32; numel_3d];
            let mut pos = 0usize;
            while pos < numel_3d {
                let end = (pos + 1999).min(numel_3d);
                dequantize_fp8_e4m3_subrange_to_f32(
                    &raw_3d[pos..end],
                    pos as u64,
                    layout_3d,
                    SafetensorsDtype::BF16,
                    &scales_3d_bf16,
                    &mut stitched_3d[pos..end],
                )
                .expect("3D subrange dequantize");
                pos = end;
            }
            for i in 0..numel_3d {
                assert_eq!(
                    stitched_3d[i].to_bits(),
                    oracle_3d[i].to_bits(),
                    "3D 0-ULP mismatch for shape [{outer}, {rows}, {cols}] at elem={i}"
                );
            }
        }

        // 4. Fail-closed guards: 0x7F/0xFF NaN weight bytes, NaN/Inf scale, OOB subrange
        for nan_byte in [0x7Fu8, 0xFFu8] {
            let bad_raw = [0x38u8, nan_byte, 0x40u8];
            let mut dst = [0.0f32; 3];
            assert!(matches!(
                dequantize_fp8_e4m3_subrange_with_f32_scales(
                    &bad_raw,
                    10,
                    Fp8ScaleLayout::PerTensorScalar,
                    &[1.0f32],
                    &mut dst,
                ),
                Err(SafetensorsError::NonFiniteFp8Value {
                    elem_index: 11,
                    raw_byte,
                }) if raw_byte == nan_byte
            ));
        }

        let mut dst1 = [0.0f32; 2];
        assert!(matches!(
            dequantize_fp8_e4m3_subrange_with_f32_scales(
                &[0x38, 0x38],
                0,
                Fp8ScaleLayout::PerTensorScalar,
                &[f32::NAN],
                &mut dst1,
            ),
            Err(SafetensorsError::NonFiniteScaleValue { scale_index: 0 })
        ));
        assert!(matches!(
            dequantize_fp8_e4m3_subrange_to_f32(
                &[0x38, 0x38],
                (numel_2d - 1) as u64,
                layout_2d,
                SafetensorsDtype::F32,
                &scales_2d_bytes,
                &mut dst1,
            ),
            Err(SafetensorsError::InvalidFp8ScaleLayout(_))
        ));
    }
}
