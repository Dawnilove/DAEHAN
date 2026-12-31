// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-safe `GGUF` v2/v3 wire contracts, fail-closed bounds constants, 11-architecture mapping,
//! [`GgufFileSummary`], and `$XDG_DATA_HOME/saebyeok/models/registry.json` [`ModelRegistryEntry`]
//! schema (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;
use std::collections::BTreeMap;

use crate::arch_spec::{
    NormKind, RopeKind, WeightQuantKind, IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES,
    Q4_SUPERBLOCK_WEIGHTS,
};
use crate::host_profile::{
    parse_contract_json, req_bool, req_str, req_u32, req_u64, ContractJsonValue, HostProfileError,
};
use crate::hot_format::{AttentionKind, ChatTemplateKind, FfnKind, ModelArchSpec, ResidualKind};

/// 4-byte wire magic at byte `0` of every valid `.gguf` file (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Minimum supported `GGUF` container format version (`2`).
pub const GGUF_VERSION_V2: u32 = 2;
/// Canonical `GGUF` container format version (`3`).
pub const GGUF_VERSION_V3: u32 = 3;
/// Fixed byte size of the `GGUF` v2/v3 header preamble (`magic[4] + version[4] + tensor_count[8] + kv_count[8] = 24 B`).
pub const GGUF_HEADER_PREAMBLE_BYTES: usize = 24;
/// Default `general.alignment` byte boundary for `GGUF` tensor data (`32 B`).
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// Hard fail-closed ceiling on `tensor_count` (`65,536`).
pub const GGUF_MAX_TENSOR_COUNT: u64 = 65_536;
/// Hard fail-closed ceiling on `metadata_kv_count` (`131,072`).
pub const GGUF_MAX_METADATA_KV_COUNT: u64 = 131_072;
/// Hard fail-closed ceiling on any `GGUF` length-prefixed UTF-8 string (`64 MiB`).
pub const GGUF_MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum tensor rank (`n_dims <= 4`) allowed by `GGUF` v2/v3.
pub const GGUF_MAX_TENSOR_DIMS: u32 = 4;

/// Standard `ggml_type` wire discriminants inside `GGUF` tensor descriptors.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Bf16 = 30,
}

impl GgmlType {
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::Iq2Xxs),
            17 => Some(Self::Iq2Xs),
            18 => Some(Self::Iq3Xxs),
            19 => Some(Self::Iq1S),
            20 => Some(Self::Iq4Nl),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            30 => Some(Self::Bf16),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// `(block_elements, block_bytes)` geometry for checked `u64` byte-size computation.
    #[must_use]
    pub const fn block_geometry(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::Bf16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (Q4_SUPERBLOCK_WEIGHTS as u64, Q4_K_SUPERBLOCK_BYTES as u64),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq4Nl => (32, 18),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (Q4_SUPERBLOCK_WEIGHTS as u64, IQ4_XS_SUPERBLOCK_BYTES as u64),
        }
    }

    #[must_use]
    pub const fn is_direct_mmap_q4_compatible(self) -> bool {
        matches!(self, Self::Iq4Xs | Self::Q4K | Self::F16 | Self::F32)
    }

    #[must_use]
    pub const fn to_native_weight_quant(self) -> Option<WeightQuantKind> {
        match self {
            Self::Iq4Xs => Some(WeightQuantKind::Iq4Xs),
            Self::Q4K => Some(WeightQuantKind::Q4K),
            Self::F16 => Some(WeightQuantKind::F16),
            Self::F32 => Some(WeightQuantKind::F32),
            _ => None,
        }
    }

    #[must_use]
    pub fn checked_tensor_bytes(self, dims: &[u64]) -> Option<u64> {
        if dims.is_empty() || dims.len() > (GGUF_MAX_TENSOR_DIMS as usize) {
            return None;
        }
        let (block_elems, block_bytes) = self.block_geometry();
        if dims[0] == 0 || dims[0] % block_elems != 0 {
            return None;
        }
        let mut total_blocks = dims[0] / block_elems;
        for &d in &dims[1..] {
            if d == 0 {
                return None;
            }
            total_blocks = total_blocks.checked_mul(d)?;
        }
        total_blocks.checked_mul(block_bytes)
    }
}

/// `GGUF` metadata KV value type tags (`0..=12`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufValueType {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::UInt8),
            1 => Some(Self::Int8),
            2 => Some(Self::UInt16),
            3 => Some(Self::Int16),
            4 => Some(Self::UInt32),
            5 => Some(Self::Int32),
            6 => Some(Self::Float32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::UInt64),
            11 => Some(Self::Int64),
            12 => Some(Self::Float64),
            _ => None,
        }
    }
}

/// Canonical `11` `general.architecture` families supported by `saebyeok-slab::gguf_import`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GgufArchFamily {
    Llama,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen4Moe,
    Gemma2,
    Gemma3,
    Mistral,
    DeepSeek2,
    Phi3,
}

impl GgufArchFamily {
    #[must_use]
    pub fn parse_arch_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "llama" => Some(Self::Llama),
            "qwen2" => Some(Self::Qwen2),
            "qwen2moe" => Some(Self::Qwen2Moe),
            "qwen3" => Some(Self::Qwen3),
            "qwen3moe" | "qwen3next" => Some(Self::Qwen3Moe),
            "qwen4moe" | "qwen4" => Some(Self::Qwen4Moe),
            "gemma2" => Some(Self::Gemma2),
            "gemma3" => Some(Self::Gemma3),
            "mistral" => Some(Self::Mistral),
            "deepseek2" => Some(Self::DeepSeek2),
            "phi3" => Some(Self::Phi3),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen4Moe => "qwen4moe",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Mistral => "mistral",
            Self::DeepSeek2 => "deepseek2",
            Self::Phi3 => "phi3",
        }
    }

    #[must_use]
    pub const fn is_moe(self) -> bool {
        matches!(
            self,
            Self::Qwen2Moe | Self::Qwen3Moe | Self::Qwen4Moe | Self::DeepSeek2
        )
    }

    #[must_use]
    pub const fn default_attention_kind(self) -> AttentionKind {
        match self {
            Self::DeepSeek2 => AttentionKind::Mla,
            Self::Qwen4Moe => AttentionKind::Qsa,
            Self::Llama
            | Self::Qwen2
            | Self::Qwen2Moe
            | Self::Qwen3
            | Self::Qwen3Moe
            | Self::Gemma2
            | Self::Gemma3
            | Self::Mistral
            | Self::Phi3 => AttentionKind::Gqa,
        }
    }

    #[must_use]
    pub const fn default_norm_kind(self) -> NormKind {
        match self {
            Self::Gemma2 | Self::Gemma3 | Self::Qwen4Moe => NormKind::GemmaZeroCenteredRmsNorm,
            _ => NormKind::RmsNorm,
        }
    }

    #[must_use]
    pub const fn default_rope_kind(self) -> RopeKind {
        match self {
            Self::Qwen3Moe | Self::Qwen4Moe => RopeKind::MultimodalMRope,
            Self::DeepSeek2 | Self::Phi3 => RopeKind::PartialRotary,
            _ => RopeKind::Standard1D,
        }
    }

    #[must_use]
    pub const fn default_chat_template(self) -> ChatTemplateKind {
        match self {
            Self::Llama => ChatTemplateKind::Llama3,
            Self::Qwen2 | Self::Qwen2Moe | Self::Qwen3 | Self::Qwen3Moe | Self::Qwen4Moe => {
                ChatTemplateKind::Qwen
            }
            Self::Gemma2 | Self::Gemma3 => ChatTemplateKind::Gemma,
            Self::Mistral | Self::DeepSeek2 | Self::Phi3 => ChatTemplateKind::ChatMl,
        }
    }
}

/// Validated metadata summary of a single tensor inside a `.gguf` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorSummary {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub byte_len: u64,
}

/// Validated zero-I/O summary of a parsed `.gguf` v2/v3 file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufFileSummary {
    pub gguf_version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size_bytes: u64,
    pub arch_family: GgufArchFamily,
    pub general_name: Option<String>,
    pub dominant_weight_type: GgmlType,
    pub direct_mmap_compatible: bool,
    pub embedded_tokenizer_vocab_size: u32,
    pub arch_spec: ModelArchSpec,
}

/// Fail-closed validation errors for `GGUF` wire headers and `models/registry.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufContractError {
    TruncatedPreamble { actual: usize },
    InvalidMagic,
    UnsupportedVersion(u32),
    TensorCountExceedsCeiling { count: u64, max: u64 },
    MetadataKvCountExceedsCeiling { count: u64, max: u64 },
    StringLengthExceedsCeiling { len: u64, max: u64 },
    InvalidAlignment(u64),
    DataOffsetOutOfBounds { data_offset: u64, file_size: u64 },
    InvalidArchSpec(String),
    RegistryValidation(String),
}

impl fmt::Display for GgufContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedPreamble { actual } => {
                write!(
                    f,
                    "truncated GGUF preamble ({actual} B < {GGUF_HEADER_PREAMBLE_BYTES} B)"
                )
            }
            Self::InvalidMagic => write!(f, "invalid GGUF magic bytes (expected b\"GGUF\")"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version {v} (expected 2 or 3)")
            }
            Self::TensorCountExceedsCeiling { count, max } => {
                write!(f, "GGUF tensor_count {count} exceeds ceiling {max}")
            }
            Self::MetadataKvCountExceedsCeiling { count, max } => {
                write!(f, "GGUF metadata_kv_count {count} exceeds ceiling {max}")
            }
            Self::StringLengthExceedsCeiling { len, max } => {
                write!(f, "GGUF string byte length {len} exceeds ceiling {max}")
            }
            Self::InvalidAlignment(a) => {
                write!(f, "GGUF alignment {a} must be a non-zero power of two")
            }
            Self::DataOffsetOutOfBounds {
                data_offset,
                file_size,
            } => write!(
                f,
                "GGUF data_offset {data_offset} exceeds file_size_bytes {file_size}"
            ),
            Self::InvalidArchSpec(msg) => write!(f, "GGUF ModelArchSpec invalid: {msg}"),
            Self::RegistryValidation(msg) => write!(f, "ModelRegistry validation error: {msg}"),
        }
    }
}

impl std::error::Error for GgufContractError {}

/// Parse and fail-closed bounds-check the 24-byte `GGUF` v2/v3 header preamble.
pub fn validate_gguf_header_preamble(preamble: &[u8]) -> Result<(u32, u64, u64), GgufContractError> {
    if preamble.len() < GGUF_HEADER_PREAMBLE_BYTES {
        return Err(GgufContractError::TruncatedPreamble {
            actual: preamble.len(),
        });
    }
    if preamble[0..4] != GGUF_MAGIC {
        return Err(GgufContractError::InvalidMagic);
    }
    let version = u32::from_le_bytes([preamble[4], preamble[5], preamble[6], preamble[7]]);
    if version != GGUF_VERSION_V2 && version != GGUF_VERSION_V3 {
        return Err(GgufContractError::UnsupportedVersion(version));
    }
    let tensor_count = u64::from_le_bytes([
        preamble[8],
        preamble[9],
        preamble[10],
        preamble[11],
        preamble[12],
        preamble[13],
        preamble[14],
        preamble[15],
    ]);
    if tensor_count > GGUF_MAX_TENSOR_COUNT {
        return Err(GgufContractError::TensorCountExceedsCeiling {
            count: tensor_count,
            max: GGUF_MAX_TENSOR_COUNT,
        });
    }
    let kv_count = u64::from_le_bytes([
        preamble[16],
        preamble[17],
        preamble[18],
        preamble[19],
        preamble[20],
        preamble[21],
        preamble[22],
        preamble[23],
    ]);
    if kv_count > GGUF_MAX_METADATA_KV_COUNT {
        return Err(GgufContractError::MetadataKvCountExceedsCeiling {
            count: kv_count,
            max: GGUF_MAX_METADATA_KV_COUNT,
        });
    }
    Ok((version, tensor_count, kv_count))
}

impl GgufFileSummary {
    pub fn validate(&self) -> Result<(), GgufContractError> {
        if self.gguf_version != GGUF_VERSION_V2 && self.gguf_version != GGUF_VERSION_V3 {
            return Err(GgufContractError::UnsupportedVersion(self.gguf_version));
        }
        if self.tensor_count > GGUF_MAX_TENSOR_COUNT {
            return Err(GgufContractError::TensorCountExceedsCeiling {
                count: self.tensor_count,
                max: GGUF_MAX_TENSOR_COUNT,
            });
        }
        if self.metadata_kv_count > GGUF_MAX_METADATA_KV_COUNT {
            return Err(GgufContractError::MetadataKvCountExceedsCeiling {
                count: self.metadata_kv_count,
                max: GGUF_MAX_METADATA_KV_COUNT,
            });
        }
        if self.alignment == 0 || !self.alignment.is_power_of_two() {
            return Err(GgufContractError::InvalidAlignment(self.alignment));
        }
        if self.data_offset > self.file_size_bytes || self.data_offset % self.alignment != 0 {
            return Err(GgufContractError::DataOffsetOutOfBounds {
                data_offset: self.data_offset,
                file_size: self.file_size_bytes,
            });
        }
        self.arch_spec
            .validate()
            .map_err(|e| GgufContractError::InvalidArchSpec(e.to_string()))?;
        Ok(())
    }
}

/// On-disk weight container format stored in `$XDG_DATA_HOME/saebyeok/models/registry.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelSourceFormat {
    DhHotV2,
    DhHotV3W4,
    GgufMmapQ4,
}

impl ModelSourceFormat {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DhHotV2 => "DhHotV2",
            Self::DhHotV3W4 => "DhHotV3W4",
            Self::GgufMmapQ4 => "GgufMmapQ4",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "DhHotV2" => Some(Self::DhHotV2),
            "DhHotV3W4" => Some(Self::DhHotV3W4),
            "GgufMmapQ4" => Some(Self::GgufMmapQ4),
            _ => None,
        }
    }
}

/// Single registered model entry inside `$XDG_DATA_HOME/saebyeok/models/registry.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRegistryEntry {
    pub model_id: String,
    pub family: String,
    pub source_format: ModelSourceFormat,
    pub path: String,
    pub arch_spec: ModelArchSpec,
    pub min_vram_mib: u64,
    pub min_ram_mib: u64,
    pub header_crc32c: u32,
}

impl ModelRegistryEntry {
    pub fn validate(&self) -> Result<(), GgufContractError> {
        if self.model_id.trim().is_empty() {
            return Err(GgufContractError::RegistryValidation(
                "model_id must be non-empty".to_owned(),
            ));
        }
        if self.family.trim().is_empty() {
            return Err(GgufContractError::RegistryValidation(
                "family must be non-empty".to_owned(),
            ));
        }
        if self.path.trim().is_empty() {
            return Err(GgufContractError::RegistryValidation(
                "path must be non-empty".to_owned(),
            ));
        }
        if self.min_ram_mib == 0 {
            return Err(GgufContractError::RegistryValidation(
                "min_ram_mib must be >= 1".to_owned(),
            ));
        }
        self.arch_spec
            .validate()
            .map_err(|e| GgufContractError::InvalidArchSpec(e.to_string()))?;
        Ok(())
    }
}

/// Deterministic `BTreeMap`-backed model registry manifest (`$XDG_DATA_HOME/saebyeok/models/registry.json`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelRegistryManifest {
    pub active_model_id: Option<String>,
    pub models: BTreeMap<String, ModelRegistryEntry>,
}

impl ModelRegistryManifest {
    pub fn validate(&self) -> Result<(), GgufContractError> {
        if let Some(active) = &self.active_model_id {
            if !self.models.contains_key(active) {
                return Err(GgufContractError::RegistryValidation(format!(
                    "active_model_id '{active}' does not exist in models map"
                )));
            }
        }
        for (key, entry) in &self.models {
            if key != &entry.model_id {
                return Err(GgufContractError::RegistryValidation(format!(
                    "registry key '{key}' mismatches entry.model_id '{}'",
                    entry.model_id
                )));
            }
            entry.validate()?;
        }
        Ok(())
    }

    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert(
            "active_model_id".to_owned(),
            match &self.active_model_id {
                Some(id) => ContractJsonValue::Str(id.clone()),
                None => ContractJsonValue::Null,
            },
        );
        let mut entries_map = BTreeMap::new();
        for (k, entry) in &self.models {
            entries_map.insert(k.clone(), encode_registry_entry(entry));
        }
        root.insert("models".to_owned(), ContractJsonValue::Object(entries_map));
        ContractJsonValue::Object(root).to_pretty_string()
    }

    pub fn from_json(raw: &str) -> Result<Self, GgufContractError> {
        let val = parse_contract_json(raw)
            .map_err(|e| GgufContractError::RegistryValidation(e.to_string()))?;
        let obj = val.as_object().ok_or_else(|| {
            GgufContractError::RegistryValidation("registry root must be object".to_owned())
        })?;
        let active_model_id = match obj.get("active_model_id") {
            None | Some(ContractJsonValue::Null) => None,
            Some(ContractJsonValue::Str(s)) => Some(s.clone()),
            _ => {
                return Err(GgufContractError::RegistryValidation(
                    "active_model_id must be string or null".to_owned(),
                ))
            }
        };
        let models_obj = obj
            .get("models")
            .and_then(ContractJsonValue::as_object)
            .ok_or_else(|| {
                GgufContractError::RegistryValidation("missing 'models' object".to_owned())
            })?;
        let mut models = BTreeMap::new();
        for (k, v) in models_obj {
            let entry = decode_registry_entry(v)
                .map_err(|e| GgufContractError::RegistryValidation(e.to_string()))?;
            models.insert(k.clone(), entry);
        }
        let manifest = Self {
            active_model_id,
            models,
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

fn encode_registry_entry(e: &ModelRegistryEntry) -> ContractJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "model_id".to_owned(),
        ContractJsonValue::Str(e.model_id.clone()),
    );
    m.insert(
        "family".to_owned(),
        ContractJsonValue::Str(e.family.clone()),
    );
    m.insert(
        "source_format".to_owned(),
        ContractJsonValue::Str(e.source_format.as_str().to_owned()),
    );
    m.insert("path".to_owned(), ContractJsonValue::Str(e.path.clone()));
    m.insert("arch_spec".to_owned(), encode_arch_spec(&e.arch_spec));
    m.insert(
        "min_vram_mib".to_owned(),
        ContractJsonValue::UInt(e.min_vram_mib),
    );
    m.insert(
        "min_ram_mib".to_owned(),
        ContractJsonValue::UInt(e.min_ram_mib),
    );
    m.insert(
        "header_crc32c".to_owned(),
        ContractJsonValue::UInt(u64::from(e.header_crc32c)),
    );
    ContractJsonValue::Object(m)
}

fn decode_registry_entry(val: &ContractJsonValue) -> Result<ModelRegistryEntry, HostProfileError> {
    let m = val
        .as_object()
        .ok_or(HostProfileError::InvalidField("ModelRegistryEntry"))?;
    let source_format = ModelSourceFormat::parse_str(req_str(m, "source_format")?)
        .ok_or(HostProfileError::InvalidField("source_format"))?;
    let arch_val = m
        .get("arch_spec")
        .ok_or(HostProfileError::InvalidField("arch_spec"))?;
    Ok(ModelRegistryEntry {
        model_id: req_str(m, "model_id")?.to_owned(),
        family: req_str(m, "family")?.to_owned(),
        source_format,
        path: req_str(m, "path")?.to_owned(),
        arch_spec: decode_arch_spec(arch_val)?,
        min_vram_mib: req_u64(m, "min_vram_mib")?,
        min_ram_mib: req_u64(m, "min_ram_mib")?,
        header_crc32c: req_u32(m, "header_crc32c")?,
    })
}

fn encode_arch_spec(s: &ModelArchSpec) -> ContractJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "arch_name".to_owned(),
        ContractJsonValue::Str(s.arch_name.clone()),
    );
    m.insert(
        "num_layers".to_owned(),
        ContractJsonValue::UInt(u64::from(s.num_layers)),
    );
    m.insert(
        "hidden_dim".to_owned(),
        ContractJsonValue::UInt(u64::from(s.hidden_dim)),
    );
    m.insert(
        "intermediate_dim".to_owned(),
        ContractJsonValue::UInt(u64::from(s.intermediate_dim)),
    );
    m.insert(
        "vocab_size".to_owned(),
        ContractJsonValue::UInt(u64::from(s.vocab_size)),
    );
    let attn = s
        .layer_attention
        .iter()
        .map(|a| {
            ContractJsonValue::Str(
                match a {
                    AttentionKind::Gqa => "Gqa",
                    AttentionKind::GatedDeltaNet => "GatedDeltaNet",
                    AttentionKind::Qsa => "Qsa",
                    AttentionKind::Mla => "Mla",
                }
                .to_owned(),
            )
        })
        .collect();
    m.insert("layer_attention".to_owned(), ContractJsonValue::Array(attn));
    m.insert(
        "residual_kind".to_owned(),
        ContractJsonValue::Str(
            match s.residual_kind {
                ResidualKind::Standard => "Standard",
                ResidualKind::HyperConnection4 => "HyperConnection4",
            }
            .to_owned(),
        ),
    );
    m.insert(
        "hc_count".to_owned(),
        ContractJsonValue::UInt(u64::from(s.hc_count)),
    );
    m.insert(
        "hc_lowrank".to_owned(),
        ContractJsonValue::UInt(u64::from(s.hc_lowrank)),
    );
    m.insert(
        "ffn_kind".to_owned(),
        ContractJsonValue::Str(
            match s.ffn_kind {
                FfnKind::DenseSwiGlu => "DenseSwiGlu",
                FfnKind::DenseGeGlu => "DenseGeGlu",
                FfnKind::SparseMoe => "SparseMoe",
            }
            .to_owned(),
        ),
    );
    m.insert(
        "experts_per_layer".to_owned(),
        ContractJsonValue::UInt(u64::from(s.experts_per_layer)),
    );
    m.insert(
        "active_top_k".to_owned(),
        ContractJsonValue::UInt(u64::from(s.active_top_k)),
    );
    m.insert("has_ple".to_owned(), ContractJsonValue::Bool(s.has_ple));
    let ple = s
        .ple_layer_indices
        .iter()
        .map(|&l| ContractJsonValue::UInt(u64::from(l)))
        .collect();
    m.insert(
        "ple_layer_indices".to_owned(),
        ContractJsonValue::Array(ple),
    );
    m.insert(
        "qsa_indexer_budget".to_owned(),
        ContractJsonValue::UInt(u64::from(s.qsa_indexer_budget)),
    );
    m.insert(
        "qsa_compress_ratio".to_owned(),
        ContractJsonValue::UInt(u64::from(s.qsa_compress_ratio)),
    );
    m.insert(
        "mtp_num_layers".to_owned(),
        ContractJsonValue::UInt(u64::from(s.mtp_num_layers)),
    );
    m.insert(
        "chat_template".to_owned(),
        ContractJsonValue::Str(
            match s.chat_template {
                ChatTemplateKind::Qwen => "Qwen",
                ChatTemplateKind::Llama3 => "Llama3",
                ChatTemplateKind::Gemma => "Gemma",
                ChatTemplateKind::ChatMl => "ChatMl",
                ChatTemplateKind::Raw => "Raw",
            }
            .to_owned(),
        ),
    );
    m.insert(
        "gemma_rms_norm_offset".to_owned(),
        ContractJsonValue::Bool(s.gemma_rms_norm_offset),
    );
    m.insert(
        "deltanet_output_gate_sigmoid".to_owned(),
        ContractJsonValue::Bool(s.deltanet_output_gate_sigmoid),
    );
    ContractJsonValue::Object(m)
}

fn decode_arch_spec(val: &ContractJsonValue) -> Result<ModelArchSpec, HostProfileError> {
    let m = val
        .as_object()
        .ok_or(HostProfileError::InvalidField("ModelArchSpec"))?;
    let num_layers = u16::try_from(req_u32(m, "num_layers")?)
        .map_err(|_| HostProfileError::InvalidField("num_layers"))?;
    let attn_arr = m
        .get("layer_attention")
        .and_then(ContractJsonValue::as_array)
        .ok_or(HostProfileError::InvalidField("layer_attention"))?;
    let mut layer_attention = Vec::with_capacity(attn_arr.len());
    for item in attn_arr {
        let kind = match item.as_str() {
            Some("Gqa") => AttentionKind::Gqa,
            Some("GatedDeltaNet") => AttentionKind::GatedDeltaNet,
            Some("Qsa") => AttentionKind::Qsa,
            Some("Mla") => AttentionKind::Mla,
            _ => return Err(HostProfileError::InvalidField("layer_attention")),
        };
        layer_attention.push(kind);
    }
    let residual_kind = match req_str(m, "residual_kind")? {
        "Standard" => ResidualKind::Standard,
        "HyperConnection4" => ResidualKind::HyperConnection4,
        _ => return Err(HostProfileError::InvalidField("residual_kind")),
    };
    let ffn_kind = match req_str(m, "ffn_kind")? {
        "DenseSwiGlu" => FfnKind::DenseSwiGlu,
        "DenseGeGlu" => FfnKind::DenseGeGlu,
        "SparseMoe" => FfnKind::SparseMoe,
        _ => return Err(HostProfileError::InvalidField("ffn_kind")),
    };
    let chat_template = match req_str(m, "chat_template")? {
        "Qwen" => ChatTemplateKind::Qwen,
        "Llama3" => ChatTemplateKind::Llama3,
        "Gemma" => ChatTemplateKind::Gemma,
        "ChatMl" => ChatTemplateKind::ChatMl,
        "Raw" => ChatTemplateKind::Raw,
        _ => return Err(HostProfileError::InvalidField("chat_template")),
    };
    let ple_arr = m
        .get("ple_layer_indices")
        .and_then(ContractJsonValue::as_array)
        .ok_or(HostProfileError::InvalidField("ple_layer_indices"))?;
    let mut ple_layer_indices = Vec::with_capacity(ple_arr.len());
    for item in ple_arr {
        let idx = item
            .as_u64()
            .and_then(|v| u16::try_from(v).ok())
            .ok_or(HostProfileError::InvalidField("ple_layer_indices"))?;
        ple_layer_indices.push(idx);
    }

    Ok(ModelArchSpec {
        arch_name: req_str(m, "arch_name")?.to_owned(),
        num_layers,
        hidden_dim: req_u32(m, "hidden_dim")?,
        intermediate_dim: req_u32(m, "intermediate_dim")?,
        vocab_size: req_u32(m, "vocab_size")?,
        layer_attention,
        residual_kind,
        hc_count: u16::try_from(req_u32(m, "hc_count")?)
            .map_err(|_| HostProfileError::InvalidField("hc_count"))?,
        hc_lowrank: u16::try_from(req_u32(m, "hc_lowrank")?)
            .map_err(|_| HostProfileError::InvalidField("hc_lowrank"))?,
        ffn_kind,
        experts_per_layer: u16::try_from(req_u32(m, "experts_per_layer")?)
            .map_err(|_| HostProfileError::InvalidField("experts_per_layer"))?,
        active_top_k: u16::try_from(req_u32(m, "active_top_k")?)
            .map_err(|_| HostProfileError::InvalidField("active_top_k"))?,
        has_ple: req_bool(m, "has_ple")?,
        ple_layer_indices,
        qsa_indexer_budget: req_u32(m, "qsa_indexer_budget")?,
        qsa_compress_ratio: u16::try_from(req_u32(m, "qsa_compress_ratio")?)
            .map_err(|_| HostProfileError::InvalidField("qsa_compress_ratio"))?,
        mtp_num_layers: u16::try_from(req_u32(m, "mtp_num_layers")?)
            .map_err(|_| HostProfileError::InvalidField("mtp_num_layers"))?,
        chat_template,
        gemma_rms_norm_offset: req_bool(m, "gemma_rms_norm_offset")?,
        deltanet_output_gate_sigmoid: req_bool(m, "deltanet_output_gate_sigmoid")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_preamble_bounds_and_11_arch_families() {
        let mut preamble = [0u8; 24];
        preamble[0..4].copy_from_slice(b"GGUF");
        preamble[4..8].copy_from_slice(&3u32.to_le_bytes());
        preamble[8..16].copy_from_slice(&512u64.to_le_bytes());
        preamble[16..24].copy_from_slice(&64u64.to_le_bytes());
        let (v, tc, kc) = validate_gguf_header_preamble(&preamble).expect("valid v3 preamble");
        assert_eq!((v, tc, kc), (3, 512, 64));

        let mut overflow_tc = preamble;
        overflow_tc[8..16].copy_from_slice(&(GGUF_MAX_TENSOR_COUNT + 1).to_le_bytes());
        assert!(matches!(
            validate_gguf_header_preamble(&overflow_tc),
            Err(GgufContractError::TensorCountExceedsCeiling { .. })
        ));

        let all_11 = [
            "llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "qwen4moe", "gemma2", "gemma3",
            "mistral", "deepseek2", "phi3",
        ];
        for name in all_11 {
            let fam = GgufArchFamily::parse_arch_str(name).expect(name);
            assert_eq!(fam.as_str(), name);
        }
        assert_eq!(
            GgufArchFamily::DeepSeek2.default_attention_kind(),
            AttentionKind::Mla
        );
        assert_eq!(
            GgmlType::Iq4Xs.checked_tensor_bytes(&[2048, 512]),
            Some((2048 / 256) * 136 * 512)
        );
    }

    #[test]
    fn test_model_registry_manifest_deterministic_json_roundtrip() {
        let mut models = BTreeMap::new();
        models.insert(
            "qwen4-35b-a3b-w4".to_owned(),
            ModelRegistryEntry {
                model_id: "qwen4-35b-a3b-w4".to_owned(),
                family: "qwen4moe".to_owned(),
                source_format: ModelSourceFormat::DhHotV3W4,
                path: "/var/lib/saebyeok/models/qwen4-35b-a3b-w4".to_owned(),
                arch_spec: ModelArchSpec::qwen4_35b_a3b(),
                min_vram_mib: 4096,
                min_ram_mib: 16_384,
                header_crc32c: 0xABCD_1234,
            },
        );
        models.insert(
            "deepseek-v2-lite-gguf".to_owned(),
            ModelRegistryEntry {
                model_id: "deepseek-v2-lite-gguf".to_owned(),
                family: "deepseek2".to_owned(),
                source_format: ModelSourceFormat::GgufMmapQ4,
                path: "/var/lib/saebyeok/models/deepseek-v2-lite.iq4_xs.gguf".to_owned(),
                arch_spec: ModelArchSpec::deepseek2_mla_moe(
                    "DeepSeek-V2-Lite",
                    27,
                    2048,
                    1408,
                    102_400,
                    64,
                    6,
                ),
                min_vram_mib: 2048,
                min_ram_mib: 8192,
                header_crc32c: 0x00C0_FFEE,
            },
        );

        let manifest = ModelRegistryManifest {
            active_model_id: Some("qwen4-35b-a3b-w4".to_owned()),
            models,
        };
        let json = manifest.to_json_pretty();
        let decoded = ModelRegistryManifest::from_json(&json).expect("roundtrip registry");
        assert_eq!(decoded, manifest);
    }
}
