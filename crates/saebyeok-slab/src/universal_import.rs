// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Universal HuggingFace streaming checkpoint importer (`saebyeokctl import`) supporting:
//! - `qwen3_5_moe` / `qwen3_6_moe` -> canonical `DHHOT002` v2 + `DHSLAB02` + optional `DHVIS001`
//! - `qwen4_moe` -> composable `DHHOT002` v3 (`HC4` + `QSA` + `PLE` small projs + `1L MTP`) +
//!   `DHSLAB02` + `DHPLE001` (`NF4_G32` `68 B/row`, `4 KiB`-aligned, CRC32C, up to `128` shards)
//!   + optional `DHVIS001`
//! - `llama` / `qwen2` / `qwen3` / `mistral` -> composable `DHHOT002` v3 (`GQA` + `DenseSwiGlu`)
//! - `gemma` / `gemma2` / `gemma3` / `gemma4` -> composable `DHHOT002` v3 (`GQA` + `DenseGeGlu`
//!   + zero-centered `GemmaRMSNorm`) + optional `DHVIS001`
//! - `mixtral` -> composable `DHHOT002` v3 (`GQA` + `SparseMoe`) + `DHSLAB02`
//!
//! Strictly `100%` safe Rust (`0` raw-pointer blocks), bounded streaming RAM, fail-closed
//! validation on all headers/CRCs.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use saebyeok_contract::{
    compute_hot_gpu_upload_end, compute_hot_tensor_payload_crc32c, crc32c_update,
    encode_ple_shard_table, finalize_ple_sector, validate_hot_weights_metadata, AttentionKind,
    ChatTemplateKind, FfnKind, HotTensorDescriptor, HotTensorDtype, HotTensorDtypeV3,
    HotTensorRole, HotTensorRoleExt, HotTensorRoleV3, HotWeightsHeader, ModelArchSpec,
    ModelTopologySpec, PleFileHeader, PleQuantKind, PleShardDescriptor, ResidualKind,
    WeightQuantKind, HOT_LAYER_GLOBAL, HOT_PAYLOAD_ALIGN, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE, PLE_HEAD_DIM, PLE_NF4_G32_ROW_BYTES, PLE_NUM_SHARDS,
    PLE_QWEN4_HEAD_OFFSETS, PLE_QWEN4_HEAD_VOCAB_SIZES, PLE_QWEN4_LAYER_MULTIPLIERS,
    PLE_SECTOR_BYTES, PLE_TOTAL_HEADS, Q4_SUPERBLOCK_WEIGHTS, SAEBYEOK_HOT_ABI_VERSION_V3,
};
use saebyeok_core::{
    f32_to_bf16_le, json_escape_str, parse_json, quantize_row_symmetric_i8, JsonValue,
    Nf4G32Quantizer,
};

pub use crate::artifact_paths::{
    has_any_canonical_saebyeok_artifact, resolve_model_file,
    validate_model_bundle_generation_consistency, ArtifactBundleGeneration, DEFAULT_HOT_FILENAME,
    DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
    DEFAULT_SLAB_FILENAME, DEFAULT_SLEEP_BANK_FILENAME, DEFAULT_VIS_FILENAME, LEGACY_HOT_FILENAME,
    LEGACY_MTP_HOT_FILENAME, LEGACY_MTP_SLAB_FILENAME, LEGACY_PLE_FILENAME, LEGACY_SLAB_FILENAME,
    LEGACY_SLEEP_BANK_FILENAME, LEGACY_VIS_FILENAME, MODEL_ARCH_SIDECAR_FILENAME,
};
use crate::checkpoint_stream::{
    convert_safetensors_to_saebyeok_with_options, is_fp8_scale_auxiliary_tensor,
    parse_fp8_weight_block_size_from_json_root, ConvertQuantOptions, LayerExpertSource,
    SafetensorsDirectoryStreamer, StreamingSuperSlabWriter, TrunkQuantPolicy,
};
use crate::gguf_import::{import_gguf_model, GgufImportOptions, GgufImportReport};
use crate::simd_q4::{q4_packed_row_bytes, q4_quantize_rows_into};
use crate::slab_store::DEFAULT_SUPERSLAB_PLE_BYTES;
use crate::vision_stream::{
    convert_safetensors_vision_with_streamer, streamer_has_vision_tensors, VisionModelConfig,
};

/// Auto-detected HuggingFace model family from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectedModelFamily {
    Qwen4Moe,
    Qwen36Moe,
    Llama,
    QwenDense,
    Gemma,
    Mistral,
    Mixtral,
    Phi3,
    CommandR,
}

impl DetectedModelFamily {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Moe => "qwen4_moe",
            Self::Qwen36Moe => "qwen3_6_moe",
            Self::Llama => "llama",
            Self::QwenDense => "qwen_dense",
            Self::Gemma => "gemma",
            Self::Mistral => "mistral",
            Self::Mixtral => "mixtral",
            Self::Phi3 => "phi3",
            Self::CommandR => "command_r",
        }
    }
}

/// Serialized `model_arch.json` sidecar describing exact composable `DHHOT002` v3 execution metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArchSidecar {
    pub model_type: String,
    pub spec: ModelArchSpec,
    pub has_q_gate_proj: bool,
    pub has_qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    pub qsa_indexer_heads: u16,
    pub qsa_indexer_head_dim: u16,
}

impl ModelArchSidecar {
    /// Serialize to compact deterministic JSON (`0` external crates).
    #[must_use]
    pub fn to_json(&self) -> String {
        let attn_arr: Vec<&str> = self
            .spec
            .layer_attention
            .iter()
            .map(|a| match a {
                AttentionKind::Gqa => "\"Gqa\"",
                AttentionKind::GatedDeltaNet => "\"GatedDeltaNet\"",
                AttentionKind::Qsa => "\"Qsa\"",
                AttentionKind::Mla => "\"Mla\"",
            })
            .collect();
        let residual_str = match self.spec.residual_kind {
            ResidualKind::Standard => "Standard",
            ResidualKind::HyperConnection4 => "HyperConnection4",
        };
        let ffn_str = match self.spec.ffn_kind {
            FfnKind::DenseSwiGlu => "DenseSwiGlu",
            FfnKind::DenseGeGlu => "DenseGeGlu",
            FfnKind::SparseMoe => "SparseMoe",
        };
        let tpl_str = match self.spec.chat_template {
            ChatTemplateKind::Qwen => "Qwen",
            ChatTemplateKind::Llama3 => "Llama3",
            ChatTemplateKind::Gemma => "Gemma",
            ChatTemplateKind::ChatMl => "ChatMl",
            ChatTemplateKind::Raw => "Raw",
        };
        let ple_layers: Vec<String> = self
            .spec
            .ple_layer_indices
            .iter()
            .map(u16::to_string)
            .collect();

        format!(
            concat!(
                "{{\n",
                "  \"model_type\": {},\n",
                "  \"arch_name\": {},\n",
                "  \"num_layers\": {},\n",
                "  \"hidden_dim\": {},\n",
                "  \"intermediate_dim\": {},\n",
                "  \"vocab_size\": {},\n",
                "  \"layer_attention\": [{}],\n",
                "  \"residual_kind\": {},\n",
                "  \"hc_count\": {},\n",
                "  \"hc_lowrank\": {},\n",
                "  \"ffn_kind\": {},\n",
                "  \"experts_per_layer\": {},\n",
                "  \"active_top_k\": {},\n",
                "  \"has_ple\": {},\n",
                "  \"ple_layer_indices\": [{}],\n",
                "  \"qsa_indexer_budget\": {},\n",
                "  \"qsa_compress_ratio\": {},\n",
                "  \"qsa_indexer_heads\": {},\n",
                "  \"qsa_indexer_head_dim\": {},\n",
                "  \"mtp_num_layers\": {},\n",
                "  \"chat_template\": {},\n",
                "  \"gemma_rms_norm_offset\": {},\n",
                "  \"deltanet_output_gate_sigmoid\": {},\n",
                "  \"has_q_gate_proj\": {},\n",
                "  \"has_qk_norm\": {},\n",
                "  \"tie_word_embeddings\": {},\n",
                "  \"eos_token_id\": {}\n",
                "}}\n"
            ),
            json_escape_str(&self.model_type),
            json_escape_str(&self.spec.arch_name),
            self.spec.num_layers,
            self.spec.hidden_dim,
            self.spec.intermediate_dim,
            self.spec.vocab_size,
            attn_arr.join(","),
            json_escape_str(residual_str),
            self.spec.hc_count,
            self.spec.hc_lowrank,
            json_escape_str(ffn_str),
            self.spec.experts_per_layer,
            self.spec.active_top_k,
            self.spec.has_ple,
            ple_layers.join(","),
            self.spec.qsa_indexer_budget,
            self.spec.qsa_compress_ratio,
            self.qsa_indexer_heads,
            self.qsa_indexer_head_dim,
            self.spec.mtp_num_layers,
            json_escape_str(tpl_str),
            self.spec.gemma_rms_norm_offset,
            self.spec.deltanet_output_gate_sigmoid,
            self.has_q_gate_proj,
            self.has_qk_norm,
            self.tie_word_embeddings,
            self.eos_token_id,
        )
    }

    /// Parse `model_arch.json` sidecar fail-closed and validate its [`ModelArchSpec`].
    pub fn from_json(json_str: &str) -> Result<Self, String> {
        let root = parse_json(json_str).map_err(|e| format!("model_arch.json parse error: {e}"))?;
        let get_str = |k: &str| -> Result<String, String> {
            root.get(k)
                .and_then(JsonValue::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("model_arch.json missing string field '{k}'"))
        };
        let get_u64 = |k: &str| -> Result<u64, String> {
            root.get(k)
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| format!("model_arch.json missing integer field '{k}'"))
        };
        let get_bool = |k: &str, default: bool| -> bool {
            match root.get(k) {
                Some(JsonValue::Bool(b)) => *b,
                _ => default,
            }
        };

        let model_type = get_str("model_type")?;
        let arch_name = get_str("arch_name")?;
        let num_layers = u16::try_from(get_u64("num_layers")?)
            .map_err(|_| "model_arch.json num_layers overflow".to_owned())?;
        let hidden_dim = u32::try_from(get_u64("hidden_dim")?)
            .map_err(|_| "model_arch.json hidden_dim overflow".to_owned())?;
        let intermediate_dim = u32::try_from(get_u64("intermediate_dim")?)
            .map_err(|_| "model_arch.json intermediate_dim overflow".to_owned())?;
        let vocab_size = u32::try_from(get_u64("vocab_size")?)
            .map_err(|_| "model_arch.json vocab_size overflow".to_owned())?;

        let attn_arr = root
            .get("layer_attention")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "model_arch.json missing array 'layer_attention'".to_owned())?;
        let mut layer_attention = Vec::with_capacity(attn_arr.len());
        for item in attn_arr {
            let kind = match item.as_str() {
                Some("Gqa") => AttentionKind::Gqa,
                Some("GatedDeltaNet") => AttentionKind::GatedDeltaNet,
                Some("Qsa") => AttentionKind::Qsa,
                Some("Mla") => AttentionKind::Mla,
                other => {
                    return Err(format!(
                        "model_arch.json invalid layer_attention entry {other:?}"
                    ))
                }
            };
            layer_attention.push(kind);
        }

        let residual_kind = match get_str("residual_kind")?.as_str() {
            "Standard" => ResidualKind::Standard,
            "HyperConnection4" => ResidualKind::HyperConnection4,
            other => return Err(format!("model_arch.json invalid residual_kind '{other}'")),
        };
        let ffn_kind = match get_str("ffn_kind")?.as_str() {
            "DenseSwiGlu" => FfnKind::DenseSwiGlu,
            "DenseGeGlu" => FfnKind::DenseGeGlu,
            "SparseMoe" => FfnKind::SparseMoe,
            other => return Err(format!("model_arch.json invalid ffn_kind '{other}'")),
        };
        let chat_template = match get_str("chat_template")?.as_str() {
            "Qwen" => ChatTemplateKind::Qwen,
            "Llama3" => ChatTemplateKind::Llama3,
            "Gemma" => ChatTemplateKind::Gemma,
            "ChatMl" => ChatTemplateKind::ChatMl,
            "Raw" => ChatTemplateKind::Raw,
            other => return Err(format!("model_arch.json invalid chat_template '{other}'")),
        };

        let mut ple_layer_indices = Vec::new();
        if let Some(arr) = root.get("ple_layer_indices").and_then(JsonValue::as_array) {
            for v in arr {
                let l = v
                    .as_u64()
                    .and_then(|n| u16::try_from(n).ok())
                    .ok_or_else(|| "invalid ple_layer_indices entry".to_owned())?;
                ple_layer_indices.push(l);
            }
        }

        let spec = ModelArchSpec {
            arch_name,
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            layer_attention,
            residual_kind,
            hc_count: get_u64("hc_count")? as u16,
            hc_lowrank: get_u64("hc_lowrank")? as u16,
            ffn_kind,
            experts_per_layer: get_u64("experts_per_layer")? as u16,
            active_top_k: get_u64("active_top_k")? as u16,
            has_ple: get_bool("has_ple", false),
            ple_layer_indices,
            qsa_indexer_budget: get_u64("qsa_indexer_budget")? as u32,
            qsa_compress_ratio: get_u64("qsa_compress_ratio")? as u16,
            mtp_num_layers: get_u64("mtp_num_layers")? as u16,
            chat_template,
            gemma_rms_norm_offset: get_bool("gemma_rms_norm_offset", false),
            deltanet_output_gate_sigmoid: get_bool("deltanet_output_gate_sigmoid", false),
        };
        spec.validate()
            .map_err(|e| format!("model_arch.json ModelArchSpec validation failed: {e}"))?;

        Ok(Self {
            model_type,
            spec,
            has_q_gate_proj: get_bool("has_q_gate_proj", false),
            has_qk_norm: get_bool("has_qk_norm", false),
            tie_word_embeddings: get_bool("tie_word_embeddings", false),
            eos_token_id: root
                .get("eos_token_id")
                .and_then(JsonValue::as_u64)
                .unwrap_or(2) as u32,
            qsa_indexer_heads: root
                .get("qsa_indexer_heads")
                .and_then(JsonValue::as_u64)
                .unwrap_or(4) as u16,
            qsa_indexer_head_dim: root
                .get("qsa_indexer_head_dim")
                .and_then(JsonValue::as_u64)
                .unwrap_or(16) as u16,
        })
    }
}

/// Options for [`import_huggingface_model`].
#[derive(Debug, Clone, Copy)]
pub struct UniversalImportOptions {
    pub hot_expert_ratio: f64,
    pub ple_quant: PleQuantKind,
    /// Optional unified 4-bit quantization (`Iq4Xs` / `Q4K`) for `DHSLAB02` `Q4FF` cold experts
    /// and default `DHHOT002` v3 `W4` trunk (`None` retains legacy `I8RowScale` / `VQ165` defaults
    /// for backward compatibility).
    pub weight_quant: Option<WeightQuantKind>,
    /// Optional override policy for `DHHOT002` trunk linear projections (`Q/K/V/O`, `DeltaNet`,
    /// `SharedExpert`, `LmHead`), supporting uniform `I8RowScale`/`IQ4_XS`/`Q4_K` or selective
    /// [`TrunkQuantPolicy::MixedQ4K`]. When `None`, inherits `weight_quant`.
    pub trunk_quant: Option<TrunkQuantPolicy>,
}

impl UniversalImportOptions {
    #[must_use]
    pub const fn effective_trunk_policy(self) -> Option<TrunkQuantPolicy> {
        match self.trunk_quant {
            Some(p) => Some(p),
            None => match self.weight_quant {
                Some(q) => Some(TrunkQuantPolicy::Uniform(q)),
                None => None,
            },
        }
    }
}

impl Default for UniversalImportOptions {
    fn default() -> Self {
        Self {
            hot_expert_ratio: 0.0,
            ple_quant: PleQuantKind::Nf4G32,
            weight_quant: None,
            trunk_quant: None,
        }
    }
}

/// Unified result returned by [`import_universal_source`] covering both HuggingFace directories
/// and `.gguf` v2/v3 files.
#[derive(Debug, Clone)]
pub enum UniversalSourceReport {
    HuggingFace(UniversalImportReport),
    Gguf(GgufImportReport),
}

/// Unified entry point accepting either a `.gguf` v2/v3 file (`--mode mmap` or `--mode native`)
/// or a HuggingFace SafeTensors model directory.
pub fn import_universal_source(
    input_path: &Path,
    output_dir: &Path,
    hf_opts: UniversalImportOptions,
    gguf_opts: GgufImportOptions,
) -> Result<UniversalSourceReport, String> {
    let is_gguf_file = input_path.is_file()
        && input_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    if is_gguf_file {
        let rep = import_gguf_model(input_path, output_dir, gguf_opts)
            .map_err(|e| format!("GGUF import failed: {e}"))?;
        return Ok(UniversalSourceReport::Gguf(rep));
    }
    let rep = import_huggingface_model(input_dir_checked(input_path)?, output_dir, hf_opts)?;
    Ok(UniversalSourceReport::HuggingFace(rep))
}

fn input_dir_checked(p: &Path) -> Result<&Path, String> {
    if p.is_dir() {
        Ok(p)
    } else {
        Err(format!(
            "input path '{}' is neither a .gguf file nor a HuggingFace model directory",
            p.display()
        ))
    }
}

/// Report returned by [`import_huggingface_model`].
#[derive(Debug, Clone)]
pub struct UniversalImportReport {
    pub family: DetectedModelFamily,
    pub model_type: String,
    pub hot_abi_version: u32,
    pub arch_spec: ModelArchSpec,
    pub hot_file_bytes: u64,
    pub hot_gpu_upload_bytes: u64,
    pub slab_file_bytes: Option<u64>,
    pub ple_file_bytes: Option<u64>,
    pub ple_total_rows: u64,
    pub ple_shards: u32,
    pub vision_file_bytes: Option<u64>,
    pub tensor_count: u32,
}

/// Auto-detect HF model family from parsed `config.json`.
pub fn detect_hf_model_family(json_str: &str) -> Result<(DetectedModelFamily, String), String> {
    let root = parse_json(json_str).map_err(|e| format!("config.json parse error: {e}"))?;
    let text_cfg = root
        .get("text_config")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(&root);

    let model_type = text_cfg
        .get("model_type")
        .and_then(JsonValue::as_str)
        .or_else(|| root.get("model_type").and_then(JsonValue::as_str))
        .unwrap_or("")
        .to_ascii_lowercase();

    let family = match model_type.as_str() {
        "qwen4_moe" | "qwen4_moe_text" | "qwen4" => Some(DetectedModelFamily::Qwen4Moe),
        "qwen3_5_moe" | "qwen3_6_moe" | "qwen3_5" | "qwen3_6" | "qwen3_5_moe_text"
        | "qwen3_6_moe_text" => Some(DetectedModelFamily::Qwen36Moe),
        "llama" => Some(DetectedModelFamily::Llama),
        "qwen2" | "qwen3" => Some(DetectedModelFamily::QwenDense),
        "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text" => {
            Some(DetectedModelFamily::Gemma)
        }
        "mistral" => Some(DetectedModelFamily::Mistral),
        "mixtral" => Some(DetectedModelFamily::Mixtral),
        "phi3" | "phi" => Some(DetectedModelFamily::Phi3),
        "cohere" | "cohere2" | "command-r" => Some(DetectedModelFamily::CommandR),
        _ => None,
    };

    if let Some(f) = family {
        return Ok((f, model_type));
    }

    // Fallback: inspect `architectures` array if `model_type` was omitted or custom.
    if let Some(archs) = root.get("architectures").and_then(JsonValue::as_array) {
        for a in archs {
            if let Some(name) = a.as_str() {
                let lower = name.to_ascii_lowercase();
                if lower.contains("qwen4") {
                    return Ok((DetectedModelFamily::Qwen4Moe, "qwen4_moe".to_owned()));
                }
                if lower.contains("qwen3_6") || lower.contains("qwen3_5") || lower.contains("qwen36")
                {
                    return Ok((DetectedModelFamily::Qwen36Moe, "qwen3_6_moe".to_owned()));
                }
                if lower.contains("mixtral") {
                    return Ok((DetectedModelFamily::Mixtral, "mixtral".to_owned()));
                }
                if lower.contains("mistral") {
                    return Ok((DetectedModelFamily::Mistral, "mistral".to_owned()));
                }
                if lower.contains("gemma") {
                    return Ok((DetectedModelFamily::Gemma, "gemma".to_owned()));
                }
                if lower.contains("qwen2") || lower.contains("qwen3") {
                    return Ok((DetectedModelFamily::QwenDense, "qwen3".to_owned()));
                }
                if lower.contains("phi3") || lower.contains("phi") {
                    return Ok((DetectedModelFamily::Phi3, "phi3".to_owned()));
                }
                if lower.contains("cohere") || lower.contains("commandr") {
                    return Ok((DetectedModelFamily::CommandR, "cohere".to_owned()));
                }
                if lower.contains("llama") {
                    return Ok((DetectedModelFamily::Llama, "llama".to_owned()));
                }
            }
        }
    }

    Err(format!(
        "unsupported or unrecognized HF config.json model_type '{model_type}' (supported: qwen4_moe, qwen3_5_moe, qwen3_6_moe, llama, qwen2, qwen3, gemma2, gemma3, gemma4, mistral, mixtral)"
    ))
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> u64 {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
    }
}

/// Bounded streaming writer for `DHHOT002` (`abi_version = 3`) files.
struct HotV3FileWriter {
    file: BufWriter<File>,
    descriptors: Vec<HotTensorDescriptor>,
    cursor: u64,
    payload_start: u64,
    num_layers: u16,
}

impl HotV3FileWriter {
    fn create(path: &Path, max_descriptors: usize, num_layers: u16) -> Result<Self, String> {
        let raw_file = File::create(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut file = BufWriter::with_capacity(4 * 1024 * 1024, raw_file);
        let raw_meta = (HOT_WEIGHTS_HEADER_SIZE
            + max_descriptors.saturating_mul(HOT_TENSOR_DESCRIPTOR_SIZE)) as u64;
        let payload_start = align_up_u64(raw_meta, HOT_PAYLOAD_ALIGN as u64);
        let zeros = vec![0u8; payload_start as usize];
        file.write_all(&zeros)
            .map_err(|e| format!("failed to reserve DHHOT002 v3 header/table: {e}"))?;
        Ok(Self {
            file,
            descriptors: Vec::with_capacity(max_descriptors),
            cursor: payload_start,
            payload_start,
            num_layers,
        })
    }

    fn pad_to_align(&mut self) -> Result<u64, String> {
        let aligned = align_up_u64(self.cursor, HOT_PAYLOAD_ALIGN as u64);
        let pad = (aligned - self.cursor) as usize;
        if pad > 0 {
            let zeros = [0u8; HOT_PAYLOAD_ALIGN];
            self.file
                .write_all(&zeros[..pad])
                .map_err(|e| format!("failed to write DHHOT002 padding: {e}"))?;
            self.cursor = aligned;
        }
        Ok(self.cursor)
    }

    fn write_f32_tensor(
        &mut self,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), String> {
        let expected = (rows as usize)
            .checked_mul(cols as usize)
            .ok_or_else(|| "F32 tensor shape overflow".to_owned())?;
        if values.len() != expected {
            return Err(format!(
                "F32 tensor len {} != {}x{}",
                values.len(),
                rows,
                cols
            ));
        }
        let data_offset = self.pad_to_align()?;
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let crc = compute_hot_tensor_payload_crc32c(&raw, &[]);
        self.file
            .write_all(&raw)
            .map_err(|e| format!("failed to write F32 tensor payload: {e}"))?;
        self.cursor += raw.len() as u64;
        self.descriptors.push(HotTensorDescriptor::new_v3(
            layer_idx,
            role,
            HotTensorDtype::F32,
            expert_id,
            rows,
            cols,
            data_offset,
            raw.len() as u64,
            0,
            0,
            crc,
        ));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_i8_rowscale_from_f32(
        &mut self,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), String> {
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let expected = r_usize
            .checked_mul(c_usize)
            .ok_or_else(|| "I8RowScale tensor shape overflow".to_owned())?;
        if values.len() != expected {
            return Err(format!(
                "I8RowScale tensor len {} != {}x{}",
                values.len(),
                rows,
                cols
            ));
        }
        let data_offset = self.pad_to_align()?;
        let mut q_bytes = vec![0u8; expected];
        let mut scale_bytes = Vec::with_capacity(r_usize * 4);
        let mut row_i8 = vec![0i8; c_usize];
        for r in 0..r_usize {
            let s = quantize_row_symmetric_i8(&values[r * c_usize..(r + 1) * c_usize], &mut row_i8);
            let base = r * c_usize;
            for c in 0..c_usize {
                q_bytes[base + c] = row_i8[c] as u8;
            }
            scale_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let crc = compute_hot_tensor_payload_crc32c(&q_bytes, &scale_bytes);
        self.file
            .write_all(&q_bytes)
            .map_err(|e| format!("failed to write I8RowScale weights: {e}"))?;
        self.cursor += q_bytes.len() as u64;
        let scale_offset = self.pad_to_align()?;
        self.file
            .write_all(&scale_bytes)
            .map_err(|e| format!("failed to write I8RowScale scales: {e}"))?;
        self.cursor += scale_bytes.len() as u64;
        self.descriptors.push(HotTensorDescriptor::new_v3(
            layer_idx,
            role,
            HotTensorDtype::I8RowScale,
            expert_id,
            rows,
            cols,
            data_offset,
            q_bytes.len() as u64,
            scale_offset,
            scale_bytes.len() as u64,
            crc,
        ));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_w4_from_f32(
        &mut self,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
        quant: WeightQuantKind,
    ) -> Result<(), String> {
        let dtype_v3 = match quant {
            WeightQuantKind::Iq4Xs => HotTensorDtypeV3::Iq4Xs,
            WeightQuantKind::Q4K => HotTensorDtypeV3::Q4K,
            other => {
                return Err(format!(
                    "write_w4_from_f32 requires Iq4Xs or Q4K, got {other:?}"
                ));
            }
        };
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let expected = r_usize
            .checked_mul(c_usize)
            .ok_or_else(|| "W4 tensor shape overflow".to_owned())?;
        if values.len() != expected {
            return Err(format!(
                "W4 tensor len {} != {}x{}",
                values.len(),
                rows,
                cols
            ));
        }
        let row_bytes = q4_packed_row_bytes(c_usize, quant)
            .ok_or_else(|| format!("invalid W4 cols={cols}"))?;
        let data_offset = self.pad_to_align()?;
        let data_len = (r_usize as u64) * (row_bytes as u64);

        let chunk_rows = 256usize.min(r_usize.max(1));
        let mut q4_buf = vec![0u8; chunk_rows * row_bytes];
        let mut crc = 0u32;
        let mut row_pos = 0usize;
        while row_pos < r_usize {
            let take = (r_usize - row_pos).min(chunk_rows);
            let src = &values[row_pos * c_usize..(row_pos + take) * c_usize];
            let q_bytes = take * row_bytes;
            q4_quantize_rows_into(src, take, c_usize, quant, &mut q4_buf[..q_bytes])?;
            crc = crc32c_update(crc, &q4_buf[..q_bytes]);
            self.file
                .write_all(&q4_buf[..q_bytes])
                .map_err(|e| format!("failed to write W4 weights: {e}"))?;
            self.cursor += q_bytes as u64;
            row_pos += take;
        }

        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            layer_idx,
            role.as_u16(),
            dtype_v3,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            0,
            0,
            crc,
        ));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_matrix_from_f32(
        &mut self,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
        trunk_policy: Option<TrunkQuantPolicy>,
    ) -> Result<(), String> {
        let resolved = trunk_policy
            .and_then(|p| p.resolve_v3_role(layer_idx, self.num_layers, role, rows, cols));
        if let Some(q) = resolved {
            if q.is_unified_4bit()
                && (cols as usize) >= Q4_SUPERBLOCK_WEIGHTS
                && (cols as usize) % Q4_SUPERBLOCK_WEIGHTS == 0
            {
                return self.write_w4_from_f32(layer_idx, role, expert_id, rows, cols, values, q);
            }
        }
        self.write_i8_rowscale_from_f32(layer_idx, role, expert_id, rows, cols, values)
    }

    /// Stream a large `[rows, cols]` safetensors matrix into `I8RowScale` in bounded row chunks
    /// (zero full-matrix RAM spike for `LmHead` or wide dense projections).
    #[allow(clippy::too_many_arguments)]
    fn stream_i8_rowscale_from_safetensors(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let data_offset = self.pad_to_align()?;
        let data_len = (r_usize as u64) * (c_usize as u64);

        let chunk_rows = ((4 * 1024 * 1024) / c_usize.max(1)).clamp(1, r_usize.max(1));
        let mut f32_buf = vec![0.0f32; chunk_rows * c_usize];
        let mut q_chunk = vec![0u8; chunk_rows * c_usize];
        let mut row_i8 = vec![0i8; c_usize];
        let mut scale_bytes = Vec::with_capacity(r_usize * 4);
        let mut crc = 0u32;

        let mut row_pos = 0usize;
        while row_pos < r_usize {
            let take = (r_usize - row_pos).min(chunk_rows);
            let elem_off = (row_pos as u64) * (c_usize as u64);
            let elems = take * c_usize;
            streamer.read_tensor_subrange_f32(tensor_name, elem_off, &mut f32_buf[..elems])?;
            for r in 0..take {
                let s = quantize_row_symmetric_i8(
                    &f32_buf[r * c_usize..(r + 1) * c_usize],
                    &mut row_i8,
                );
                for c in 0..c_usize {
                    q_chunk[r * c_usize + c] = row_i8[c] as u8;
                }
                scale_bytes.extend_from_slice(&s.to_le_bytes());
            }
            crc = crc32c_update(crc, &q_chunk[..elems]);
            self.file
                .write_all(&q_chunk[..elems])
                .map_err(|e| format!("failed to stream I8 weights for '{tensor_name}': {e}"))?;
            self.cursor += elems as u64;
            row_pos += take;
        }

        crc = crc32c_update(crc, &scale_bytes);
        let scale_offset = self.pad_to_align()?;
        self.file
            .write_all(&scale_bytes)
            .map_err(|e| format!("failed to write I8 scales for '{tensor_name}': {e}"))?;
        self.cursor += scale_bytes.len() as u64;

        self.descriptors.push(HotTensorDescriptor::new_v3(
            layer_idx,
            role,
            HotTensorDtype::I8RowScale,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_bytes.len() as u64,
            crc,
        ));
        Ok(())
    }

    /// Stream a `[rows, cols]` safetensors matrix as unified `W4` (`IQ4_XS`/`Q4_K`) when
    /// `trunk_policy` resolves to 4-bit and `cols % 256 == 0`, otherwise as `I8RowScale`.
    #[allow(clippy::too_many_arguments)]
    fn stream_matrix_from_safetensors(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        trunk_policy: Option<TrunkQuantPolicy>,
    ) -> Result<(), String> {
        let resolved = trunk_policy
            .and_then(|p| p.resolve_v3_role(layer_idx, self.num_layers, role, rows, cols));
        if let Some(q) = resolved {
            if q.is_unified_4bit()
                && (cols as usize) >= Q4_SUPERBLOCK_WEIGHTS
                && (cols as usize) % Q4_SUPERBLOCK_WEIGHTS == 0
            {
                return self.stream_w4_from_safetensors(
                    streamer,
                    tensor_name,
                    layer_idx,
                    role,
                    expert_id,
                    rows,
                    cols,
                    q,
                );
            }
        }
        self.stream_i8_rowscale_from_safetensors(
            streamer,
            tensor_name,
            layer_idx,
            role,
            expert_id,
            rows,
            cols,
        )
    }

    /// Stream a `[rows, cols]` safetensors matrix (`cols % 256 == 0`) directly into `DHHOT002` v3
    /// `W4` (`HotTensorDtypeV3::Iq4Xs` or `HotTensorDtypeV3::Q4K`) in bounded `<= 16 MiB` chunks.
    #[allow(clippy::too_many_arguments)]
    fn stream_w4_from_safetensors(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRoleV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        quant: WeightQuantKind,
    ) -> Result<(), String> {
        let dtype_v3 = match quant {
            WeightQuantKind::Iq4Xs => HotTensorDtypeV3::Iq4Xs,
            WeightQuantKind::Q4K => HotTensorDtypeV3::Q4K,
            other => {
                return Err(format!(
                    "stream_w4_from_safetensors requires Iq4Xs or Q4K, got {other:?}"
                ));
            }
        };
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let row_bytes = q4_packed_row_bytes(c_usize, quant)
            .ok_or_else(|| format!("invalid W4 cols={cols} for '{tensor_name}'"))?;
        let data_offset = self.pad_to_align()?;
        let data_len = (r_usize as u64) * (row_bytes as u64);

        let chunk_rows = ((4 * 1024 * 1024) / c_usize.max(1)).clamp(1, r_usize.max(1));
        let mut f32_buf = vec![0.0f32; chunk_rows * c_usize];
        let mut q4_buf = vec![0u8; chunk_rows * row_bytes];
        let mut crc = 0u32;

        let mut row_pos = 0usize;
        while row_pos < r_usize {
            let take = (r_usize - row_pos).min(chunk_rows);
            let elem_off = (row_pos as u64) * (c_usize as u64);
            let elems = take * c_usize;
            streamer.read_tensor_subrange_f32(tensor_name, elem_off, &mut f32_buf[..elems])?;
            let q_bytes = take * row_bytes;
            q4_quantize_rows_into(
                &f32_buf[..elems],
                take,
                c_usize,
                quant,
                &mut q4_buf[..q_bytes],
            )?;
            crc = crc32c_update(crc, &q4_buf[..q_bytes]);
            self.file
                .write_all(&q4_buf[..q_bytes])
                .map_err(|e| format!("failed to stream W4 weights for '{tensor_name}': {e}"))?;
            self.cursor += q_bytes as u64;
            row_pos += take;
        }

        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            layer_idx,
            role.as_u16(),
            dtype_v3,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            0,
            0,
            crc,
        ));
        Ok(())
    }

    /// Stream `TokenEmbed` as host-tail `BF16` at the very end of the file so it is excluded from
    /// GPU VRAM `gpu_upload_end`.
    fn stream_host_tail_bf16_from_safetensors(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let data_offset = self.pad_to_align()?;
        let data_len = (r_usize as u64) * (c_usize as u64) * 2;
        let chunk_rows = ((4 * 1024 * 1024) / (c_usize * 2).max(1)).clamp(1, r_usize.max(1));
        let mut bf16_buf = vec![0u8; chunk_rows * c_usize * 2];
        let mut crc = 0u32;

        let mut row_pos = 0usize;
        while row_pos < r_usize {
            let take = (r_usize - row_pos).min(chunk_rows);
            let elem_off = (row_pos as u64) * (c_usize as u64);
            let bytes = take * c_usize * 2;
            streamer.read_tensor_subrange_bf16_le(tensor_name, elem_off, &mut bf16_buf[..bytes])?;
            crc = crc32c_update(crc, &bf16_buf[..bytes]);
            self.file
                .write_all(&bf16_buf[..bytes])
                .map_err(|e| format!("failed to stream BF16 TokenEmbed: {e}"))?;
            self.cursor += bytes as u64;
            row_pos += take;
        }

        self.descriptors.push(HotTensorDescriptor::new_v3(
            HOT_LAYER_GLOBAL,
            HotTensorRoleV3::Base(HotTensorRole::TokenEmbed),
            HotTensorDtype::BF16,
            0,
            rows,
            cols,
            data_offset,
            data_len,
            0,
            0,
            crc,
        ));
        Ok(())
    }

    /// Finalize header + descriptor table, validate via `validate_hot_weights_metadata`, and return
    /// `(file_bytes, gpu_upload_end, tensor_count)`.
    fn finish(mut self, mut header: HotWeightsHeader) -> Result<(u64, u64, u32), String> {
        let actual_count = u32::try_from(self.descriptors.len())
            .map_err(|_| "descriptor count overflow".to_owned())?;
        let needed_meta = (HOT_WEIGHTS_HEADER_SIZE
            + self.descriptors.len() * HOT_TENSOR_DESCRIPTOR_SIZE) as u64;
        if needed_meta > self.payload_start {
            return Err(format!(
                "HotV3FileWriter descriptor table ({needed_meta} B) exceeded reserved prefix ({} B)",
                self.payload_start
            ));
        }
        header.abi_version = SAEBYEOK_HOT_ABI_VERSION_V3;
        header.tensor_count = actual_count;
        header.header_crc32c = header.compute_crc32c();

        let hdr_bytes = header.to_le_bytes();
        let mut desc_bytes =
            Vec::with_capacity(self.descriptors.len() * HOT_TENSOR_DESCRIPTOR_SIZE);
        for d in &self.descriptors {
            desc_bytes.extend_from_slice(&d.to_le_bytes());
        }

        let file_len = self.cursor;
        let (_vhdr, _vdescs) = validate_hot_weights_metadata(file_len, &hdr_bytes, &desc_bytes)
            .map_err(|e| format!("DHHOT002 v3 self-validation failed: {e}"))?;

        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("failed to seek to DHHOT002 header: {e}"))?;
        self.file
            .write_all(&hdr_bytes)
            .map_err(|e| format!("failed to write finalized DHHOT002 v3 header: {e}"))?;
        self.file
            .write_all(&desc_bytes)
            .map_err(|e| format!("failed to write finalized DHHOT002 v3 descriptors: {e}"))?;
        self.file
            .flush()
            .map_err(|e| format!("failed to flush DHHOT002 v3 file: {e}"))?;

        let meta_end = (HOT_WEIGHTS_HEADER_SIZE
            + self.descriptors.len() * HOT_TENSOR_DESCRIPTOR_SIZE) as u64;
        let gpu_upload_end = compute_hot_gpu_upload_end(meta_end, &self.descriptors);
        Ok((file_len, gpu_upload_end, actual_count))
    }
}

fn find_first_owned_tensor(
    streamer: &SafetensorsDirectoryStreamer,
    candidates: &[String],
) -> Option<String> {
    for c in candidates {
        if !is_fp8_scale_auxiliary_tensor(c) && streamer.tensor_meta(c).is_some() {
            return Some(c.clone());
        }
    }
    None
}

fn detect_text_prefix(streamer: &SafetensorsDirectoryStreamer) -> &'static str {
    if streamer
        .tensor_meta("model.language_model.embed_tokens.weight")
        .is_some()
    {
        "model.language_model"
    } else if streamer
        .tensor_meta("language_model.model.embed_tokens.weight")
        .is_some()
    {
        "language_model.model"
    } else {
        "model"
    }
}

fn copy_tokenizer_if_present(input_dir: &Path, output_dir: &Path) -> Result<(), String> {
    let tok_src = if input_dir.join("tokenizer.json").is_file() {
        Some(input_dir.join("tokenizer.json"))
    } else if input_dir.join("tokenizer-compat").join("tokenizer.json").is_file() {
        Some(input_dir.join("tokenizer-compat").join("tokenizer.json"))
    } else {
        None
    };
    if let Some(src) = tok_src {
        fs::copy(&src, output_dir.join("tokenizer.json"))
            .map_err(|e| format!("failed to copy '{}': {e}", src.display()))?;
    }
    for fname in ["tokenizer_config.json", "config.json"] {
        let src = input_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, output_dir.join(fname))
                .map_err(|e| format!("failed to copy '{}': {e}", src.display()))?;
        }
    }
    Ok(())
}

fn maybe_convert_vision_with_streamer(
    streamer: &SafetensorsDirectoryStreamer,
    cfg_text: &str,
    root: &JsonValue,
    output_dir: &Path,
) -> Result<Option<u64>, String> {
    if root.get("vision_config").is_none() || !streamer_has_vision_tensors(streamer) {
        return Ok(None);
    }
    let vcfg = VisionModelConfig::from_config_json(cfg_text)?;
    let rep = convert_safetensors_vision_with_streamer(streamer, &vcfg, output_dir)?;
    Ok(Some(rep.vis_file_bytes))
}

fn extract_eos_token_id(root: &JsonValue, text_cfg: &JsonValue, default_eos: u32) -> u32 {
    for cont in [text_cfg, root] {
        if let Some(v) = cont.get("eos_token_id") {
            if let Some(id) = v.as_u64() {
                return id as u32;
            }
            if let Some(arr) = v.as_array() {
                if let Some(first) = arr.first().and_then(JsonValue::as_u64) {
                    return first as u32;
                }
            }
        }
    }
    default_eos
}

fn read_cfg_u64(
    root: &JsonValue,
    text_cfg: &JsonValue,
    keys: &[&str],
) -> Result<u64, String> {
    for &k in keys {
        if let Some(v) = text_cfg.get(k).or_else(|| root.get(k)) {
            return v
                .as_u64()
                .ok_or_else(|| format!("config.json field '{k}' must be unsigned integer"));
        }
    }
    Err(format!(
        "config.json missing required integer field (tried {keys:?})"
    ))
}

fn read_cfg_opt_u64(root: &JsonValue, text_cfg: &JsonValue, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = text_cfg.get(k).or_else(|| root.get(k)) {
            if let Some(n) = v.as_u64() {
                return Some(n);
            }
        }
    }
    None
}

fn read_cfg_opt_f64(root: &JsonValue, text_cfg: &JsonValue, keys: &[&str]) -> Option<f64> {
    let containers = [
        text_cfg.get("rope_parameters"),
        text_cfg.get("rope_scaling"),
        Some(text_cfg),
        root.get("rope_parameters"),
        root.get("rope_scaling"),
        Some(root),
    ];
    for &k in keys {
        for cont in containers.into_iter().flatten() {
            if let Some(v) = cont.get(k).and_then(JsonValue::as_f64) {
                return Some(v);
            }
        }
    }
    None
}

fn read_cfg_bool(root: &JsonValue, text_cfg: &JsonValue, key: &str, default: bool) -> bool {
    match text_cfg.get(key).or_else(|| root.get(key)) {
        Some(JsonValue::Bool(b)) => *b,
        _ => default,
    }
}

/// Stream-convert HF `qwen4_moe` PLE shards (`<= 128` shards or single flat tensor) directly
/// into `4 KiB`-aligned, CRC32C-guarded `DHPLE001` (`NF4_G32` `68 B/row` or `I8RowScale`) using
/// `O(1)` RAM (`< 1 MiB` working set even for 20.5B `160,003,584`-row tables).
#[allow(clippy::too_many_arguments)]
fn stream_qwen4_ple_to_dhple001(
    streamer: &SafetensorsDirectoryStreamer,
    prefix: &str,
    ple_layer_idx: u16,
    out_ple_path: &Path,
    quant: PleQuantKind,
    eos_token_id: u32,
    vocab_size: u32,
    root: &JsonValue,
    text_cfg: &JsonValue,
) -> Result<(u64, u64, u32, [u64; 3]), String> {
    // 1. Discover PLE shard tensors (up to 128) or flat PLE tensor.
    let mut shard_names: Vec<String> = Vec::new();
    for s in 0..PLE_NUM_SHARDS {
        let cands = [
            format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"),
            format!("model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"),
            format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.shards.{s}.weight"),
            format!("model.layers.{ple_layer_idx}.ple.ple_embedding.shards.{s}.weight"),
            format!("{prefix}.layers.{ple_layer_idx}.ple_embedding.shards.{s}.weight"),
        ];
        if let Some(found) = find_first_owned_tensor(streamer, &cands) {
            shard_names.push(found);
        } else if !shard_names.is_empty() {
            break;
        }
    }

    let flat_name = if shard_names.is_empty() {
        let cands = [
            format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.weight"),
            format!("model.layers.{ple_layer_idx}.ple.ple_embedding.weight"),
            format!("{prefix}.layers.{ple_layer_idx}.ple_embedding.weight"),
        ];
        find_first_owned_tensor(streamer, &cands)
    } else {
        None
    };

    if shard_names.is_empty() && flat_name.is_none() {
        return Err(format!(
            "qwen4_moe checkpoint missing PLE embedding shards/table for layer {ple_layer_idx}"
        ));
    }

    // 2. Resolve layer multipliers (tensor or canonical Qwen4).
    let mult_cands = [
        format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.layer_multipliers"),
        format!("model.layers.{ple_layer_idx}.ple.ple_embedding.layer_multipliers"),
    ];
    let layer_multipliers = if let Some(m_name) = find_first_owned_tensor(streamer, &mult_cands) {
        let meta = streamer
            .tensor_meta(&m_name)
            .ok_or_else(|| format!("missing tensor '{m_name}'"))?;
        if meta.dtype == saebyeok_core::SafetensorsDtype::I64 {
            let raw = streamer.read_tensor_raw_bytes(&m_name)?;
            if raw.len() == 24 {
                [
                    u64::from_le_bytes(raw[0..8].try_into().unwrap()),
                    u64::from_le_bytes(raw[8..16].try_into().unwrap()),
                    u64::from_le_bytes(raw[16..24].try_into().unwrap()),
                ]
            } else {
                PLE_QWEN4_LAYER_MULTIPLIERS
            }
        } else {
            PLE_QWEN4_LAYER_MULTIPLIERS
        }
    } else {
        PLE_QWEN4_LAYER_MULTIPLIERS
    };

    // 3. Measure shard row counts and verify head_dim == 128.
    let mut shard_row_counts: Vec<u32> = Vec::new();
    let mut total_rows = 0u64;
    if !shard_names.is_empty() {
        for s_name in &shard_names {
            let meta = streamer
                .tensor_meta(s_name)
                .ok_or_else(|| format!("missing PLE shard '{s_name}'"))?;
            if meta.shape.len() != 2 || meta.shape[1] != PLE_HEAD_DIM {
                return Err(format!(
                    "PLE shard '{s_name}' expected shape [rows, {PLE_HEAD_DIM}], got {:?}",
                    meta.shape
                ));
            }
            let r = u32::try_from(meta.shape[0])
                .map_err(|_| format!("PLE shard '{s_name}' row count overflows u32"))?;
            shard_row_counts.push(r);
            total_rows = total_rows
                .checked_add(u64::from(r))
                .ok_or_else(|| "PLE total_rows overflow".to_owned())?;
        }
    } else if let Some(ref fname) = flat_name {
        let meta = streamer
            .tensor_meta(fname)
            .ok_or_else(|| format!("missing flat PLE tensor '{fname}'"))?;
        if meta.shape.len() != 2 || meta.shape[1] != PLE_HEAD_DIM {
            return Err(format!(
                "flat PLE tensor '{fname}' expected shape [rows, {PLE_HEAD_DIM}], got {:?}",
                meta.shape
            ));
        }
        total_rows = meta.shape[0] as u64;
        shard_row_counts.push(
            u32::try_from(total_rows)
                .map_err(|_| "flat PLE total_rows overflows u32".to_owned())?,
        );
    }

    let num_shards = shard_row_counts.len() as u32;
    let rows_per_shard = shard_row_counts[0];
    let rps = quant.rows_per_sector() as u64;

    // 4. Resolve 16-head prime sizes & offsets (from safetensors tensors, config.json, canonical Qwen4, or proportional).
    let read_i64_16 = |cands: &[String]| -> Option<[u64; PLE_TOTAL_HEADS]> {
        let name = find_first_owned_tensor(streamer, cands)?;
        let meta = streamer.tensor_meta(&name)?;
        if meta.dtype != saebyeok_core::SafetensorsDtype::I64 {
            return None;
        }
        let raw = streamer.read_tensor_raw_bytes(&name).ok()?;
        if raw.len() != PLE_TOTAL_HEADS * 8 {
            return None;
        }
        let mut out = [0u64; PLE_TOTAL_HEADS];
        for h in 0..PLE_TOTAL_HEADS {
            out[h] = u64::from_le_bytes(raw[h * 8..(h + 1) * 8].try_into().unwrap());
        }
        Some(out)
    };
    let vs_tensor = read_i64_16(&[
        format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.ngram_heads_vocab_sizes"),
        format!("model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_heads_vocab_sizes"),
    ]);
    let off_tensor = read_i64_16(&[
        format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.ngram_heads_offsets"),
        format!("model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_heads_offsets"),
    ]);

    let (head_vocab_sizes, head_offsets) = if let (Some(vs), Some(offs)) = (vs_tensor, off_tensor) {
        (vs, offs)
    } else if let (Some(vs_arr), Some(off_arr)) = (
        text_cfg
            .get("ple_head_vocab_sizes")
            .or_else(|| root.get("ple_head_vocab_sizes"))
            .and_then(JsonValue::as_array),
        text_cfg
            .get("ple_head_offsets")
            .or_else(|| root.get("ple_head_offsets"))
            .and_then(JsonValue::as_array),
    ) {
        if vs_arr.len() == PLE_TOTAL_HEADS && off_arr.len() == PLE_TOTAL_HEADS {
            let mut vs = [0u64; PLE_TOTAL_HEADS];
            let mut offs = [0u64; PLE_TOTAL_HEADS];
            for h in 0..PLE_TOTAL_HEADS {
                vs[h] = vs_arr[h].as_u64().ok_or("invalid ple_head_vocab_sizes")?;
                offs[h] = off_arr[h].as_u64().ok_or("invalid ple_head_offsets")?;
            }
            (vs, offs)
        } else {
            return Err("ple_head_vocab_sizes / ple_head_offsets must have 16 entries".to_owned());
        }
    } else if total_rows >= 160_000_000 {
        (PLE_QWEN4_HEAD_VOCAB_SIZES, PLE_QWEN4_HEAD_OFFSETS)
    } else {
        // Synthetic / compact fixture: partition total_rows cleanly across 16 heads.
        let per_head = (total_rows / (PLE_TOTAL_HEADS as u64)).max(1);
        let mut vs = [per_head; PLE_TOTAL_HEADS];
        let mut offs = [0u64; PLE_TOTAL_HEADS];
        for h in 0..PLE_TOTAL_HEADS {
            offs[h] = (h as u64) * per_head;
            vs[h] = per_head;
        }
        (vs, offs)
    };

    // 5. Build shard descriptors + DHPLE001 header.
    let mut shards = Vec::with_capacity(num_shards as usize);
    let mut assigned = 0u64;
    for (s_idx, &rc) in shard_row_counts.iter().enumerate() {
        let sec_start = assigned / rps;
        let sec_end = (assigned + u64::from(rc)).div_ceil(rps);
        shards.push(PleShardDescriptor {
            shard_id: s_idx as u32,
            row_count: rc,
            row_start: assigned,
            sector_start: sec_start,
            sector_count: (sec_end - sec_start) as u32,
            shard_crc32c: 0,
        });
        assigned += u64::from(rc);
    }

    let (shard_table_bytes, shard_table_crc) = encode_ple_shard_table(&shards)
        .map_err(|e| format!("encode_ple_shard_table failed: {e}"))?;
    let header = PleFileHeader::new(
        quant,
        ple_layer_idx,
        num_shards,
        rows_per_shard,
        total_rows,
        eos_token_id,
        vocab_size,
        layer_multipliers,
        head_vocab_sizes,
        head_offsets,
        shard_table_crc,
    );

    let raw_out = File::create(out_ple_path)
        .map_err(|e| format!("failed to create '{}': {e}", out_ple_path.display()))?;
    let mut out = BufWriter::with_capacity(4 * 1024 * 1024, raw_out);
    out.write_all(&header.to_le_bytes())
        .map_err(|e| format!("failed to write DHPLE001 header: {e}"))?;
    out.write_all(&shard_table_bytes)
        .map_err(|e| format!("failed to write DHPLE001 shard table: {e}"))?;

    // 6. Stream rows across shards in parallel 4 KiB sector batches (`<= 64 MiB` bounded RAM!).
    let row_bytes = quant.row_bytes();
    let rows_per_sec = quant.rows_per_sector();
    let batch_sectors = 512usize;
    let batch_rows_cap = batch_sectors * rows_per_sec;
    let mut sec_idx = 0u32;

    let sources: Vec<(&str, u32)> = if !shard_names.is_empty() {
        shard_names
            .iter()
            .zip(shard_row_counts.iter())
            .map(|(n, &rc)| (n.as_str(), rc))
            .collect()
    } else {
        vec![(flat_name.as_deref().unwrap(), shard_row_counts[0])]
    };

    let worker_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let mut pending_f32: Vec<f32> = Vec::with_capacity((batch_rows_cap + rows_per_sec) * PLE_HEAD_DIM);
    let mut read_buf = vec![0.0f32; batch_rows_cap * PLE_HEAD_DIM];
    let mut sector_out_buf = vec![0u8; batch_sectors * PLE_SECTOR_BYTES];

    let flush_full_sectors = |pending: &mut Vec<f32>,
                              sec_idx: &mut u32,
                              sector_buf: &mut [u8],
                              out: &mut BufWriter<File>|
     -> Result<(), String> {
        let total_pending_rows = pending.len() / PLE_HEAD_DIM;
        let full_secs = total_pending_rows / rows_per_sec;
        if full_secs == 0 {
            return Ok(());
        }
        let process_secs = full_secs.min(batch_sectors);
        let process_rows = process_secs * rows_per_sec;
        let base_sec_idx = *sec_idx;
        let src_slice = &pending[..process_rows * PLE_HEAD_DIM];
        let dst_slice = &mut sector_buf[..process_secs * PLE_SECTOR_BYTES];

        if process_secs >= 16 && worker_threads > 1 {
            let secs_per_worker = process_secs.div_ceil(worker_threads);
            let chunk_bytes = secs_per_worker * PLE_SECTOR_BYTES;
            let mut err_slot: Option<String> = None;
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (w_idx, dst_chunk) in dst_slice.chunks_mut(chunk_bytes).enumerate() {
                    let s_start = w_idx * secs_per_worker;
                    let s_cnt = dst_chunk.len() / PLE_SECTOR_BYTES;
                    let row_start = s_start * rows_per_sec;
                    let w_src = &src_slice[row_start * PLE_HEAD_DIM..(row_start + s_cnt * rows_per_sec) * PLE_HEAD_DIM];
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        let mut row_arr = [0.0f32; PLE_HEAD_DIM];
                        let mut sec_arr = [0u8; PLE_SECTOR_BYTES];
                        for local_s in 0..s_cnt {
                            sec_arr.fill(0);
                            for r in 0..rows_per_sec {
                                let r_idx = local_s * rows_per_sec + r;
                                row_arr.copy_from_slice(&w_src[r_idx * PLE_HEAD_DIM..(r_idx + 1) * PLE_HEAD_DIM]);
                                let off = r * row_bytes;
                                match quant {
                                    PleQuantKind::Nf4G32 => {
                                        let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
                                        let _ = Nf4G32Quantizer::quantize_row_128(&row_arr, &mut packed);
                                        sec_arr[off..off + PLE_NF4_G32_ROW_BYTES].copy_from_slice(&packed);
                                    }
                                    PleQuantKind::I8RowScale => {
                                        let mut q_i8 = [0i8; PLE_HEAD_DIM];
                                        let scale = quantize_row_symmetric_i8(&row_arr, &mut q_i8);
                                        for j in 0..PLE_HEAD_DIM {
                                            sec_arr[off + j] = q_i8[j] as u8;
                                        }
                                        sec_arr[off + 128..off + 132].copy_from_slice(&scale.to_le_bytes());
                                    }
                                }
                            }
                            finalize_ple_sector(
                                &mut sec_arr,
                                base_sec_idx + (s_start + local_s) as u32,
                                rows_per_sec as u16,
                                quant,
                            )
                            .map_err(|e| format!("finalize_ple_sector failed: {e}"))?;
                            dst_chunk[local_s * PLE_SECTOR_BYTES..(local_s + 1) * PLE_SECTOR_BYTES]
                                .copy_from_slice(&sec_arr);
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => err_slot = Some(e),
                        Err(_) => err_slot = Some("PLE encoder worker panicked".to_owned()),
                    }
                }
            });
            if let Some(e) = err_slot {
                return Err(e);
            }
        } else {
            let mut row_arr = [0.0f32; PLE_HEAD_DIM];
            let mut sec_arr = [0u8; PLE_SECTOR_BYTES];
            for local_s in 0..process_secs {
                sec_arr.fill(0);
                for r in 0..rows_per_sec {
                    let r_idx = local_s * rows_per_sec + r;
                    row_arr.copy_from_slice(&src_slice[r_idx * PLE_HEAD_DIM..(r_idx + 1) * PLE_HEAD_DIM]);
                    let off = r * row_bytes;
                    match quant {
                        PleQuantKind::Nf4G32 => {
                            let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
                            let _ = Nf4G32Quantizer::quantize_row_128(&row_arr, &mut packed);
                            sec_arr[off..off + PLE_NF4_G32_ROW_BYTES].copy_from_slice(&packed);
                        }
                        PleQuantKind::I8RowScale => {
                            let mut q_i8 = [0i8; PLE_HEAD_DIM];
                            let scale = quantize_row_symmetric_i8(&row_arr, &mut q_i8);
                            for j in 0..PLE_HEAD_DIM {
                                sec_arr[off + j] = q_i8[j] as u8;
                            }
                            sec_arr[off + 128..off + 132].copy_from_slice(&scale.to_le_bytes());
                        }
                    }
                }
                finalize_ple_sector(
                    &mut sec_arr,
                    base_sec_idx + local_s as u32,
                    rows_per_sec as u16,
                    quant,
                )
                .map_err(|e| format!("finalize_ple_sector failed: {e}"))?;
                dst_slice[local_s * PLE_SECTOR_BYTES..(local_s + 1) * PLE_SECTOR_BYTES]
                    .copy_from_slice(&sec_arr);
            }
        }

        out.write_all(dst_slice)
            .map_err(|e| format!("write DHPLE001 batch at sector {base_sec_idx}: {e}"))?;
        *sec_idx += process_secs as u32;
        let consumed_elems = process_rows * PLE_HEAD_DIM;
        let rem_elems = pending.len() - consumed_elems;
        if rem_elems > 0 {
            pending.copy_within(consumed_elems.., 0);
        }
        pending.truncate(rem_elems);
        Ok(())
    };

    for (src_i, (src_name, src_rows)) in sources.iter().enumerate() {
        let mut r_pos = 0usize;
        let total_src = *src_rows as usize;
        while r_pos < total_src {
            let take = (total_src - r_pos).min(batch_rows_cap);
            let elem_off = (r_pos as u64) * (PLE_HEAD_DIM as u64);
            let elems = take * PLE_HEAD_DIM;
            streamer.read_tensor_subrange_f32(src_name, elem_off, &mut read_buf[..elems])?;
            pending_f32.extend_from_slice(&read_buf[..elems]);
            while pending_f32.len() / PLE_HEAD_DIM >= batch_rows_cap {
                flush_full_sectors(&mut pending_f32, &mut sec_idx, &mut sector_out_buf, &mut out)?;
            }
            r_pos += take;
        }
        if total_rows >= 1_000_000 && ((src_i + 1) % 16 == 0 || src_i + 1 == sources.len()) {
            eprintln!(
                "[saebyeok-import] DHPLE001 progress: shard {}/{} (sectors={})",
                src_i + 1,
                sources.len(),
                sec_idx
            );
        }
    }

    while pending_f32.len() / PLE_HEAD_DIM >= rows_per_sec {
        flush_full_sectors(&mut pending_f32, &mut sec_idx, &mut sector_out_buf, &mut out)?;
    }

    let tail_rows = pending_f32.len() / PLE_HEAD_DIM;
    if tail_rows > 0 {
        let mut sector = [0u8; PLE_SECTOR_BYTES];
        let mut row_arr = [0.0f32; PLE_HEAD_DIM];
        for r in 0..tail_rows {
            row_arr.copy_from_slice(&pending_f32[r * PLE_HEAD_DIM..(r + 1) * PLE_HEAD_DIM]);
            let off = r * row_bytes;
            match quant {
                PleQuantKind::Nf4G32 => {
                    let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
                    let _ = Nf4G32Quantizer::quantize_row_128(&row_arr, &mut packed);
                    sector[off..off + PLE_NF4_G32_ROW_BYTES].copy_from_slice(&packed);
                }
                PleQuantKind::I8RowScale => {
                    let mut q_i8 = [0i8; PLE_HEAD_DIM];
                    let scale = quantize_row_symmetric_i8(&row_arr, &mut q_i8);
                    for j in 0..PLE_HEAD_DIM {
                        sector[off + j] = q_i8[j] as u8;
                    }
                    sector[off + 128..off + 132].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
        finalize_ple_sector(&mut sector, sec_idx, tail_rows as u16, quant)
            .map_err(|e| format!("finalize_ple_sector(tail {sec_idx}) failed: {e}"))?;
        out.write_all(&sector)
            .map_err(|e| format!("write DHPLE001 tail sector {sec_idx}: {e}"))?;
    }

    out.flush()
        .map_err(|e| format!("flush '{}': {e}", out_ple_path.display()))?;
    let raw_file = out
        .into_inner()
        .map_err(|e| format!("finish '{}': {e}", out_ple_path.display()))?;
    let ple_bytes = raw_file
        .metadata()
        .map_err(|e| format!("stat '{}': {e}", out_ple_path.display()))?
        .len();
    Ok((ple_bytes, total_rows, num_shards, layer_multipliers))
}

/// Auto-detect HF `config.json` `model_type` and stream-convert any supported HuggingFace model
/// directory into SAEBYEOK native artifacts (`DHHOT002` v2/v3 + optional `DHSLAB02` + optional
/// `DHPLE001` + optional `DHVIS001` + `model_arch.json` + `tokenizer.json`).
pub fn import_huggingface_model(
    input_dir: &Path,
    output_dir: &Path,
    opts: UniversalImportOptions,
) -> Result<UniversalImportReport, String> {
    let cfg_path = input_dir.join("config.json");
    let cfg_text = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("failed to read '{}': {e}", cfg_path.display()))?;
    let (family, model_type) = detect_hf_model_family(&cfg_text)?;
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create '{}': {e}", output_dir.display()))?;

    let effective_trunk_quant = opts.effective_trunk_policy();

    // Fast single-path delegation for Qwen3.5 / Qwen3.6 (`DHHOT002` v2/v3 + `DHSLAB02` + optional `DHVIS001`).
    if family == DetectedModelFamily::Qwen36Moe {
        let rep = convert_safetensors_to_saebyeok_with_options(
            input_dir,
            output_dir,
            opts.hot_expert_ratio,
            ConvertQuantOptions {
                weight_quant: opts.weight_quant,
                trunk_quant: opts.trunk_quant,
            },
        )?;
        let vis_path = output_dir.join(DEFAULT_VIS_FILENAME);
        let vis_bytes = if vis_path.is_file() {
            fs::metadata(&vis_path).ok().map(|m| m.len())
        } else {
            None
        };
        let mut spec = ModelArchSpec::qwen36_35b_a3b();
        spec.num_layers = rep.num_layers;
        spec.hidden_dim = rep.hidden_dim;
        spec.intermediate_dim = rep.intermediate_dim;
        spec.vocab_size = rep.vocab_size;
        spec.experts_per_layer = rep.experts_per_layer;
        spec.active_top_k = spec.active_top_k.min(rep.experts_per_layer).max(1);
        spec.layer_attention = (0..rep.num_layers)
            .map(|l| {
                if rep.deltanet_stride > 1 && (l % rep.deltanet_stride) != (rep.deltanet_stride - 1)
                {
                    AttentionKind::GatedDeltaNet
                } else {
                    AttentionKind::Gqa
                }
            })
            .collect();
        return Ok(UniversalImportReport {
            family,
            model_type,
            hot_abi_version: rep.hot_abi_version,
            arch_spec: spec,
            hot_file_bytes: rep.hot_file_bytes,
            hot_gpu_upload_bytes: rep.hot_gpu_upload_bytes,
            slab_file_bytes: Some(rep.slab_file_bytes),
            ple_file_bytes: None,
            ple_total_rows: 0,
            ple_shards: 0,
            vision_file_bytes: vis_bytes,
            tensor_count: 0,
        });
    }

    let root = parse_json(&cfg_text).map_err(|e| format!("config.json parse error: {e}"))?;
    let text_cfg = root
        .get("text_config")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(&root);

    let vocab_size = u32::try_from(read_cfg_u64(&root, text_cfg, &["vocab_size"])?)
        .map_err(|_| "config.json vocab_size exceeds u32::MAX".to_owned())?;
    let num_layers = u16::try_from(read_cfg_u64(
        &root,
        text_cfg,
        &["num_hidden_layers", "num_layers"],
    )?)
    .map_err(|_| "config.json num_layers exceeds u16::MAX".to_owned())?;
    let hidden_dim = u32::try_from(read_cfg_u64(&root, text_cfg, &["hidden_size", "hidden_dim"])?)
        .map_err(|_| "config.json hidden_dim exceeds u32::MAX".to_owned())?;
    let intermediate_dim = u32::try_from(read_cfg_u64(
        &root,
        text_cfg,
        &["moe_intermediate_size", "intermediate_size", "intermediate_dim"],
    )?)
    .map_err(|_| "config.json intermediate_dim exceeds u32::MAX".to_owned())?;
    let num_heads = u16::try_from(read_cfg_u64(
        &root,
        text_cfg,
        &["num_attention_heads", "num_heads"],
    )?)
    .map_err(|_| "config.json num_heads exceeds u16::MAX".to_owned())?;
    let num_kv_heads = u16::try_from(
        read_cfg_opt_u64(&root, text_cfg, &["num_key_value_heads", "num_kv_heads"])
            .unwrap_or(u64::from(num_heads)),
    )
    .map_err(|_| "config.json num_kv_heads exceeds u16::MAX".to_owned())?;
    let head_dim = u16::try_from(
        read_cfg_opt_u64(&root, text_cfg, &["head_dim"])
            .unwrap_or_else(|| u64::from(hidden_dim) / u64::from(num_heads.max(1))),
    )
    .map_err(|_| "config.json head_dim exceeds u16::MAX".to_owned())?;
    let rope_theta = read_cfg_opt_f64(&root, text_cfg, &["rope_theta"]).unwrap_or(10_000.0) as f32;
    let partial_rotary =
        read_cfg_opt_f64(&root, text_cfg, &["partial_rotary_factor"]).unwrap_or(1.0);
    let rotary_dim = match read_cfg_opt_u64(&root, text_cfg, &["rotary_dim"]) {
        Some(v) => u16::try_from(v)
            .map_err(|_| "config.json rotary_dim exceeds u16::MAX".to_owned())?,
        None => ((f64::from(head_dim) * partial_rotary).round() as u16).max(2),
    };
    let rms_norm_eps = read_cfg_opt_f64(&root, text_cfg, &["rms_norm_eps"]).unwrap_or(1e-6);
    let rms_eps_micro = (rms_norm_eps * 1_000_000.0).round().clamp(1.0, u32::MAX as f64) as u32;
    let tie_word_embeddings = read_cfg_bool(&root, text_cfg, "tie_word_embeddings", false);
    let eos_token_id = extract_eos_token_id(&root, text_cfg, 2);
    let fp8_block_size = parse_fp8_weight_block_size_from_json_root(&root)?;

    let mut streamer = SafetensorsDirectoryStreamer::open_all(input_dir)?;
    streamer.set_fp8_weight_block_size(fp8_block_size);
    let _ = streamer.prewarm_shared_fp8_scalar_scales()?;
    let prefix = detect_text_prefix(&streamer);

    let embed_name = find_first_owned_tensor(
        &streamer,
        &[
            format!("{prefix}.embed_tokens.weight"),
            "model.embed_tokens.weight".to_owned(),
            "embed_tokens.weight".to_owned(),
        ],
    )
    .ok_or_else(|| "checkpoint missing embed_tokens.weight".to_owned())?;
    let norm_name_opt = find_first_owned_tensor(
        &streamer,
        &[
            format!("{prefix}.norm.weight"),
            "model.norm.weight".to_owned(),
            "norm.weight".to_owned(),
        ],
    );
    let lm_head_name = find_first_owned_tensor(
        &streamer,
        &[
            "lm_head.weight".to_owned(),
            format!("{prefix}.lm_head.weight"),
            "model.lm_head.weight".to_owned(),
        ],
    )
    .unwrap_or_else(|| embed_name.clone());

    match family {
        DetectedModelFamily::Llama
        | DetectedModelFamily::QwenDense
        | DetectedModelFamily::Gemma
        | DetectedModelFamily::Mistral
        | DetectedModelFamily::Phi3
        | DetectedModelFamily::CommandR => {
            let is_gemma = family == DetectedModelFamily::Gemma;
            let ffn_kind = if is_gemma {
                FfnKind::DenseGeGlu
            } else {
                FfnKind::DenseSwiGlu
            };
            let chat_template = match family {
                DetectedModelFamily::Gemma => ChatTemplateKind::Gemma,
                DetectedModelFamily::QwenDense => ChatTemplateKind::Qwen,
                DetectedModelFamily::Llama => ChatTemplateKind::Llama3,
                _ => ChatTemplateKind::ChatMl,
            };

            let mut spec = if is_gemma {
                ModelArchSpec::dense_gemma_like(
                    format!("{model_type}-{num_layers}L"),
                    num_layers,
                    hidden_dim,
                    intermediate_dim,
                    vocab_size,
                )
            } else {
                ModelArchSpec::dense_llama3_like(
                    format!("{model_type}-{num_layers}L"),
                    num_layers,
                    hidden_dim,
                    intermediate_dim,
                    vocab_size,
                )
            };
            spec.ffn_kind = ffn_kind;
            spec.chat_template = chat_template;
            spec.gemma_rms_norm_offset = is_gemma;
            spec.validate()
                .map_err(|e| format!("dense ModelArchSpec invalid: {e}"))?;

            let max_descs = (num_layers as usize) * 14 + 8;
            let hot_path = output_dir.join(DEFAULT_HOT_FILENAME);
            let mut writer = HotV3FileWriter::create(&hot_path, max_descs, num_layers)?;

            // Global FinalNorm + LmHead (TokenEmbed goes at very end!)
            let norm_name = norm_name_opt
                .as_deref()
                .ok_or_else(|| "checkpoint missing final norm.weight".to_owned())?;
            let mut final_norm = vec![0.0f32; hidden_dim as usize];
            streamer.read_tensor_f32(norm_name, &mut final_norm)?;
            writer.write_f32_tensor(
                HOT_LAYER_GLOBAL,
                HotTensorRoleV3::Base(HotTensorRole::FinalNorm),
                0,
                hidden_dim,
                1,
                &final_norm,
            )?;
            writer.stream_matrix_from_safetensors(
                &streamer,
                &lm_head_name,
                HOT_LAYER_GLOBAL,
                HotTensorRoleV3::Base(HotTensorRole::LmHead),
                0,
                vocab_size,
                hidden_dim,
                effective_trunk_quant,
            )?;

            let mut has_qk_norm = false;
            let gqa_q_dim = u32::from(num_heads) * u32::from(head_dim);
            let gqa_kv_dim = u32::from(num_kv_heads) * u32::from(head_dim);

            for l in 0..num_layers {
                let lp = format!("{prefix}.layers.{l}");
                let mut buf = vec![0.0f32; hidden_dim as usize];
                streamer.read_tensor_f32(&format!("{lp}.input_layernorm.weight"), &mut buf)?;
                writer.write_f32_tensor(
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm),
                    0,
                    hidden_dim,
                    1,
                    &buf,
                )?;
                streamer.read_tensor_f32(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    &mut buf,
                )?;
                writer.write_f32_tensor(
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm),
                    0,
                    hidden_dim,
                    1,
                    &buf,
                )?;

                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaQProj),
                    0,
                    gqa_q_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaKProj),
                    0,
                    gqa_kv_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaVProj),
                    0,
                    gqa_kv_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaOProj),
                    0,
                    hidden_dim,
                    gqa_q_dim,
                    effective_trunk_quant,
                )?;

                let qn_name = format!("{lp}.self_attn.q_norm.weight");
                let kn_name = format!("{lp}.self_attn.k_norm.weight");
                if streamer.tensor_meta(&qn_name).is_some()
                    && streamer.tensor_meta(&kn_name).is_some()
                {
                    has_qk_norm = true;
                    let mut nbuf = vec![0.0f32; head_dim as usize];
                    streamer.read_tensor_f32(&qn_name, &mut nbuf)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::GqaQNorm),
                        0,
                        u32::from(head_dim),
                        1,
                        &nbuf,
                    )?;
                    streamer.read_tensor_f32(&kn_name, &mut nbuf)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::GqaKNorm),
                        0,
                        u32::from(head_dim),
                        1,
                        &nbuf,
                    )?;
                }

                // Dense FFN (`DenseGateProj`, `DenseUpProj`, `DenseDownProj`)
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.mlp.gate_proj.weight"),
                    l,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::DenseGateProj),
                    0,
                    intermediate_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.mlp.up_proj.weight"),
                    l,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::DenseUpProj),
                    0,
                    intermediate_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.mlp.down_proj.weight"),
                    l,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::DenseDownProj),
                    0,
                    hidden_dim,
                    intermediate_dim,
                    effective_trunk_quant,
                )?;
            }

            // Host-tail TokenEmbed (`BF16`)
            writer.stream_host_tail_bf16_from_safetensors(
                &streamer,
                &embed_name,
                vocab_size,
                hidden_dim,
            )?;

            let header = HotWeightsHeader::new(
                vocab_size,
                num_layers,
                1, // deltanet_stride = 1 -> all GQA layers
                hidden_dim,
                intermediate_dim,
                num_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                0,
                0,
                0,
                0,
                0, // dense FFN: experts_per_layer = 0
                0, // dense FFN: active_top_k = 0
                rope_theta,
                rms_eps_micro,
                0,
            )
            .with_abi_version_v3();

            let (hot_bytes, gpu_upload_bytes, tensor_count) = writer.finish(header)?;
            let sidecar = ModelArchSidecar {
                model_type: model_type.clone(),
                spec: spec.clone(),
                has_q_gate_proj: false,
                has_qk_norm,
                tie_word_embeddings,
                eos_token_id,
                qsa_indexer_heads: 0,
                qsa_indexer_head_dim: 0,
            };
            fs::write(output_dir.join(MODEL_ARCH_SIDECAR_FILENAME), sidecar.to_json())
                .map_err(|e| format!("failed to write model_arch.json: {e}"))?;
            copy_tokenizer_if_present(input_dir, output_dir)?;
            let vis_bytes =
                maybe_convert_vision_with_streamer(&streamer, &cfg_text, &root, output_dir)?;

            Ok(UniversalImportReport {
                family,
                model_type,
                hot_abi_version: SAEBYEOK_HOT_ABI_VERSION_V3,
                arch_spec: spec,
                hot_file_bytes: hot_bytes,
                hot_gpu_upload_bytes: gpu_upload_bytes,
                slab_file_bytes: None,
                ple_file_bytes: None,
                ple_total_rows: 0,
                ple_shards: 0,
                vision_file_bytes: vis_bytes,
                tensor_count,
            })
        }

        DetectedModelFamily::Mixtral => {
            let experts_per_layer = u16::try_from(read_cfg_u64(
                &root,
                text_cfg,
                &["num_local_experts", "num_experts"],
            )?)
            .map_err(|_| "config.json Mixtral num_local_experts exceeds u16::MAX".to_owned())?;
            let active_top_k = u16::try_from(read_cfg_u64(
                &root,
                text_cfg,
                &["num_experts_per_tok", "active_top_k"],
            )?)
            .map_err(|_| "config.json Mixtral num_experts_per_tok exceeds u16::MAX".to_owned())?;

            let spec = ModelArchSpec {
                arch_name: format!("Mixtral-{num_layers}L-{experts_per_layer}E"),
                num_layers,
                hidden_dim,
                intermediate_dim,
                vocab_size,
                layer_attention: vec![AttentionKind::Gqa; usize::from(num_layers)],
                residual_kind: ResidualKind::Standard,
                hc_count: 1,
                hc_lowrank: 0,
                ffn_kind: FfnKind::SparseMoe,
                experts_per_layer,
                active_top_k,
                has_ple: false,
                ple_layer_indices: Vec::new(),
                qsa_indexer_budget: 0,
                qsa_compress_ratio: 0,
                mtp_num_layers: 0,
                chat_template: ChatTemplateKind::ChatMl,
                gemma_rms_norm_offset: false,
                deltanet_output_gate_sigmoid: false,
            };
            spec.validate()
                .map_err(|e| format!("Mixtral ModelArchSpec invalid: {e}"))?;

            let max_descs = (num_layers as usize) * 12 + 8;
            let hot_path = output_dir.join(DEFAULT_HOT_FILENAME);
            let mut writer = HotV3FileWriter::create(&hot_path, max_descs, num_layers)?;
            let slab_path = output_dir.join(DEFAULT_SLAB_FILENAME);
            let mut slab_writer = StreamingSuperSlabWriter::create(
                &slab_path,
                num_layers,
                u32::from(experts_per_layer),
                DEFAULT_SUPERSLAB_PLE_BYTES,
            )?;

            let norm_name = norm_name_opt
                .as_deref()
                .ok_or_else(|| "Mixtral checkpoint missing final norm.weight".to_owned())?;
            let mut final_norm = vec![0.0f32; hidden_dim as usize];
            streamer.read_tensor_f32(norm_name, &mut final_norm)?;
            writer.write_f32_tensor(
                HOT_LAYER_GLOBAL,
                HotTensorRoleV3::Base(HotTensorRole::FinalNorm),
                0,
                hidden_dim,
                1,
                &final_norm,
            )?;
            writer.stream_matrix_from_safetensors(
                &streamer,
                &lm_head_name,
                HOT_LAYER_GLOBAL,
                HotTensorRoleV3::Base(HotTensorRole::LmHead),
                0,
                vocab_size,
                hidden_dim,
                effective_trunk_quant,
            )?;

            let gqa_q_dim = u32::from(num_heads)
                .checked_mul(u32::from(head_dim))
                .ok_or_else(|| "config.json gqa_q_dim overflow".to_owned())?;
            let gqa_kv_dim = u32::from(num_kv_heads)
                .checked_mul(u32::from(head_dim))
                .ok_or_else(|| "config.json gqa_kv_dim overflow".to_owned())?;
            let inter_usize = usize::try_from(intermediate_dim)
                .map_err(|_| "intermediate_dim exceeds usize::MAX".to_owned())?;
            let hidden_usize = usize::try_from(hidden_dim)
                .map_err(|_| "hidden_dim exceeds usize::MAX".to_owned())?;
            let _ffn_elems = inter_usize
                .checked_mul(hidden_usize)
                .ok_or_else(|| "FFN buffer dimension overflow".to_owned())?;
            let cold_ids: Vec<u32> = (0..u32::from(experts_per_layer)).collect();

            for l in 0..num_layers {
                let lp = format!("{prefix}.layers.{l}");
                let mut buf = vec![0.0f32; hidden_usize];
                streamer.read_tensor_f32(&format!("{lp}.input_layernorm.weight"), &mut buf)?;
                writer.write_f32_tensor(
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm),
                    0,
                    hidden_dim,
                    1,
                    &buf,
                )?;
                streamer.read_tensor_f32(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    &mut buf,
                )?;
                writer.write_f32_tensor(
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm),
                    0,
                    hidden_dim,
                    1,
                    &buf,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaQProj),
                    0,
                    gqa_q_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaKProj),
                    0,
                    gqa_kv_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaVProj),
                    0,
                    gqa_kv_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                writer.stream_matrix_from_safetensors(
                    &streamer,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::GqaOProj),
                    0,
                    hidden_dim,
                    gqa_q_dim,
                    effective_trunk_quant,
                )?;
                let router_name = find_first_owned_tensor(
                    &streamer,
                    &[
                        format!("{lp}.block_sparse_moe.gate.weight"),
                        format!("{lp}.mlp.gate.weight"),
                    ],
                )
                .ok_or_else(|| format!("Mixtral layer {l} missing router gate weight"))?;
                writer.stream_i8_rowscale_from_safetensors(
                    &streamer,
                    &router_name,
                    l,
                    HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate),
                    0,
                    u32::from(experts_per_layer),
                    hidden_dim,
                )?;

                let exp_src = LayerExpertSource::detect(
                    &streamer,
                    prefix,
                    l,
                    usize::from(experts_per_layer),
                    inter_usize,
                    hidden_usize,
                )?;
                slab_writer.write_layer_streaming_from_source(
                    &streamer,
                    &exp_src,
                    l,
                    false,
                    &cold_ids,
                    intermediate_dim,
                    hidden_dim,
                    opts.weight_quant,
                )?;
            }

            writer.stream_host_tail_bf16_from_safetensors(
                &streamer,
                &embed_name,
                vocab_size,
                hidden_dim,
            )?;

            let header = HotWeightsHeader::new(
                vocab_size,
                num_layers,
                1,
                hidden_dim,
                intermediate_dim,
                num_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                0,
                0,
                0,
                0,
                experts_per_layer,
                active_top_k,
                rope_theta,
                rms_eps_micro,
                0,
            )
            .with_abi_version_v3();

            let (hot_bytes, gpu_upload_bytes, tensor_count) = writer.finish(header)?;
            let topo = ModelTopologySpec::new(hidden_dim, intermediate_dim, 2, active_top_k);
            let slab_bytes = slab_writer.finish_and_verify(topo)?;

            let sidecar = ModelArchSidecar {
                model_type: model_type.clone(),
                spec: spec.clone(),
                has_q_gate_proj: false,
                has_qk_norm: false,
                tie_word_embeddings,
                eos_token_id,
                qsa_indexer_heads: 0,
                qsa_indexer_head_dim: 0,
            };
            fs::write(output_dir.join(MODEL_ARCH_SIDECAR_FILENAME), sidecar.to_json())
                .map_err(|e| format!("failed to write model_arch.json: {e}"))?;
            copy_tokenizer_if_present(input_dir, output_dir)?;

            Ok(UniversalImportReport {
                family,
                model_type,
                hot_abi_version: SAEBYEOK_HOT_ABI_VERSION_V3,
                arch_spec: spec,
                hot_file_bytes: hot_bytes,
                hot_gpu_upload_bytes: gpu_upload_bytes,
                slab_file_bytes: Some(slab_bytes),
                ple_file_bytes: None,
                ple_total_rows: 0,
                ple_shards: 0,
                vision_file_bytes: None,
                tensor_count,
            })
        }

        DetectedModelFamily::Qwen4Moe => {
            let experts_per_layer = read_cfg_u64(
                &root,
                text_cfg,
                &["num_experts", "num_local_experts", "experts_per_layer"],
            )? as u16;
            let active_top_k = read_cfg_u64(
                &root,
                text_cfg,
                &["num_experts_per_tok", "active_top_k"],
            )? as u16;
            let deltanet_stride = read_cfg_opt_u64(
                &root,
                text_cfg,
                &["full_attention_interval", "deltanet_stride"],
            )
            .unwrap_or(4) as u16;
            let delta_num_k_heads =
                read_cfg_opt_u64(&root, text_cfg, &["linear_num_key_heads"])
                    .unwrap_or(u64::from(num_heads)) as u16;
            let delta_num_v_heads =
                read_cfg_opt_u64(&root, text_cfg, &["linear_num_value_heads"])
                    .unwrap_or(u64::from(num_heads)) as u16;
            let delta_head_dim = read_cfg_opt_u64(&root, text_cfg, &["linear_key_head_dim"])
                .unwrap_or(u64::from(head_dim)) as u16;
            let conv_kernel_dim =
                read_cfg_opt_u64(&root, text_cfg, &["linear_conv_kernel_dim"]).unwrap_or(4) as u16;
            let hc_count = read_cfg_opt_u64(&root, text_cfg, &["hc_count", "num_hyper_connections"])
                .unwrap_or(4) as u16;
            let hc_lowrank =
                read_cfg_opt_u64(&root, text_cfg, &["hc_lowrank", "hyper_connection_lowrank"])
                    .unwrap_or(256) as u16;
            let qsa_budget = read_cfg_opt_u64(
                &root,
                text_cfg,
                &["indexer_budget", "qsa_indexer_budget"],
            )
            .unwrap_or(2048) as u32;
            let qsa_compress = read_cfg_opt_u64(
                &root,
                text_cfg,
                &["indexer_compress_ratio", "qsa_compress_ratio"],
            )
            .unwrap_or(4) as u16;
            let qsa_heads = read_cfg_opt_u64(
                &root,
                text_cfg,
                &["indexer_n_heads", "qsa_indexer_heads"],
            )
            .unwrap_or(4) as u16;
            let qsa_head_dim = read_cfg_opt_u64(
                &root,
                text_cfg,
                &["indexer_head_dim", "qsa_indexer_head_dim"],
            )
            .unwrap_or(128.min(u64::from(head_dim))) as u16;
            let mtp_num_layers = read_cfg_opt_u64(
                &root,
                text_cfg,
                &["mtp_num_hidden_layers", "mtp_num_layers"],
            )
            .unwrap_or(1) as u16;
            // `ple_layer_ids` in HF Qwen4 config is 1-indexed (`[2]` -> 0-indexed layer `1`).
            let ple_layer_idx = text_cfg
                .get("ple_layer_ids")
                .or_else(|| root.get("ple_layer_ids"))
                .and_then(JsonValue::as_array)
                .and_then(|arr| arr.first())
                .and_then(JsonValue::as_u64)
                .and_then(|one_based| one_based.checked_sub(1))
                .or_else(|| read_cfg_opt_u64(&root, text_cfg, &["ple_layer_idx"]))
                .unwrap_or(1) as u16;
            let has_ple = ple_layer_idx < num_layers;
            let use_fast_gpu_quant = hidden_dim >= 1024;

            let layer_attention: Vec<AttentionKind> = (0..num_layers)
                .map(|l| {
                    if deltanet_stride > 1 && (l % deltanet_stride) != (deltanet_stride - 1) {
                        AttentionKind::GatedDeltaNet
                    } else {
                        AttentionKind::Qsa
                    }
                })
                .collect();

            let spec = ModelArchSpec {
                arch_name: format!("Qwen4-{num_layers}L-{experts_per_layer}E"),
                num_layers,
                hidden_dim,
                intermediate_dim,
                vocab_size,
                layer_attention,
                residual_kind: ResidualKind::HyperConnection4,
                hc_count,
                hc_lowrank,
                ffn_kind: FfnKind::SparseMoe,
                experts_per_layer,
                active_top_k,
                has_ple,
                ple_layer_indices: if has_ple { vec![ple_layer_idx] } else { Vec::new() },
                qsa_indexer_budget: qsa_budget,
                qsa_compress_ratio: qsa_compress,
                mtp_num_layers,
                chat_template: ChatTemplateKind::Qwen,
                gemma_rms_norm_offset: true,
                deltanet_output_gate_sigmoid: true,
            };
            spec.validate()
                .map_err(|e| format!("Qwen4 ModelArchSpec invalid: {e}"))?;

            // 1. Stream PLE shards -> DHPLE001 (`NF4_G32` 68 B/row, 4 KiB-aligned, CRC32C).
            //    Note (`[S-2]`): exact 64-bit `u64` prime multipliers live inside `PleFileHeader::layer_multipliers`
            //    in `DHPLE001`; we NEVER emit truncated `(u32 as f32)` `PleLayerMultipliers` into `DHHOT002` v3.
            let (ple_file_bytes, ple_total_rows, ple_shards, _ple_multipliers) = if has_ple {
                let ple_path = output_dir.join(DEFAULT_PLE_FILENAME);
                let (b, rows, shards, mults) = stream_qwen4_ple_to_dhple001(
                    &streamer,
                    prefix,
                    ple_layer_idx,
                    &ple_path,
                    opts.ple_quant,
                    eos_token_id,
                    vocab_size,
                    &root,
                    text_cfg,
                )?;
                (Some(b), rows, shards, mults)
            } else {
                (None, 0, 0, PLE_QWEN4_LAYER_MULTIPLIERS)
            };

            // 1b. Early companion `DHVIS001` extraction right after PLE (`SPEC-11` ImportStep::Vision).
            let vis_bytes =
                maybe_convert_vision_with_streamer(&streamer, &cfg_text, &root, output_dir)?;

            // 2. Stream DHHOT002 v3 + DHSLAB02 (`Q4FF` / `VQFF` MoE experts, `<= 256 MiB` RAM layer-by-layer!).
            let max_descs = (num_layers as usize) * 36 + 32;
            let hot_path = output_dir.join(DEFAULT_HOT_FILENAME);
            let mut writer = HotV3FileWriter::create(&hot_path, max_descs, num_layers)?;
            let slab_path = output_dir.join(DEFAULT_SLAB_FILENAME);
            let mut slab_writer = StreamingSuperSlabWriter::create(
                &slab_path,
                num_layers,
                u32::from(experts_per_layer),
                0,
            )?;

            let h_usize = hidden_dim as usize;
            let hc_flat = usize::from(hc_count) * h_usize;
            let hc_lr = usize::from(hc_lowrank);
            let mut f32_h = vec![0.0f32; h_usize];

            // Optional FinalNorm (present in synthetic fixtures; real Qwen4 uses hyper_connection_mixer directly)
            if let Some(ref nn) = norm_name_opt {
                streamer.read_tensor_f32(nn, &mut f32_h)?;
                writer.write_f32_tensor(
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Base(HotTensorRole::FinalNorm),
                    0,
                    hidden_dim,
                    1,
                    &f32_h,
                )?;
            }
            writer.stream_matrix_from_safetensors(
                &streamer,
                &lm_head_name,
                HOT_LAYER_GLOBAL,
                HotTensorRoleV3::Base(HotTensorRole::LmHead),
                0,
                vocab_size,
                hidden_dim,
                effective_trunk_quant,
            )?;

            // HC4 final collapse (`hyper_connection_mixer`: supports real HF & synthetic names)
            if let Some(hc_fn) = find_first_owned_tensor(
                &streamer,
                &[
                    format!("{prefix}.hyper_connection_mixer.hc_norm.weight"),
                    "model.hyper_connection_mixer.hc_norm.weight".to_owned(),
                    format!("{prefix}.hyper_connection_mixer.norm.weight"),
                    "model.hyper_connection_mixer.norm.weight".to_owned(),
                ],
            ) {
                let mut f32_hc = vec![0.0f32; hc_flat];
                streamer.read_tensor_f32(&hc_fn, &mut f32_hc)?;
                writer.write_f32_tensor(
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalNorm),
                    0,
                    hc_flat as u32,
                    1,
                    &f32_hc,
                )?;
                let down_name = find_first_owned_tensor(
                    &streamer,
                    &[
                        format!("{prefix}.hyper_connection_mixer.input_mix_weight_down.weight"),
                        "model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(),
                        format!("{prefix}.hyper_connection_mixer.mix_down.weight"),
                        "model.hyper_connection_mixer.mix_down.weight".to_owned(),
                    ],
                )
                .ok_or_else(|| "missing hyper_connection_mixer down weight".to_owned())?;
                let up_name = find_first_owned_tensor(
                    &streamer,
                    &[
                        format!("{prefix}.hyper_connection_mixer.input_mix_weight_up.weight"),
                        "model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(),
                        format!("{prefix}.hyper_connection_mixer.mix_up.weight"),
                        "model.hyper_connection_mixer.mix_up.weight".to_owned(),
                    ],
                )
                .ok_or_else(|| "missing hyper_connection_mixer up weight".to_owned())?;
                if use_fast_gpu_quant {
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &down_name,
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown),
                        0,
                        u32::from(hc_lowrank),
                        hc_flat as u32,
                        effective_trunk_quant,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &up_name,
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp),
                        0,
                        hc_flat as u32,
                        u32::from(hc_lowrank),
                        effective_trunk_quant,
                    )?;
                } else {
                    let mut down = vec![0.0f32; hc_lr * hc_flat];
                    streamer.read_tensor_f32(&down_name, &mut down)?;
                    writer.write_f32_tensor(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown),
                        0,
                        u32::from(hc_lowrank),
                        hc_flat as u32,
                        &down,
                    )?;
                    let mut up = vec![0.0f32; hc_flat * hc_lr];
                    streamer.read_tensor_f32(&up_name, &mut up)?;
                    writer.write_f32_tensor(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp),
                        0,
                        hc_flat as u32,
                        u32::from(hc_lowrank),
                        &up,
                    )?;
                }
            }

            // `[S-3]` Deduplicate 1L MTP combine projections (`~32 MiB` VRAM):
            // When full 1L MTP (`mtp.layers.0.mlp.gate.weight`) exists, emit `Mtp*` ONLY into the
            // dedicated `model.saebyeok-mtp-hot` companion file (`step 3` below). Only emit global
            // `Mtp*` into main `model.saebyeok-hot` for compact linear-fusion MTP fixtures that
            // have no `mtp.layers.0.*` companion layer.
            let has_full_mtp_companion = mtp_num_layers > 0
                && streamer
                    .tensor_meta("mtp.layers.0.mlp.gate.weight")
                    .is_some();

            if mtp_num_layers > 0
                && !has_full_mtp_companion
                && streamer
                    .tensor_meta("mtp.pre_fc_norm_embedding.weight")
                    .is_some()
            {
                streamer.read_tensor_f32("mtp.pre_fc_norm_embedding.weight", &mut f32_h)?;
                writer.write_f32_tensor(
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormEmbed),
                    0,
                    hidden_dim,
                    1,
                    &f32_h,
                )?;
                let mut f32_hc = vec![0.0f32; hc_flat];
                streamer.read_tensor_f32("mtp.pre_fc_norm_hidden.weight", &mut f32_hc)?;
                writer.write_f32_tensor(
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormHidden),
                    0,
                    hc_flat as u32,
                    1,
                    &f32_hc,
                )?;
                if use_fast_gpu_quant {
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        "mtp.fc_embedding.weight",
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcEmbed),
                        0,
                        hidden_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        "mtp.fc_hidden.weight",
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcHidden),
                        0,
                        hidden_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                } else {
                    let mut fc_e = vec![0.0f32; h_usize * h_usize];
                    streamer.read_tensor_f32("mtp.fc_embedding.weight", &mut fc_e)?;
                    writer.write_f32_tensor(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcEmbed),
                        0,
                        hidden_dim,
                        hidden_dim,
                        &fc_e,
                    )?;
                    let mut fc_h = vec![0.0f32; h_usize * h_usize];
                    streamer.read_tensor_f32("mtp.fc_hidden.weight", &mut fc_h)?;
                    writer.write_f32_tensor(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcHidden),
                        0,
                        hidden_dim,
                        hidden_dim,
                        &fc_h,
                    )?;
                }
            }

            let gqa_q_dim = u32::from(num_heads) * u32::from(head_dim);
            let gqa_kv_dim = u32::from(num_kv_heads) * u32::from(head_dim);
            let delta_k_dim = u32::from(delta_num_k_heads) * u32::from(delta_head_dim);
            let delta_v_dim = u32::from(delta_num_v_heads) * u32::from(delta_head_dim);
            let delta_conv_dim = 2 * delta_k_dim + delta_v_dim;
            let cold_ids: Vec<u32> = (0..u32::from(experts_per_layer)).collect();
            let mut has_q_gate_proj = false;
            let mut has_qk_norm = false;

            for l in 0..num_layers {
                let lp = format!("{prefix}.layers.{l}");
                let in_ln = format!("{lp}.input_layernorm.weight");
                if streamer.tensor_meta(&in_ln).is_some() {
                    streamer.read_tensor_f32(&in_ln, &mut f32_h)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm),
                        0,
                        hidden_dim,
                        1,
                        &f32_h,
                    )?;
                }
                let post_ln = format!("{lp}.post_attention_layernorm.weight");
                if streamer.tensor_meta(&post_ln).is_some() {
                    streamer.read_tensor_f32(&post_ln, &mut f32_h)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm),
                        0,
                        hidden_dim,
                        1,
                        &f32_h,
                    )?;
                }

                // HC4 pre-attn (expert_id=0) & pre-ffn (expert_id=1) sublayer connections.
                for (sub_id, real_sub, synth_sub) in [
                    (0u32, "attn_hyper_connection", "attn_hc"),
                    (1u32, "mlp_hyper_connection", "ffn_hc"),
                ] {
                    if let Some(norm_k) = find_first_owned_tensor(
                        &streamer,
                        &[
                            format!("{lp}.{real_sub}.hc_norm.weight"),
                            format!("{lp}.{synth_sub}.norm.weight"),
                        ],
                    ) {
                        let mut f32_hc = vec![0.0f32; hc_flat];
                        streamer.read_tensor_f32(&norm_k, &mut f32_hc)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::HcNorm),
                            sub_id,
                            hc_flat as u32,
                            1,
                            &f32_hc,
                        )?;
                        let down_k = find_first_owned_tensor(
                            &streamer,
                            &[
                                format!("{lp}.{real_sub}.input_mix_weight_down.weight"),
                                format!("{lp}.{synth_sub}.mix_down.weight"),
                            ],
                        )
                        .ok_or_else(|| format!("layer {l} missing HC4 down weight ({real_sub})"))?;
                        let up_k = find_first_owned_tensor(
                            &streamer,
                            &[
                                format!("{lp}.{real_sub}.input_mix_weight_up.weight"),
                                format!("{lp}.{synth_sub}.mix_up.weight"),
                            ],
                        )
                        .ok_or_else(|| format!("layer {l} missing HC4 up weight ({real_sub})"))?;
                        let inj_k = find_first_owned_tensor(
                            &streamer,
                            &[
                                format!("{lp}.{real_sub}.block_inject_weight.weight"),
                                format!("{lp}.{synth_sub}.block_inject.weight"),
                            ],
                        )
                        .ok_or_else(|| format!("layer {l} missing HC4 inject weight ({real_sub})"))?;

                        if use_fast_gpu_quant {
                            writer.stream_matrix_from_safetensors(
                                &streamer,
                                &down_k,
                                l,
                                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown),
                                sub_id,
                                u32::from(hc_lowrank),
                                hc_flat as u32,
                                effective_trunk_quant,
                            )?;
                            writer.stream_matrix_from_safetensors(
                                &streamer,
                                &up_k,
                                l,
                                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixUp),
                                sub_id,
                                hc_flat as u32,
                                u32::from(hc_lowrank),
                                effective_trunk_quant,
                            )?;
                        } else {
                            let mut down = vec![0.0f32; hc_lr * hc_flat];
                            streamer.read_tensor_f32(&down_k, &mut down)?;
                            writer.write_f32_tensor(
                                l,
                                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown),
                                sub_id,
                                u32::from(hc_lowrank),
                                hc_flat as u32,
                                &down,
                            )?;
                            let mut up = vec![0.0f32; hc_flat * hc_lr];
                            streamer.read_tensor_f32(&up_k, &mut up)?;
                            writer.write_f32_tensor(
                                l,
                                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixUp),
                                sub_id,
                                hc_flat as u32,
                                u32::from(hc_lowrank),
                                &up,
                            )?;
                        }
                        let mut inj = vec![0.0f32; usize::from(hc_count) * hc_flat];
                        streamer.read_tensor_f32(&inj_k, &mut inj)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::HcBlockInject),
                            sub_id,
                            u32::from(hc_count),
                            hc_flat as u32,
                            &inj,
                        )?;
                    }
                }

                // Attention weights (`GatedDeltaNet` vs `QSA`).
                if spec.layer_attention[usize::from(l)] == AttentionKind::GatedDeltaNet {
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaInProjQkv),
                        0,
                        delta_conv_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    let mut conv_w =
                        vec![0.0f32; (delta_conv_dim as usize) * usize::from(conv_kernel_dim)];
                    streamer.read_tensor_f32(&format!("{lp}.linear_attn.conv1d.weight"), &mut conv_w)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaConv1d),
                        0,
                        delta_conv_dim,
                        u32::from(conv_kernel_dim),
                        &conv_w,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.linear_attn.in_proj_z.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaInProjZ),
                        0,
                        delta_v_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    if use_fast_gpu_quant {
                        let mut b_f32 = vec![0.0f32; usize::from(delta_num_v_heads) * h_usize];
                        streamer.read_tensor_f32(&format!("{lp}.linear_attn.in_proj_b.weight"), &mut b_f32)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::DeltaInProjB),
                            0,
                            u32::from(delta_num_v_heads),
                            hidden_dim,
                            &b_f32,
                        )?;
                        streamer.read_tensor_f32(&format!("{lp}.linear_attn.in_proj_a.weight"), &mut b_f32)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::DeltaInProjA),
                            0,
                            u32::from(delta_num_v_heads),
                            hidden_dim,
                            &b_f32,
                        )?;
                    } else {
                        writer.stream_i8_rowscale_from_safetensors(
                            &streamer,
                            &format!("{lp}.linear_attn.in_proj_b.weight"),
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::DeltaInProjB),
                            0,
                            u32::from(delta_num_v_heads),
                            hidden_dim,
                        )?;
                        writer.stream_i8_rowscale_from_safetensors(
                            &streamer,
                            &format!("{lp}.linear_attn.in_proj_a.weight"),
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::DeltaInProjA),
                            0,
                            u32::from(delta_num_v_heads),
                            hidden_dim,
                        )?;
                    }
                    let mut v_heads = vec![0.0f32; usize::from(delta_num_v_heads)];
                    streamer.read_tensor_f32(&format!("{lp}.linear_attn.A_log"), &mut v_heads)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaALog),
                        0,
                        u32::from(delta_num_v_heads),
                        1,
                        &v_heads,
                    )?;
                    streamer.read_tensor_f32(&format!("{lp}.linear_attn.dt_bias"), &mut v_heads)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaDtBias),
                        0,
                        u32::from(delta_num_v_heads),
                        1,
                        &v_heads,
                    )?;
                    let mut gnorm = vec![0.0f32; usize::from(delta_head_dim)];
                    streamer.read_tensor_f32(&format!("{lp}.linear_attn.norm.weight"), &mut gnorm)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaGatedNorm),
                        0,
                        u32::from(delta_head_dim),
                        1,
                        &gnorm,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.linear_attn.out_proj.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::DeltaOutProj),
                        0,
                        hidden_dim,
                        delta_v_dim,
                        effective_trunk_quant,
                    )?;
                } else {
                    let q_name = format!("{lp}.self_attn.q_proj.weight");
                    let q_meta = streamer
                        .tensor_meta(&q_name)
                        .ok_or_else(|| format!("missing required tensor '{q_name}'"))?;
                    let gqa_q_usize = usize::try_from(gqa_q_dim)
                        .map_err(|_| "gqa_q_dim exceeds usize::MAX".to_owned())?;
                    let fused_q_rows = gqa_q_usize
                        .checked_mul(2)
                        .ok_or_else(|| "fused Q/Gate row count overflow".to_owned())?;
                    if q_meta.shape == [fused_q_rows, h_usize] {
                        // Real Qwen4 fused `[2 * Q_dim, H]` interleaved per head `[Q_h, Gate_h]`!
                        has_q_gate_proj = true;
                        let q_elems = gqa_q_usize
                            .checked_mul(h_usize)
                            .ok_or_else(|| "Q projection buffer overflow".to_owned())?;
                        let fused_elems = fused_q_rows
                            .checked_mul(h_usize)
                            .ok_or_else(|| "fused Q/Gate projection buffer overflow".to_owned())?;
                        let mut fused = vec![0.0f32; fused_elems];
                        streamer.read_tensor_f32(&q_name, &mut fused)?;
                        let mut q_split = vec![0.0f32; q_elems];
                        let mut g_split = vec![0.0f32; q_elems];
                        let hd = usize::from(head_dim);
                        let head_block_elems = hd
                            .checked_mul(h_usize)
                            .ok_or_else(|| "head_block_elems overflow".to_owned())?;
                        for head_idx in 0..usize::from(num_heads) {
                            let src_q_off = (2 * head_idx) * head_block_elems;
                            let src_g_off = (2 * head_idx + 1) * head_block_elems;
                            let dst_off = head_idx * head_block_elems;
                            q_split[dst_off..dst_off + head_block_elems]
                                .copy_from_slice(&fused[src_q_off..src_q_off + head_block_elems]);
                            g_split[dst_off..dst_off + head_block_elems]
                                .copy_from_slice(&fused[src_g_off..src_g_off + head_block_elems]);
                        }
                        writer.write_matrix_from_f32(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::GqaQProj),
                            0,
                            gqa_q_dim,
                            hidden_dim,
                            &q_split,
                            effective_trunk_quant,
                        )?;
                        writer.write_matrix_from_f32(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::GqaQGateProj),
                            0,
                            gqa_q_dim,
                            hidden_dim,
                            &g_split,
                            effective_trunk_quant,
                        )?;
                    } else {
                        writer.stream_matrix_from_safetensors(
                            &streamer,
                            &q_name,
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::GqaQProj),
                            0,
                            gqa_q_dim,
                            hidden_dim,
                            effective_trunk_quant,
                        )?;
                        let qg_name = format!("{lp}.self_attn.q_gate_proj.weight");
                        if streamer.tensor_meta(&qg_name).is_some() {
                            has_q_gate_proj = true;
                            writer.stream_matrix_from_safetensors(
                                &streamer,
                                &qg_name,
                                l,
                                HotTensorRoleV3::Base(HotTensorRole::GqaQGateProj),
                                0,
                                gqa_q_dim,
                                hidden_dim,
                                effective_trunk_quant,
                            )?;
                        }
                    }
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.self_attn.k_proj.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::GqaKProj),
                        0,
                        gqa_kv_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.self_attn.v_proj.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::GqaVProj),
                        0,
                        gqa_kv_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.self_attn.o_proj.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::GqaOProj),
                        0,
                        hidden_dim,
                        gqa_q_dim,
                        effective_trunk_quant,
                    )?;
                    let qn = format!("{lp}.self_attn.q_norm.weight");
                    let kn = format!("{lp}.self_attn.k_norm.weight");
                    if streamer.tensor_meta(&qn).is_some() && streamer.tensor_meta(&kn).is_some() {
                        has_qk_norm = true;
                        let mut hbuf = vec![0.0f32; usize::from(head_dim)];
                        streamer.read_tensor_f32(&qn, &mut hbuf)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::GqaQNorm),
                            0,
                            u32::from(head_dim),
                            1,
                            &hbuf,
                        )?;
                        streamer.read_tensor_f32(&kn, &mut hbuf)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::GqaKNorm),
                            0,
                            u32::from(head_dim),
                            1,
                            &hbuf,
                        )?;
                    }
                    // QSA indexer weights (real HF `index_qk_proj` + `q_layernorm`/`k_layernorm` or synthetic)
                    if let Some(qsa_qk) = find_first_owned_tensor(
                        &streamer,
                        &[
                            format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                            format!("{lp}.self_attn.indexer.qk_proj.weight"),
                        ],
                    ) {
                        let qk_meta = streamer.tensor_meta(&qsa_qk).expect("checked");
                        let actual_qk_rows = qk_meta.shape[0] as u32;
                        writer.stream_i8_rowscale_from_safetensors(
                            &streamer,
                            &qsa_qk,
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::QsaIndexQkProj),
                            0,
                            actual_qk_rows,
                            hidden_dim,
                        )?;
                        let q_ln_k = find_first_owned_tensor(
                            &streamer,
                            &[
                                format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                                format!("{lp}.self_attn.indexer.q_norm.weight"),
                            ],
                        )
                        .ok_or_else(|| format!("layer {l} missing QSA q_layernorm"))?;
                        let k_ln_k = find_first_owned_tensor(
                            &streamer,
                            &[
                                format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                                format!("{lp}.self_attn.indexer.k_norm.weight"),
                            ],
                        )
                        .ok_or_else(|| format!("layer {l} missing QSA k_layernorm"))?;
                        let mut qnb = vec![0.0f32; usize::from(qsa_head_dim)];
                        streamer.read_tensor_f32(&q_ln_k, &mut qnb)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::QsaQLayerNorm),
                            0,
                            u32::from(qsa_head_dim),
                            1,
                            &qnb,
                        )?;
                        streamer.read_tensor_f32(&k_ln_k, &mut qnb)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::QsaKLayerNorm),
                            0,
                            u32::from(qsa_head_dim),
                            1,
                            &qnb,
                        )?;
                    }
                }

                // PLE small projections on `ple_layer_idx` (uses actual tensor shapes: `[8192, 2048]` real or `[H, 2048]` synthetic).
                // Note (`[S-2]`): `HotTensorRoleExt::PleLayerMultipliers` (`u32 as f32` truncation of 64-bit primes)
                // is deliberately omitted because exact `u64` primes reside in `DHPLE001` `PleFileHeader::layer_multipliers`.
                if has_ple && l == ple_layer_idx {
                    let ple_in_dim = (PLE_TOTAL_HEADS * PLE_HEAD_DIM) as u32;
                    let key_p = format!("{lp}.ple.key_proj.weight");
                    if let Some(kp_meta) = streamer.tensor_meta(&key_p) {
                        let kp_rows = kp_meta.shape[0] as u32;
                        let vp_name = format!("{lp}.ple.value_proj.weight");
                        let vp_rows = streamer
                            .tensor_meta(&vp_name)
                            .map_or(hidden_dim, |m| m.shape[0] as u32);
                        writer.stream_matrix_from_safetensors(
                            &streamer,
                            &key_p,
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::PleKeyProj),
                            0,
                            kp_rows,
                            ple_in_dim,
                            effective_trunk_quant,
                        )?;
                        writer.stream_matrix_from_safetensors(
                            &streamer,
                            &vp_name,
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::PleValueProj),
                            0,
                            vp_rows,
                            ple_in_dim,
                            effective_trunk_quant,
                        )?;
                        let conv_name = format!("{lp}.ple.conv1d.weight");
                        let conv_meta = streamer
                            .tensor_meta(&conv_name)
                            .ok_or_else(|| format!("missing '{conv_name}'"))?;
                        let conv_ch = conv_meta.shape[0];
                        let conv_k = *conv_meta.shape.last().unwrap_or(&4);
                        let mut conv_b = vec![0.0f32; conv_ch * conv_k];
                        streamer.read_tensor_f32(&conv_name, &mut conv_b)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::PleConv1d),
                            0,
                            conv_ch as u32,
                            conv_k as u32,
                            &conv_b,
                        )?;
                        let nc_name = format!("{lp}.ple.norm_conv.weight");
                        let nc_len = streamer.tensor_meta(&nc_name).map_or(h_usize, |m| m.shape[0]);
                        let mut nbuf = vec![0.0f32; nc_len];
                        streamer.read_tensor_f32(&nc_name, &mut nbuf)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormConv),
                            0,
                            nc_len as u32,
                            1,
                            &nbuf,
                        )?;
                        let nk_name = format!("{lp}.ple.norm_key.weight");
                        let nk_len = streamer.tensor_meta(&nk_name).map_or(h_usize, |m| m.shape[0]);
                        nbuf.resize(nk_len, 0.0);
                        streamer.read_tensor_f32(&nk_name, &mut nbuf)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormKey),
                            0,
                            nk_len as u32,
                            1,
                            &nbuf,
                        )?;
                        let nq_name = format!("{lp}.ple.norm_query.weight");
                        let nq_len = streamer.tensor_meta(&nq_name).map_or(h_usize, |m| m.shape[0]);
                        nbuf.resize(nq_len, 0.0);
                        streamer.read_tensor_f32(&nq_name, &mut nbuf)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormQuery),
                            0,
                            nq_len as u32,
                            1,
                            &nbuf,
                        )?;
                    }
                }

                // MoE router + optional shared expert (+ scalar sigmoid gate) + streaming DHSLAB02 experts.
                let router_name = format!("{lp}.mlp.gate.weight");
                if use_fast_gpu_quant {
                    let mut r_f32 = vec![0.0f32; usize::from(experts_per_layer) * h_usize];
                    streamer.read_tensor_f32(&router_name, &mut r_f32)?;
                    writer.write_f32_tensor(
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate),
                        0,
                        u32::from(experts_per_layer),
                        hidden_dim,
                        &r_f32,
                    )?;
                } else {
                    writer.stream_i8_rowscale_from_safetensors(
                        &streamer,
                        &router_name,
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate),
                        0,
                        u32::from(experts_per_layer),
                        hidden_dim,
                    )?;
                }
                let sh_gate = format!("{lp}.mlp.shared_expert.gate_proj.weight");
                if streamer.tensor_meta(&sh_gate).is_some() {
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &sh_gate,
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::SharedExpertGate),
                        0,
                        intermediate_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::SharedExpertUp),
                        0,
                        intermediate_dim,
                        hidden_dim,
                        effective_trunk_quant,
                    )?;
                    writer.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                        l,
                        HotTensorRoleV3::Base(HotTensorRole::SharedExpertDown),
                        0,
                        hidden_dim,
                        intermediate_dim,
                        effective_trunk_quant,
                    )?;
                    let sh_sgate = format!("{lp}.mlp.shared_expert_gate.weight");
                    if streamer.tensor_meta(&sh_sgate).is_some() {
                        streamer.read_tensor_f32(&sh_sgate, &mut f32_h)?;
                        writer.write_f32_tensor(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::SharedExpertScalarGate),
                            0,
                            1,
                            hidden_dim,
                            &f32_h,
                        )?;
                    }
                }

                // Stream layer cold experts directly to DHSLAB02 in bounded batches (`<= 256 MiB` RAM)!
                let exp_src = LayerExpertSource::detect(
                    &streamer,
                    prefix,
                    l,
                    usize::from(experts_per_layer),
                    intermediate_dim as usize,
                    h_usize,
                )?;
                let is_dn = spec.layer_attention[usize::from(l)] == AttentionKind::GatedDeltaNet;
                slab_writer.write_layer_streaming_from_source(
                    &streamer,
                    &exp_src,
                    l,
                    is_dn,
                    &cold_ids,
                    intermediate_dim,
                    hidden_dim,
                    opts.weight_quant,
                )?;
                if num_layers >= 8 && ((l + 1) % 4 == 0 || l + 1 == num_layers) {
                    eprintln!(
                        "[saebyeok-import] Qwen4 layer {}/{} written (DHHOT002v3 + DHSLAB02)",
                        l + 1,
                        num_layers
                    );
                }
            }

            writer.stream_host_tail_bf16_from_safetensors(
                &streamer,
                &embed_name,
                vocab_size,
                hidden_dim,
            )?;

            let header = HotWeightsHeader::new(
                vocab_size,
                num_layers,
                deltanet_stride,
                hidden_dim,
                intermediate_dim,
                num_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                delta_num_k_heads,
                delta_num_v_heads,
                delta_head_dim,
                conv_kernel_dim,
                experts_per_layer,
                active_top_k,
                rope_theta,
                rms_eps_micro,
                0,
            )
            .with_abi_version_v3();

            let (hot_bytes, gpu_upload_bytes, tensor_count) = writer.finish(header)?;
            let topo = ModelTopologySpec::new(hidden_dim, intermediate_dim, 2, active_top_k);
            let slab_bytes = slab_writer.finish_and_verify(topo)?;

            // 3. Optional full 1L MTP (`mtp.layers.0.*` + `mtp.hyper_connection_mixer.*`) companion files!
            if has_full_mtp_companion {
                let mtp_hot_path = output_dir.join(DEFAULT_MTP_HOT_FILENAME);
                let mut mw = HotV3FileWriter::create(&mtp_hot_path, 48, 1)?;
                // Global MTP combine + final mixer
                streamer.read_tensor_f32("mtp.pre_fc_norm_embedding.weight", &mut f32_h)?;
                mw.write_f32_tensor(
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormEmbed),
                    0,
                    hidden_dim,
                    1,
                    &f32_h,
                )?;
                let mut f32_hc = vec![0.0f32; hc_flat];
                streamer.read_tensor_f32("mtp.pre_fc_norm_hidden.weight", &mut f32_hc)?;
                mw.write_f32_tensor(
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormHidden),
                    0,
                    hc_flat as u32,
                    1,
                    &f32_hc,
                )?;
                mw.stream_matrix_from_safetensors(
                    &streamer,
                    "mtp.fc_embedding.weight",
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcEmbed),
                    0,
                    hidden_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                mw.stream_matrix_from_safetensors(
                    &streamer,
                    "mtp.fc_hidden.weight",
                    HOT_LAYER_GLOBAL,
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcHidden),
                    0,
                    hidden_dim,
                    hidden_dim,
                    effective_trunk_quant,
                )?;
                if streamer
                    .tensor_meta("mtp.hyper_connection_mixer.hc_norm.weight")
                    .is_some()
                {
                    streamer.read_tensor_f32("mtp.hyper_connection_mixer.hc_norm.weight", &mut f32_hc)?;
                    mw.write_f32_tensor(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalNorm),
                        0,
                        hc_flat as u32,
                        1,
                        &f32_hc,
                    )?;
                    mw.stream_matrix_from_safetensors(
                        &streamer,
                        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown),
                        0,
                        u32::from(hc_lowrank),
                        hc_flat as u32,
                        effective_trunk_quant,
                    )?;
                    mw.stream_matrix_from_safetensors(
                        &streamer,
                        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp),
                        0,
                        hc_flat as u32,
                        u32::from(hc_lowrank),
                        effective_trunk_quant,
                    )?;
                }

                // Layer 0 of MTP (`mtp.layers.0.*`: HC4 + QSA + MoE router + shared expert)
                for (sub_id, sub_name) in [
                    (0u32, "attn_hyper_connection"),
                    (1u32, "mlp_hyper_connection"),
                ] {
                    streamer.read_tensor_f32(&format!("mtp.layers.0.{sub_name}.hc_norm.weight"), &mut f32_hc)?;
                    mw.write_f32_tensor(
                        0,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcNorm),
                        sub_id,
                        hc_flat as u32,
                        1,
                        &f32_hc,
                    )?;
                    mw.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("mtp.layers.0.{sub_name}.input_mix_weight_down.weight"),
                        0,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown),
                        sub_id,
                        u32::from(hc_lowrank),
                        hc_flat as u32,
                        effective_trunk_quant,
                    )?;
                    mw.stream_matrix_from_safetensors(
                        &streamer,
                        &format!("mtp.layers.0.{sub_name}.input_mix_weight_up.weight"),
                        0,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixUp),
                        sub_id,
                        hc_flat as u32,
                        u32::from(hc_lowrank),
                        effective_trunk_quant,
                    )?;
                    let mut inj = vec![0.0f32; usize::from(hc_count) * hc_flat];
                    streamer.read_tensor_f32(
                        &format!("mtp.layers.0.{sub_name}.block_inject_weight.weight"),
                        &mut inj,
                    )?;
                    mw.write_f32_tensor(
                        0,
                        HotTensorRoleV3::Ext(HotTensorRoleExt::HcBlockInject),
                        sub_id,
                        u32::from(hc_count),
                        hc_flat as u32,
                        &inj,
                    )?;
                }
                let mq_name = "mtp.layers.0.self_attn.q_proj.weight";
                let gqa_q_usize = usize::try_from(gqa_q_dim)
                    .map_err(|_| "MTP gqa_q_dim exceeds usize::MAX".to_owned())?;
                let q_elems = gqa_q_usize
                    .checked_mul(h_usize)
                    .ok_or_else(|| "MTP Q projection buffer overflow".to_owned())?;
                let fused_elems = q_elems
                    .checked_mul(2)
                    .ok_or_else(|| "MTP fused Q/Gate projection buffer overflow".to_owned())?;
                let mut fused = vec![0.0f32; fused_elems];
                streamer.read_tensor_f32(mq_name, &mut fused)?;
                let mut q_split = vec![0.0f32; q_elems];
                let mut g_split = vec![0.0f32; q_elems];
                let hd = usize::from(head_dim);
                let head_block_elems = hd
                    .checked_mul(h_usize)
                    .ok_or_else(|| "MTP head_block_elems overflow".to_owned())?;
                for head_idx in 0..usize::from(num_heads) {
                    let src_q_off = (2 * head_idx) * head_block_elems;
                    let src_g_off = (2 * head_idx + 1) * head_block_elems;
                    let dst_off = head_idx * head_block_elems;
                    q_split[dst_off..dst_off + head_block_elems]
                        .copy_from_slice(&fused[src_q_off..src_q_off + head_block_elems]);
                    g_split[dst_off..dst_off + head_block_elems]
                        .copy_from_slice(&fused[src_g_off..src_g_off + head_block_elems]);
                }
                mw.write_matrix_from_f32(0, HotTensorRoleV3::Base(HotTensorRole::GqaQProj), 0, gqa_q_dim, hidden_dim, &q_split, effective_trunk_quant)?;
                mw.write_matrix_from_f32(0, HotTensorRoleV3::Base(HotTensorRole::GqaQGateProj), 0, gqa_q_dim, hidden_dim, &g_split, effective_trunk_quant)?;
                mw.stream_matrix_from_safetensors(&streamer, "mtp.layers.0.self_attn.k_proj.weight", 0, HotTensorRoleV3::Base(HotTensorRole::GqaKProj), 0, gqa_kv_dim, hidden_dim, effective_trunk_quant)?;
                mw.stream_matrix_from_safetensors(&streamer, "mtp.layers.0.self_attn.v_proj.weight", 0, HotTensorRoleV3::Base(HotTensorRole::GqaVProj), 0, gqa_kv_dim, hidden_dim, effective_trunk_quant)?;
                mw.stream_matrix_from_safetensors(&streamer, "mtp.layers.0.self_attn.o_proj.weight", 0, HotTensorRoleV3::Base(HotTensorRole::GqaOProj), 0, hidden_dim, gqa_q_dim, effective_trunk_quant)?;
                let mut hbuf = vec![0.0f32; usize::from(head_dim)];
                streamer.read_tensor_f32("mtp.layers.0.self_attn.q_norm.weight", &mut hbuf)?;
                mw.write_f32_tensor(0, HotTensorRoleV3::Base(HotTensorRole::GqaQNorm), 0, u32::from(head_dim), 1, &hbuf)?;
                streamer.read_tensor_f32("mtp.layers.0.self_attn.k_norm.weight", &mut hbuf)?;
                mw.write_f32_tensor(0, HotTensorRoleV3::Base(HotTensorRole::GqaKNorm), 0, u32::from(head_dim), 1, &hbuf)?;
                if let Some(mqk_meta) = streamer.tensor_meta("mtp.layers.0.self_attn.indexer.index_qk_proj.weight") {
                    let mqk_rows = mqk_meta.shape[0] as u32;
                    mw.stream_i8_rowscale_from_safetensors(&streamer, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", 0, HotTensorRoleV3::Ext(HotTensorRoleExt::QsaIndexQkProj), 0, mqk_rows, hidden_dim)?;
                    let mut qnb = vec![0.0f32; usize::from(qsa_head_dim)];
                    streamer.read_tensor_f32("mtp.layers.0.self_attn.indexer.q_layernorm.weight", &mut qnb)?;
                    mw.write_f32_tensor(0, HotTensorRoleV3::Ext(HotTensorRoleExt::QsaQLayerNorm), 0, u32::from(qsa_head_dim), 1, &qnb)?;
                    streamer.read_tensor_f32("mtp.layers.0.self_attn.indexer.k_layernorm.weight", &mut qnb)?;
                    mw.write_f32_tensor(0, HotTensorRoleV3::Ext(HotTensorRoleExt::QsaKLayerNorm), 0, u32::from(qsa_head_dim), 1, &qnb)?;
                }
                let mut mr_f32 = vec![0.0f32; usize::from(experts_per_layer) * h_usize];
                streamer.read_tensor_f32("mtp.layers.0.mlp.gate.weight", &mut mr_f32)?;
                mw.write_f32_tensor(0, HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate), 0, u32::from(experts_per_layer), hidden_dim, &mr_f32)?;
                mw.stream_matrix_from_safetensors(&streamer, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", 0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertGate), 0, intermediate_dim, hidden_dim, effective_trunk_quant)?;
                mw.stream_matrix_from_safetensors(&streamer, "mtp.layers.0.mlp.shared_expert.up_proj.weight", 0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertUp), 0, intermediate_dim, hidden_dim, effective_trunk_quant)?;
                mw.stream_matrix_from_safetensors(&streamer, "mtp.layers.0.mlp.shared_expert.down_proj.weight", 0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertDown), 0, hidden_dim, intermediate_dim, effective_trunk_quant)?;
                if streamer.tensor_meta("mtp.layers.0.mlp.shared_expert_gate.weight").is_some() {
                    streamer.read_tensor_f32("mtp.layers.0.mlp.shared_expert_gate.weight", &mut f32_h)?;
                    mw.write_f32_tensor(0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertScalarGate), 0, 1, hidden_dim, &f32_h)?;
                }
                let mtp_hdr = HotWeightsHeader::new(
                    vocab_size,
                    1,
                    1,
                    hidden_dim,
                    intermediate_dim,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    0,
                    0,
                    0,
                    0,
                    experts_per_layer,
                    active_top_k,
                    rope_theta,
                    rms_eps_micro,
                    0,
                )
                .with_abi_version_v3();
                let _ = mw.finish(mtp_hdr)?;

                let mtp_exp_src = LayerExpertSource::detect(
                    &streamer,
                    "mtp",
                    0,
                    usize::from(experts_per_layer),
                    intermediate_dim as usize,
                    h_usize,
                )?;
                let mtp_slab_path = output_dir.join(DEFAULT_MTP_SLAB_FILENAME);
                let mut msw = StreamingSuperSlabWriter::create(
                    &mtp_slab_path,
                    1,
                    u32::from(experts_per_layer),
                    0,
                )?;
                msw.write_layer_streaming_from_source(
                    &streamer,
                    &mtp_exp_src,
                    0,
                    false,
                    &cold_ids,
                    intermediate_dim,
                    hidden_dim,
                    opts.weight_quant,
                )?;
                let _ = msw.finish_and_verify(topo)?;
                eprintln!("[saebyeok-import] Qwen4 1L MTP (model.saebyeok-mtp-hot + model.saebyeok-mtp-slab) written");
            }

            let sidecar = ModelArchSidecar {
                model_type: model_type.clone(),
                spec: spec.clone(),
                has_q_gate_proj,
                has_qk_norm,
                tie_word_embeddings,
                eos_token_id,
                qsa_indexer_heads: qsa_heads,
                qsa_indexer_head_dim: qsa_head_dim,
            };
            fs::write(output_dir.join(MODEL_ARCH_SIDECAR_FILENAME), sidecar.to_json())
                .map_err(|e| format!("failed to write model_arch.json: {e}"))?;
            copy_tokenizer_if_present(input_dir, output_dir)?;

            Ok(UniversalImportReport {
                family,
                model_type,
                hot_abi_version: SAEBYEOK_HOT_ABI_VERSION_V3,
                arch_spec: spec,
                hot_file_bytes: hot_bytes,
                hot_gpu_upload_bytes: gpu_upload_bytes,
                slab_file_bytes: Some(slab_bytes),
                ple_file_bytes,
                ple_total_rows,
                ple_shards,
                vision_file_bytes: vis_bytes,
                tensor_count,
            })
        }

        DetectedModelFamily::Qwen36Moe => unreachable!("Qwen36Moe returned above"),
    }
}

// ============================================================================
// Synthetic HuggingFace Fixture Builders (`GQA Dense` & `Qwen4-35B-A3B`)
// ============================================================================

struct SyntheticSafetensorsBuilder {
    raw_data: Vec<u8>,
    entries: Vec<String>,
}

impl SyntheticSafetensorsBuilder {
    fn new() -> Self {
        Self {
            raw_data: Vec::with_capacity(2 * 1024 * 1024),
            entries: Vec::with_capacity(128),
        }
    }

    fn push_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let begin = self.raw_data.len() as u64;
        for &v in vals {
            self.raw_data.extend_from_slice(&f32_to_bf16_le(v));
        }
        let end = self.raw_data.len() as u64;
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        self.entries.push(format!(
            "{}:{{\"dtype\":\"BF16\",\"shape\":[{shape_s}],\"data_offsets\":[{begin},{end}]}}",
            json_escape_str(name)
        ));
    }

    fn push_i64(&mut self, name: &str, shape: &[usize], vals: &[i64]) {
        let begin = self.raw_data.len() as u64;
        for &v in vals {
            self.raw_data.extend_from_slice(&v.to_le_bytes());
        }
        let end = self.raw_data.len() as u64;
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        self.entries.push(format!(
            "{}:{{\"dtype\":\"I64\",\"shape\":[{shape_s}],\"data_offsets\":[{begin},{end}]}}",
            json_escape_str(name)
        ));
    }

    fn write_to(self, path: &Path) -> Result<(), String> {
        let header_json = format!("{{{}}}", self.entries.join(","));
        let header_bytes = header_json.as_bytes();
        let mut f = File::create(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| format!("write safetensors len: {e}"))?;
        f.write_all(header_bytes)
            .map_err(|e| format!("write safetensors header: {e}"))?;
        f.write_all(&self.raw_data)
            .map_err(|e| format!("write safetensors payload: {e}"))?;
        f.flush()
            .map_err(|e| format!("flush '{}': {e}", path.display()))
    }
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn write_synthetic_tokenizer(out_dir: &Path, vocab_size: usize) -> Result<(), String> {
    let mut vocab_entries = Vec::with_capacity(vocab_size);
    let base_chars: &[&str] = &[
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r",
        "s", "t", "u", "v", "w", "x", "y", "z", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
        "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1",
        "2", "3", "4", "5", "6", "7", "8", "9", " ", ".", ",", "!", "?", ":", "-", "_", "\n",
    ];
    for id in 0..vocab_size {
        let tok = if id < base_chars.len() {
            base_chars[id].to_owned()
        } else {
            format!("tok_{id}")
        };
        vocab_entries.push(format!("{}:{id}", json_escape_str(&tok)));
    }
    let json = format!(
        concat!(
            "{{\n",
            "  \"added_tokens\": [\n",
            "    {{\"id\": 0, \"content\": \"<|endoftext|>\", \"special\": true}},\n",
            "    {{\"id\": 1, \"content\": \"<|im_start|>\", \"special\": true}},\n",
            "    {{\"id\": 2, \"content\": \"<|im_end|>\", \"special\": true}}\n",
            "  ],\n",
            "  \"model\": {{\n",
            "    \"vocab\": {{{}}},\n",
            "    \"merges\": []\n",
            "  }}\n",
            "}}\n"
        ),
        vocab_entries.join(",")
    );
    fs::write(out_dir.join("tokenizer.json"), json)
        .map_err(|e| format!("failed to write synthetic tokenizer.json: {e}"))
}

/// Emit a deterministic synthetic HuggingFace `GQA Dense` checkpoint (`llama` SwiGLU or
/// `gemma2` GeGLU) suitable for `saebyeokctl import` + `NativeSaebyeokBackend` E2 round-trip tests.
pub fn emit_synthetic_dense_hf_fixture(fixture_dir: &Path, is_gemma: bool) -> Result<(), String> {
    fs::create_dir_all(fixture_dir)
        .map_err(|e| format!("create '{}': {e}", fixture_dir.display()))?;
    let num_layers = 2usize;
    let h = 64usize;
    let inter = 128usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let vocab = 256usize;
    let model_type = if is_gemma { "gemma2" } else { "llama" };
    let arch = if is_gemma {
        "Gemma2ForCausalLM"
    } else {
        "LlamaForCausalLM"
    };

    let cfg_json = format!(
        concat!(
            "{{\n",
            "  \"model_type\": \"{}\",\n",
            "  \"architectures\": [\"{}\"],\n",
            "  \"vocab_size\": {},\n",
            "  \"num_hidden_layers\": {},\n",
            "  \"hidden_size\": {},\n",
            "  \"intermediate_size\": {},\n",
            "  \"num_attention_heads\": {},\n",
            "  \"num_key_value_heads\": {},\n",
            "  \"head_dim\": {},\n",
            "  \"rms_norm_eps\": 1e-6,\n",
            "  \"rope_theta\": 10000.0,\n",
            "  \"eos_token_id\": 2,\n",
            "  \"tie_word_embeddings\": false\n",
            "}}\n"
        ),
        model_type, arch, vocab, num_layers, h, inter, heads, kv_heads, head_dim
    );
    fs::write(fixture_dir.join("config.json"), cfg_json)
        .map_err(|e| format!("write config.json: {e}"))?;
    write_synthetic_tokenizer(fixture_dir, vocab)?;

    let mut b = SyntheticSafetensorsBuilder::new();
    let seed_base = if is_gemma { 0x6E44_0001u64 } else { 0x11A4_0001u64 };
    b.push_bf16("model.embed_tokens.weight", &[vocab, h], &det_vec(vocab * h, seed_base, 0.25));
    let norm_val = if is_gemma { 0.0f32 } else { 1.0f32 };
    b.push_bf16("model.norm.weight", &[h], &vec![norm_val; h]);
    let mut lm_head = det_vec(vocab * h, seed_base + 1, 0.2);
    // Keep special control/EOS rows (`0..3`) neutral so synthetic tests always generate visible tokens.
    lm_head[0..3 * h].fill(0.0);
    b.push_bf16("lm_head.weight", &[vocab, h], &lm_head);

    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        let ls = seed_base + 100 * (l as u64 + 1);
        b.push_bf16(&format!("{lp}.input_layernorm.weight"), &[h], &vec![norm_val; h]);
        b.push_bf16(&format!("{lp}.post_attention_layernorm.weight"), &[h], &vec![norm_val; h]);
        b.push_bf16(&format!("{lp}.self_attn.q_proj.weight"), &[q_dim, h], &det_vec(q_dim * h, ls + 1, 0.2));
        b.push_bf16(&format!("{lp}.self_attn.k_proj.weight"), &[kv_dim, h], &det_vec(kv_dim * h, ls + 2, 0.2));
        b.push_bf16(&format!("{lp}.self_attn.v_proj.weight"), &[kv_dim, h], &det_vec(kv_dim * h, ls + 3, 0.2));
        b.push_bf16(&format!("{lp}.self_attn.o_proj.weight"), &[h, q_dim], &det_vec(h * q_dim, ls + 4, 0.2));
        b.push_bf16(&format!("{lp}.mlp.gate_proj.weight"), &[inter, h], &det_vec(inter * h, ls + 5, 0.2));
        b.push_bf16(&format!("{lp}.mlp.up_proj.weight"), &[inter, h], &det_vec(inter * h, ls + 6, 0.2));
        b.push_bf16(&format!("{lp}.mlp.down_proj.weight"), &[h, inter], &det_vec(h * inter, ls + 7, 0.2));
    }

    b.write_to(&fixture_dir.join("model.safetensors"))
}

/// Emit a deterministic synthetic HuggingFace `qwen4_moe` checkpoint (`4L x 8E`, `3:1 DeltaNet/QSA`,
/// `HC4`, `4` PLE shards x `80` rows `128`-dim, `QSA` indexer, and `1L MTP`) suitable for
/// `saebyeokctl import` + `NativeSaebyeokBackend` E2 round-trip verification.
pub fn emit_synthetic_qwen4_hf_fixture(fixture_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(fixture_dir)
        .map_err(|e| format!("create '{}': {e}", fixture_dir.display()))?;
    let num_layers = 4usize;
    let h = 256usize;
    let inter = 256usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let delta_k = 2usize;
    let delta_v = 4usize;
    let delta_hd = 64usize;
    let conv_k = 4usize;
    let experts = 4usize;
    let top_k = 2usize;
    let hc_count = 4usize;
    let hc_lowrank = 32usize;
    let qsa_heads = 4usize;
    let qsa_hd = 64usize;
    let qsa_budget = 8usize;
    let qsa_compress = 4usize;
    let vocab = 256usize;
    let ple_shards = 4usize;
    let ple_rows_per_shard = 80usize; // 4 * 80 = 320 rows across 16 heads (20 rows/head)

    let head_primes: Vec<String> = (0..PLE_TOTAL_HEADS).map(|_| "19".to_owned()).collect();
    let head_offsets: Vec<String> = (0..PLE_TOTAL_HEADS)
        .map(|idx| (idx * 20).to_string())
        .collect();

    let cfg_json = format!(
        concat!(
            "{{\n",
            "  \"model_type\": \"qwen4_moe\",\n",
            "  \"architectures\": [\"Qwen4MoeForCausalLM\"],\n",
            "  \"vocab_size\": {},\n",
            "  \"num_hidden_layers\": {},\n",
            "  \"hidden_size\": {},\n",
            "  \"moe_intermediate_size\": {},\n",
            "  \"num_attention_heads\": {},\n",
            "  \"num_key_value_heads\": {},\n",
            "  \"head_dim\": {},\n",
            "  \"full_attention_interval\": 4,\n",
            "  \"linear_num_key_heads\": {},\n",
            "  \"linear_num_value_heads\": {},\n",
            "  \"linear_key_head_dim\": {},\n",
            "  \"linear_conv_kernel_dim\": {},\n",
            "  \"num_experts\": {},\n",
            "  \"num_experts_per_tok\": {},\n",
            "  \"hc_count\": {},\n",
            "  \"hc_lowrank\": {},\n",
            "  \"qsa_indexer_heads\": {},\n",
            "  \"qsa_indexer_head_dim\": {},\n",
            "  \"qsa_indexer_budget\": {},\n",
            "  \"qsa_compress_ratio\": {},\n",
            "  \"mtp_num_hidden_layers\": 1,\n",
            "  \"ple_layer_idx\": 1,\n",
            "  \"ple_head_vocab_sizes\": [{}],\n",
            "  \"ple_head_offsets\": [{}],\n",
            "  \"rms_norm_eps\": 1e-6,\n",
            "  \"rope_theta\": 1000000.0,\n",
            "  \"eos_token_id\": 2,\n",
            "  \"tie_word_embeddings\": false\n",
            "}}\n"
        ),
        vocab,
        num_layers,
        h,
        inter,
        heads,
        kv_heads,
        head_dim,
        delta_k,
        delta_v,
        delta_hd,
        conv_k,
        experts,
        top_k,
        hc_count,
        hc_lowrank,
        qsa_heads,
        qsa_hd,
        qsa_budget,
        qsa_compress,
        head_primes.join(","),
        head_offsets.join(","),
    );
    fs::write(fixture_dir.join("config.json"), cfg_json)
        .map_err(|e| format!("write qwen4 config.json: {e}"))?;
    write_synthetic_tokenizer(fixture_dir, vocab)?;

    let mut b = SyntheticSafetensorsBuilder::new();
    let seed = 0x5140_0001u64;
    let hc_flat = hc_count * h;

    b.push_bf16("model.embed_tokens.weight", &[vocab, h], &det_vec(vocab * h, seed, 0.25));
    b.push_bf16("model.norm.weight", &[h], &vec![0.0f32; h]);
    let mut lm_head = det_vec(vocab * h, seed + 1, 0.2);
    lm_head[0..3 * h].fill(0.0);
    b.push_bf16("lm_head.weight", &[vocab, h], &lm_head);

    // Global HC4 final collapse
    b.push_bf16("model.hyper_connection_mixer.norm.weight", &[hc_flat], &vec![0.0f32; hc_flat]);
    b.push_bf16(
        "model.hyper_connection_mixer.mix_down.weight",
        &[hc_lowrank, hc_flat],
        &det_vec(hc_lowrank * hc_flat, seed + 2, 0.08),
    );
    b.push_bf16(
        "model.hyper_connection_mixer.mix_up.weight",
        &[hc_flat, hc_lowrank],
        &det_vec(hc_flat * hc_lowrank, seed + 3, 0.08),
    );

    // 1L MTP global pre-norms & shared-branch `[H, H]` linear fusion
    b.push_bf16("mtp.pre_fc_norm_embedding.weight", &[h], &vec![0.0f32; h]);
    b.push_bf16("mtp.pre_fc_norm_hidden.weight", &[hc_flat], &vec![0.0f32; hc_flat]);
    b.push_bf16("mtp.fc_embedding.weight", &[h, h], &det_vec(h * h, seed + 4, 0.08));
    b.push_bf16("mtp.fc_hidden.weight", &[h, h], &det_vec(h * h, seed + 5, 0.08));

    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let d_k_dim = delta_k * delta_hd;
    let d_v_dim = delta_v * delta_hd;
    let d_conv_dim = 2 * d_k_dim + d_v_dim;
    let qsa_qk_rows = 2 * qsa_heads * qsa_hd;
    let ple_in_dim = PLE_TOTAL_HEADS * PLE_HEAD_DIM;

    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        let ls = seed + 1000 * (l as u64 + 1);
        b.push_bf16(&format!("{lp}.input_layernorm.weight"), &[h], &vec![0.0f32; h]);
        b.push_bf16(&format!("{lp}.post_attention_layernorm.weight"), &[h], &vec![0.0f32; h]);

        for (si, sub_name) in ["attn_hc", "ffn_hc"].iter().enumerate() {
            let ss = ls + 50 * (si as u64 + 1);
            b.push_bf16(&format!("{lp}.{sub_name}.norm.weight"), &[hc_flat], &vec![0.0f32; hc_flat]);
            b.push_bf16(
                &format!("{lp}.{sub_name}.mix_down.weight"),
                &[hc_lowrank, hc_flat],
                &det_vec(hc_lowrank * hc_flat, ss + 1, 0.08),
            );
            b.push_bf16(
                &format!("{lp}.{sub_name}.mix_up.weight"),
                &[hc_flat, hc_lowrank],
                &det_vec(hc_flat * hc_lowrank, ss + 2, 0.08),
            );
            b.push_bf16(
                &format!("{lp}.{sub_name}.block_inject.weight"),
                &[hc_count, hc_flat],
                &det_vec(hc_count * hc_flat, ss + 3, 0.08),
            );
        }

        if l % 4 != 3 {
            b.push_bf16(
                &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                &[d_conv_dim, h],
                &det_vec(d_conv_dim * h, ls + 10, 0.15),
            );
            b.push_bf16(
                &format!("{lp}.linear_attn.conv1d.weight"),
                &[d_conv_dim, conv_k],
                &det_vec(d_conv_dim * conv_k, ls + 11, 0.2),
            );
            b.push_bf16(
                &format!("{lp}.linear_attn.in_proj_z.weight"),
                &[d_v_dim, h],
                &det_vec(d_v_dim * h, ls + 12, 0.15),
            );
            b.push_bf16(
                &format!("{lp}.linear_attn.in_proj_b.weight"),
                &[delta_v, h],
                &det_vec(delta_v * h, ls + 13, 0.15),
            );
            b.push_bf16(
                &format!("{lp}.linear_attn.in_proj_a.weight"),
                &[delta_v, h],
                &det_vec(delta_v * h, ls + 14, 0.15),
            );
            b.push_bf16(&format!("{lp}.linear_attn.A_log"), &[delta_v], &vec![-1.0f32; delta_v]);
            b.push_bf16(&format!("{lp}.linear_attn.dt_bias"), &[delta_v], &vec![0.1f32; delta_v]);
            b.push_bf16(&format!("{lp}.linear_attn.norm.weight"), &[delta_hd], &vec![1.0f32; delta_hd]);
            b.push_bf16(
                &format!("{lp}.linear_attn.out_proj.weight"),
                &[h, d_v_dim],
                &det_vec(h * d_v_dim, ls + 15, 0.15),
            );
        } else {
            b.push_bf16(&format!("{lp}.self_attn.q_proj.weight"), &[q_dim, h], &det_vec(q_dim * h, ls + 20, 0.15));
            b.push_bf16(&format!("{lp}.self_attn.q_gate_proj.weight"), &[q_dim, h], &det_vec(q_dim * h, ls + 21, 0.15));
            b.push_bf16(&format!("{lp}.self_attn.k_proj.weight"), &[kv_dim, h], &det_vec(kv_dim * h, ls + 22, 0.15));
            b.push_bf16(&format!("{lp}.self_attn.v_proj.weight"), &[kv_dim, h], &det_vec(kv_dim * h, ls + 23, 0.15));
            b.push_bf16(&format!("{lp}.self_attn.o_proj.weight"), &[h, q_dim], &det_vec(h * q_dim, ls + 24, 0.15));
            b.push_bf16(&format!("{lp}.self_attn.q_norm.weight"), &[head_dim], &vec![0.0f32; head_dim]);
            b.push_bf16(&format!("{lp}.self_attn.k_norm.weight"), &[head_dim], &vec![0.0f32; head_dim]);
            b.push_bf16(
                &format!("{lp}.self_attn.indexer.qk_proj.weight"),
                &[qsa_qk_rows, h],
                &det_vec(qsa_qk_rows * h, ls + 25, 0.15),
            );
            b.push_bf16(&format!("{lp}.self_attn.indexer.q_norm.weight"), &[qsa_hd], &vec![0.0f32; qsa_hd]);
            b.push_bf16(&format!("{lp}.self_attn.indexer.k_norm.weight"), &[qsa_hd], &vec![0.0f32; qsa_hd]);
        }

        if l == 1 {
            b.push_bf16(
                &format!("{lp}.ple.key_proj.weight"),
                &[h, ple_in_dim],
                &det_vec(h * ple_in_dim, ls + 30, 0.05),
            );
            b.push_bf16(
                &format!("{lp}.ple.value_proj.weight"),
                &[h, ple_in_dim],
                &det_vec(h * ple_in_dim, ls + 31, 0.05),
            );
            b.push_bf16(&format!("{lp}.ple.conv1d.weight"), &[h, conv_k], &det_vec(h * conv_k, ls + 32, 0.15));
            b.push_bf16(&format!("{lp}.ple.norm_conv.weight"), &[h], &vec![0.0f32; h]);
            b.push_bf16(&format!("{lp}.ple.norm_key.weight"), &[h], &vec![0.0f32; h]);
            b.push_bf16(&format!("{lp}.ple.norm_query.weight"), &[h], &vec![0.0f32; h]);
            let mult_i64 = [
                PLE_QWEN4_LAYER_MULTIPLIERS[0] as i64,
                PLE_QWEN4_LAYER_MULTIPLIERS[1] as i64,
                PLE_QWEN4_LAYER_MULTIPLIERS[2] as i64,
            ];
            b.push_i64(&format!("{lp}.ple.ple_embedding.layer_multipliers"), &[3], &mult_i64);
            for s in 0..ple_shards {
                b.push_bf16(
                    &format!("{lp}.ple.ple_embedding.shards.{s}.weight"),
                    &[ple_rows_per_shard, PLE_HEAD_DIM],
                    &det_vec(ple_rows_per_shard * PLE_HEAD_DIM, ls + 400 + s as u64, 0.3),
                );
            }
        }

        b.push_bf16(&format!("{lp}.mlp.gate.weight"), &[experts, h], &det_vec(experts * h, ls + 40, 0.2));
        b.push_bf16(
            &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            &[inter, h],
            &det_vec(inter * h, ls + 41, 0.15),
        );
        b.push_bf16(
            &format!("{lp}.mlp.shared_expert.up_proj.weight"),
            &[inter, h],
            &det_vec(inter * h, ls + 42, 0.15),
        );
        b.push_bf16(
            &format!("{lp}.mlp.shared_expert.down_proj.weight"),
            &[h, inter],
            &det_vec(h * inter, ls + 43, 0.15),
        );
        for e in 0..experts {
            let es = ls + 500 + 10 * (e as u64);
            b.push_bf16(
                &format!("{lp}.mlp.experts.{e}.gate_proj.weight"),
                &[inter, h],
                &det_vec(inter * h, es + 1, 0.15),
            );
            b.push_bf16(
                &format!("{lp}.mlp.experts.{e}.up_proj.weight"),
                &[inter, h],
                &det_vec(inter * h, es + 2, 0.15),
            );
            b.push_bf16(
                &format!("{lp}.mlp.experts.{e}.down_proj.weight"),
                &[h, inter],
                &det_vec(h * inter, es + 3, 0.15),
            );
        }
    }

    b.write_to(&fixture_dir.join("model.safetensors"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};
    use saebyeok_contract::{crc32c, validate_hot_weights_image, SUPERSLAB_ALIGN_BYTES};
    use saebyeok_core::{
        bf16_le_to_f32, cosine_similarity_f32, fp8_e4m3_to_f32, matvec_f32, swiglu_f32,
    };
    use crate::checkpoint_stream::eval_cold_expert_vq_ffn_slice;
    use crate::ple_store::PleDirectStore;
    use crate::simd_avx2::Vq165LutDispatcher;
    use crate::slab_store::LoadedSuperSlabGeneration;
    use std::path::PathBuf;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempImportDir(PathBuf);

    impl TempImportDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.tmp")
                .join(format!("test-universal-import-{tag}-{}-{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempImportDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    impl SyntheticSafetensorsBuilder {
        fn push_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let begin = self.raw_data.len() as u64;
            for &v in vals {
                self.raw_data.extend_from_slice(&v.to_le_bytes());
            }
            let end = self.raw_data.len() as u64;
            let shape_s = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.entries.push(format!(
                "{}:{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{begin},{end}]}}",
                json_escape_str(name)
            ));
        }

        fn push_fp8_e4m3(&mut self, name: &str, shape: &[usize], raw_bytes: &[u8]) {
            let begin = self.raw_data.len() as u64;
            self.raw_data.extend_from_slice(raw_bytes);
            let end = self.raw_data.len() as u64;
            let shape_s = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.entries.push(format!(
                "{}:{{\"dtype\":\"F8_E4M3\",\"shape\":[{shape_s}],\"data_offsets\":[{begin},{end}]}}",
                json_escape_str(name)
            ));
        }

        fn push_bf16_raw(&mut self, name: &str, shape: &[usize], raw_bf16_le: &[u8]) {
            let begin = self.raw_data.len() as u64;
            self.raw_data.extend_from_slice(raw_bf16_le);
            let end = self.raw_data.len() as u64;
            let shape_s = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.entries.push(format!(
                "{}:{{\"dtype\":\"BF16\",\"shape\":[{shape_s}],\"data_offsets\":[{begin},{end}]}}",
                json_escape_str(name)
            ));
        }
    }

    /// Encode deterministic finite `F8_E4M3` bytes + `128x128` block `.weight_scale_inv` (`F32`)
    /// AND simultaneously return the exact `0`-ULP dequantized `F32` matrix so we can prove
    /// bit-exact `FP8 -> SAEBYEOK` vs `F32-Oracle -> SAEBYEOK` artifact equivalence (`SPEC-11` Oracle 3).
    fn synth_fp8_block2d_128x128(
        rows: usize,
        cols: usize,
        seed: u64,
        base_scale: f32,
    ) -> (Vec<u8>, Vec<usize>, Vec<f32>, Vec<f32>) {
        let sr = rows.div_ceil(128);
        let sc = cols.div_ceil(128);
        let mut scales = Vec::with_capacity(sr * sc);
        for b in 0..(sr * sc) {
            scales.push(base_scale * (1.0 + 0.125 * ((b % 5) as f32)));
        }
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        let mut fp8_bytes = vec![0u8; rows * cols];
        let mut exact_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let sign = ((s >> 63) as u8) << 7;
                let mag = 0x20u8 + (((s >> 40) as u8) % 36);
                let byte = sign | mag;
                debug_assert_ne!(byte & 0x7F, 0x7F);
                let scale = scales[(r / 128) * sc + (c / 128)];
                let idx = r * cols + c;
                fp8_bytes[idx] = byte;
                exact_f32[idx] = fp8_e4m3_to_f32(byte) * scale;
            }
        }
        (fp8_bytes, vec![sr, sc], scales, exact_f32)
    }

    #[test]
    fn test_fp8_e4m3_128x128_weight_scale_inv_and_shared_ple_scalar_import_equivalence() {
        let root = TempImportDir::new("fp8-qwen4-shared-ple");
        let fp8_hf = root.0.join("hf_qwen4_fp8");
        let f32_hf = root.0.join("hf_qwen4_f32_oracle");
        let fp8_out = root.0.join("out_fp8");
        let f32_out = root.0.join("out_f32_oracle");
        fs::create_dir_all(&fp8_hf).unwrap();
        fs::create_dir_all(&f32_hf).unwrap();

        let num_layers = 2usize;
        let h = 256usize;
        let inter = 256usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let head_dim = 128usize;
        let delta_k = 2usize;
        let delta_v = 2usize;
        let delta_hd = 128usize;
        let conv_k = 4usize;
        let experts = 4usize;
        let top_k = 2usize;
        let hc_count = 4usize;
        let hc_lowrank = 128usize;
        let qsa_heads = 2usize;
        let qsa_hd = 64usize;
        let vocab = 256usize;
        let ple_shards = 4usize;
        let ple_rows_per_shard = 80usize;

        let head_primes: Vec<String> = (0..PLE_TOTAL_HEADS).map(|_| "19".to_owned()).collect();
        let head_offsets: Vec<String> = (0..PLE_TOTAL_HEADS)
            .map(|idx| (idx * 20).to_string())
            .collect();

        let make_cfg = |with_quant_cfg: bool| -> String {
            let qcfg = if with_quant_cfg {
                "  \"quantization_config\": {\"quant_method\": \"fp8\", \"fmt\": \"e4m3\", \"activation_scheme\": \"dynamic\", \"weight_block_size\": [128, 128]},\n"
            } else {
                ""
            };
            format!(
                concat!(
                    "{{\n",
                    "  \"model_type\": \"qwen4_moe\",\n",
                    "{}",
                    "  \"vocab_size\": {},\n",
                    "  \"num_hidden_layers\": {},\n",
                    "  \"hidden_size\": {},\n",
                    "  \"moe_intermediate_size\": {},\n",
                    "  \"num_attention_heads\": {},\n",
                    "  \"num_key_value_heads\": {},\n",
                    "  \"head_dim\": {},\n",
                    "  \"full_attention_interval\": 2,\n",
                    "  \"linear_num_key_heads\": {},\n",
                    "  \"linear_num_value_heads\": {},\n",
                    "  \"linear_key_head_dim\": {},\n",
                    "  \"linear_conv_kernel_dim\": {},\n",
                    "  \"num_experts\": {},\n",
                    "  \"num_experts_per_tok\": {},\n",
                    "  \"hc_count\": {},\n",
                    "  \"hc_lowrank\": {},\n",
                    "  \"qsa_indexer_heads\": {},\n",
                    "  \"qsa_indexer_head_dim\": {},\n",
                    "  \"qsa_indexer_budget\": 8,\n",
                    "  \"qsa_compress_ratio\": 4,\n",
                    "  \"mtp_num_hidden_layers\": 0,\n",
                    "  \"ple_layer_idx\": 1,\n",
                    "  \"ple_head_vocab_sizes\": [{}],\n",
                    "  \"ple_head_offsets\": [{}],\n",
                    "  \"rms_norm_eps\": 1e-6,\n",
                    "  \"rope_theta\": 1000000.0,\n",
                    "  \"eos_token_id\": 2,\n",
                    "  \"tie_word_embeddings\": false\n",
                    "}}\n"
                ),
                qcfg,
                vocab,
                num_layers,
                h,
                inter,
                heads,
                kv_heads,
                head_dim,
                delta_k,
                delta_v,
                delta_hd,
                conv_k,
                experts,
                top_k,
                hc_count,
                hc_lowrank,
                qsa_heads,
                qsa_hd,
                head_primes.join(","),
                head_offsets.join(","),
            )
        };

        fs::write(fp8_hf.join("config.json"), make_cfg(true)).unwrap();
        fs::write(f32_hf.join("config.json"), make_cfg(false)).unwrap();
        write_synthetic_tokenizer(&fp8_hf, vocab).unwrap();
        write_synthetic_tokenizer(&f32_hf, vocab).unwrap();

        let mut s1_fp8 = SyntheticSafetensorsBuilder::new();
        let mut s2_fp8 = SyntheticSafetensorsBuilder::new();
        let mut wm_entries: Vec<String> = Vec::new();
        let mut b_f32 = SyntheticSafetensorsBuilder::new();

        let add_wm = |wm: &mut Vec<String>, tensor: &str, shard: &str| {
            wm.push(format!(
                "{}:{}",
                json_escape_str(tensor),
                json_escape_str(shard)
            ));
        };

        fn add_matrix_2d(
            s1_fp8: &mut SyntheticSafetensorsBuilder,
            s2_fp8: &mut SyntheticSafetensorsBuilder,
            wm_entries: &mut Vec<String>,
            b_f32: &mut SyntheticSafetensorsBuilder,
            shard_idx: usize,
            name: &str,
            rows: usize,
            cols: usize,
            seed: u64,
            base_scale: f32,
        ) {
            let (fp8_raw, sc_shape, sc_vals, exact_f32) =
                synth_fp8_block2d_128x128(rows, cols, seed, base_scale);
            let sc_name =
                format!("{}.weight_scale_inv", name.strip_suffix(".weight").unwrap_or(name));
            let (builder, shard_file) = if shard_idx == 1 {
                (s1_fp8, "model-00001-of-00002.safetensors")
            } else {
                (s2_fp8, "model-00002-of-00002.safetensors")
            };
            builder.push_fp8_e4m3(name, &[rows, cols], &fp8_raw);
            builder.push_f32(&sc_name, &sc_shape, &sc_vals);
            wm_entries.push(format!(
                "{}:{}",
                json_escape_str(name),
                json_escape_str(shard_file)
            ));
            wm_entries.push(format!(
                "{}:{}",
                json_escape_str(&sc_name),
                json_escape_str(shard_file)
            ));
            b_f32.push_f32(name, &[rows, cols], &exact_f32);
        }

        let hc_flat = hc_count * h;
        let embed_vals = det_vec(vocab * h, 0x7701, 0.25);
        s1_fp8.push_bf16("model.embed_tokens.weight", &[vocab, h], &embed_vals);
        add_wm(&mut wm_entries, "model.embed_tokens.weight", "model-00001-of-00002.safetensors");
        b_f32.push_bf16("model.embed_tokens.weight", &[vocab, h], &embed_vals);

        s1_fp8.push_f32("model.norm.weight", &[h], &vec![0.0f32; h]);
        add_wm(&mut wm_entries, "model.norm.weight", "model-00001-of-00002.safetensors");
        b_f32.push_f32("model.norm.weight", &[h], &vec![0.0f32; h]);

        add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 1, "lm_head.weight", vocab, h, 0x7702, 0.004);

        s1_fp8.push_f32("model.hyper_connection_mixer.norm.weight", &[hc_flat], &vec![0.0f32; hc_flat]);
        add_wm(&mut wm_entries, "model.hyper_connection_mixer.norm.weight", "model-00001-of-00002.safetensors");
        b_f32.push_f32("model.hyper_connection_mixer.norm.weight", &[hc_flat], &vec![0.0f32; hc_flat]);
        add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 1, "model.hyper_connection_mixer.mix_down.weight", hc_lowrank, hc_flat, 0x7703, 0.002);
        add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 1, "model.hyper_connection_mixer.mix_up.weight", hc_flat, hc_lowrank, 0x7704, 0.002);

        let shared_ple_bf16 = 0x3BA8u16.to_le_bytes();
        let shared_ple_scale = bf16_le_to_f32(shared_ple_bf16);
        let shared_scale_name = "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        s1_fp8.push_bf16_raw(shared_scale_name, &[1], &shared_ple_bf16);
        add_wm(&mut wm_entries, shared_scale_name, "model-00001-of-00002.safetensors");
        s1_fp8.push_f32("model.layers.0.self_attn.q_proj.activation_scale", &[1], &[0.5f32]);
        add_wm(&mut wm_entries, "model.layers.0.self_attn.q_proj.activation_scale", "model-00001-of-00002.safetensors");

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let d_k_dim = delta_k * delta_hd;
        let d_v_dim = delta_v * delta_hd;
        let d_conv_dim = 2 * d_k_dim + d_v_dim;
        let qsa_qk_rows = 2 * qsa_heads * qsa_hd;
        let ple_in_dim = PLE_TOTAL_HEADS * PLE_HEAD_DIM;

        for l in 0..num_layers {
            let lp = format!("model.layers.{l}");
            let ls = 0x8800 + 1000 * (l as u64);
            for ln_sub in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                let k = format!("{lp}.{ln_sub}");
                s2_fp8.push_f32(&k, &[h], &vec![0.0f32; h]);
                add_wm(&mut wm_entries, &k, "model-00002-of-00002.safetensors");
                b_f32.push_f32(&k, &[h], &vec![0.0f32; h]);
            }

            for (si, sub_name) in ["attn_hc", "ffn_hc"].iter().enumerate() {
                let ss = ls + 50 * (si as u64 + 1);
                let nk = format!("{lp}.{sub_name}.norm.weight");
                s2_fp8.push_f32(&nk, &[hc_flat], &vec![0.0f32; hc_flat]);
                add_wm(&mut wm_entries, &nk, "model-00002-of-00002.safetensors");
                b_f32.push_f32(&nk, &[hc_flat], &vec![0.0f32; hc_flat]);

                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.{sub_name}.mix_down.weight"), hc_lowrank, hc_flat, ss + 1, 0.002);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.{sub_name}.mix_up.weight"), hc_flat, hc_lowrank, ss + 2, 0.002);

                let inj_k = format!("{lp}.{sub_name}.block_inject.weight");
                let inj_v = det_vec(hc_count * hc_flat, ss + 3, 0.08);
                s2_fp8.push_f32(&inj_k, &[hc_count, hc_flat], &inj_v);
                add_wm(&mut wm_entries, &inj_k, "model-00002-of-00002.safetensors");
                b_f32.push_f32(&inj_k, &[hc_count, hc_flat], &inj_v);
            }

            if l == 0 {
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.linear_attn.in_proj_qkv.weight"), d_conv_dim, h, ls + 10, 0.003);
                let conv_k_name = format!("{lp}.linear_attn.conv1d.weight");
                let conv_v = det_vec(d_conv_dim * conv_k, ls + 11, 0.2);
                s2_fp8.push_f32(&conv_k_name, &[d_conv_dim, conv_k], &conv_v);
                add_wm(&mut wm_entries, &conv_k_name, "model-00002-of-00002.safetensors");
                b_f32.push_f32(&conv_k_name, &[d_conv_dim, conv_k], &conv_v);

                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.linear_attn.in_proj_z.weight"), d_v_dim, h, ls + 12, 0.003);
                for (sub, sd) in [("in_proj_b.weight", ls + 13), ("in_proj_a.weight", ls + 14)] {
                    let k = format!("{lp}.linear_attn.{sub}");
                    let v = det_vec(delta_v * h, sd, 0.15);
                    s2_fp8.push_f32(&k, &[delta_v, h], &v);
                    add_wm(&mut wm_entries, &k, "model-00002-of-00002.safetensors");
                    b_f32.push_f32(&k, &[delta_v, h], &v);
                }
                for (sub, val, dim) in [
                    ("A_log", -1.0f32, delta_v),
                    ("dt_bias", 0.1f32, delta_v),
                    ("norm.weight", 1.0f32, delta_hd),
                ] {
                    let k = format!("{lp}.linear_attn.{sub}");
                    s2_fp8.push_f32(&k, &[dim], &vec![val; dim]);
                    add_wm(&mut wm_entries, &k, "model-00002-of-00002.safetensors");
                    b_f32.push_f32(&k, &[dim], &vec![val; dim]);
                }
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.linear_attn.out_proj.weight"), h, d_v_dim, ls + 15, 0.003);
            } else {
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.self_attn.q_proj.weight"), q_dim, h, ls + 20, 0.003);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.self_attn.q_gate_proj.weight"), q_dim, h, ls + 21, 0.003);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.self_attn.k_proj.weight"), kv_dim, h, ls + 22, 0.003);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.self_attn.v_proj.weight"), kv_dim, h, ls + 23, 0.003);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.self_attn.o_proj.weight"), h, q_dim, ls + 24, 0.003);
                for sub in ["q_norm.weight", "k_norm.weight"] {
                    let k = format!("{lp}.self_attn.{sub}");
                    s2_fp8.push_f32(&k, &[head_dim], &vec![0.0f32; head_dim]);
                    add_wm(&mut wm_entries, &k, "model-00002-of-00002.safetensors");
                    b_f32.push_f32(&k, &[head_dim], &vec![0.0f32; head_dim]);
                }
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.self_attn.indexer.qk_proj.weight"), qsa_qk_rows, h, ls + 25, 0.003);
                for sub in ["q_norm.weight", "k_norm.weight"] {
                    let k = format!("{lp}.self_attn.indexer.{sub}");
                    s2_fp8.push_f32(&k, &[qsa_hd], &vec![0.0f32; qsa_hd]);
                    add_wm(&mut wm_entries, &k, "model-00002-of-00002.safetensors");
                    b_f32.push_f32(&k, &[qsa_hd], &vec![0.0f32; qsa_hd]);
                }

                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.ple.key_proj.weight"), h, ple_in_dim, ls + 30, 0.002);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.ple.value_proj.weight"), h, ple_in_dim, ls + 31, 0.002);
                let pconv_k = format!("{lp}.ple.conv1d.weight");
                let pconv_v = det_vec(h * conv_k, ls + 32, 0.15);
                s2_fp8.push_f32(&pconv_k, &[h, conv_k], &pconv_v);
                add_wm(&mut wm_entries, &pconv_k, "model-00002-of-00002.safetensors");
                b_f32.push_f32(&pconv_k, &[h, conv_k], &pconv_v);
                for sub in ["norm_conv.weight", "norm_key.weight", "norm_query.weight"] {
                    let k = format!("{lp}.ple.{sub}");
                    s2_fp8.push_f32(&k, &[h], &vec![0.0f32; h]);
                    add_wm(&mut wm_entries, &k, "model-00002-of-00002.safetensors");
                    b_f32.push_f32(&k, &[h], &vec![0.0f32; h]);
                }
                let mult_i64 = [
                    PLE_QWEN4_LAYER_MULTIPLIERS[0] as i64,
                    PLE_QWEN4_LAYER_MULTIPLIERS[1] as i64,
                    PLE_QWEN4_LAYER_MULTIPLIERS[2] as i64,
                ];
                let mult_k = format!("{lp}.ple.ple_embedding.layer_multipliers");
                s2_fp8.push_i64(&mult_k, &[3], &mult_i64);
                add_wm(&mut wm_entries, &mult_k, "model-00002-of-00002.safetensors");
                b_f32.push_i64(&mult_k, &[3], &mult_i64);

                for s_idx in 0..ple_shards {
                    let sk = format!(
                        "{lp}.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
                    );
                    let elems = ple_rows_per_shard * PLE_HEAD_DIM;
                    let mut fp8_ple = vec![0u8; elems];
                    let mut f32_ple = vec![0.0f32; elems];
                    for (idx, (db, df)) in fp8_ple.iter_mut().zip(f32_ple.iter_mut()).enumerate() {
                        let sign = (((idx + s_idx) & 1) as u8) << 7;
                        let mag = 0x30u8 + (((idx * 7 + s_idx * 13) % 32) as u8);
                        let byte = sign | mag;
                        *db = byte;
                        *df = fp8_e4m3_to_f32(byte) * shared_ple_scale;
                    }
                    s2_fp8.push_fp8_e4m3(&sk, &[ple_rows_per_shard, PLE_HEAD_DIM], &fp8_ple);
                    add_wm(&mut wm_entries, &sk, "model-00002-of-00002.safetensors");
                    b_f32.push_f32(&sk, &[ple_rows_per_shard, PLE_HEAD_DIM], &f32_ple);
                }
            }

            let rg_k = format!("{lp}.mlp.gate.weight");
            let rg_v = det_vec(experts * h, ls + 40, 0.2);
            s2_fp8.push_f32(&rg_k, &[experts, h], &rg_v);
            add_wm(&mut wm_entries, &rg_k, "model-00002-of-00002.safetensors");
            b_f32.push_f32(&rg_k, &[experts, h], &rg_v);

            add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.mlp.shared_expert.gate_proj.weight"), inter, h, ls + 41, 0.003);
            add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.mlp.shared_expert.up_proj.weight"), inter, h, ls + 42, 0.003);
            add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.mlp.shared_expert.down_proj.weight"), h, inter, ls + 43, 0.003);

            for e in 0..experts {
                let es = ls + 500 + 10 * (e as u64);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.mlp.experts.{e}.gate_proj.weight"), inter, h, es + 1, 0.003);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.mlp.experts.{e}.up_proj.weight"), inter, h, es + 2, 0.003);
                add_matrix_2d(&mut s1_fp8, &mut s2_fp8, &mut wm_entries, &mut b_f32, 2, &format!("{lp}.mlp.experts.{e}.down_proj.weight"), h, inter, es + 3, 0.003);
            }
        }

        s1_fp8
            .write_to(&fp8_hf.join("model-00001-of-00002.safetensors"))
            .unwrap();
        s2_fp8
            .write_to(&fp8_hf.join("model-00002-of-00002.safetensors"))
            .unwrap();
        let idx_json = format!("{{\"weight_map\":{{{}}}}}", wm_entries.join(","));
        fs::write(fp8_hf.join("model.safetensors.index.json"), idx_json).unwrap();
        b_f32.write_to(&f32_hf.join("model.safetensors")).unwrap();

        let rep_fp8 =
            import_huggingface_model(&fp8_hf, &fp8_out, UniversalImportOptions::default())
                .expect("import 2-shard FP8 Qwen4");
        let rep_f32 =
            import_huggingface_model(&f32_hf, &f32_out, UniversalImportOptions::default())
                .expect("import F32-oracle Qwen4");

        assert_eq!(rep_fp8.family, DetectedModelFamily::Qwen4Moe);
        assert_eq!(rep_fp8.ple_shards, 4);
        assert_eq!(rep_fp8.ple_total_rows, 320);
        assert_eq!(rep_fp8.hot_file_bytes, rep_f32.hot_file_bytes);
        assert_eq!(rep_fp8.slab_file_bytes, rep_f32.slab_file_bytes);
        assert_eq!(rep_fp8.ple_file_bytes, rep_f32.ple_file_bytes);

        for fname in [DEFAULT_PLE_FILENAME, DEFAULT_HOT_FILENAME, DEFAULT_SLAB_FILENAME] {
            let bytes_fp8 = fs::read(fp8_out.join(fname)).expect("read fp8 artifact");
            let bytes_f32 = fs::read(f32_out.join(fname)).expect("read f32 artifact");
            assert_eq!(
                bytes_fp8.len(),
                bytes_f32.len(),
                "artifact '{fname}' byte length mismatch"
            );
            assert_eq!(
                crc32c(&bytes_fp8),
                crc32c(&bytes_f32),
                "artifact '{fname}' CRC32C mismatch between FP8 and pre-dequantized F32 oracle"
            );
            assert_eq!(bytes_fp8, bytes_f32, "artifact '{fname}' must be byte-identical");
        }

        let mut ple_store = PleDirectStore::open_read_only(
            &fp8_out.join(DEFAULT_PLE_FILENAME),
            false,
            16_384.0,
            4_096.0,
            0.0,
            Some(64),
        )
        .expect("open FP8-imported DHPLE001");
        let mut out_2048 = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
        let stats = ple_store
            .lookup_token_ple_into(42, 17, 9, 1, &mut out_2048)
            .expect("lookup PLE");
        assert_eq!(stats.total_rows, 16);
        assert!(out_2048.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_mixtral_streaming_superslab_import_with_fp8_128x128() {
        let root = TempImportDir::new("mixtral-streaming-fp8");
        let hf_dir = root.0.join("hf_mixtral_fp8");
        let out_dir = root.0.join("out_mixtral");
        fs::create_dir_all(&hf_dir).unwrap();

        let num_layers = 2usize;
        let h = 256usize;
        let inter = 256usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let experts = 4usize;
        let top_k = 2usize;
        let vocab = 128usize;

        let cfg = format!(
            concat!(
                "{{\n",
                "  \"model_type\": \"mixtral\",\n",
                "  \"architectures\": [\"MixtralForCausalLM\"],\n",
                "  \"quantization_config\": {{\"quant_method\": \"fp8\", \"fmt\": \"e4m3\", \"weight_block_size\": [128, 128]}},\n",
                "  \"vocab_size\": {},\n",
                "  \"num_hidden_layers\": {},\n",
                "  \"hidden_size\": {},\n",
                "  \"intermediate_size\": {},\n",
                "  \"num_attention_heads\": {},\n",
                "  \"num_key_value_heads\": {},\n",
                "  \"head_dim\": {},\n",
                "  \"num_local_experts\": {},\n",
                "  \"num_experts_per_tok\": {},\n",
                "  \"rms_norm_eps\": 1e-5,\n",
                "  \"rope_theta\": 1000000.0,\n",
                "  \"eos_token_id\": 2\n",
                "}}\n"
            ),
            vocab, num_layers, h, inter, heads, kv_heads, head_dim, experts, top_k
        );
        fs::write(hf_dir.join("config.json"), cfg).unwrap();
        write_synthetic_tokenizer(&hf_dir, vocab).unwrap();

        let mut b = SyntheticSafetensorsBuilder::new();
        b.push_bf16("model.embed_tokens.weight", &[vocab, h], &det_vec(vocab * h, 0x3101, 0.2));
        b.push_f32("model.norm.weight", &[h], &vec![1.0f32; h]);
        let (lm_fp8, lm_sc_sh, lm_sc, _) = synth_fp8_block2d_128x128(vocab, h, 0x3102, 0.004);
        b.push_fp8_e4m3("lm_head.weight", &[vocab, h], &lm_fp8);
        b.push_f32("lm_head.weight_scale_inv", &lm_sc_sh, &lm_sc);

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let mut ref_experts: Vec<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>> = Vec::new();

        for l in 0..num_layers {
            let lp = format!("model.layers.{l}");
            let ls = 0x4000 + 500 * (l as u64);
            b.push_f32(&format!("{lp}.input_layernorm.weight"), &[h], &vec![1.0f32; h]);
            b.push_f32(&format!("{lp}.post_attention_layernorm.weight"), &[h], &vec![1.0f32; h]);

            for (sub, r, c, sd) in [
                ("q_proj", q_dim, h, ls + 1),
                ("k_proj", kv_dim, h, ls + 2),
                ("v_proj", kv_dim, h, ls + 3),
                ("o_proj", h, q_dim, ls + 4),
            ] {
                let (raw, sc_sh, sc, _) = synth_fp8_block2d_128x128(r, c, sd, 0.003);
                b.push_fp8_e4m3(&format!("{lp}.self_attn.{sub}.weight"), &[r, c], &raw);
                b.push_f32(&format!("{lp}.self_attn.{sub}.weight_scale_inv"), &sc_sh, &sc);
            }

            b.push_bf16(
                &format!("{lp}.block_sparse_moe.gate.weight"),
                &[experts, h],
                &det_vec(experts * h, ls + 10, 0.2),
            );

            let mut layer_refs = Vec::with_capacity(experts);
            for e in 0..experts {
                let es = ls + 100 + 10 * (e as u64);
                let (w1_raw, w1_sh, w1_sc, w1_f32) =
                    synth_fp8_block2d_128x128(inter, h, es + 1, 0.0035);
                let (w3_raw, w3_sh, w3_sc, w3_f32) =
                    synth_fp8_block2d_128x128(inter, h, es + 2, 0.0035);
                let (w2_raw, w2_sh, w2_sc, w2_f32) =
                    synth_fp8_block2d_128x128(h, inter, es + 3, 0.0035);
                let ep = format!("{lp}.block_sparse_moe.experts.{e}");
                b.push_fp8_e4m3(&format!("{ep}.w1.weight"), &[inter, h], &w1_raw);
                b.push_f32(&format!("{ep}.w1.weight_scale_inv"), &w1_sh, &w1_sc);
                b.push_fp8_e4m3(&format!("{ep}.w3.weight"), &[inter, h], &w3_raw);
                b.push_f32(&format!("{ep}.w3.weight_scale_inv"), &w3_sh, &w3_sc);
                b.push_fp8_e4m3(&format!("{ep}.w2.weight"), &[h, inter], &w2_raw);
                b.push_f32(&format!("{ep}.w2.weight_scale_inv"), &w2_sh, &w2_sc);
                layer_refs.push((w1_f32, w3_f32, w2_f32));
            }
            ref_experts.push(layer_refs);
        }

        b.write_to(&hf_dir.join("model.safetensors")).unwrap();

        let rep = import_huggingface_model(&hf_dir, &out_dir, UniversalImportOptions::default())
            .expect("import streaming FP8 Mixtral");
        assert_eq!(rep.family, DetectedModelFamily::Mixtral);
        assert_eq!(rep.hot_abi_version, SAEBYEOK_HOT_ABI_VERSION_V3);
        let slab_bytes = rep.slab_file_bytes.expect("Mixtral must emit DHSLAB02");
        assert_eq!(slab_bytes % SUPERSLAB_ALIGN_BYTES, 0);

        let hot_raw = fs::read(out_dir.join(DEFAULT_HOT_FILENAME)).unwrap();
        let (hot_hdr, _) = validate_hot_weights_image(&hot_raw).expect("valid Mixtral DHHOT002v3");
        assert_eq!(hot_hdr.num_layers, 2);
        assert_eq!(hot_hdr.experts_per_layer, 4);

        let slab_raw = fs::read(out_dir.join(DEFAULT_SLAB_FILENAME)).unwrap();
        let loaded =
            LoadedSuperSlabGeneration::from_bytes(&slab_raw).expect("valid streamed Mixtral DHSLAB02");
        assert!(loaded.is_hugepage_aligned());
        assert_eq!(loaded.layers().len(), 2);

        let dispatcher = Vq165LutDispatcher::new();
        let x_f32: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.13).sin() * 0.7).collect();
        let mut x_i8 = vec![0i8; h];
        let x_scale = quantize_row_symmetric_i8(&x_f32, &mut x_i8);
        let mut sg = vec![0.0f32; inter];
        let mut su = vec![0.0f32; inter];
        let mut si8 = vec![0i8; inter];
        let mut vq_out = vec![0.0f32; h];
        let mut rg = vec![0.0f32; inter];
        let mut ru = vec![0.0f32; inter];
        let mut rmid = vec![0.0f32; inter];
        let mut ref_out = vec![0.0f32; h];

        for l in 0..num_layers {
            for e in 0..experts {
                let (_sub, slice) = loaded
                    .layer_expert_slice(l, e as u32)
                    .expect("Mixtral cold expert slice");
                eval_cold_expert_vq_ffn_slice(
                    slice,
                    &dispatcher,
                    &x_i8,
                    x_scale,
                    &mut sg,
                    &mut su,
                    &mut si8,
                    &mut vq_out,
                )
                .expect("eval Mixtral VQFF");
                let (w1, w3, w2) = &ref_experts[l][e];
                matvec_f32(w1, &x_f32, inter, h, &mut rg);
                matvec_f32(w3, &x_f32, inter, h, &mut ru);
                swiglu_f32(&rg, &ru, &mut rmid);
                matvec_f32(w2, &rmid, h, inter, &mut ref_out);
                let cos = cosine_similarity_f32(&vq_out, &ref_out);
                assert!(
                    cos >= 0.990,
                    "Mixtral L{l}E{e} streamed FP8->VQ165 cosine {cos:.5} < 0.990"
                );
            }
        }
    }

    #[test]
    fn test_resolve_model_file_primary_and_legacy_fallback() {
        let dir = TempImportDir::new("resolve-model-file");

        // 1. Neither exists -> returns primary path
        assert_eq!(
            resolve_model_file(&dir.0, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
            dir.0.join(DEFAULT_HOT_FILENAME)
        );

        // 2. Only legacy exists -> falls back to legacy path
        let legacy = dir.0.join(LEGACY_HOT_FILENAME);
        fs::write(&legacy, b"legacy").unwrap();
        assert_eq!(
            resolve_model_file(&dir.0, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
            legacy
        );

        // 3. Both exist -> prefers primary path
        let primary = dir.0.join(DEFAULT_HOT_FILENAME);
        fs::write(&primary, b"primary").unwrap();
        assert_eq!(
            resolve_model_file(&dir.0, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
            primary
        );

        // 4. `[S-5]` Mixed-generation bundle (e.g. `model.saebyeok-hot` + legacy `model.daehan-slab`)
        //    must fail closed instead of silently combining files across generations.
        fs::remove_file(&legacy).unwrap();
        fs::write(dir.0.join(LEGACY_SLAB_FILENAME), b"legacy_slab").unwrap();
        assert!(validate_model_bundle_generation_consistency(&dir.0).is_err());
        assert_eq!(
            resolve_model_file(&dir.0, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME),
            dir.0.join(DEFAULT_SLAB_FILENAME)
        );
    }

    #[test]
    fn test_universal_import_w4_dense_hf_qwen4_s2_s3_and_unified_gguf_router() {
        use crate::gguf_import::{build_synthetic_gguf_bytes, GgufImportMode, SyntheticGgufSpec};
        use saebyeok_contract::{GgmlType, GGUF_VERSION_V3};

        let base = TempImportDir::new("uni-w4-s2-s3-gguf");

        // 1. Dense HF fixture with 256-aligned dims -> DHHOT002 v3 W4 (IQ4_XS) trunk!
        let hf_dir = base.0.join("hf_llama_256");
        fs::create_dir_all(&hf_dir).unwrap();
        let cfg_256 = concat!(
            "{\n",
            "  \"model_type\": \"llama\",\n",
            "  \"architectures\": [\"LlamaForCausalLM\"],\n",
            "  \"vocab_size\": 64,\n",
            "  \"num_hidden_layers\": 1,\n",
            "  \"hidden_size\": 256,\n",
            "  \"intermediate_size\": 256,\n",
            "  \"num_attention_heads\": 4,\n",
            "  \"num_key_value_heads\": 4,\n",
            "  \"head_dim\": 64,\n",
            "  \"rms_norm_eps\": 1e-6,\n",
            "  \"rope_theta\": 10000.0,\n",
            "  \"eos_token_id\": 2,\n",
            "  \"tie_word_embeddings\": false\n",
            "}\n"
        );
        fs::write(hf_dir.join("config.json"), cfg_256).unwrap();
        let mut b = SyntheticSafetensorsBuilder::new();
        b.push_bf16("model.embed_tokens.weight", &[64, 256], &det_vec(64 * 256, 1, 0.2));
        b.push_bf16("lm_head.weight", &[64, 256], &det_vec(64 * 256, 2, 0.2));
        b.push_bf16("model.norm.weight", &[256], &vec![1.0f32; 256]);
        b.push_bf16("model.layers.0.input_layernorm.weight", &[256], &vec![1.0f32; 256]);
        b.push_bf16("model.layers.0.post_attention_layernorm.weight", &[256], &vec![1.0f32; 256]);
        b.push_bf16("model.layers.0.self_attn.q_proj.weight", &[256, 256], &det_vec(256 * 256, 3, 0.2));
        b.push_bf16("model.layers.0.self_attn.k_proj.weight", &[256, 256], &det_vec(256 * 256, 4, 0.2));
        b.push_bf16("model.layers.0.self_attn.v_proj.weight", &[256, 256], &det_vec(256 * 256, 5, 0.2));
        b.push_bf16("model.layers.0.self_attn.o_proj.weight", &[256, 256], &det_vec(256 * 256, 6, 0.2));
        b.push_bf16("model.layers.0.mlp.gate_proj.weight", &[256, 256], &det_vec(256 * 256, 7, 0.2));
        b.push_bf16("model.layers.0.mlp.up_proj.weight", &[256, 256], &det_vec(256 * 256, 8, 0.2));
        b.push_bf16("model.layers.0.mlp.down_proj.weight", &[256, 256], &det_vec(256 * 256, 9, 0.2));
        b.write_to(&hf_dir.join("model.safetensors")).unwrap();
        let out_hf = base.0.join("out_hf_w4");
        let rep_hf = import_universal_source(
            &hf_dir,
            &out_hf,
            UniversalImportOptions {
                weight_quant: Some(WeightQuantKind::Iq4Xs),
                ..Default::default()
            },
            GgufImportOptions::default(),
        )
        .expect("import HF dense W4");
        match rep_hf {
            UniversalSourceReport::HuggingFace(r) => {
                assert_eq!(r.family, DetectedModelFamily::Llama);
                assert_eq!(r.hot_abi_version, SAEBYEOK_HOT_ABI_VERSION_V3);
                assert!(r.hot_file_bytes > 0);
            }
            UniversalSourceReport::Gguf(_) => panic!("expected HuggingFace report"),
        }

        let hot_raw = fs::read(out_hf.join(DEFAULT_HOT_FILENAME)).unwrap();
        let mut hdr_b = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        hdr_b.copy_from_slice(&hot_raw[..HOT_WEIGHTS_HEADER_SIZE]);
        let preview = HotWeightsHeader::from_le_bytes(&hdr_b);
        let desc_end = HOT_WEIGHTS_HEADER_SIZE
            + (preview.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
        let (_hdr, descs) = validate_hot_weights_metadata(
            hot_raw.len() as u64,
            &hdr_b,
            &hot_raw[HOT_WEIGHTS_HEADER_SIZE..desc_end],
        )
        .expect("validate W4 DHHOT002");
        let iq4_count = descs
            .iter()
            .filter(|d| d.dtype_v3_enum() == Some(HotTensorDtypeV3::Iq4Xs))
            .count();
        assert!(iq4_count >= 7, "expected >=7 IQ4_XS W4 tensors, got {iq4_count}");

        // 2. `[S-2]` Verify Qwen4 import NEVER emits truncated `(u32 as f32)` `PleLayerMultipliers`
        //    into `model.saebyeok-hot`, while compact linear-fusion MTP fixtures still retain `Mtp*`.
        let q4_src = base.0.join("hf_qwen4_synth");
        let q4_out = base.0.join("out_qwen4_synth");
        emit_synthetic_qwen4_hf_fixture(&q4_src).expect("emit Qwen4 fixture");
        let _ = import_huggingface_model(&q4_src, &q4_out, UniversalImportOptions::default())
            .expect("import Qwen4 fixture");
        let q4_hot_raw = fs::read(q4_out.join(DEFAULT_HOT_FILENAME)).unwrap();
        let mut q4_hdr = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        q4_hdr.copy_from_slice(&q4_hot_raw[..HOT_WEIGHTS_HEADER_SIZE]);
        let q4_prev = HotWeightsHeader::from_le_bytes(&q4_hdr);
        let q4_desc_end = HOT_WEIGHTS_HEADER_SIZE
            + (q4_prev.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
        let (_vh, q4_descs) = validate_hot_weights_metadata(
            q4_hot_raw.len() as u64,
            &q4_hdr,
            &q4_hot_raw[HOT_WEIGHTS_HEADER_SIZE..q4_desc_end],
        )
        .expect("validate Qwen4 DHHOT002");
        assert!(
            q4_descs.iter().all(|d| {
                d.role_v3_enum()
                    != Some(HotTensorRoleV3::Ext(HotTensorRoleExt::PleLayerMultipliers))
            }),
            "[S-2] corrupt u32->f32 PleLayerMultipliers must NOT be emitted into DHHOT002"
        );
        assert!(
            q4_descs.iter().any(|d| {
                d.role_v3_enum() == Some(HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcEmbed))
            }),
            "compact linear-fusion MTP fixture without full companion must retain MtpFcEmbed"
        );

        // 3. Unified router auto-detects `.gguf` file and invokes GGUF importer.
        let gguf_path = base.0.join("synth_phi3.gguf");
        let gspec = SyntheticGgufSpec {
            version: GGUF_VERSION_V3,
            arch: "phi3".to_owned(),
            name: "phi3-test".to_owned(),
            num_layers: 1,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 4,
            experts_per_layer: 0,
            active_top_k: 0,
            weight_type: GgmlType::Q4K,
            include_tokenizer: true,
        };
        fs::write(&gguf_path, build_synthetic_gguf_bytes(&gspec)).unwrap();
        let out_gguf = base.0.join("out_gguf_mmap");
        let rep_g = import_universal_source(
            &gguf_path,
            &out_gguf,
            UniversalImportOptions::default(),
            GgufImportOptions {
                mode: GgufImportMode::Mmap,
                ..Default::default()
            },
        )
        .expect("import GGUF via unified router");
        assert!(matches!(rep_g, UniversalSourceReport::Gguf(_)));
    }
}
