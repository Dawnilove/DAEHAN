// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Streaming multi-shard `.safetensors` reader (with `model.safetensors.index.json`, visual/MTP
//! filtering, and 3D fused expert byte-subslice seeks), `DHHOT002` (`.saebyeok-hot` with Host-Tail
//! `BF16` `TokenEmbed`) + `DHSLAB02` (`.saebyeok-slab`) offline converter, and deterministic
//! decoupled Qwen3.6 `4L` fixture emitter (`100%` safe Rust, `0` raw-pointer blocks, `0` external crates).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use saebyeok_contract::{
    compute_hot_gpu_upload_end, crc32c, crc32c_update, encode_q16,
    validate_cold_expert_vq_ffn_slice, validate_hot_weights_metadata,
    validate_superslab_descriptors, ColdExpertVqFfnHeader, DeltaNetFooterSummary, ExpertSubSlice,
    HotTensorDescriptor, HotTensorDtype, HotTensorDtypeV3, HotTensorRole, HotTensorRoleExt,
    HotTensorRoleV3, HotWeightsHeader, LayerSuperSlabDescriptor, ModelTopologySpec,
    SuperSlabHeader, WeightQuantKind, COLD_EXPERT_VQ_FFN_HEADER_SIZE,
    DEFAULT_ACTIVATION_ELEM_BYTES, DELTANET_FOOTER_MAGIC, DELTANET_FOOTER_SIZE,
    EXPERT_SUBSLICE_SIZE, HOT_LAYER_GLOBAL, HOT_PAYLOAD_ALIGN, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE, LAYER_SUPERSLAB_DESCRIPTOR_SIZE, MAX_CONV_KERNEL_DIM,
    MAX_EXPERTS_PER_LAYER, MAX_LAYERS, Q4_SUPERBLOCK_WEIGHTS, QUANT_FORMAT_IQ4_XS_4_25B,
    QUANT_FORMAT_Q4_K_4_50B, QUANT_FORMAT_VQ_1_65B, SAEBYEOK_HOT_ABI_VERSION,
    SAEBYEOK_HOT_ABI_VERSION_V3, SUBSLICE_ALIGN_BYTES, SUPERSLAB_ALIGN_BYTES,
    SUPERSLAB_HEADER_SIZE, VQ165_CODEBOOK_BYTES,
};
use saebyeok_core::{
    bf16_le_to_f32, build_byte_to_unicode, decode_tensor_bytes_to_f32,
    dequantize_fp8_e4m3_subrange_with_f32_scales, f32_to_bf16_le, fit_vq165_matrix_64,
    json_escape_str, parse_json, parse_safetensors_header_bytes, parse_safetensors_header_prefix,
    quantize_row_symmetric_i8, Fp8ScaleLayout, JsonValue, ReferenceAttentionWeights,
    ReferenceModelConfig, ReferenceModelWeights4L, SafetensorsDtype, SafetensorsTensorMeta,
    TokenizerCodec, VQ165_BLOCK_WEIGHTS,
};

use crate::aligned_arena::AlignedArena;
use crate::fp8_stream::{
    resolve_fp8_block_size, resolve_ple_shared_scale_name, validate_fp8_scale_meta, Fp8ScaleCache,
};
use crate::simd_q4::{pack_cold_expert_q4_ffn, q4_packed_row_bytes, q4_quantize_rows_into};
use crate::slab_store::LoadedSuperSlabGeneration;
pub use crate::vq_ffn_eval::eval_cold_expert_vq_ffn_slice;
#[allow(unused_imports)]
pub(crate) use crate::vq_ffn_eval::{
    decode_cold_expert_header, eval_cold_expert_vq_ffn_slice_multi_token,
    eval_cold_vq165_rows_range, eval_cold_vq165_rows_range_multi_token,
    eval_cold_vq165_rows_range_with_bias,
};

/// Maximum scratch chunk size (`16 MiB`) used when streaming `.safetensors` tensors from disk.
pub const STREAM_READ_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Row chunk size used when streaming massive `[vocab_size, hidden_dim]` global matrices
/// (`LmHead`, `TokenEmbed`) so peak conversion RAM stays `<= 256 MiB`.
const STREAM_VOCAB_ROW_CHUNK: usize = 4_096;
/// Maximum single-tensor decoded `FP32` buffer ceiling (`2 GiB`) to guarantee bounded conversion RAM.
const MAX_SINGLE_TENSOR_F32_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Total worker-thread scratch budget (`128 MiB`) for parallel cold-expert quantization so
/// streaming BF16/FP8 -> `DHHOT002` v3 + `DHSLAB02` `Q4FF`/`VQFF` stays `<= 256 MiB` peak RAM.
const MAX_COLD_WORKER_SCRATCH_BUDGET_BYTES: u64 = 128 * 1024 * 1024;
/// Number of cold experts quantized per streaming write batch (`16 * ~1.6 MiB ≈ 25.6 MiB`).
const STREAM_COLD_EXPERT_BATCH: usize = 16;
/// Maximum `DHSLAB02` image size (`256 MiB`) verified in-memory via `LoadedSuperSlabGeneration`;
/// larger multi-GB images are verified streamingly one layer SuperSlab at a time.
const MAX_INMEM_SLAB_VERIFY_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum number of parallel worker threads used during cold-expert quantization.
const MAX_VQ_WORKER_THREADS: usize = 8;
/// Default Lloyd-Max iteration count for `1.65-bit` 64-centroid VQ fitting.
const DEFAULT_VQ165_LLOYD_ITERS: usize = 4;
/// Maximum open shard file descriptors cached simultaneously inside [`ShardReaderCache`].
const SHARD_READER_CACHE_MAX_FILES: usize = 2;

#[inline]
fn is_visual_tensor(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("visual.")
}

#[inline]
fn is_ignored_auxiliary_tensor(name: &str) -> bool {
    is_visual_tensor(name) || name.starts_with("mtp.")
}

/// Returns `true` for HuggingFace `FP8` companion scale/scale_inv auxiliary tensors
/// (`*.weight_scale_inv`, `*.weight_scale`, `*_scale_inv`, `*_scale`, `*.scale_inv`, `*.scale`).
#[inline]
pub(crate) fn is_fp8_scale_auxiliary_tensor(name: &str) -> bool {
    name.ends_with(".weight_scale_inv")
        || name.ends_with(".weight_scale")
        || name.ends_with("_scale_inv")
        || name.ends_with("_scale")
        || name.ends_with(".scale_inv")
        || name.ends_with(".scale")
}

/// Parse optional `quantization_config.weight_block_size` (`[block_r, block_c]`) from a parsed
/// HuggingFace `config.json` root object, failing closed on unsupported `quant_method` / `fmt`
/// or zero/malformed block dimensions.
pub(crate) fn parse_fp8_weight_block_size_from_json_root(
    root: &JsonValue,
) -> Result<Option<(usize, usize)>, String> {
    let text_cfg = root
        .get("text_config")
        .filter(|v| v.as_object().is_some());
    let qcfg_val = text_cfg
        .and_then(|tc| tc.get("quantization_config"))
        .or_else(|| root.get("quantization_config"));
    let Some(qcfg_val) = qcfg_val else {
        return Ok(None);
    };
    if matches!(qcfg_val, JsonValue::Null) {
        return Ok(None);
    }
    let qcfg = qcfg_val
        .as_object()
        .ok_or_else(|| "config.json 'quantization_config' must be a JSON object".to_owned())?;

    if let Some(qm_val) = qcfg.get("quant_method") {
        if !matches!(qm_val, JsonValue::Null) {
            let qm = qm_val
                .as_str()
                .ok_or_else(|| "quantization_config.quant_method must be a string".to_owned())?;
            let qm_low = qm.to_ascii_lowercase();
            if !matches!(qm_low.as_str(), "fp8" | "f8_e4m3" | "fp8_e4m3") {
                return Err(format!(
                    "unsupported quantization_config.quant_method '{qm}' (only 'fp8' F8_E4M3 is supported)"
                ));
            }
        }
    }

    for fmt_key in ["fmt", "format"] {
        if let Some(fmt_val) = qcfg.get(fmt_key) {
            if !matches!(fmt_val, JsonValue::Null) {
                let fmt_s = fmt_val
                    .as_str()
                    .ok_or_else(|| format!("quantization_config.{fmt_key} must be a string"))?;
                let low = fmt_s.to_ascii_lowercase();
                if !matches!(low.as_str(), "e4m3" | "e4m3fn" | "f8_e4m3" | "float8_e4m3fn") {
                    return Err(format!(
                        "unsupported FP8 format '{fmt_s}' in quantization_config.{fmt_key} (expected 'e4m3')"
                    ));
                }
            }
        }
    }

    if let Some(wbs_val) = qcfg
        .get("weight_block_size")
        .or_else(|| qcfg.get("block_size"))
    {
        if matches!(wbs_val, JsonValue::Null) {
            return Ok(None);
        }
        if let Some(arr) = wbs_val.as_array() {
            if arr.len() != 2 {
                return Err(format!(
                    "quantization_config.weight_block_size must have 2 integers [block_r, block_c], got len {}",
                    arr.len()
                ));
            }
            let br_u64 = arr[0].as_u64().ok_or_else(|| {
                "quantization_config.weight_block_size[0] must be a positive integer".to_owned()
            })?;
            let bc_u64 = arr[1].as_u64().ok_or_else(|| {
                "quantization_config.weight_block_size[1] must be a positive integer".to_owned()
            })?;
            let br = usize::try_from(br_u64)
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| "quantization_config.weight_block_size[0] must be >= 1".to_owned())?;
            let bc = usize::try_from(bc_u64)
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| "quantization_config.weight_block_size[1] must be >= 1".to_owned())?;
            return Ok(Some((br, bc)));
        }
        if let Some(single_u64) = wbs_val.as_u64() {
            let b = usize::try_from(single_u64)
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| "quantization_config.block_size must be >= 1".to_owned())?;
            return Ok(Some((b, b)));
        }
        return Err(
            "quantization_config.weight_block_size must be a [block_r, block_c] integer array"
                .to_owned(),
        );
    }

    Ok(None)
}

#[derive(Debug, Clone)]
struct IndexedTensor {
    shard_idx: usize,
    data_base_offset: u64,
    meta: SafetensorsTensorMeta,
}

/// Thread-safe 2-slot LRU cache of open `Arc<File>` shard handles.
///
/// All reads execute outside the cache mutex using offset-stateless `pread64`
/// (`std::os::unix::fs::FileExt::read_exact_at`), eliminating both `30,000+` `File::open` calls
/// and POSIX shared-FD `seek` offset races across 8 parallel VQ worker threads (`[BLK-06]`).
#[derive(Debug, Default)]
struct ShardReaderCache {
    lru: Vec<(usize, Arc<File>)>,
}

impl ShardReaderCache {
    fn get(&mut self, shard_idx: usize) -> Option<Arc<File>> {
        let pos = self.lru.iter().position(|(idx, _)| *idx == shard_idx)?;
        let entry = self.lru.remove(pos);
        let file = Arc::clone(&entry.1);
        self.lru.push(entry);
        Some(file)
    }

    fn insert(&mut self, shard_idx: usize, file: Arc<File>) {
        if let Some(pos) = self.lru.iter().position(|(idx, _)| *idx == shard_idx) {
            self.lru.remove(pos);
        } else if self.lru.len() >= SHARD_READER_CACHE_MAX_FILES {
            self.lru.remove(0);
        }
        self.lru.push((shard_idx, file));
    }

    fn clear(&mut self) {
        self.lru.clear();
    }
}

struct ResolvedFp8Scale {
    layout: Fp8ScaleLayout,
    scales_f32: Arc<[f32]>,
}

fn read_file_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut rem = dst;
        let mut cur_off = offset;
        while !rem.is_empty() {
            match file.seek_read(rem, cur_off) {
                Ok(0) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer via seek_read",
                    ));
                }
                Ok(n) => {
                    rem = &mut rem[n..];
                    cur_off = cur_off.checked_add(n as u64).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "seek_read offset overflow",
                        )
                    })?;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset, dst);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positioned file read unsupported on target OS",
        ))
    }
}

/// Low-RAM streaming reader over a directory of one or more `.safetensors` shards.
///
/// Supports both single-shard `model.safetensors` and sharded `model.safetensors.index.json`
/// layouts. Opens each shard read-only, parses ONLY the 8-byte length prefix + JSON header
/// (`<= 64 MiB`), audits non-overlapping bounds via [`parse_safetensors_header_bytes`], separates
/// `*_scale_inv` / `*_scale` FP8 auxiliary scale tensors from model weights, ignores non-text
/// `model.visual.*` / `visual.*` / `mtp.*` tensors when requested, and streams full tensors or
/// arbitrary element subranges (`3D` fused experts, `LmHead` / `TokenEmbed` row chunks, `F8_E4M3`
/// block/shared-scalar dequantization) in bounded `<= 16 MiB` `pread64` chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamerFilter {
    TextOnly,
    VisionOnly,
    All,
}

#[derive(Debug, Clone)]
pub struct SafetensorsDirectoryStreamer {
    shard_paths: Vec<PathBuf>,
    tensors: BTreeMap<String, IndexedTensor>,
    scale_tensors: BTreeMap<String, IndexedTensor>,
    fp8_weight_block_size: Option<(usize, usize)>,
    reader_cache: Arc<Mutex<ShardReaderCache>>,
    fp8_scale_cache: Arc<Fp8ScaleCache>,
    shard_open_calls: Arc<AtomicU64>,
}

impl SafetensorsDirectoryStreamer {
    /// Scan `safetensors_dir` (honoring `model.safetensors.index.json` when present, else all
    /// `*.safetensors` sorted deterministically by filename) and audit every shard header,
    /// indexing text-backbone tensors (ignoring `model.visual.*` / `mtp.*`).
    pub fn open(safetensors_dir: &Path) -> Result<Self, String> {
        Self::open_filtered(safetensors_dir, StreamerFilter::TextOnly)
    }

    /// Scan `safetensors_dir` and index ONLY `model.visual.*` / `visual.*` tensors (`<= 64 MiB`
    /// header parsing only; zero whole-shard reads) for streaming `model.saebyeok-vis` extraction.
    pub fn open_vision_only(safetensors_dir: &Path) -> Result<Self, String> {
        Self::open_filtered(safetensors_dir, StreamerFilter::VisionOnly)
    }

    /// Scan `safetensors_dir` and index ALL tensors across every shard (including `mtp.*`,
    /// `ple.*`, `hyper_connection*`, `model.visual.*`) for universal `DHHOT002` v3 + `DHPLE001`
    /// streaming import (`<= 64 MiB` header parsing only; zero whole-shard reads).
    pub fn open_all(safetensors_dir: &Path) -> Result<Self, String> {
        Self::open_filtered(safetensors_dir, StreamerFilter::All)
    }

    fn open_filtered(safetensors_dir: &Path, filter: StreamerFilter) -> Result<Self, String> {
        let mut shard_files: Vec<(String, PathBuf)> = Vec::new();
        let index_path = safetensors_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let index_str = fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read '{}': {e}", index_path.display()))?;
            let index_json = parse_json(&index_str)
                .map_err(|e| format!("invalid '{}': {e}", index_path.display()))?;
            let weight_map = index_json
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    "model.safetensors.index.json missing object 'weight_map'".to_owned()
                })?;
            let mut unique_shards: BTreeSet<String> = BTreeSet::new();
            for (_tensor_name, shard_val) in weight_map {
                let shard_name = shard_val.as_str().ok_or_else(|| {
                    "model.safetensors.index.json weight_map values must be strings".to_owned()
                })?;
                if shard_name.is_empty()
                    || shard_name.contains('\0')
                    || shard_name.contains('/')
                    || shard_name.contains('\\')
                    || shard_name.contains("..")
                {
                    return Err(format!(
                        "unsafe shard filename '{shard_name}' in model.safetensors.index.json"
                    ));
                }
                unique_shards.insert(shard_name.to_owned());
            }
            for file_name in unique_shards {
                let path = safetensors_dir.join(&file_name);
                if !path.is_file() {
                    return Err(format!(
                        "shard '{file_name}' referenced by model.safetensors.index.json not found in '{}'",
                        safetensors_dir.display()
                    ));
                }
                shard_files.push((file_name, path));
            }
        } else {
            let entries = fs::read_dir(safetensors_dir).map_err(|e| {
                format!(
                    "failed to read safetensors directory '{}': {e}",
                    safetensors_dir.display()
                )
            })?;

            for entry_res in entries {
                let entry =
                    entry_res.map_err(|e| format!("failed to iterate safetensors dir: {e}"))?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !ext.eq_ignore_ascii_case("safetensors") {
                    continue;
                }
                let file_name = entry.file_name().to_string_lossy().into_owned();
                shard_files.push((file_name, path));
            }
            shard_files.sort_by(|a, b| a.0.cmp(&b.0));
        }

        if shard_files.is_empty() {
            return Err(format!(
                "no '*.safetensors' shards found in '{}'",
                safetensors_dir.display()
            ));
        }

        let mut fp8_weight_block_size = None;
        let cfg_path = safetensors_dir.join("config.json");
        if cfg_path.is_file() {
            if let Ok(cfg_str) = fs::read_to_string(&cfg_path) {
                if let Ok(cfg_root) = parse_json(&cfg_str) {
                    fp8_weight_block_size =
                        parse_fp8_weight_block_size_from_json_root(&cfg_root)?;
                }
            }
        }

        let mut shard_paths = Vec::with_capacity(shard_files.len());
        let mut tensors: BTreeMap<String, IndexedTensor> = BTreeMap::new();
        let mut scale_tensors: BTreeMap<String, IndexedTensor> = BTreeMap::new();

        for (shard_idx, (file_name, path)) in shard_files.into_iter().enumerate() {
            let mut file = File::open(&path)
                .map_err(|e| format!("failed to open shard '{file_name}': {e}"))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("failed to stat shard '{file_name}': {e}"))?
                .len();
            if file_len < 8 {
                return Err(format!(
                    "shard '{file_name}' too short ({file_len} B < 8 B header prefix)"
                ));
            }

            let mut prefix = [0u8; 8];
            file.read_exact(&mut prefix)
                .map_err(|e| format!("failed to read 8B prefix of '{file_name}': {e}"))?;
            let header_len = parse_safetensors_header_prefix(&prefix)
                .map_err(|e| format!("invalid header prefix in '{file_name}': {e}"))?;

            let data_base_offset = 8u64
                .checked_add(header_len as u64)
                .ok_or_else(|| format!("header length overflow in '{file_name}'"))?;
            if data_base_offset > file_len {
                return Err(format!(
                    "shard '{file_name}' truncated: 8 + header_len ({data_base_offset}) > file_len ({file_len})"
                ));
            }

            let mut header_buf = vec![0u8; header_len];
            file.read_exact(&mut header_buf)
                .map_err(|e| format!("failed to read JSON header of '{file_name}': {e}"))?;
            let data_section_len = file_len - data_base_offset;
            let manifest = parse_safetensors_header_bytes(&header_buf, data_section_len)
                .map_err(|e| format!("shard '{file_name}' header audit failed: {e}"))?;

            for (name, meta) in manifest.tensors {
                if is_fp8_scale_auxiliary_tensor(&name) {
                    if scale_tensors.contains_key(&name) {
                        return Err(format!(
                            "duplicate FP8 scale tensor '{name}' encountered in shard '{file_name}'"
                        ));
                    }
                    scale_tensors.insert(
                        name,
                        IndexedTensor {
                            shard_idx,
                            data_base_offset,
                            meta,
                        },
                    );
                    continue;
                }
                match filter {
                    StreamerFilter::VisionOnly => {
                        if !is_visual_tensor(&name) {
                            continue;
                        }
                    }
                    StreamerFilter::TextOnly => {
                        if is_ignored_auxiliary_tensor(&name) {
                            continue;
                        }
                    }
                    StreamerFilter::All => {}
                }
                if tensors.contains_key(&name) {
                    return Err(format!(
                        "duplicate tensor '{name}' encountered in shard '{file_name}'"
                    ));
                }
                tensors.insert(
                    name,
                    IndexedTensor {
                        shard_idx,
                        data_base_offset,
                        meta,
                    },
                );
            }
            shard_paths.push(path);
        }

        Ok(Self {
            shard_paths,
            tensors,
            scale_tensors,
            fp8_weight_block_size,
            reader_cache: Arc::new(Mutex::new(ShardReaderCache::default())),
            fp8_scale_cache: Arc::new(Fp8ScaleCache::new()),
            shard_open_calls: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Override or set the `FP8` `(block_r, block_c)` tile parsed from `config.json`
    /// `quantization_config.weight_block_size`.
    pub fn set_fp8_weight_block_size(&mut self, block_size: Option<(usize, usize)>) {
        self.fp8_weight_block_size = block_size;
    }

    /// Configured `FP8` `(block_r, block_c)` tile from `quantization_config.weight_block_size`, if any.
    #[must_use]
    pub const fn fp8_weight_block_size(&self) -> Option<(usize, usize)> {
        self.fp8_weight_block_size
    }

    /// Number of indexed `.safetensors` shard files.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// Total number of indexed non-scale model tensors across all shards.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Total number of indexed auxiliary FP8 scale tensors (`*_scale_inv` / `*_scale`).
    #[must_use]
    pub fn scale_tensor_count(&self) -> usize {
        self.scale_tensors.len()
    }

    /// Number of `File::open` calls performed on shard payloads via [`ShardReaderCache`].
    #[must_use]
    pub fn shard_open_count(&self) -> u64 {
        self.shard_open_calls.load(Ordering::Relaxed)
    }

    /// Number of decoded `FP32` scale tensors currently retained in memory.
    #[must_use]
    pub fn cached_fp8_scale_count(&self) -> usize {
        self.fp8_scale_cache.len()
    }

    /// Return a previously cached companion FP8 scale slice if loaded.
    #[must_use]
    pub fn cached_scale_arc(&self, scale_name: &str) -> Option<Arc<[f32]>> {
        self.fp8_scale_cache.get(scale_name)
    }

    /// Look up validated tensor metadata by exact tensor name.
    #[must_use]
    pub fn tensor_meta(&self, name: &str) -> Option<&SafetensorsTensorMeta> {
        self.tensors.get(name).map(|entry| &entry.meta)
    }

    /// Look up validated auxiliary FP8 scale tensor metadata by exact tensor name.
    #[must_use]
    pub fn scale_tensor_meta(&self, name: &str) -> Option<&SafetensorsTensorMeta> {
        self.scale_tensors.get(name).map(|entry| &entry.meta)
    }

    /// Iterate over all indexed non-scale tensor names in deterministic sorted order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Drop cached open shard `Arc<File>` handles immediately.
    pub fn clear_shard_reader_cache(&self) {
        self.reader_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn get_or_open_shard(&self, shard_idx: usize, tensor_name: &str) -> Result<Arc<File>, String> {
        let mut guard = self
            .reader_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = guard.get(shard_idx) {
            return Ok(cached);
        }
        let shard_path = &self.shard_paths[shard_idx];
        let file = File::open(shard_path).map_err(|e| {
            format!(
                "failed to open shard '{}' for tensor '{tensor_name}': {e}",
                shard_path.display()
            )
        })?;
        self.shard_open_calls.fetch_add(1, Ordering::Relaxed);
        let arc = Arc::new(file);
        guard.insert(shard_idx, Arc::clone(&arc));
        Ok(arc)
    }

    fn read_shard_exact_at(
        &self,
        shard_idx: usize,
        offset: u64,
        dst: &mut [u8],
        tensor_name: &str,
    ) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let file = self.get_or_open_shard(shard_idx, tensor_name)?;
        read_file_exact_at(&file, offset, dst).map_err(|e| {
            format!(
                "failed to pread {} B for tensor '{tensor_name}' at offset {offset}: {e}",
                dst.len()
            )
        })
    }

    fn read_indexed_tensor_raw_bytes(
        &self,
        name: &str,
        entry: &IndexedTensor,
    ) -> Result<Vec<u8>, String> {
        let byte_len_u64 = entry
            .meta
            .data_offsets
            .1
            .checked_sub(entry.meta.data_offsets.0)
            .ok_or_else(|| format!("invalid byte span for tensor '{name}'"))?;
        if byte_len_u64 > MAX_SINGLE_TENSOR_F32_BYTES {
            return Err(format!(
                "tensor '{name}' raw byte length ({byte_len_u64} B) exceeds 2 GiB streaming ceiling"
            ));
        }
        let byte_len = usize::try_from(byte_len_u64)
            .map_err(|_| format!("tensor '{name}' byte length overflows usize"))?;
        let abs_start = entry
            .data_base_offset
            .checked_add(entry.meta.data_offsets.0)
            .ok_or_else(|| format!("tensor '{name}' seek offset overflow"))?;
        let mut out = vec![0u8; byte_len];
        self.read_shard_exact_at(entry.shard_idx, abs_start, &mut out, name)?;
        Ok(out)
    }

    /// Pre-warm all scalar (`numel == 1`) FP8 scale tensors into the permanently pinned scale cache
    /// so shared `model-00001` scalar scales (such as `ngram_embedding.weight_scale`) survive even
    /// if earlier shards are evicted or unlinked during staged imports.
    pub fn prewarm_shared_fp8_scalar_scales(&self) -> Result<usize, String> {
        let mut warmed = 0usize;
        for (scale_name, scale_entry) in &self.scale_tensors {
            if scale_entry.meta.numel() == Some(1) {
                let _ = self.load_and_cache_fp8_scale_f32(scale_name, scale_entry)?;
                warmed += 1;
            }
        }
        Ok(warmed)
    }

    fn load_and_cache_fp8_scale_f32(
        &self,
        scale_name: &str,
        scale_entry: &IndexedTensor,
    ) -> Result<Arc<[f32]>, String> {
        validate_fp8_scale_meta(scale_name, Some(&scale_entry.meta))?;
        if let Some(cached) = self.fp8_scale_cache.get(scale_name) {
            return Ok(cached);
        }

        let numel_u64 = scale_entry
            .meta
            .numel()
            .ok_or_else(|| format!("FP8 scale tensor '{scale_name}' numel overflow"))?;
        if numel_u64 == 0 {
            return Err(format!("FP8 scale tensor '{scale_name}' is empty"));
        }
        let numel = usize::try_from(numel_u64)
            .map_err(|_| format!("FP8 scale tensor '{scale_name}' numel overflows usize"))?;
        let raw = self.read_indexed_tensor_raw_bytes(scale_name, scale_entry)?;
        let mut decoded = vec![0.0f32; numel];
        decode_tensor_bytes_to_f32(scale_entry.meta.dtype, &raw, &mut decoded)
            .map_err(|e| format!("failed to decode FP8 scale tensor '{scale_name}': {e}"))?;

        for (idx, &s) in decoded.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(format!(
                    "FP8 scale tensor '{scale_name}' has invalid non-positive/non-finite scale {s} at index {idx}"
                ));
            }
        }

        let arc: Arc<[f32]> = Arc::from(decoded.into_boxed_slice());
        Ok(self.fp8_scale_cache.insert(scale_name.to_owned(), arc))
    }

    fn infer_fp8_block_pair(
        &self,
        weight_name: &str,
        _scale_name: &str,
        rows: usize,
        cols: usize,
        sr: usize,
        sc: usize,
    ) -> Result<(usize, usize), String> {
        let configured = self.fp8_weight_block_size.map(|(br, bc)| [br, bc]);
        resolve_fp8_block_size(configured, weight_name, rows, cols, sr, sc)
    }

    /// Resolve and cache the companion dequantization scale tensor for `F8_E4M3` tensor `weight_name`:
    /// 1. Direct companion `.weight_scale_inv` / `.weight_scale` / `*_scale_inv` / `*_scale`.
    /// 2. Canonical shared PLE scalar `weight_scale` (`.shard_` / `.shards.{s}.` via [`resolve_ple_shared_scale_name`]).
    /// 3. Ancestor module shared scalar `.weight_scale_inv` / `.weight_scale`.
    fn resolve_fp8_scale_cached(
        &self,
        weight_name: &str,
        weight_meta: &SafetensorsTensorMeta,
    ) -> Result<ResolvedFp8Scale, String> {
        let stem_opt = weight_name.strip_suffix(".weight");
        let direct_candidates: Vec<String> = if let Some(stem) = stem_opt {
            vec![
                format!("{stem}.weight_scale_inv"),
                format!("{stem}.weight_scale"),
                format!("{stem}_scale_inv"),
                format!("{stem}_scale"),
                format!("{stem}.scale_inv"),
                format!("{stem}.scale"),
            ]
        } else {
            vec![
                format!("{weight_name}_scale_inv"),
                format!("{weight_name}.weight_scale_inv"),
                format!("{weight_name}_scale"),
                format!("{weight_name}.weight_scale"),
                format!("{weight_name}.scale_inv"),
                format!("{weight_name}.scale"),
            ]
        };

        let mut matched: Option<(&str, &IndexedTensor, bool)> = None;
        for cand in &direct_candidates {
            if let Some((k, v)) = self.scale_tensors.get_key_value(cand.as_str()) {
                matched = Some((k.as_str(), v, false));
                break;
            }
        }

        if matched.is_none() {
            if let Some(shared_ple) = resolve_ple_shared_scale_name(weight_name) {
                if let Some((k, v)) = self.scale_tensors.get_key_value(shared_ple.as_str()) {
                    if v.meta.numel() != Some(1) {
                        return Err(format!(
                            "shared PLE FP8 scale '{k}' for '{weight_name}' must be scalar (numel == 1), got shape {:?}",
                            v.meta.shape
                        ));
                    }
                    matched = Some((k.as_str(), v, true));
                }
            }
        }

        if matched.is_none() {
            let mut cur = stem_opt.unwrap_or(weight_name);
            while let Some((parent, _leaf)) = cur.rsplit_once('.') {
                if matches!(parent, "model" | "language_model") {
                    break;
                }
                let ancestor_cands = [
                    format!("{parent}.weight_scale_inv"),
                    format!("{parent}.weight_scale"),
                    format!("{parent}.scale_inv"),
                    format!("{parent}.scale"),
                ];
                for cand in &ancestor_cands {
                    if let Some((k, v)) = self.scale_tensors.get_key_value(cand.as_str()) {
                        if v.meta.numel() != Some(1) {
                            return Err(format!(
                                "ancestor shared FP8 scale '{k}' for '{weight_name}' must be scalar (numel == 1), got shape {:?}",
                                v.meta.shape
                            ));
                        }
                        matched = Some((k.as_str(), v, true));
                        break;
                    }
                }
                if matched.is_some() {
                    break;
                }
                cur = parent;
            }
        }

        let (scale_name, scale_entry, is_ancestor_shared) = matched.ok_or_else(|| {
            format!(
                "F8_E4M3 tensor '{weight_name}' missing companion scale tensor (.weight_scale_inv / .weight_scale)"
            )
        })?;

        let scale_numel = scale_entry
            .meta
            .numel()
            .ok_or_else(|| format!("FP8 scale tensor '{scale_name}' shape overflow"))?;
        let s_shape = &scale_entry.meta.shape;
        let w_shape = &weight_meta.shape;

        let layout = if is_ancestor_shared || s_shape.is_empty() || s_shape.as_slice() == [1] {
            if scale_numel != 1 {
                return Err(format!(
                    "FP8 scalar scale '{scale_name}' expected 1 element, got {scale_numel}"
                ));
            }
            Fp8ScaleLayout::PerTensorScalar
        } else if w_shape.len() == 2 {
            let (rows, cols) = (w_shape[0], w_shape[1]);
            if s_shape.as_slice() == [rows] {
                Fp8ScaleLayout::Block2D {
                    rows,
                    cols,
                    block_r: 1,
                    block_c: cols,
                }
            } else if s_shape.len() == 2 {
                let (block_r, block_c) = self.infer_fp8_block_pair(
                    weight_name,
                    scale_name,
                    rows,
                    cols,
                    s_shape[0],
                    s_shape[1],
                )?;
                Fp8ScaleLayout::Block2D {
                    rows,
                    cols,
                    block_r,
                    block_c,
                }
            } else if scale_numel == 1 {
                Fp8ScaleLayout::PerTensorScalar
            } else {
                return Err(format!(
                    "2D F8_E4M3 tensor '{weight_name}' {:?} incompatible with scale '{scale_name}' {:?}",
                    w_shape, s_shape
                ));
            }
        } else if w_shape.len() == 3 {
            let (outer, rows, cols) = (w_shape[0], w_shape[1], w_shape[2]);
            if s_shape.len() == 3 {
                if s_shape[0] != outer {
                    return Err(format!(
                        "3D F8_E4M3 tensor '{weight_name}' outer dim {outer} != scale '{scale_name}' outer dim {}",
                        s_shape[0]
                    ));
                }
                let (block_r, block_c) = self.infer_fp8_block_pair(
                    weight_name,
                    scale_name,
                    rows,
                    cols,
                    s_shape[1],
                    s_shape[2],
                )?;
                Fp8ScaleLayout::Block3D {
                    outer,
                    rows,
                    cols,
                    block_r,
                    block_c,
                }
            } else if scale_numel == 1 {
                Fp8ScaleLayout::PerTensorScalar
            } else {
                return Err(format!(
                    "3D F8_E4M3 tensor '{weight_name}' {:?} incompatible with scale '{scale_name}' {:?}",
                    w_shape, s_shape
                ));
            }
        } else if scale_numel == 1 {
            Fp8ScaleLayout::PerTensorScalar
        } else {
            return Err(format!(
                "F8_E4M3 tensor '{weight_name}' {:?} only supports scalar scale, got '{scale_name}' {:?}",
                w_shape, s_shape
            ));
        };

        let scales_f32 = self.load_and_cache_fp8_scale_f32(scale_name, scale_entry)?;
        Ok(ResolvedFp8Scale { layout, scales_f32 })
    }

    /// Read exact raw little-endian bytes of tensor `name` (supports integer dtypes like `I64`).
    pub fn read_tensor_raw_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .tensors
            .get(name)
            .or_else(|| self.scale_tensors.get(name))
            .ok_or_else(|| format!("missing required safetensors tensor '{name}'"))?;
        self.read_indexed_tensor_raw_bytes(name, entry)
    }

    /// Stream and decode an arbitrary element subrange `[elem_offset .. elem_offset + dst.len())`
    /// of tensor `name` (`BF16`, `F16`, `F32`, or `F8_E4M3`) directly from disk using stateless
    /// `pread64` (`read_exact_at`) via [`ShardReaderCache`] and a bounded `<= 16 MiB` scratch buffer.
    pub fn read_tensor_subrange_f32(
        &self,
        name: &str,
        elem_offset: u64,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing required safetensors tensor '{name}'"))?;
        let total_numel = entry
            .meta
            .numel()
            .ok_or_else(|| format!("tensor '{name}' element count overflow"))?;
        let end_elem = elem_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| format!("tensor '{name}' subrange overflow"))?;
        if end_elem > total_numel {
            return Err(format!(
                "tensor '{name}' subrange [{elem_offset}..{end_elem}) exceeds numel {total_numel}"
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }

        let fp8_resolved = if entry.meta.dtype == SafetensorsDtype::F8_E4M3 {
            Some(self.resolve_fp8_scale_cached(name, &entry.meta)?)
        } else {
            None
        };

        let elem_bytes_u64 = entry.meta.dtype.elem_bytes();
        let byte_offset = elem_offset
            .checked_mul(elem_bytes_u64)
            .ok_or_else(|| format!("tensor '{name}' subrange byte offset overflow"))?;
        let abs_start = entry
            .data_base_offset
            .checked_add(entry.meta.data_offsets.0)
            .and_then(|v| v.checked_add(byte_offset))
            .ok_or_else(|| format!("tensor '{name}' seek offset overflow"))?;

        let elem_bytes = elem_bytes_u64 as usize;
        let max_chunk_elems = (STREAM_READ_CHUNK_BYTES / elem_bytes).max(1);
        let alloc_elems = dst.len().min(max_chunk_elems);
        let mut raw_buf = vec![0u8; alloc_elems * elem_bytes];

        let mut elem_pos = 0usize;
        while elem_pos < dst.len() {
            let chunk_elems = (dst.len() - elem_pos).min(max_chunk_elems);
            let chunk_bytes = chunk_elems * elem_bytes;
            let chunk_abs_offset = abs_start
                .checked_add((elem_pos as u64).saturating_mul(elem_bytes_u64))
                .ok_or_else(|| format!("tensor '{name}' chunk offset overflow"))?;
            let raw_slice = &mut raw_buf[..chunk_bytes];
            self.read_shard_exact_at(entry.shard_idx, chunk_abs_offset, raw_slice, name)?;
            if let Some(ref fp8) = fp8_resolved {
                dequantize_fp8_e4m3_subrange_with_f32_scales(
                    raw_slice,
                    elem_offset + (elem_pos as u64),
                    fp8.layout,
                    &fp8.scales_f32,
                    &mut dst[elem_pos..elem_pos + chunk_elems],
                )
                .map_err(|e| format!("failed to dequantize F8_E4M3 tensor '{name}': {e}"))?;
            } else {
                decode_tensor_bytes_to_f32(
                    entry.meta.dtype,
                    raw_slice,
                    &mut dst[elem_pos..elem_pos + chunk_elems],
                )
                .map_err(|e| format!("failed to decode tensor '{name}': {e}"))?;
            }
            elem_pos += chunk_elems;
        }

        Ok(())
    }

    /// Stream and decode tensor `name` (`BF16`, `F16`, `F32`, or `F8_E4M3`) into `dst` using a
    /// bounded `<= 16 MiB` scratch buffer.
    pub fn read_tensor_f32(&self, name: &str, dst: &mut [f32]) -> Result<(), String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing required safetensors tensor '{name}'"))?;
        let expected_numel = entry
            .meta
            .numel()
            .ok_or_else(|| format!("tensor '{name}' element count overflow"))?;
        if expected_numel != dst.len() as u64 {
            return Err(format!(
                "tensor '{name}' length mismatch: dst has {} elems, manifest has {expected_numel}",
                dst.len()
            ));
        }
        self.read_tensor_subrange_f32(name, 0, dst)
    }

    /// Stream an element subrange of tensor `name` as little-endian `BF16` bytes (`2 * num_elems` B).
    /// Performs a direct zero-conversion `pread64` copy when the source shard dtype is already `BF16`.
    pub fn read_tensor_subrange_bf16_le(
        &self,
        name: &str,
        elem_offset: u64,
        out_bf16_le: &mut [u8],
    ) -> Result<(), String> {
        if out_bf16_le.len() % 2 != 0 {
            return Err(format!(
                "tensor '{name}' BF16 output byte length ({}) must be even",
                out_bf16_le.len()
            ));
        }
        let num_elems = out_bf16_le.len() / 2;
        if num_elems == 0 {
            return Ok(());
        }
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing required safetensors tensor '{name}'"))?;
        let total_numel = entry
            .meta
            .numel()
            .ok_or_else(|| format!("tensor '{name}' element count overflow"))?;
        let end_elem = elem_offset
            .checked_add(num_elems as u64)
            .ok_or_else(|| format!("tensor '{name}' BF16 subrange overflow"))?;
        if end_elem > total_numel {
            return Err(format!(
                "tensor '{name}' BF16 subrange [{elem_offset}..{end_elem}) exceeds numel {total_numel}"
            ));
        }

        if entry.meta.dtype == SafetensorsDtype::BF16 {
            let byte_offset = elem_offset
                .checked_mul(2)
                .ok_or_else(|| format!("tensor '{name}' BF16 seek offset overflow"))?;
            let abs_start = entry
                .data_base_offset
                .checked_add(entry.meta.data_offsets.0)
                .and_then(|v| v.checked_add(byte_offset))
                .ok_or_else(|| format!("tensor '{name}' BF16 abs seek overflow"))?;
            self.read_shard_exact_at(entry.shard_idx, abs_start, out_bf16_le, name)?;
            return Ok(());
        }

        let mut tmp_f32 = vec![0.0f32; num_elems];
        self.read_tensor_subrange_f32(name, elem_offset, &mut tmp_f32)?;
        for (i, &val) in tmp_f32.iter().enumerate() {
            let bf = f32_to_bf16_le(val);
            out_bf16_le[i * 2] = bf[0];
            out_bf16_le[i * 2 + 1] = bf[1];
        }
        Ok(())
    }
}

/// Parsed decoupled Qwen3.6 model topology from HuggingFace `config.json` (flat or nested `text_config`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheckpointModelConfig {
    pub vocab_size: u32,
    pub num_layers: u16,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub num_heads: u16,
    pub num_kv_heads: u16,
    pub head_dim: u16,
    pub rotary_dim: u16,
    pub delta_num_k_heads: u16,
    pub delta_num_v_heads: u16,
    pub delta_head_dim: u16,
    pub conv_kernel_dim: u16,
    pub experts_per_layer: u16,
    pub active_top_k: u16,
    pub deltanet_stride: u16,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub zero_centered_rmsnorm: bool,
}

impl CheckpointModelConfig {
    /// Returns `true` when `layer_idx` uses `GatedDeltaNet` (`l % stride != stride - 1`).
    #[must_use]
    pub const fn is_deltanet_layer(&self, layer_idx: u16) -> bool {
        if self.deltanet_stride <= 1 {
            return false;
        }
        (layer_idx % self.deltanet_stride) != (self.deltanet_stride - 1)
    }

    #[must_use]
    pub const fn gqa_attn_dim(&self) -> usize {
        (self.num_heads as usize) * (self.head_dim as usize)
    }

    #[must_use]
    pub const fn gqa_kv_dim(&self) -> usize {
        (self.num_kv_heads as usize) * (self.head_dim as usize)
    }

    #[must_use]
    pub const fn delta_key_dim(&self) -> usize {
        (self.delta_num_k_heads as usize) * (self.delta_head_dim as usize)
    }

    #[must_use]
    pub const fn delta_value_dim(&self) -> usize {
        (self.delta_num_v_heads as usize) * (self.delta_head_dim as usize)
    }

    #[must_use]
    pub const fn delta_conv_dim(&self) -> usize {
        2 * self.delta_key_dim() + self.delta_value_dim()
    }

    /// Encode `rms_norm_eps` into `HotWeightsHeader::rms_eps_micro` (`1e-6 -> 1`).
    #[must_use]
    pub fn rms_eps_micro(&self) -> u32 {
        (self.rms_norm_eps * 1_000_000.0)
            .round()
            .clamp(1.0, u32::MAX as f64) as u32
    }

    /// Parse HuggingFace (flat or nested `text_config`) / SAEBYEOK `config.json` into a validated
    /// [`CheckpointModelConfig`].
    pub fn from_config_json(json_str: &str) -> Result<Self, String> {
        let root = parse_json(json_str).map_err(|e| format!("config.json parse error: {e}"))?;
        let text_cfg = root
            .get("text_config")
            .filter(|v| v.as_object().is_some())
            .unwrap_or(&root);

        let lookup = |keys: &[&'static str]| -> Option<(&'static str, &JsonValue)> {
            for &k in keys {
                if let Some(v) = text_cfg.get(k) {
                    return Some((k, v));
                }
            }
            if !core::ptr::eq(text_cfg, &root) {
                for &k in keys {
                    if let Some(v) = root.get(k) {
                        return Some((k, v));
                    }
                }
            }
            None
        };

        let read_u64 = |keys: &[&'static str]| -> Result<u64, String> {
            let Some((k, v)) = lookup(keys) else {
                return Err(format!("config.json missing required field (tried {:?})", keys));
            };
            v.as_u64()
                .ok_or_else(|| format!("config.json field '{k}' must be unsigned integer"))
        };

        let read_opt_u64 = |keys: &[&'static str]| -> Result<Option<u64>, String> {
            let Some((k, v)) = lookup(keys) else {
                return Ok(None);
            };
            let n = v
                .as_u64()
                .ok_or_else(|| format!("config.json field '{k}' must be unsigned integer"))?;
            Ok(Some(n))
        };

        let lookup_rope_f64 = |key: &str| -> Result<Option<f64>, String> {
            let containers = [
                text_cfg.get("rope_parameters"),
                text_cfg.get("rope_scaling"),
                Some(text_cfg),
                root.get("rope_parameters"),
                root.get("rope_scaling"),
                Some(&root),
            ];
            for cont in containers.into_iter().flatten() {
                if let Some(v) = cont.get(key) {
                    let f = v
                        .as_f64()
                        .ok_or_else(|| format!("config.json field '{key}' must be numeric"))?;
                    return Ok(Some(f));
                }
            }
            Ok(None)
        };

        let vocab_size = u32::try_from(read_u64(&["vocab_size"])?)
            .map_err(|_| "config.json 'vocab_size' overflows u32".to_owned())?;
        let num_layers = u16::try_from(read_u64(&["num_hidden_layers", "num_layers"])?)
            .map_err(|_| "config.json 'num_hidden_layers' overflows u16".to_owned())?;
        let hidden_dim = u32::try_from(read_u64(&["hidden_size", "hidden_dim"])?)
            .map_err(|_| "config.json 'hidden_size' overflows u32".to_owned())?;
        let intermediate_dim = u32::try_from(read_u64(&[
            "moe_intermediate_size",
            "intermediate_size",
            "intermediate_dim",
        ])?)
        .map_err(|_| "config.json 'moe_intermediate_size' overflows u32".to_owned())?;

        if let Some(shared_i) = read_opt_u64(&["shared_expert_intermediate_size"])? {
            if shared_i != u64::from(intermediate_dim) {
                return Err(format!(
                    "config.json shared_expert_intermediate_size ({shared_i}) != moe_intermediate_size ({intermediate_dim})"
                ));
            }
        }

        let num_heads = u16::try_from(read_u64(&["num_attention_heads", "num_heads"])?)
            .map_err(|_| "config.json 'num_attention_heads' overflows u16".to_owned())?;
        let num_kv_heads = u16::try_from(read_u64(&["num_key_value_heads", "num_kv_heads"])?)
            .map_err(|_| "config.json 'num_key_value_heads' overflows u16".to_owned())?;

        let head_dim = match read_opt_u64(&["head_dim"])? {
            Some(raw) => u16::try_from(raw)
                .map_err(|_| "config.json 'head_dim' overflows u16".to_owned())?,
            None => {
                if num_heads == 0 || hidden_dim % u32::from(num_heads) != 0 {
                    return Err(
                        "config.json missing 'head_dim' and hidden_size not divisible by num_heads"
                            .to_owned(),
                    );
                }
                u16::try_from(hidden_dim / u32::from(num_heads))
                    .map_err(|_| "derived 'head_dim' overflows u16".to_owned())?
            }
        };

        let rope_theta = lookup_rope_f64("rope_theta")?.unwrap_or(10_000.0);
        let rotary_dim = if let Some(explicit_rdim) = read_opt_u64(&["rotary_dim"])? {
            u16::try_from(explicit_rdim)
                .map_err(|_| "config.json 'rotary_dim' overflows u16".to_owned())?
        } else if let Some(factor) = lookup_rope_f64("partial_rotary_factor")? {
            if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
                return Err(format!(
                    "config.json partial_rotary_factor ({factor}) must be in (0.0, 1.0]"
                ));
            }
            ((f64::from(head_dim)) * factor).round() as u16
        } else {
            head_dim
        };

        let delta_num_k_heads = match read_opt_u64(&["linear_num_key_heads"])? {
            Some(raw) => u16::try_from(raw)
                .map_err(|_| "config.json 'linear_num_key_heads' overflows u16".to_owned())?,
            None => num_heads,
        };
        let delta_num_v_heads = match read_opt_u64(&["linear_num_value_heads"])? {
            Some(raw) => u16::try_from(raw)
                .map_err(|_| "config.json 'linear_num_value_heads' overflows u16".to_owned())?,
            None => {
                if lookup(&["linear_num_key_heads"]).is_some() {
                    delta_num_k_heads
                        .checked_mul(2)
                        .ok_or_else(|| "derived delta_num_v_heads overflow".to_owned())?
                } else {
                    num_heads
                }
            }
        };
        let k_hdim_opt = read_opt_u64(&["linear_key_head_dim"])?;
        let v_hdim_opt = read_opt_u64(&["linear_value_head_dim"])?;
        let delta_head_dim = match (k_hdim_opt, v_hdim_opt) {
            (Some(kd), Some(vd)) => {
                if kd != vd {
                    return Err(format!(
                        "config.json linear_key_head_dim ({kd}) != linear_value_head_dim ({vd})"
                    ));
                }
                u16::try_from(kd)
                    .map_err(|_| "config.json 'linear_key_head_dim' overflows u16".to_owned())?
            }
            (Some(d), None) | (None, Some(d)) => u16::try_from(d)
                .map_err(|_| "config.json linear head dim overflows u16".to_owned())?,
            (None, None) => head_dim,
        };
        let conv_kernel_dim = match read_opt_u64(&["linear_conv_kernel_dim", "conv_kernel_dim"])? {
            Some(raw) => u16::try_from(raw)
                .map_err(|_| "config.json 'linear_conv_kernel_dim' overflows u16".to_owned())?,
            None => 4,
        };

        let experts_per_layer = u16::try_from(read_u64(&[
            "num_experts",
            "num_local_experts",
            "experts_per_layer",
        ])?)
        .map_err(|_| "config.json 'num_experts' overflows u16".to_owned())?;
        let active_top_k = u16::try_from(read_u64(&["num_experts_per_tok", "active_top_k"])?)
            .map_err(|_| "config.json 'num_experts_per_tok' overflows u16".to_owned())?;

        let deltanet_stride =
            match read_opt_u64(&["full_attention_interval", "deltanet_stride"])? {
                Some(raw) => u16::try_from(raw)
                    .map_err(|_| "config.json 'full_attention_interval' overflows u16".to_owned())?,
                None => 4,
            };

        let rms_norm_eps = match lookup(&["rms_norm_eps", "rms_eps"]) {
            Some((_, v)) => v
                .as_f64()
                .ok_or_else(|| "config.json 'rms_norm_eps' must be numeric".to_owned())?,
            None => 1e-6,
        };

        let tie_word_embeddings = match lookup(&["tie_word_embeddings"]) {
            Some((_, JsonValue::Bool(b))) => *b,
            Some(_) => {
                return Err("config.json 'tie_word_embeddings' must be boolean".to_owned());
            }
            None => false,
        };

        let zero_centered_rmsnorm = match lookup(&["zero_centered_rmsnorm"]) {
            Some((_, JsonValue::Bool(b))) => *b,
            Some(_) => {
                return Err("config.json 'zero_centered_rmsnorm' must be boolean".to_owned());
            }
            None => {
                let model_type = lookup(&["model_type"])
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let mt = model_type.to_ascii_lowercase();
                mt.starts_with("qwen3_5") || mt.starts_with("qwen3_6")
            }
        };

        let cfg = Self {
            vocab_size,
            num_layers,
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
            deltanet_stride,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            zero_centered_rmsnorm,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0
            || self.num_layers == 0
            || self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.rotary_dim == 0
            || self.delta_num_k_heads == 0
            || self.delta_num_v_heads == 0
            || self.delta_head_dim == 0
            || self.conv_kernel_dim == 0
            || self.experts_per_layer == 0
            || self.deltanet_stride == 0
        {
            return Err("config.json contains zero model topology dimension".to_owned());
        }
        if u32::from(self.num_layers) > MAX_LAYERS {
            return Err(format!(
                "config.json num_layers ({}) exceeds MAX_LAYERS ({MAX_LAYERS})",
                self.num_layers
            ));
        }
        if u32::from(self.experts_per_layer) > MAX_EXPERTS_PER_LAYER {
            return Err(format!(
                "config.json experts_per_layer ({}) exceeds MAX_EXPERTS_PER_LAYER ({MAX_EXPERTS_PER_LAYER})",
                self.experts_per_layer
            ));
        }
        if self.hidden_dim < 4 || self.hidden_dim % 4 != 0 {
            return Err(format!(
                "config.json hidden_dim ({}) must be >= 4 and divisible by 4 for DP4A",
                self.hidden_dim
            ));
        }
        if self.intermediate_dim < 4 || self.intermediate_dim % 4 != 0 {
            return Err(format!(
                "config.json intermediate_dim ({}) must be >= 4 and divisible by 4 for DP4A",
                self.intermediate_dim
            ));
        }
        if self.head_dim < 4 || self.head_dim % 4 != 0 {
            return Err(format!(
                "config.json head_dim ({}) must be >= 4 and divisible by 4",
                self.head_dim
            ));
        }
        if self.rotary_dim < 2 || self.rotary_dim > self.head_dim || self.rotary_dim % 2 != 0 {
            return Err(format!(
                "config.json rotary_dim ({}) must be even and in 2..={}",
                self.rotary_dim, self.head_dim
            ));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(format!(
                "config.json num_heads ({}) not divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            ));
        }
        if self.delta_num_v_heads % self.delta_num_k_heads != 0 {
            return Err(format!(
                "config.json linear_num_value_heads ({}) not divisible by linear_num_key_heads ({})",
                self.delta_num_v_heads, self.delta_num_k_heads
            ));
        }
        if self.delta_head_dim < 4 || self.delta_head_dim % 4 != 0 {
            return Err(format!(
                "config.json delta_head_dim ({}) must be >= 4 and divisible by 4",
                self.delta_head_dim
            ));
        }
        if self.conv_kernel_dim > MAX_CONV_KERNEL_DIM {
            return Err(format!(
                "config.json conv_kernel_dim ({}) exceeds MAX_CONV_KERNEL_DIM ({MAX_CONV_KERNEL_DIM})",
                self.conv_kernel_dim
            ));
        }
        if self.active_top_k == 0 || self.active_top_k > self.experts_per_layer {
            return Err(format!(
                "config.json active_top_k ({}) must be in 1..={}",
                self.active_top_k, self.experts_per_layer
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err("config.json rms_norm_eps must be finite and positive".to_owned());
        }
        let rope_f32 = self.rope_theta as f32;
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !rope_f32.is_finite()
            || rope_f32 <= 0.0
        {
            return Err("config.json rope_theta must be finite and positive".to_owned());
        }
        Ok(())
    }
}

/// Minimum projection element count (`rows * cols`) quantized to `Q4_K` under
/// [`TrunkQuantPolicy::MixedQ4K`].
pub const MIXED_Q4K_MIN_ELEMS: u64 = 256 * 256;

/// Selective `DHHOT002` v3 trunk quantization policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrunkQuantPolicy {
    /// Apply a uniform [`WeightQuantKind`] to every eligible `DHHOT002` trunk linear projection.
    Uniform(WeightQuantKind),
    /// Selective `mixed_q4k` trunk (`--trunk-quant mixed_q4k`):
    /// - Keeps `LmHead`, `TokenEmbed`, Layer `0`, Layer `num_layers - 1`, `MoeRouterGate`,
    ///   `DeltaNet` small/state projections (`conv1d`, `in_proj_b`, `in_proj_a`, `A_log`,
    ///   `dt_bias`, `norm`), `HC4`/`MTP`/`PLE`/`QSA`, and projections with `rows * cols < 256*256`
    ///   or `cols % 256 != 0` in `I8RowScale` (or `F32` where already `F32`).
    /// - Quantizes middle-layer (`1..num_layers-1`) bulk `SharedExpert` (`gate`/`up`/`down`),
    ///   bulk `GQA` (`q`/`q_gate`/`k`/`v`/`o`), bulk `DeltaNet` (`in_proj_qkv`/`in_proj_z`/
    ///   `out_proj`), and bulk dense FFN (`gate`/`up`/`down`) projections (`rows * cols >= 256*256`,
    ///   `cols % 256 == 0`) to `Q4_K` (`4.50 bpw`) in `DHHOT002` v3.
    MixedQ4K,
}

impl TrunkQuantPolicy {
    /// Resolve the per-tensor linear quantization kind for a `DHHOT002` v3 role.
    #[must_use]
    pub const fn resolve_v3_role(
        self,
        layer_idx: u16,
        num_layers: u16,
        role: HotTensorRoleV3,
        rows: u32,
        cols: u32,
    ) -> Option<WeightQuantKind> {
        match self {
            Self::Uniform(q) => Some(q),
            Self::MixedQ4K => {
                if layer_idx == HOT_LAYER_GLOBAL
                    || layer_idx == 0
                    || (layer_idx as usize) + 1 >= (num_layers as usize)
                {
                    return Some(WeightQuantKind::I8RowScale);
                }
                let elems = (rows as u64).saturating_mul(cols as u64);
                let cols_usize = cols as usize;
                if elems < MIXED_Q4K_MIN_ELEMS
                    || cols_usize < Q4_SUPERBLOCK_WEIGHTS
                    || cols_usize % Q4_SUPERBLOCK_WEIGHTS != 0
                {
                    return Some(WeightQuantKind::I8RowScale);
                }
                let eligible_role = matches!(
                    role,
                    HotTensorRoleV3::Base(
                        HotTensorRole::SharedExpertGate
                            | HotTensorRole::SharedExpertUp
                            | HotTensorRole::SharedExpertDown
                            | HotTensorRole::GqaQProj
                            | HotTensorRole::GqaQGateProj
                            | HotTensorRole::GqaKProj
                            | HotTensorRole::GqaVProj
                            | HotTensorRole::GqaOProj
                            | HotTensorRole::DeltaInProjQkv
                            | HotTensorRole::DeltaInProjZ
                            | HotTensorRole::DeltaOutProj
                    ) | HotTensorRoleV3::Ext(
                        HotTensorRoleExt::DenseGateProj
                            | HotTensorRoleExt::DenseUpProj
                            | HotTensorRoleExt::DenseDownProj
                    )
                );
                if eligible_role {
                    Some(WeightQuantKind::Q4K)
                } else {
                    Some(WeightQuantKind::I8RowScale)
                }
            }
        }
    }

    /// Resolve the per-tensor linear quantization kind for a base [`HotTensorRole`].
    #[must_use]
    pub const fn resolve_base_role(
        self,
        layer_idx: u16,
        num_layers: u16,
        role: HotTensorRole,
        rows: u32,
        cols: u32,
    ) -> Option<WeightQuantKind> {
        self.resolve_v3_role(
            layer_idx,
            num_layers,
            HotTensorRoleV3::Base(role),
            rows,
            cols,
        )
    }
}

/// Quantization options for [`convert_safetensors_to_saebyeok_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConvertQuantOptions {
    /// MoE cold-expert quantization (`Iq4Xs` / `Q4K` -> `DHSLAB02` `Q4FF`, `None` / `I8RowScale`
    /// -> legacy `VQ165`) and default trunk linear projection quantization when `trunk_quant` is `None`.
    pub weight_quant: Option<WeightQuantKind>,
    /// Optional override policy for `DHHOT002` trunk linear projections (`Q/K/V/O`, `DeltaNet`
    /// `in_proj`/`out_proj`, `SharedExpert`, `LmHead`), supporting uniform `I8RowScale`/`IQ4_XS`/
    /// `Q4_K` or selective [`TrunkQuantPolicy::MixedQ4K`]. When `None`, inherits `weight_quant`.
    pub trunk_quant: Option<TrunkQuantPolicy>,
}

impl ConvertQuantOptions {
    /// Effective quantization policy applied to `DHHOT002` trunk linear projections.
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

    /// Resolve per-tensor linear quantization for a base [`HotTensorRole`].
    #[must_use]
    pub const fn resolve_trunk_quant(
        self,
        layer_idx: u16,
        num_layers: u16,
        role: HotTensorRole,
        rows: u32,
        cols: u32,
    ) -> Option<WeightQuantKind> {
        match self.effective_trunk_policy() {
            Some(policy) => policy.resolve_base_role(layer_idx, num_layers, role, rows, cols),
            None => None,
        }
    }

    /// `DHSLAB02` `ExpertSubSlice::quant_format` tag emitted for cold experts.
    #[must_use]
    pub const fn cold_slab_quant_format(self) -> u16 {
        match self.weight_quant {
            Some(WeightQuantKind::Iq4Xs) => QUANT_FORMAT_IQ4_XS_4_25B,
            Some(WeightQuantKind::Q4K) => QUANT_FORMAT_Q4_K_4_50B,
            _ => QUANT_FORMAT_VQ_1_65B,
        }
    }
}

/// Summary report returned by [`convert_safetensors_to_saebyeok`] and
/// [`convert_safetensors_to_saebyeok_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversionReport {
    pub num_layers: u16,
    pub deltanet_stride: u16,
    pub experts_per_layer: u16,
    pub hot_experts_per_layer: u16,
    pub cold_experts_per_layer: u16,
    pub hot_abi_version: u32,
    pub slab_quant_format: u16,
    pub hot_file_bytes: u64,
    pub hot_gpu_upload_bytes: u64,
    pub host_tail_embed_bytes: u64,
    pub slab_file_bytes: u64,
    pub vocab_size: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub num_heads: u16,
    pub num_kv_heads: u16,
    pub head_dim: u16,
    pub rotary_dim: u16,
    pub delta_num_k_heads: u16,
    pub delta_num_v_heads: u16,
    pub delta_head_dim: u16,
    pub conv_kernel_dim: u16,
}

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
    }
}

struct HotWeightsFileWriter {
    writer: BufWriter<File>,
    descriptors: Vec<HotTensorDescriptor>,
    expected_count: usize,
    meta_end: u64,
    cursor: u64,
    wrote_v3_dtype: bool,
}

impl HotWeightsFileWriter {
    fn create(path: &Path, expected_count: usize) -> Result<Self, String> {
        let file = File::create(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        let meta_end =
            (HOT_WEIGHTS_HEADER_SIZE + expected_count * HOT_TENSOR_DESCRIPTOR_SIZE) as u64;
        // Reserve header + descriptor table space with deterministic zeroes.
        let zeros = [0u8; 4096];
        let mut remaining = meta_end;
        while remaining > 0 {
            let n = (remaining as usize).min(zeros.len());
            writer
                .write_all(&zeros[..n])
                .map_err(|e| format!("failed to reserve DHHOT002 metadata space: {e}"))?;
            remaining -= n as u64;
        }
        Ok(Self {
            writer,
            descriptors: Vec::with_capacity(expected_count),
            expected_count,
            meta_end,
            cursor: meta_end,
            wrote_v3_dtype: false,
        })
    }

    fn align_cursor(&mut self) -> Result<(), String> {
        let aligned = align_up_u64(self.cursor, HOT_PAYLOAD_ALIGN as u64);
        let pad = (aligned - self.cursor) as usize;
        if pad > 0 {
            let zeros = [0u8; HOT_PAYLOAD_ALIGN];
            self.writer
                .write_all(&zeros[..pad])
                .map_err(|e| format!("failed to write 64B alignment padding: {e}"))?;
            self.cursor = aligned;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_f32_tensor(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), String> {
        let expected_elems = (rows as usize)
            .checked_mul(cols as usize)
            .ok_or_else(|| "hot tensor element count overflow".to_owned())?;
        if values.len() != expected_elems {
            return Err(format!(
                "write_f32_tensor length mismatch: got {}, expected {expected_elems}",
                values.len()
            ));
        }

        self.align_cursor()?;
        let data_offset = self.cursor;
        let data_len = (expected_elems as u64) * 4;

        let mut crc = 0u32;
        let mut chunk_buf = [0u8; 4096];
        let mut pos = 0usize;
        while pos < values.len() {
            let take = (values.len() - pos).min(chunk_buf.len() / 4);
            for i in 0..take {
                let le = values[pos + i].to_le_bytes();
                let off = i * 4;
                chunk_buf[off..off + 4].copy_from_slice(&le);
            }
            let slice = &chunk_buf[..take * 4];
            crc = crc32c_update(crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write F32 hot tensor payload: {e}"))?;
            pos += take;
        }
        self.cursor += data_len;

        self.descriptors.push(HotTensorDescriptor::new(
            layer_idx,
            role,
            HotTensorDtype::F32,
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
    fn write_i8_row_scale_tensor(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), String> {
        if cols < 4 || cols % 4 != 0 {
            return Err(format!(
                "write_i8_row_scale_tensor cols ({cols}) must be >= 4 and divisible by 4 for DP4A"
            ));
        }
        let rows_usize = rows as usize;
        let cols_usize = cols as usize;
        let expected_elems = rows_usize
            .checked_mul(cols_usize)
            .ok_or_else(|| "hot I8 tensor element count overflow".to_owned())?;
        if values.len() != expected_elems {
            return Err(format!(
                "write_i8_row_scale_tensor length mismatch: got {}, expected {expected_elems}",
                values.len()
            ));
        }

        let mut row_i8 = vec![0i8; cols_usize];
        let mut row_scales = Vec::with_capacity(rows_usize);
        let mut chunk_buf = [0u8; 4096];

        self.align_cursor()?;
        let data_offset = self.cursor;
        let data_len = expected_elems as u64;
        let mut payload_crc = 0u32;

        for r in 0..rows_usize {
            let row_src = &values[r * cols_usize..(r + 1) * cols_usize];
            let scale = quantize_row_symmetric_i8(row_src, &mut row_i8);
            row_scales.push(scale);

            let mut c_pos = 0usize;
            while c_pos < cols_usize {
                let take = (cols_usize - c_pos).min(chunk_buf.len());
                for i in 0..take {
                    chunk_buf[i] = row_i8[c_pos + i] as u8;
                }
                let slice = &chunk_buf[..take];
                payload_crc = crc32c_update(payload_crc, slice);
                self.writer
                    .write_all(slice)
                    .map_err(|e| format!("failed to write I8RowScale data payload: {e}"))?;
                c_pos += take;
            }
        }
        self.cursor += data_len;

        self.align_cursor()?;
        let scale_offset = self.cursor;
        let scale_len = (row_scales.len() as u64) * 4;
        let mut s_pos = 0usize;
        while s_pos < row_scales.len() {
            let take = (row_scales.len() - s_pos).min(chunk_buf.len() / 4);
            for i in 0..take {
                let le = row_scales[s_pos + i].to_le_bytes();
                let off = i * 4;
                chunk_buf[off..off + 4].copy_from_slice(&le);
            }
            let slice = &chunk_buf[..take * 4];
            payload_crc = crc32c_update(payload_crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write I8RowScale scales payload: {e}"))?;
            s_pos += take;
        }
        self.cursor += scale_len;

        self.descriptors.push(HotTensorDescriptor::new(
            layer_idx,
            role,
            HotTensorDtype::I8RowScale,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            payload_crc,
        ));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_w4_tensor(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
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
                    "write_w4_tensor requires Iq4Xs or Q4K, got {other:?}"
                ));
            }
        };
        let rows_usize = rows as usize;
        let cols_usize = cols as usize;
        let expected_elems = rows_usize
            .checked_mul(cols_usize)
            .ok_or_else(|| "hot W4 tensor element count overflow".to_owned())?;
        if values.len() != expected_elems {
            return Err(format!(
                "write_w4_tensor length mismatch: got {}, expected {expected_elems}",
                values.len()
            ));
        }
        let row_bytes = q4_packed_row_bytes(cols_usize, quant).ok_or_else(|| {
            format!(
                "write_w4_tensor cols ({cols}) must be a positive multiple of {Q4_SUPERBLOCK_WEIGHTS}"
            )
        })?;
        let data_len = (rows_usize as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| "hot W4 tensor byte length overflow".to_owned())?;

        self.align_cursor()?;
        let data_offset = self.cursor;
        let chunk_rows = 256usize.min(rows_usize.max(1));
        let mut q4_chunk = vec![0u8; chunk_rows * row_bytes];
        let mut payload_crc = 0u32;

        let mut row_pos = 0usize;
        while row_pos < rows_usize {
            let take = (rows_usize - row_pos).min(chunk_rows);
            let src = &values[row_pos * cols_usize..(row_pos + take) * cols_usize];
            let dst_len = take * row_bytes;
            q4_quantize_rows_into(src, take, cols_usize, quant, &mut q4_chunk[..dst_len])?;
            let slice = &q4_chunk[..dst_len];
            payload_crc = crc32c_update(payload_crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write W4 hot tensor payload: {e}"))?;
            row_pos += take;
        }
        self.cursor += data_len;
        self.wrote_v3_dtype = true;

        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            layer_idx,
            role as u16,
            dtype_v3,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            0,
            0,
            payload_crc,
        ));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_linear_tensor(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
        trunk_quant: Option<WeightQuantKind>,
    ) -> Result<(), String> {
        if let Some(q) = trunk_quant {
            if q.is_unified_4bit()
                && (cols as usize) >= Q4_SUPERBLOCK_WEIGHTS
                && (cols as usize) % Q4_SUPERBLOCK_WEIGHTS == 0
            {
                return self.write_w4_tensor(layer_idx, role, expert_id, rows, cols, values, q);
            }
        }
        self.write_i8_row_scale_tensor(layer_idx, role, expert_id, rows, cols, values)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_w4_tensor_streaming(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRole,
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
                    "write_w4_tensor_streaming requires Iq4Xs or Q4K, got {other:?}"
                ));
            }
        };
        let rows_usize = rows as usize;
        let cols_usize = cols as usize;
        verify_tensor_shape_2d(streamer, tensor_name, rows_usize, cols_usize)?;
        let row_bytes = q4_packed_row_bytes(cols_usize, quant).ok_or_else(|| {
            format!(
                "write_w4_tensor_streaming cols ({cols}) must be a positive multiple of {Q4_SUPERBLOCK_WEIGHTS}"
            )
        })?;
        let data_len = (rows_usize as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| "streaming W4 tensor byte length overflow".to_owned())?;

        self.align_cursor()?;
        let data_offset = self.cursor;
        let mut payload_crc = 0u32;

        let chunk_rows_cap = STREAM_VOCAB_ROW_CHUNK.min(rows_usize.max(1));
        let mut f32_chunk = vec![0.0f32; chunk_rows_cap * cols_usize];
        let mut q4_chunk = vec![0u8; chunk_rows_cap * row_bytes];

        let mut row_start = 0usize;
        while row_start < rows_usize {
            let take_rows = (rows_usize - row_start).min(chunk_rows_cap);
            let chunk_elems = take_rows * cols_usize;
            let elem_off = (row_start as u64) * (cols_usize as u64);
            streamer.read_tensor_subrange_f32(
                tensor_name,
                elem_off,
                &mut f32_chunk[..chunk_elems],
            )?;
            let dst_len = take_rows * row_bytes;
            q4_quantize_rows_into(
                &f32_chunk[..chunk_elems],
                take_rows,
                cols_usize,
                quant,
                &mut q4_chunk[..dst_len],
            )?;
            let slice = &q4_chunk[..dst_len];
            payload_crc = crc32c_update(payload_crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write streaming W4 data: {e}"))?;
            row_start += take_rows;
        }
        self.cursor += data_len;
        self.wrote_v3_dtype = true;

        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            layer_idx,
            role as u16,
            dtype_v3,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            0,
            0,
            payload_crc,
        ));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_linear_tensor_streaming(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        trunk_quant: Option<WeightQuantKind>,
    ) -> Result<(), String> {
        if let Some(q) = trunk_quant {
            if q.is_unified_4bit()
                && (cols as usize) >= Q4_SUPERBLOCK_WEIGHTS
                && (cols as usize) % Q4_SUPERBLOCK_WEIGHTS == 0
            {
                return self.write_w4_tensor_streaming(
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
        self.write_i8_row_scale_tensor_streaming(
            streamer,
            tensor_name,
            layer_idx,
            role,
            expert_id,
            rows,
            cols,
        )
    }

    /// Stream-quantize a large `[rows, cols]` matrix (such as `LmHead [248320, 2048]`) in bounded
    /// `STREAM_VOCAB_ROW_CHUNK`-row chunks directly from `streamer` into `DHHOT002` (`~32 MiB` RAM).
    #[allow(clippy::too_many_arguments)]
    fn write_i8_row_scale_tensor_streaming(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        if cols < 4 || cols % 4 != 0 {
            return Err(format!(
                "write_i8_row_scale_tensor_streaming cols ({cols}) must be >= 4 and divisible by 4"
            ));
        }
        let rows_usize = rows as usize;
        let cols_usize = cols as usize;
        verify_tensor_shape_2d(streamer, tensor_name, rows_usize, cols_usize)?;
        let expected_elems = (rows_usize as u64)
            .checked_mul(cols_usize as u64)
            .ok_or_else(|| "streaming hot I8 tensor element count overflow".to_owned())?;

        self.align_cursor()?;
        let data_offset = self.cursor;
        let data_len = expected_elems;
        let mut payload_crc = 0u32;

        let chunk_rows_cap = STREAM_VOCAB_ROW_CHUNK.min(rows_usize.max(1));
        let mut f32_chunk = vec![0.0f32; chunk_rows_cap * cols_usize];
        let mut row_i8 = vec![0i8; cols_usize];
        let mut row_u8 = vec![0u8; cols_usize];
        let mut row_scales = Vec::with_capacity(rows_usize);

        let mut row_start = 0usize;
        while row_start < rows_usize {
            let take_rows = (rows_usize - row_start).min(chunk_rows_cap);
            let chunk_elems = take_rows * cols_usize;
            let elem_off = (row_start as u64) * (cols_usize as u64);
            streamer.read_tensor_subrange_f32(
                tensor_name,
                elem_off,
                &mut f32_chunk[..chunk_elems],
            )?;
            for local_r in 0..take_rows {
                let row_src = &f32_chunk[local_r * cols_usize..(local_r + 1) * cols_usize];
                let scale = quantize_row_symmetric_i8(row_src, &mut row_i8);
                row_scales.push(scale);
                for i in 0..cols_usize {
                    row_u8[i] = row_i8[i] as u8;
                }
                payload_crc = crc32c_update(payload_crc, &row_u8);
                self.writer
                    .write_all(&row_u8)
                    .map_err(|e| format!("failed to write streaming I8RowScale data: {e}"))?;
            }
            row_start += take_rows;
        }
        self.cursor += data_len;

        self.align_cursor()?;
        let scale_offset = self.cursor;
        let scale_len = (row_scales.len() as u64) * 4;
        let mut s_chunk = [0u8; 4096];
        let mut s_pos = 0usize;
        while s_pos < row_scales.len() {
            let take = (row_scales.len() - s_pos).min(s_chunk.len() / 4);
            for i in 0..take {
                let le = row_scales[s_pos + i].to_le_bytes();
                s_chunk[i * 4..i * 4 + 4].copy_from_slice(&le);
            }
            let slice = &s_chunk[..take * 4];
            payload_crc = crc32c_update(payload_crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write streaming I8RowScale scales: {e}"))?;
            s_pos += take;
        }
        self.cursor += scale_len;

        self.descriptors.push(HotTensorDescriptor::new(
            layer_idx,
            role,
            HotTensorDtype::I8RowScale,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            payload_crc,
        ));
        Ok(())
    }

    /// Stream a large `[rows, cols]` tensor (host-tail `TokenEmbed [248320, 2048]`) as raw LE
    /// `HotTensorDtype::BF16` in `STREAM_VOCAB_ROW_CHUNK`-row chunks (`~16 MiB` peak RAM).
    #[allow(clippy::too_many_arguments)]
    fn write_bf16_tensor_streaming(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        tensor_name: &str,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
    ) -> Result<u64, String> {
        let rows_usize = rows as usize;
        let cols_usize = cols as usize;
        verify_tensor_shape_2d(streamer, tensor_name, rows_usize, cols_usize)?;
        let expected_elems = (rows_usize as u64)
            .checked_mul(cols_usize as u64)
            .ok_or_else(|| "streaming BF16 tensor element count overflow".to_owned())?;
        let data_len = expected_elems
            .checked_mul(2)
            .ok_or_else(|| "streaming BF16 tensor byte length overflow".to_owned())?;

        self.align_cursor()?;
        let data_offset = self.cursor;
        let mut payload_crc = 0u32;

        let chunk_rows_cap = STREAM_VOCAB_ROW_CHUNK.min(rows_usize.max(1));
        let mut bf16_buf = vec![0u8; chunk_rows_cap * cols_usize * 2];

        let mut row_start = 0usize;
        while row_start < rows_usize {
            let take_rows = (rows_usize - row_start).min(chunk_rows_cap);
            let chunk_bytes = take_rows * cols_usize * 2;
            let elem_off = (row_start as u64) * (cols_usize as u64);
            streamer.read_tensor_subrange_bf16_le(
                tensor_name,
                elem_off,
                &mut bf16_buf[..chunk_bytes],
            )?;
            let slice = &bf16_buf[..chunk_bytes];
            payload_crc = crc32c_update(payload_crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write streaming BF16 payload: {e}"))?;
            row_start += take_rows;
        }
        self.cursor += data_len;

        self.descriptors.push(HotTensorDescriptor::new(
            layer_idx,
            role,
            HotTensorDtype::BF16,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            0,
            0,
            payload_crc,
        ));
        Ok(data_len)
    }

    fn finish(mut self, cfg: &CheckpointModelConfig) -> Result<(u64, u64, u32), String> {
        if self.descriptors.len() != self.expected_count {
            return Err(format!(
                "internal DHHOT002 descriptor count mismatch: wrote {}, reserved {}",
                self.descriptors.len(),
                self.expected_count
            ));
        }
        self.align_cursor()?;
        let total_bytes = self.cursor;
        let gpu_upload_end = compute_hot_gpu_upload_end(self.meta_end, &self.descriptors);

        let mut header = HotWeightsHeader::new(
            cfg.vocab_size,
            cfg.num_layers,
            cfg.deltanet_stride,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.delta_num_k_heads,
            cfg.delta_num_v_heads,
            cfg.delta_head_dim,
            cfg.conv_kernel_dim,
            cfg.experts_per_layer,
            cfg.active_top_k,
            cfg.rope_theta as f32,
            cfg.rms_eps_micro(),
            self.descriptors.len() as u32,
        );
        let abi_version = if self.wrote_v3_dtype {
            header = header.with_abi_version_v3();
            SAEBYEOK_HOT_ABI_VERSION_V3
        } else {
            SAEBYEOK_HOT_ABI_VERSION
        };

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| format!("failed to flush DHHOT002 writer: {e}"))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("failed to rewind DHHOT002 file: {e}"))?;
        file.write_all(&header.to_le_bytes())
            .map_err(|e| format!("failed to write DHHOT002 header: {e}"))?;
        for desc in &self.descriptors {
            file.write_all(&desc.to_le_bytes())
                .map_err(|e| format!("failed to write DHHOT002 descriptor: {e}"))?;
        }
        file.flush()
            .map_err(|e| format!("failed to flush DHHOT002 metadata: {e}"))?;

        Ok((total_bytes, gpu_upload_end, abi_version))
    }
}

fn verify_tensor_shape_1d_or_row(
    streamer: &SafetensorsDirectoryStreamer,
    name: &str,
    dim: usize,
) -> Result<(), String> {
    let meta = streamer
        .tensor_meta(name)
        .ok_or_else(|| format!("missing required tensor '{name}'"))?;
    if meta.shape == [dim] || meta.shape == [1, dim] {
        Ok(())
    } else {
        Err(format!(
            "tensor '{name}' shape {:?} != expected [{dim}] or [1, {dim}]",
            meta.shape
        ))
    }
}

fn verify_tensor_shape_2d(
    streamer: &SafetensorsDirectoryStreamer,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let meta = streamer
        .tensor_meta(name)
        .ok_or_else(|| format!("missing required tensor '{name}'"))?;
    if meta.shape == [rows, cols] {
        Ok(())
    } else {
        Err(format!(
            "tensor '{name}' shape {:?} != expected [{rows}, {cols}]",
            meta.shape
        ))
    }
}

fn read_verified_1d_f32(
    streamer: &SafetensorsDirectoryStreamer,
    name: &str,
    dim: usize,
    buf: &mut Vec<f32>,
) -> Result<(), String> {
    verify_tensor_shape_1d_or_row(streamer, name, dim)?;
    let f32_bytes = (dim as u64)
        .checked_mul(4)
        .ok_or_else(|| format!("tensor '{name}' byte size overflow"))?;
    if f32_bytes > MAX_SINGLE_TENSOR_F32_BYTES {
        return Err(format!(
            "tensor '{name}' decoded size ({f32_bytes} B) exceeds 2 GiB streaming RAM ceiling"
        ));
    }
    buf.resize(dim, 0.0);
    streamer.read_tensor_f32(name, buf)
}

fn read_verified_2d_f32(
    streamer: &SafetensorsDirectoryStreamer,
    name: &str,
    rows: usize,
    cols: usize,
    buf: &mut Vec<f32>,
) -> Result<(), String> {
    verify_tensor_shape_2d(streamer, name, rows, cols)?;
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("tensor '{name}' dimensions overflow"))?;
    let f32_bytes = (n as u64)
        .checked_mul(4)
        .ok_or_else(|| format!("tensor '{name}' byte size overflow"))?;
    if f32_bytes > MAX_SINGLE_TENSOR_F32_BYTES {
        return Err(format!(
            "tensor '{name}' decoded size ({f32_bytes} B) exceeds 2 GiB streaming RAM ceiling"
        ));
    }
    buf.resize(n, 0.0);
    streamer.read_tensor_f32(name, buf)
}

fn read_verified_conv1d_f32(
    streamer: &SafetensorsDirectoryStreamer,
    name: &str,
    conv_dim: usize,
    kernel_dim: usize,
    buf: &mut Vec<f32>,
) -> Result<(), String> {
    let meta = streamer
        .tensor_meta(name)
        .ok_or_else(|| format!("missing required tensor '{name}'"))?;
    if meta.shape != [conv_dim, 1, kernel_dim] && meta.shape != [conv_dim, kernel_dim] {
        return Err(format!(
            "tensor '{name}' shape {:?} != expected [{conv_dim}, 1, {kernel_dim}] or [{conv_dim}, {kernel_dim}]",
            meta.shape
        ));
    }
    let n = conv_dim
        .checked_mul(kernel_dim)
        .ok_or_else(|| format!("tensor '{name}' dimensions overflow"))?;
    buf.resize(n, 0.0);
    streamer.read_tensor_f32(name, buf)
}

#[inline]
fn fold_zero_centered_rmsnorm(vals: &mut [f32], zero_centered: bool) {
    if zero_centered {
        for v in vals.iter_mut() {
            *v += 1.0;
        }
    }
}

/// Write `count` zero bytes to `writer` using a bounded stack buffer (`0` heap alloc).
fn write_zero_bytes(writer: &mut BufWriter<File>, mut count: u64) -> Result<(), String> {
    let zeros = [0u8; 65_536];
    while count > 0 {
        let take = (count as usize).min(zeros.len());
        writer
            .write_all(&zeros[..take])
            .map_err(|e| format!("failed to write zero padding: {e}"))?;
        count -= take as u64;
    }
    Ok(())
}

/// Update `crc` by streaming `len` bytes from `file` starting at `offset` in bounded `64 KiB` chunks.
fn stream_file_crc32c(
    file: &mut File,
    offset: u64,
    len: u64,
    initial_crc: u32,
    buf: &mut [u8],
) -> Result<u32, String> {
    if len == 0 {
        return Ok(initial_crc);
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("failed to seek to offset {offset}: {e}"))?;
    let mut crc = initial_crc;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        file.read_exact(&mut buf[..take])
            .map_err(|e| format!("failed to read {take} B for CRC32C verification: {e}"))?;
        crc = crc32c_update(crc, &buf[..take]);
        rem -= take as u64;
    }
    Ok(crc)
}

/// Streaming fail-closed verifier for `model.saebyeok-hot` (`DHHOT002`) that NEVER loads the full file
/// into RAM (`0` `fs::read` calls).
fn verify_hot_weights_file_streaming(
    path: &Path,
    expected_len: u64,
) -> Result<HotWeightsHeader, String> {
    let mut file = File::open(path).map_err(|e| {
        format!(
            "failed to open '{}' for streaming verification: {e}",
            path.display()
        )
    })?;
    let actual_len = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if actual_len != expected_len {
        return Err(format!(
            "DHHOT002 file length mismatch: on disk {actual_len} B != expected {expected_len} B"
        ));
    }
    if actual_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
        return Err(format!("DHHOT002 file too short ({actual_len} B)"));
    }

    let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    file.read_exact(&mut hdr_buf)
        .map_err(|e| format!("failed to read DHHOT002 header: {e}"))?;
    let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
    let desc_bytes_u64 = u64::from(preview.tensor_count)
        .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
        .ok_or_else(|| "DHHOT002 descriptor table size overflow".to_owned())?;
    let desc_bytes_usize = usize::try_from(desc_bytes_u64)
        .map_err(|_| "DHHOT002 descriptor table overflows usize".to_owned())?;
    if desc_bytes_u64 > actual_len.saturating_sub(HOT_WEIGHTS_HEADER_SIZE as u64) {
        return Err("DHHOT002 descriptor table exceeds file length".to_owned());
    }
    let mut desc_table_bytes = vec![0u8; desc_bytes_usize];
    file.read_exact(&mut desc_table_bytes)
        .map_err(|e| format!("failed to read DHHOT002 descriptor table: {e}"))?;

    let (header, descriptors) =
        validate_hot_weights_metadata(actual_len, &hdr_buf, &desc_table_bytes)
            .map_err(|e| format!("generated DHHOT002 metadata failed validation: {e}"))?;

    let mut chunk_buf = [0u8; 65_536];
    for (idx, desc) in descriptors.iter().enumerate() {
        let mut crc =
            stream_file_crc32c(&mut file, desc.data_offset, desc.data_len, 0, &mut chunk_buf)?;
        if desc.scale_len > 0 {
            crc = stream_file_crc32c(
                &mut file,
                desc.scale_offset,
                desc.scale_len,
                crc,
                &mut chunk_buf,
            )?;
        }
        if crc != desc.payload_crc32c {
            return Err(format!(
                "generated DHHOT002 descriptor[{idx}] payload CRC32C mismatch (expected 0x{:08x}, got 0x{crc:08x})",
                desc.payload_crc32c
            ));
        }
    }

    Ok(header)
}

/// Build a single layer's `DHSLAB02` SuperSlab byte vector (`ExpertSubSlice` table + 64B-aligned
/// cold expert payloads + optional PLE slot + `DeltaNetFooterSummary` with full `layer_crc32c`).
#[allow(clippy::too_many_arguments)]
fn build_single_layer_superslab_bytes(
    layer_idx: u16,
    is_deltanet_layer: bool,
    experts_per_layer: u32,
    ple_slot_bytes: u32,
    intermediate_dim: u32,
    hidden_dim: u32,
    layer_cold: &[PackedColdExpert],
    layer_offset: u64,
) -> Result<(Vec<u8>, LayerSuperSlabDescriptor), String> {
    let raw_table_bytes = u64::from(experts_per_layer) * (EXPERT_SUBSLICE_SIZE as u64);
    let aligned_table_bytes = align_up_u64(raw_table_bytes, SUBSLICE_ALIGN_BYTES);
    let ple_bytes_u64 = u64::from(ple_slot_bytes);

    let mut seen = vec![false; experts_per_layer as usize];
    let mut rel_cursor = aligned_table_bytes;
    for ce in layer_cold {
        if ce.expert_id >= experts_per_layer {
            return Err(format!(
                "layer {layer_idx} cold expert_id {} >= experts_per_layer ({experts_per_layer})",
                ce.expert_id
            ));
        }
        if seen[ce.expert_id as usize] {
            return Err(format!(
                "layer {layer_idx} duplicate cold expert_id {}",
                ce.expert_id
            ));
        }
        seen[ce.expert_id as usize] = true;
        if ce.payload.is_empty() {
            return Err(format!(
                "layer {layer_idx} cold expert {} has empty payload",
                ce.expert_id
            ));
        }
        let padded_len = align_up_u64(ce.payload.len() as u64, SUBSLICE_ALIGN_BYTES);
        rel_cursor = rel_cursor
            .checked_add(padded_len)
            .ok_or_else(|| format!("layer {layer_idx} SuperSlab size overflow"))?;
    }

    let ple_offset_rel = rel_cursor;
    let footer_offset_rel = ple_offset_rel
        .checked_add(ple_bytes_u64)
        .ok_or_else(|| format!("layer {layer_idx} PLE offset overflow"))?;
    let layer_span_bytes = footer_offset_rel
        .checked_add(DELTANET_FOOTER_SIZE as u64)
        .ok_or_else(|| format!("layer {layer_idx} footer offset overflow"))?;
    let span_usize = usize::try_from(layer_span_bytes)
        .map_err(|_| format!("layer {layer_idx} SuperSlab span overflows usize"))?;

    let mut buf = vec![0u8; span_usize];

    for eid in 0..experts_per_layer {
        let ph = ExpertSubSlice::hot_vram_placeholder(eid);
        let t_off = (eid as usize) * EXPERT_SUBSLICE_SIZE;
        buf[t_off..t_off + EXPERT_SUBSLICE_SIZE].copy_from_slice(&ph.to_le_bytes());
    }

    let mut write_rel = aligned_table_bytes;
    for ce in layer_cold {
        let padded_len = align_up_u64(ce.payload.len() as u64, SUBSLICE_ALIGN_BYTES);
        let start = write_rel as usize;
        let end = start + (padded_len as usize);
        buf[start..start + ce.payload.len()].copy_from_slice(&ce.payload);
        let sub_crc = crc32c(&buf[start..end]);

        let sub = ExpertSubSlice::new_cold(
            (write_rel / SUBSLICE_ALIGN_BYTES) as u32,
            (padded_len / SUBSLICE_ALIGN_BYTES) as u32,
            ce.expert_id,
            intermediate_dim,
            hidden_dim,
            sub_crc,
            QUANT_FORMAT_VQ_1_65B,
            0,
            ce.codebook_crc32c,
        );
        let t_off = (ce.expert_id as usize) * EXPERT_SUBSLICE_SIZE;
        buf[t_off..t_off + EXPERT_SUBSLICE_SIZE].copy_from_slice(&sub.to_le_bytes());
        write_rel += padded_len;
    }

    let footer_off = footer_offset_rel as usize;
    let mut footer =
        DeltaNetFooterSummary::new(0, u32::from(layer_idx), is_deltanet_layer, [0u8; 32], 0, 0);
    buf[footer_off..footer_off + DELTANET_FOOTER_SIZE].copy_from_slice(&footer.to_le_bytes());
    footer.layer_crc32c = crc32c(&buf[..footer_off + 56]);
    buf[footer_off..footer_off + DELTANET_FOOTER_SIZE].copy_from_slice(&footer.to_le_bytes());

    let ple_offset_rel_u32 = u32::try_from(ple_offset_rel).map_err(|_| {
        format!("layer[{layer_idx}] ple_offset_rel ({ple_offset_rel}) exceeds u32::MAX")
    })?;
    let footer_offset_rel_u32 = u32::try_from(footer_offset_rel).map_err(|_| {
        format!("layer[{layer_idx}] footer_offset_rel ({footer_offset_rel}) exceeds u32::MAX")
    })?;

    let desc = LayerSuperSlabDescriptor::new(
        layer_offset,
        layer_span_bytes,
        u32::from(layer_idx),
        layer_cold.len() as u32,
        ple_offset_rel_u32,
        footer_offset_rel_u32,
    );
    Ok((buf, desc))
}

/// Streaming layer-by-layer `DHSLAB02` writer keeping at most ONE layer SuperSlab in RAM at once.
pub(crate) struct StreamingSuperSlabWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    num_layers: u16,
    experts_per_layer: u32,
    ple_slot_bytes: u32,
    deltanet_count: u16,
    cursor: u64,
    layer_descs: Vec<LayerSuperSlabDescriptor>,
}

impl StreamingSuperSlabWriter {
    pub(crate) fn create(
        path: &Path,
        num_layers: u16,
        experts_per_layer: u32,
        ple_slot_bytes: u32,
    ) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        let metadata_end = (SUPERSLAB_HEADER_SIZE
            + usize::from(num_layers) * LAYER_SUPERSLAB_DESCRIPTOR_SIZE)
            as u64;
        let first_layer_offset = if num_layers == 0 {
            align_up_u64(metadata_end, SUBSLICE_ALIGN_BYTES)
        } else {
            align_up_u64(
                metadata_end.max(SUPERSLAB_ALIGN_BYTES),
                SUPERSLAB_ALIGN_BYTES,
            )
        };
        write_zero_bytes(&mut writer, first_layer_offset)?;

        Ok(Self {
            path: path.to_path_buf(),
            writer,
            num_layers,
            experts_per_layer,
            ple_slot_bytes,
            deltanet_count: 0,
            cursor: first_layer_offset,
            layer_descs: Vec::with_capacity(usize::from(num_layers)),
        })
    }

    #[allow(dead_code)]
    pub(crate) fn write_layer(
        &mut self,
        layer_idx: u16,
        is_deltanet_layer: bool,
        layer_cold: &[PackedColdExpert],
        intermediate_dim: u32,
        hidden_dim: u32,
    ) -> Result<(), String> {
        if is_deltanet_layer {
            self.deltanet_count = self.deltanet_count.saturating_add(1);
        }
        let layer_offset = align_up_u64(self.cursor, SUPERSLAB_ALIGN_BYTES);
        if layer_offset > self.cursor {
            write_zero_bytes(&mut self.writer, layer_offset - self.cursor)?;
            self.cursor = layer_offset;
        }
        let (layer_buf, desc) = build_single_layer_superslab_bytes(
            layer_idx,
            is_deltanet_layer,
            self.experts_per_layer,
            self.ple_slot_bytes,
            intermediate_dim,
            hidden_dim,
            layer_cold,
            layer_offset,
        )?;
        self.writer
            .write_all(&layer_buf)
            .map_err(|e| format!("failed to write DHSLAB02 layer {layer_idx}: {e}"))?;
        self.cursor += layer_buf.len() as u64;

        let next_aligned = align_up_u64(self.cursor, SUPERSLAB_ALIGN_BYTES);
        if next_aligned > self.cursor {
            write_zero_bytes(&mut self.writer, next_aligned - self.cursor)?;
            self.cursor = next_aligned;
        }
        self.layer_descs.push(desc);
        Ok(())
    }

    /// Stream-quantize and write a single layer's cold experts in bounded `STREAM_COLD_EXPERT_BATCH`
    /// batches directly to disk so conversion peak RAM stays `<= 256 MiB` even on `256`-expert
    /// `Q4FF` layers (`~410 MiB`/layer on disk).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_layer_streaming_from_source(
        &mut self,
        streamer: &SafetensorsDirectoryStreamer,
        expert_src: &LayerExpertSource,
        layer_idx: u16,
        is_deltanet_layer: bool,
        cold_ids: &[u32],
        intermediate_dim: u32,
        hidden_dim: u32,
        weight_quant: Option<WeightQuantKind>,
    ) -> Result<(), String> {
        if is_deltanet_layer {
            self.deltanet_count = self.deltanet_count.saturating_add(1);
        }
        let mut seen = vec![false; self.experts_per_layer as usize];
        for &eid in cold_ids {
            if eid >= self.experts_per_layer {
                return Err(format!(
                    "layer {layer_idx} cold expert_id {eid} >= experts_per_layer ({})",
                    self.experts_per_layer
                ));
            }
            if seen[eid as usize] {
                return Err(format!(
                    "layer {layer_idx} duplicate cold expert_id {eid}"
                ));
            }
            seen[eid as usize] = true;
        }
        if !cold_ids.is_empty() {
            expert_src.verify_expert_ids(
                streamer,
                cold_ids,
                intermediate_dim as usize,
                hidden_dim as usize,
            )?;
        }

        let quant_format = match weight_quant {
            Some(WeightQuantKind::Iq4Xs) => QUANT_FORMAT_IQ4_XS_4_25B,
            Some(WeightQuantKind::Q4K) => QUANT_FORMAT_Q4_K_4_50B,
            _ => QUANT_FORMAT_VQ_1_65B,
        };

        let layer_offset = align_up_u64(self.cursor, SUPERSLAB_ALIGN_BYTES);
        if layer_offset > self.cursor {
            write_zero_bytes(&mut self.writer, layer_offset - self.cursor)?;
            self.cursor = layer_offset;
        }

        let raw_table_bytes = u64::from(self.experts_per_layer) * (EXPERT_SUBSLICE_SIZE as u64);
        let aligned_table_bytes = align_up_u64(raw_table_bytes, SUBSLICE_ALIGN_BYTES);
        let mut sub_table = vec![0u8; aligned_table_bytes as usize];
        for eid in 0..self.experts_per_layer {
            let ph = ExpertSubSlice::hot_vram_placeholder(eid);
            let t_off = (eid as usize) * EXPERT_SUBSLICE_SIZE;
            sub_table[t_off..t_off + EXPERT_SUBSLICE_SIZE].copy_from_slice(&ph.to_le_bytes());
        }

        self.writer
            .write_all(&sub_table)
            .map_err(|e| format!("failed to reserve DHSLAB02 layer {layer_idx} table: {e}"))?;
        let mut write_rel = aligned_table_bytes;
        self.cursor += aligned_table_bytes;

        let zeros_pad = [0u8; SUBSLICE_ALIGN_BYTES as usize];
        for batch_ids in cold_ids.chunks(STREAM_COLD_EXPERT_BATCH) {
            let packed_batch = fit_layer_cold_experts_parallel_quant(
                streamer,
                expert_src,
                layer_idx,
                hidden_dim,
                intermediate_dim,
                batch_ids,
                weight_quant,
            )?;
            for ce in &packed_batch {
                if ce.payload.is_empty() {
                    return Err(format!(
                        "layer {layer_idx} cold expert {} has empty payload",
                        ce.expert_id
                    ));
                }
                let padded_len = align_up_u64(ce.payload.len() as u64, SUBSLICE_ALIGN_BYTES);
                let pad = (padded_len as usize) - ce.payload.len();
                let mut sub_crc = crc32c(&ce.payload);
                if pad > 0 {
                    sub_crc = crc32c_update(sub_crc, &zeros_pad[..pad]);
                }
                self.writer.write_all(&ce.payload).map_err(|e| {
                    format!(
                        "failed to write DHSLAB02 layer {layer_idx} expert {}: {e}",
                        ce.expert_id
                    )
                })?;
                if pad > 0 {
                    self.writer
                        .write_all(&zeros_pad[..pad])
                        .map_err(|e| format!("failed to write DHSLAB02 expert padding: {e}"))?;
                }
                let sub = ExpertSubSlice::new_cold(
                    (write_rel / SUBSLICE_ALIGN_BYTES) as u32,
                    (padded_len / SUBSLICE_ALIGN_BYTES) as u32,
                    ce.expert_id,
                    intermediate_dim,
                    hidden_dim,
                    sub_crc,
                    quant_format,
                    0,
                    ce.codebook_crc32c,
                );
                let t_off = (ce.expert_id as usize) * EXPERT_SUBSLICE_SIZE;
                sub_table[t_off..t_off + EXPERT_SUBSLICE_SIZE].copy_from_slice(&sub.to_le_bytes());
                write_rel = write_rel
                    .checked_add(padded_len)
                    .ok_or_else(|| format!("layer {layer_idx} SuperSlab size overflow"))?;
                self.cursor += padded_len;
            }
        }

        let ple_offset_rel = write_rel;
        let ple_bytes_u64 = u64::from(self.ple_slot_bytes);
        if ple_bytes_u64 > 0 {
            write_zero_bytes(&mut self.writer, ple_bytes_u64)?;
            self.cursor += ple_bytes_u64;
        }
        let footer_offset_rel = ple_offset_rel
            .checked_add(ple_bytes_u64)
            .ok_or_else(|| format!("layer {layer_idx} PLE offset overflow"))?;
        let layer_span_bytes = footer_offset_rel
            .checked_add(DELTANET_FOOTER_SIZE as u64)
            .ok_or_else(|| format!("layer {layer_idx} footer offset overflow"))?;

        let mut footer = DeltaNetFooterSummary::new(
            0,
            u32::from(layer_idx),
            is_deltanet_layer,
            [0u8; 32],
            0,
            0,
        );
        self.writer
            .write_all(&footer.to_le_bytes())
            .map_err(|e| format!("failed to write DHSLAB02 layer {layer_idx} footer: {e}"))?;
        self.cursor += DELTANET_FOOTER_SIZE as u64;

        self.writer
            .flush()
            .map_err(|e| format!("failed to flush DHSLAB02 layer {layer_idx}: {e}"))?;
        {
            let file = self.writer.get_mut();
            file.seek(SeekFrom::Start(layer_offset))
                .map_err(|e| format!("failed to seek DHSLAB02 layer {layer_idx} table: {e}"))?;
            file.write_all(&sub_table)
                .map_err(|e| format!("failed to backfill DHSLAB02 layer {layer_idx} table: {e}"))?;
            let mut crc_buf = [0u8; 65_536];
            footer.layer_crc32c = stream_file_crc32c(
                file,
                layer_offset,
                footer_offset_rel + 56,
                0,
                &mut crc_buf,
            )?;
            file.seek(SeekFrom::Start(layer_offset + footer_offset_rel))
                .map_err(|e| format!("failed to seek DHSLAB02 layer {layer_idx} footer: {e}"))?;
            file.write_all(&footer.to_le_bytes())
                .map_err(|e| format!("failed to finalize DHSLAB02 layer {layer_idx} footer: {e}"))?;
            file.seek(SeekFrom::Start(self.cursor)).map_err(|e| {
                format!("failed to restore DHSLAB02 cursor after layer {layer_idx}: {e}")
            })?;
        }

        let next_aligned = align_up_u64(self.cursor, SUPERSLAB_ALIGN_BYTES);
        if next_aligned > self.cursor {
            write_zero_bytes(&mut self.writer, next_aligned - self.cursor)?;
            self.cursor = next_aligned;
        }

        let ple_offset_rel_u32 = u32::try_from(ple_offset_rel).map_err(|_| {
            format!("layer[{layer_idx}] ple_offset_rel ({ple_offset_rel}) exceeds u32::MAX")
        })?;
        let footer_offset_rel_u32 = u32::try_from(footer_offset_rel).map_err(|_| {
            format!("layer[{layer_idx}] footer_offset_rel ({footer_offset_rel}) exceeds u32::MAX")
        })?;
        self.layer_descs.push(LayerSuperSlabDescriptor::new(
            layer_offset,
            layer_span_bytes,
            u32::from(layer_idx),
            cold_ids.len() as u32,
            ple_offset_rel_u32,
            footer_offset_rel_u32,
        ));
        Ok(())
    }

    pub(crate) fn finish_and_verify(self, topology: ModelTopologySpec) -> Result<u64, String> {
        if self.layer_descs.len() != usize::from(self.num_layers) {
            return Err(format!(
                "internal DHSLAB02 layer count mismatch: wrote {}, expected {}",
                self.layer_descs.len(),
                self.num_layers
            ));
        }

        let header = SuperSlabHeader::with_topology(
            u32::from(self.num_layers),
            self.experts_per_layer,
            self.ple_slot_bytes,
            encode_q16(0.97),
            self.deltanet_count,
            0,
            topology,
        );
        let total_bytes = self.cursor;

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| format!("failed to flush DHSLAB02 writer: {e}"))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("failed to rewind DHSLAB02 file: {e}"))?;
        file.write_all(&header.to_le_bytes())
            .map_err(|e| format!("failed to write DHSLAB02 header: {e}"))?;
        for ld in &self.layer_descs {
            file.write_all(&ld.to_le_bytes())
                .map_err(|e| format!("failed to write DHSLAB02 layer descriptor: {e}"))?;
        }
        file.flush()
            .map_err(|e| format!("failed to flush DHSLAB02 metadata: {e}"))?;
        drop(file);

        validate_superslab_descriptors(total_bytes, &header, &self.layer_descs)
            .map_err(|e| format!("generated DHSLAB02 descriptor validation failed: {e}"))?;

        if total_bytes <= MAX_INMEM_SLAB_VERIFY_BYTES {
            let mut arena = AlignedArena::new_hugepage_aligned(total_bytes as usize)
                .map_err(|e| format!("failed to allocate verification arena: {e}"))?;
            let mut f = File::open(&self.path).map_err(|e| {
                format!(
                    "failed to open '{}' for verification: {e}",
                    self.path.display()
                )
            })?;
            f.read_exact(arena.as_mut_slice()).map_err(|e| {
                format!(
                    "failed to read '{}' into verification arena: {e}",
                    self.path.display()
                )
            })?;
            let loaded_slab = LoadedSuperSlabGeneration::from_aligned_arena(arena).map_err(|e| {
                format!("generated DHSLAB02 failed LoadedSuperSlabGeneration validation: {e}")
            })?;
            if !loaded_slab.is_hugepage_aligned() {
                return Err("generated DHSLAB02 arena is not 2 MiB HugePage-aligned".to_owned());
            }
        } else {
            let mut f = File::open(&self.path).map_err(|e| {
                format!(
                    "failed to open '{}' for streaming verification: {e}",
                    self.path.display()
                )
            })?;
            let table_bytes = (self.experts_per_layer as usize) * EXPERT_SUBSLICE_SIZE;
            let mut table_buf = vec![0u8; table_bytes];
            let mut crc_buf = [0u8; 65_536];
            for (l_idx, ld) in self.layer_descs.iter().enumerate() {
                let footer_off = u64::from(ld.footer_offset_rel);
                f.seek(SeekFrom::Start(ld.layer_offset + footer_off))
                    .map_err(|e| format!("failed to seek DHSLAB02 layer {l_idx} footer: {e}"))?;
                let mut f_bytes = [0u8; DELTANET_FOOTER_SIZE];
                f.read_exact(&mut f_bytes)
                    .map_err(|e| format!("failed to read DHSLAB02 layer {l_idx} footer: {e}"))?;
                let footer = DeltaNetFooterSummary::from_le_bytes(&f_bytes);
                if footer.footer_magic != DELTANET_FOOTER_MAGIC {
                    return Err(format!("DHSLAB02 layer {l_idx} footer magic mismatch"));
                }
                let actual_layer_crc =
                    stream_file_crc32c(&mut f, ld.layer_offset, footer_off + 56, 0, &mut crc_buf)?;
                if actual_layer_crc != footer.layer_crc32c {
                    return Err(format!("DHSLAB02 layer {l_idx} CRC32C mismatch"));
                }
                f.seek(SeekFrom::Start(ld.layer_offset))
                    .map_err(|e| format!("failed to seek DHSLAB02 layer {l_idx} table: {e}"))?;
                f.read_exact(&mut table_buf)
                    .map_err(|e| format!("failed to read DHSLAB02 layer {l_idx} table: {e}"))?;
                for eid in 0..self.experts_per_layer {
                    let e_off = (eid as usize) * EXPERT_SUBSLICE_SIZE;
                    let mut s_bytes = [0u8; EXPERT_SUBSLICE_SIZE];
                    s_bytes.copy_from_slice(&table_buf[e_off..e_off + EXPERT_SUBSLICE_SIZE]);
                    let sub = ExpertSubSlice::from_le_bytes(&s_bytes);
                    if sub.is_cold_populated() {
                        let actual_sub_crc = stream_file_crc32c(
                            &mut f,
                            ld.layer_offset + sub.rel_offset_bytes(),
                            sub.len_bytes(),
                            0,
                            &mut crc_buf,
                        )?;
                        if actual_sub_crc != sub.sub_crc32c {
                            return Err(format!(
                                "DHSLAB02 layer {l_idx} expert {eid} subslice CRC32C mismatch"
                            ));
                        }
                    }
                }
            }
        }

        Ok(total_bytes)
    }
}

/// Fit `1.65-bit` 64-centroid VQ-LUT weights for a single cold expert SwiGLU FFN
/// (`gate: [I, H]`, `up: [I, H]`, `down: [H, I]`), pack into a validated `64 B`-aligned
/// [`ColdExpertVqFfnHeader`] (`VQFF`) buffer, and return `(vqff_bytes, codebook_crc32c)`.
pub fn pack_cold_expert_vq_ffn(
    hidden_dim: u32,
    intermediate_dim: u32,
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    lloyd_iters: usize,
) -> Result<(Vec<u8>, u32), String> {
    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    if h == 0 || h % VQ165_BLOCK_WEIGHTS != 0 {
        return Err(format!(
            "cold VQ-1.65b hidden_dim ({hidden_dim}) must be a positive multiple of {VQ165_BLOCK_WEIGHTS}"
        ));
    }
    if i_dim == 0 || i_dim % VQ165_BLOCK_WEIGHTS != 0 {
        return Err(format!(
            "cold VQ-1.65b intermediate_dim ({intermediate_dim}) must be a positive multiple of {VQ165_BLOCK_WEIGHTS}"
        ));
    }
    if gate_w.len() != i_dim * h || up_w.len() != i_dim * h || down_w.len() != h * i_dim {
        return Err(format!(
            "cold VQ-1.65b FFN weight length mismatch for H={hidden_dim}, I={intermediate_dim}"
        ));
    }

    let (gate_cb, gate_scales, gate_packed) = fit_vq165_matrix_64(gate_w, i_dim, h, lloyd_iters);
    let (up_cb, up_scales, up_packed) = fit_vq165_matrix_64(up_w, i_dim, h, lloyd_iters);
    let (down_cb, down_scales, down_packed) = fit_vq165_matrix_64(down_w, h, i_dim, lloyd_iters);

    let hdr = ColdExpertVqFfnHeader::canonical_layout(hidden_dim, intermediate_dim)
        .map_err(|e| format!("failed to build VQFF layout: {e}"))?;
    let mut buf = vec![0u8; hdr.total_payload_bytes as usize];

    buf[0..COLD_EXPERT_VQ_FFN_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());

    let copy_at = |dst: &mut [u8], offset: u32, src: &[u8]| {
        let start = offset as usize;
        dst[start..start + src.len()].copy_from_slice(src);
    };

    copy_at(&mut buf, hdr.gate_packed_offset, &gate_packed);
    copy_at(&mut buf, hdr.up_packed_offset, &up_packed);
    copy_at(&mut buf, hdr.down_packed_offset, &down_packed);

    let gate_cb_u8 = gate_cb.map(|v| v as u8);
    let up_cb_u8 = up_cb.map(|v| v as u8);
    let down_cb_u8 = down_cb.map(|v| v as u8);
    copy_at(&mut buf, hdr.gate_codebook_offset, &gate_cb_u8);
    copy_at(&mut buf, hdr.up_codebook_offset, &up_cb_u8);
    copy_at(&mut buf, hdr.down_codebook_offset, &down_cb_u8);

    let write_scales = |dst: &mut [u8], offset: u32, scales: &[f32]| {
        let start = offset as usize;
        for (idx, &s) in scales.iter().enumerate() {
            dst[start + idx * 4..start + (idx + 1) * 4].copy_from_slice(&s.to_le_bytes());
        }
    };
    write_scales(&mut buf, hdr.gate_scales_offset, &gate_scales);
    write_scales(&mut buf, hdr.up_scales_offset, &up_scales);
    write_scales(&mut buf, hdr.down_scales_offset, &down_scales);

    validate_cold_expert_vq_ffn_slice(&buf)
        .map_err(|e| format!("packed cold expert VQFF failed validation: {e}"))?;

    let cb_start = hdr.gate_codebook_offset as usize;
    let cb_end = (hdr.down_codebook_offset as usize) + (VQ165_CODEBOOK_BYTES as usize);
    let codebook_crc = crc32c(&buf[cb_start..cb_end]);
    Ok((buf, codebook_crc))
}

#[derive(Debug, Clone)]
pub(crate) enum LayerExpertSource {
    Fused3D {
        gate_up_name: String,
        down_name: String,
    },
    PerExpert2D {
        layer_prefix: String,
    },
    MixtralPerExpert2D {
        layer_prefix: String,
    },
}

impl LayerExpertSource {
    pub(crate) fn detect(
        streamer: &SafetensorsDirectoryStreamer,
        prefix: &str,
        layer_idx: u16,
        experts_per_layer: usize,
        intermediate_dim: usize,
        hidden_dim: usize,
    ) -> Result<Self, String> {
        let gu_candidates = [
            format!("{prefix}.layers.{layer_idx}.mlp.experts.gate_up_proj"),
            format!("{prefix}.layers.{layer_idx}.mlp.experts.gate_up_proj.weight"),
        ];
        let down_candidates = [
            format!("{prefix}.layers.{layer_idx}.mlp.experts.down_proj"),
            format!("{prefix}.layers.{layer_idx}.mlp.experts.down_proj.weight"),
        ];
        if let (Some(gu_name), Some(down_name)) = (
            gu_candidates
                .iter()
                .find(|n| streamer.tensor_meta(n).is_some())
                .cloned(),
            down_candidates
                .iter()
                .find(|n| streamer.tensor_meta(n).is_some())
                .cloned(),
        ) {
            let gu_meta = streamer
                .tensor_meta(&gu_name)
                .ok_or_else(|| format!("missing tensor '{gu_name}'"))?;
            let down_meta = streamer
                .tensor_meta(&down_name)
                .ok_or_else(|| format!("missing tensor '{down_name}'"))?;
            let expected_gu = [experts_per_layer, 2 * intermediate_dim, hidden_dim];
            let expected_down = [experts_per_layer, hidden_dim, intermediate_dim];
            if gu_meta.shape != expected_gu {
                return Err(format!(
                    "tensor '{gu_name}' shape {:?} != expected {:?}",
                    gu_meta.shape, expected_gu
                ));
            }
            if down_meta.shape != expected_down {
                return Err(format!(
                    "tensor '{down_name}' shape {:?} != expected {:?}",
                    down_meta.shape, expected_down
                ));
            }
            return Ok(Self::Fused3D {
                gate_up_name: gu_name,
                down_name,
            });
        }
        let mixtral_probe =
            format!("{prefix}.layers.{layer_idx}.block_sparse_moe.experts.0.w1.weight");
        if streamer.tensor_meta(&mixtral_probe).is_some() {
            return Ok(Self::MixtralPerExpert2D {
                layer_prefix: format!("{prefix}.layers.{layer_idx}"),
            });
        }
        Ok(Self::PerExpert2D {
            layer_prefix: format!("{prefix}.layers.{layer_idx}"),
        })
    }

    fn verify_expert_ids(
        &self,
        streamer: &SafetensorsDirectoryStreamer,
        expert_ids: &[u32],
        intermediate_dim: usize,
        hidden_dim: usize,
    ) -> Result<(), String> {
        match self {
            Self::Fused3D { .. } => Ok(()),
            Self::PerExpert2D { layer_prefix } => {
                for &eid in expert_ids {
                    let gate_name = format!("{layer_prefix}.mlp.experts.{eid}.gate_proj.weight");
                    let up_name = format!("{layer_prefix}.mlp.experts.{eid}.up_proj.weight");
                    let down_name = format!("{layer_prefix}.mlp.experts.{eid}.down_proj.weight");
                    verify_tensor_shape_2d(streamer, &gate_name, intermediate_dim, hidden_dim)?;
                    verify_tensor_shape_2d(streamer, &up_name, intermediate_dim, hidden_dim)?;
                    verify_tensor_shape_2d(streamer, &down_name, hidden_dim, intermediate_dim)?;
                }
                Ok(())
            }
            Self::MixtralPerExpert2D { layer_prefix } => {
                for &eid in expert_ids {
                    let w1_name =
                        format!("{layer_prefix}.block_sparse_moe.experts.{eid}.w1.weight");
                    let w3_name =
                        format!("{layer_prefix}.block_sparse_moe.experts.{eid}.w3.weight");
                    let w2_name =
                        format!("{layer_prefix}.block_sparse_moe.experts.{eid}.w2.weight");
                    verify_tensor_shape_2d(streamer, &w1_name, intermediate_dim, hidden_dim)?;
                    verify_tensor_shape_2d(streamer, &w3_name, intermediate_dim, hidden_dim)?;
                    verify_tensor_shape_2d(streamer, &w2_name, hidden_dim, intermediate_dim)?;
                }
                Ok(())
            }
        }
    }

    fn read_expert_f32(
        &self,
        streamer: &SafetensorsDirectoryStreamer,
        eid: u32,
        intermediate_dim: usize,
        hidden_dim: usize,
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        down_buf: &mut [f32],
    ) -> Result<(), String> {
        let mat_elems = (intermediate_dim as u64)
            .checked_mul(hidden_dim as u64)
            .ok_or_else(|| "expert matrix element count overflow".to_owned())?;
        match self {
            Self::Fused3D {
                gate_up_name,
                down_name,
            } => {
                let gu_base = u64::from(eid)
                    .checked_mul(2)
                    .and_then(|v| v.checked_mul(mat_elems))
                    .ok_or_else(|| "3D gate_up_proj element offset overflow".to_owned())?;
                let up_base = gu_base
                    .checked_add(mat_elems)
                    .ok_or_else(|| "3D gate_up_proj up offset overflow".to_owned())?;
                let down_base = u64::from(eid)
                    .checked_mul(mat_elems)
                    .ok_or_else(|| "3D down_proj element offset overflow".to_owned())?;
                streamer.read_tensor_subrange_f32(gate_up_name, gu_base, gate_buf)?;
                streamer.read_tensor_subrange_f32(gate_up_name, up_base, up_buf)?;
                streamer.read_tensor_subrange_f32(down_name, down_base, down_buf)?;
                Ok(())
            }
            Self::PerExpert2D { layer_prefix } => {
                let gate_name = format!("{layer_prefix}.mlp.experts.{eid}.gate_proj.weight");
                let up_name = format!("{layer_prefix}.mlp.experts.{eid}.up_proj.weight");
                let down_name = format!("{layer_prefix}.mlp.experts.{eid}.down_proj.weight");
                streamer.read_tensor_f32(&gate_name, gate_buf)?;
                streamer.read_tensor_f32(&up_name, up_buf)?;
                streamer.read_tensor_f32(&down_name, down_buf)?;
                Ok(())
            }
            Self::MixtralPerExpert2D { layer_prefix } => {
                let w1_name = format!("{layer_prefix}.block_sparse_moe.experts.{eid}.w1.weight");
                let w3_name = format!("{layer_prefix}.block_sparse_moe.experts.{eid}.w3.weight");
                let w2_name = format!("{layer_prefix}.block_sparse_moe.experts.{eid}.w2.weight");
                streamer.read_tensor_f32(&w1_name, gate_buf)?;
                streamer.read_tensor_f32(&w3_name, up_buf)?;
                streamer.read_tensor_f32(&w2_name, down_buf)?;
                Ok(())
            }
        }
    }
}

pub(crate) struct PackedColdExpert {
    pub(crate) expert_id: u32,
    pub(crate) codebook_crc32c: u32,
    pub(crate) payload: Vec<u8>,
}

#[allow(dead_code)]
pub(crate) fn fit_layer_cold_experts_parallel(
    streamer: &SafetensorsDirectoryStreamer,
    expert_src: &LayerExpertSource,
    layer_idx: u16,
    hidden_dim: u32,
    intermediate_dim: u32,
    cold_ids: &[u32],
) -> Result<Vec<PackedColdExpert>, String> {
    fit_layer_cold_experts_parallel_quant(
        streamer,
        expert_src,
        layer_idx,
        hidden_dim,
        intermediate_dim,
        cold_ids,
        None,
    )
}

pub(crate) fn fit_layer_cold_experts_parallel_quant(
    streamer: &SafetensorsDirectoryStreamer,
    expert_src: &LayerExpertSource,
    layer_idx: u16,
    hidden_dim: u32,
    intermediate_dim: u32,
    cold_ids: &[u32],
    weight_quant: Option<WeightQuantKind>,
) -> Result<Vec<PackedColdExpert>, String> {
    if cold_ids.is_empty() {
        return Ok(Vec::new());
    }

    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    let mat_elems = i_dim
        .checked_mul(h)
        .ok_or_else(|| "cold expert matrix dimensions overflow".to_owned())?;
    let single_mat_bytes = (mat_elems as u64)
        .checked_mul(4)
        .ok_or_else(|| "cold expert matrix byte size overflow".to_owned())?;
    let per_worker_bytes = single_mat_bytes
        .checked_mul(3)
        .ok_or_else(|| "cold expert worker scratch size overflow".to_owned())?;
    if per_worker_bytes > MAX_SINGLE_TENSOR_F32_BYTES {
        return Err(format!(
            "layer {layer_idx} cold expert worker scratch ({per_worker_bytes} B) exceeds 2 GiB streaming ceiling"
        ));
    }

    // Validate EVERY cold expert tensor's existence and exact shape BEFORE allocating any worker scratch!
    expert_src.verify_expert_ids(streamer, cold_ids, i_dim, h)?;

    let max_workers_by_ram =
        (MAX_COLD_WORKER_SCRATCH_BUDGET_BYTES / per_worker_bytes.max(1)).max(1) as usize;
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, MAX_VQ_WORKER_THREADS)
        .min(cold_ids.len())
        .min(max_workers_by_ram);
    let chunk_size = cold_ids.len().div_ceil(worker_count);

    let mut chunk_results: Vec<Result<Vec<PackedColdExpert>, String>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for chunk in cold_ids.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<Vec<PackedColdExpert>, String> {
                    let mut gate_buf = vec![0.0f32; mat_elems];
                    let mut up_buf = vec![0.0f32; mat_elems];
                    let mut down_buf = vec![0.0f32; mat_elems];
                    let mut local = Vec::with_capacity(chunk.len());

                    for &eid in chunk {
                        expert_src.read_expert_f32(
                            streamer,
                            eid,
                            i_dim,
                            h,
                            &mut gate_buf,
                            &mut up_buf,
                            &mut down_buf,
                        )?;
                        let (payload, codebook_crc32c) = match weight_quant {
                            Some(q) if q.is_unified_4bit() => pack_cold_expert_q4_ffn(
                                hidden_dim,
                                intermediate_dim,
                                q,
                                &gate_buf,
                                &up_buf,
                                &down_buf,
                            )?,
                            _ => pack_cold_expert_vq_ffn(
                                hidden_dim,
                                intermediate_dim,
                                &gate_buf,
                                &up_buf,
                                &down_buf,
                                DEFAULT_VQ165_LLOYD_ITERS,
                            )?,
                        };
                        local.push(PackedColdExpert {
                            expert_id: eid,
                            codebook_crc32c,
                            payload,
                        });
                    }
                    Ok(local)
                }));
            }

            let mut results = Vec::with_capacity(handles.len());
            for handle in handles {
                let res = handle
                    .join()
                    .map_err(|_| "cold-expert quantization worker thread panicked".to_owned())?;
                results.push(res);
            }
            Ok::<_, String>(results)
        })?;

    let mut out = Vec::with_capacity(cold_ids.len());
    for res in chunk_results.drain(..) {
        out.extend(res?);
    }
    out.sort_by_key(|ce| ce.expert_id);
    Ok(out)
}

fn detect_text_backbone_prefix(streamer: &SafetensorsDirectoryStreamer) -> Result<&'static str, String> {
    if streamer
        .tensor_meta("model.language_model.embed_tokens.weight")
        .is_some()
    {
        Ok("model.language_model")
    } else if streamer.tensor_meta("model.embed_tokens.weight").is_some() {
        Ok("model")
    } else {
        Err("missing embed_tokens.weight under both 'model.language_model.*' and 'model.*'".to_owned())
    }
}

fn resolve_lm_head_name(
    streamer: &SafetensorsDirectoryStreamer,
    prefix: &str,
    tie_word_embeddings: bool,
) -> Result<String, String> {
    if streamer.tensor_meta("lm_head.weight").is_some() {
        return Ok("lm_head.weight".to_owned());
    }
    let prefixed = format!("{prefix}.lm_head.weight");
    if streamer.tensor_meta(&prefixed).is_some() {
        return Ok(prefixed);
    }
    if tie_word_embeddings {
        return Ok(format!("{prefix}.embed_tokens.weight"));
    }
    Err(format!(
        "missing 'lm_head.weight' or '{prefixed}' (and tie_word_embeddings is false)"
    ))
}

/// Stream a `.safetensors` checkpoint directory layer-by-layer into canonical SAEBYEOK v3.1
/// runtime artifacts (`<= 256 MiB` typical peak RAM, `<= 2 GiB` hard ceiling):
/// - `out_dir/model.saebyeok-hot` (`DHHOT002`, with Host-Tail `BF16` `TokenEmbed` placed last)
/// - `out_dir/model.saebyeok-slab` (`DHSLAB02`, `2 MiB` SuperSlabs with `VQFF` cold experts)
/// - `out_dir/tokenizer.json` (validated via [`TokenizerCodec::from_tokenizer_json`])
pub fn convert_safetensors_to_saebyeok(
    safetensors_dir: &Path,
    out_dir: &Path,
    hot_expert_ratio: f64,
) -> Result<ConversionReport, String> {
    convert_safetensors_to_saebyeok_with_options(
        safetensors_dir,
        out_dir,
        hot_expert_ratio,
        ConvertQuantOptions::default(),
    )
}

/// Stream a `.safetensors` checkpoint directory layer-by-layer into SAEBYEOK v3.1/v3.6 runtime
/// artifacts (`<= 256 MiB` peak RAM) with configurable `W4` (`IQ4_XS`/`Q4_K`) or `I8RowScale`
/// trunk quantization and `Q4FF` (`IQ4_XS` `4.25 bpw` / `Q4_K` `4.50 bpw`) or legacy `VQ165`
/// `DHSLAB02` cold experts.
pub fn convert_safetensors_to_saebyeok_with_options(
    safetensors_dir: &Path,
    out_dir: &Path,
    hot_expert_ratio: f64,
    quant_opts: ConvertQuantOptions,
) -> Result<ConversionReport, String> {
    let slab_quant_format = quant_opts.cold_slab_quant_format();
    let config_path = safetensors_dir.join("config.json");
    let config_str = fs::read_to_string(&config_path)
        .map_err(|e| format!("failed to read '{}': {e}", config_path.display()))?;
    let cfg = CheckpointModelConfig::from_config_json(&config_str)?;
    let num_layers_total = cfg.num_layers;
    let trunk_quant_for = |layer: u16, role: HotTensorRole, rows: u32, cols: u32| {
        quant_opts.resolve_trunk_quant(layer, num_layers_total, role, rows, cols)
    };

    let tokenizer_src_path = safetensors_dir.join("tokenizer.json");
    let tokenizer_str = fs::read_to_string(&tokenizer_src_path)
        .map_err(|e| format!("failed to read '{}': {e}", tokenizer_src_path.display()))?;
    let codec = TokenizerCodec::from_tokenizer_json(&tokenizer_str).map_err(|e| {
        format!(
            "invalid tokenizer.json in '{}': {e}",
            tokenizer_src_path.display()
        )
    })?;
    if codec.vocab_size() == 0 {
        return Err("tokenizer.json vocabulary is empty".to_owned());
    }

    let config_root =
        parse_json(&config_str).map_err(|e| format!("config.json parse error: {e}"))?;
    let fp8_block_size = parse_fp8_weight_block_size_from_json_root(&config_root)?;

    let mut streamer = SafetensorsDirectoryStreamer::open(safetensors_dir)?;
    streamer.set_fp8_weight_block_size(fp8_block_size);
    let _ = streamer.prewarm_shared_fp8_scalar_scales()?;
    let prefix = detect_text_backbone_prefix(&streamer)?;
    let embed_name = format!("{prefix}.embed_tokens.weight");
    let final_norm_name = format!("{prefix}.norm.weight");
    let lm_head_name = resolve_lm_head_name(&streamer, prefix, cfg.tie_word_embeddings)?;

    let ratio = if hot_expert_ratio.is_finite() {
        hot_expert_ratio.clamp(0.0, 1.0)
    } else {
        return Err("hot_expert_ratio must be finite".to_owned());
    };
    let experts_usize = usize::from(cfg.experts_per_layer);
    let hot_count = ((experts_usize as f64) * ratio)
        .round()
        .clamp(0.0, experts_usize as f64) as usize;
    let cold_count = experts_usize - hot_count;

    let h = cfg.hidden_dim as usize;
    let i_dim = cfg.intermediate_dim as usize;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();
    let delta_v_dim = cfg.delta_value_dim();
    let delta_conv_dim = cfg.delta_conv_dim();
    let delta_v_heads = usize::from(cfg.delta_num_v_heads);
    let delta_head_dim = usize::from(cfg.delta_head_dim);
    let k_conv = usize::from(cfg.conv_kernel_dim);

    // Pre-scan optional shared experts, shared scalar gates, and 3D/2D expert layout per layer
    // to compute the exact DHHOT002 descriptor count upfront.
    let mut layer_has_shared = Vec::with_capacity(usize::from(cfg.num_layers));
    let mut layer_has_shared_scalar_gate = Vec::with_capacity(usize::from(cfg.num_layers));
    let mut layer_expert_sources = Vec::with_capacity(usize::from(cfg.num_layers));
    let mut expected_hot_tensors: usize = 3; // FinalNorm, LmHead, and Host-Tail TokenEmbed

    for l in 0..cfg.num_layers {
        let sg = format!("{prefix}.layers.{l}.mlp.shared_expert.gate_proj.weight");
        let su = format!("{prefix}.layers.{l}.mlp.shared_expert.up_proj.weight");
        let sd = format!("{prefix}.layers.{l}.mlp.shared_expert.down_proj.weight");
        let has_g = streamer.tensor_meta(&sg).is_some();
        let has_u = streamer.tensor_meta(&su).is_some();
        let has_d = streamer.tensor_meta(&sd).is_some();
        if (has_g || has_u || has_d) && !(has_g && has_u && has_d) {
            return Err(format!(
                "layer {l} has incomplete shared_expert projections (gate={has_g}, up={has_u}, down={has_d})"
            ));
        }
        let has_shared = has_g;
        let sgate_name = format!("{prefix}.layers.{l}.mlp.shared_expert_gate.weight");
        let has_scalar_gate = streamer.tensor_meta(&sgate_name).is_some();
        if has_scalar_gate && !has_shared {
            return Err(format!(
                "layer {l} has shared_expert_gate.weight without shared_expert projections"
            ));
        }
        layer_has_shared.push(has_shared);
        layer_has_shared_scalar_gate.push(has_scalar_gate);

        let exp_src = LayerExpertSource::detect(&streamer, prefix, l, experts_usize, i_dim, h)?;
        layer_expert_sources.push(exp_src);

        // 2 layer norms + attention (9 DeltaNet or 7 GQA) + 1 MoE router gate + optional shared (3 + 0/1) + 3 * hot_count
        let attn_count = if cfg.is_deltanet_layer(l) { 9 } else { 7 };
        let shared_count = if has_shared {
            3 + usize::from(has_scalar_gate)
        } else {
            0
        };
        expected_hot_tensors += 2 + attn_count + 1 + shared_count + 3 * hot_count;
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output dir '{}': {e}", out_dir.display()))?;

    let hot_path = out_dir.join(crate::artifact_paths::DEFAULT_HOT_FILENAME);
    let mut hot_writer = HotWeightsFileWriter::create(&hot_path, expected_hot_tensors)?;

    let slab_path = out_dir.join(crate::artifact_paths::DEFAULT_SLAB_FILENAME);
    let mut slab_writer = StreamingSuperSlabWriter::create(
        &slab_path,
        cfg.num_layers,
        u32::from(cfg.experts_per_layer),
        0,
    )?;

    let mut scratch_f32: Vec<f32> = Vec::new();
    let mut scratch_q: Vec<f32> = Vec::new();
    let mut scratch_q_gate: Vec<f32> = Vec::new();
    let mut exp_gate_buf = vec![0.0f32; i_dim * h];
    let mut exp_up_buf = vec![0.0f32; i_dim * h];
    let mut exp_down_buf = vec![0.0f32; h * i_dim];

    // 1. GPU-resident global tensors (`FinalNorm` + streamed `LmHead`).
    //    `TokenEmbed` is written LAST at the host tail so `compute_hot_gpu_upload_end` excludes it!
    read_verified_1d_f32(&streamer, &final_norm_name, h, &mut scratch_f32)?;
    fold_zero_centered_rmsnorm(&mut scratch_f32, cfg.zero_centered_rmsnorm);
    hot_writer.write_f32_tensor(
        HOT_LAYER_GLOBAL,
        HotTensorRole::FinalNorm,
        0,
        1,
        cfg.hidden_dim,
        &scratch_f32,
    )?;

    hot_writer.write_linear_tensor_streaming(
        &streamer,
        &lm_head_name,
        HOT_LAYER_GLOBAL,
        HotTensorRole::LmHead,
        0,
        cfg.vocab_size,
        cfg.hidden_dim,
        trunk_quant_for(
            HOT_LAYER_GLOBAL,
            HotTensorRole::LmHead,
            cfg.vocab_size,
            cfg.hidden_dim,
        ),
    )?;

    // 2. Stream layer by layer (0..num_layers), writing each layer's DHSLAB02 SuperSlab directly
    //    to disk in bounded batches (`<= 256 MiB` peak RAM).
    let cold_ids: Vec<u32> = (hot_count..experts_usize).map(|e| e as u32).collect();
    let hot_ids: Vec<u32> = (0..hot_count).map(|e| e as u32).collect();

    for l in 0..cfg.num_layers {
        let l_usize = usize::from(l);
        let in_norm = format!("{prefix}.layers.{l}.input_layernorm.weight");
        read_verified_1d_f32(&streamer, &in_norm, h, &mut scratch_f32)?;
        fold_zero_centered_rmsnorm(&mut scratch_f32, cfg.zero_centered_rmsnorm);
        hot_writer.write_f32_tensor(
            l,
            HotTensorRole::LayerAttnNorm,
            0,
            1,
            cfg.hidden_dim,
            &scratch_f32,
        )?;

        let post_norm = format!("{prefix}.layers.{l}.post_attention_layernorm.weight");
        read_verified_1d_f32(&streamer, &post_norm, h, &mut scratch_f32)?;
        fold_zero_centered_rmsnorm(&mut scratch_f32, cfg.zero_centered_rmsnorm);
        hot_writer.write_f32_tensor(
            l,
            HotTensorRole::LayerPostAttnNorm,
            0,
            1,
            cfg.hidden_dim,
            &scratch_f32,
        )?;

        if cfg.is_deltanet_layer(l) {
            let qkv_name = format!("{prefix}.layers.{l}.linear_attn.in_proj_qkv.weight");
            read_verified_2d_f32(&streamer, &qkv_name, delta_conv_dim, h, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::DeltaInProjQkv,
                0,
                delta_conv_dim as u32,
                cfg.hidden_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::DeltaInProjQkv,
                    delta_conv_dim as u32,
                    cfg.hidden_dim,
                ),
            )?;

            let conv_name = format!("{prefix}.layers.{l}.linear_attn.conv1d.weight");
            read_verified_conv1d_f32(
                &streamer,
                &conv_name,
                delta_conv_dim,
                k_conv,
                &mut scratch_f32,
            )?;
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::DeltaConv1d,
                0,
                delta_conv_dim as u32,
                u32::from(cfg.conv_kernel_dim),
                &scratch_f32,
            )?;

            let z_name = format!("{prefix}.layers.{l}.linear_attn.in_proj_z.weight");
            read_verified_2d_f32(&streamer, &z_name, delta_v_dim, h, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::DeltaInProjZ,
                0,
                delta_v_dim as u32,
                cfg.hidden_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::DeltaInProjZ,
                    delta_v_dim as u32,
                    cfg.hidden_dim,
                ),
            )?;

            let b_name = format!("{prefix}.layers.{l}.linear_attn.in_proj_b.weight");
            read_verified_2d_f32(&streamer, &b_name, delta_v_heads, h, &mut scratch_f32)?;
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::DeltaInProjB,
                0,
                u32::from(cfg.delta_num_v_heads),
                cfg.hidden_dim,
                &scratch_f32,
            )?;

            let a_name = format!("{prefix}.layers.{l}.linear_attn.in_proj_a.weight");
            read_verified_2d_f32(&streamer, &a_name, delta_v_heads, h, &mut scratch_f32)?;
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::DeltaInProjA,
                0,
                u32::from(cfg.delta_num_v_heads),
                cfg.hidden_dim,
                &scratch_f32,
            )?;

            let alog_name = format!("{prefix}.layers.{l}.linear_attn.A_log");
            read_verified_1d_f32(&streamer, &alog_name, delta_v_heads, &mut scratch_f32)?;
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::DeltaALog,
                0,
                1,
                u32::from(cfg.delta_num_v_heads),
                &scratch_f32,
            )?;

            let dt_name = format!("{prefix}.layers.{l}.linear_attn.dt_bias");
            read_verified_1d_f32(&streamer, &dt_name, delta_v_heads, &mut scratch_f32)?;
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::DeltaDtBias,
                0,
                1,
                u32::from(cfg.delta_num_v_heads),
                &scratch_f32,
            )?;

            // RAW weight (NEVER + 1.0!) for RMSNormGated!
            let gnorm_name = format!("{prefix}.layers.{l}.linear_attn.norm.weight");
            read_verified_1d_f32(&streamer, &gnorm_name, delta_head_dim, &mut scratch_f32)?;
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::DeltaGatedNorm,
                0,
                1,
                u32::from(cfg.delta_head_dim),
                &scratch_f32,
            )?;

            let out_name = format!("{prefix}.layers.{l}.linear_attn.out_proj.weight");
            read_verified_2d_f32(&streamer, &out_name, h, delta_v_dim, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::DeltaOutProj,
                0,
                cfg.hidden_dim,
                delta_v_dim as u32,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::DeltaOutProj,
                    cfg.hidden_dim,
                    delta_v_dim as u32,
                ),
            )?;
        } else {
            // GQA: support fused `[2 * attn_dim, H]` interleaved per-head `[Q_h, Gate_h]` OR
            // split `q_proj [attn_dim, H]` + `q_gate_proj [attn_dim, H]`.
            let q_name = format!("{prefix}.layers.{l}.self_attn.q_proj.weight");
            let q_meta = streamer
                .tensor_meta(&q_name)
                .ok_or_else(|| format!("missing required tensor '{q_name}'"))?;
            if q_meta.shape == [2 * gqa_attn_dim, h] {
                read_verified_2d_f32(&streamer, &q_name, 2 * gqa_attn_dim, h, &mut scratch_f32)?;
                scratch_q.resize(gqa_attn_dim * h, 0.0);
                scratch_q_gate.resize(gqa_attn_dim * h, 0.0);
                let hd = usize::from(cfg.head_dim);
                let head_block_elems = hd * h;
                for head_idx in 0..usize::from(cfg.num_heads) {
                    let src_q_off = (2 * head_idx) * head_block_elems;
                    let src_g_off = (2 * head_idx + 1) * head_block_elems;
                    let dst_off = head_idx * head_block_elems;
                    scratch_q[dst_off..dst_off + head_block_elems]
                        .copy_from_slice(&scratch_f32[src_q_off..src_q_off + head_block_elems]);
                    scratch_q_gate[dst_off..dst_off + head_block_elems]
                        .copy_from_slice(&scratch_f32[src_g_off..src_g_off + head_block_elems]);
                }
                hot_writer.write_linear_tensor(
                    l,
                    HotTensorRole::GqaQProj,
                    0,
                    gqa_attn_dim as u32,
                    cfg.hidden_dim,
                    &scratch_q,
                    trunk_quant_for(
                        l,
                        HotTensorRole::GqaQProj,
                        gqa_attn_dim as u32,
                        cfg.hidden_dim,
                    ),
                )?;
                hot_writer.write_linear_tensor(
                    l,
                    HotTensorRole::GqaQGateProj,
                    0,
                    gqa_attn_dim as u32,
                    cfg.hidden_dim,
                    &scratch_q_gate,
                    trunk_quant_for(
                        l,
                        HotTensorRole::GqaQGateProj,
                        gqa_attn_dim as u32,
                        cfg.hidden_dim,
                    ),
                )?;
            } else if q_meta.shape == [gqa_attn_dim, h] {
                read_verified_2d_f32(&streamer, &q_name, gqa_attn_dim, h, &mut scratch_f32)?;
                hot_writer.write_linear_tensor(
                    l,
                    HotTensorRole::GqaQProj,
                    0,
                    gqa_attn_dim as u32,
                    cfg.hidden_dim,
                    &scratch_f32,
                    trunk_quant_for(
                        l,
                        HotTensorRole::GqaQProj,
                        gqa_attn_dim as u32,
                        cfg.hidden_dim,
                    ),
                )?;
                let qg_name = format!("{prefix}.layers.{l}.self_attn.q_gate_proj.weight");
                read_verified_2d_f32(&streamer, &qg_name, gqa_attn_dim, h, &mut scratch_f32)?;
                hot_writer.write_linear_tensor(
                    l,
                    HotTensorRole::GqaQGateProj,
                    0,
                    gqa_attn_dim as u32,
                    cfg.hidden_dim,
                    &scratch_f32,
                    trunk_quant_for(
                        l,
                        HotTensorRole::GqaQGateProj,
                        gqa_attn_dim as u32,
                        cfg.hidden_dim,
                    ),
                )?;
            } else {
                return Err(format!(
                    "tensor '{q_name}' shape {:?} != expected [{}, {h}] or [{gqa_attn_dim}, {h}]",
                    q_meta.shape,
                    2 * gqa_attn_dim
                ));
            }

            let k_name = format!("{prefix}.layers.{l}.self_attn.k_proj.weight");
            read_verified_2d_f32(&streamer, &k_name, gqa_kv_dim, h, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::GqaKProj,
                0,
                gqa_kv_dim as u32,
                cfg.hidden_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::GqaKProj,
                    gqa_kv_dim as u32,
                    cfg.hidden_dim,
                ),
            )?;

            let v_name = format!("{prefix}.layers.{l}.self_attn.v_proj.weight");
            read_verified_2d_f32(&streamer, &v_name, gqa_kv_dim, h, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::GqaVProj,
                0,
                gqa_kv_dim as u32,
                cfg.hidden_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::GqaVProj,
                    gqa_kv_dim as u32,
                    cfg.hidden_dim,
                ),
            )?;

            let qn_name = format!("{prefix}.layers.{l}.self_attn.q_norm.weight");
            read_verified_1d_f32(
                &streamer,
                &qn_name,
                usize::from(cfg.head_dim),
                &mut scratch_f32,
            )?;
            fold_zero_centered_rmsnorm(&mut scratch_f32, cfg.zero_centered_rmsnorm);
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::GqaQNorm,
                0,
                1,
                u32::from(cfg.head_dim),
                &scratch_f32,
            )?;

            let kn_name = format!("{prefix}.layers.{l}.self_attn.k_norm.weight");
            read_verified_1d_f32(
                &streamer,
                &kn_name,
                usize::from(cfg.head_dim),
                &mut scratch_f32,
            )?;
            fold_zero_centered_rmsnorm(&mut scratch_f32, cfg.zero_centered_rmsnorm);
            hot_writer.write_f32_tensor(
                l,
                HotTensorRole::GqaKNorm,
                0,
                1,
                u32::from(cfg.head_dim),
                &scratch_f32,
            )?;

            let o_name = format!("{prefix}.layers.{l}.self_attn.o_proj.weight");
            read_verified_2d_f32(&streamer, &o_name, h, gqa_attn_dim, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::GqaOProj,
                0,
                cfg.hidden_dim,
                gqa_attn_dim as u32,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::GqaOProj,
                    cfg.hidden_dim,
                    gqa_attn_dim as u32,
                ),
            )?;
        }

        // MoE router gate (RAW F32)
        let router_name = format!("{prefix}.layers.{l}.mlp.gate.weight");
        read_verified_2d_f32(&streamer, &router_name, experts_usize, h, &mut scratch_f32)?;
        hot_writer.write_f32_tensor(
            l,
            HotTensorRole::MoeRouterGate,
            0,
            u32::from(cfg.experts_per_layer),
            cfg.hidden_dim,
            &scratch_f32,
        )?;

        // Optional shared expert + optional scalar sigmoid gate
        if layer_has_shared[l_usize] {
            let sg = format!("{prefix}.layers.{l}.mlp.shared_expert.gate_proj.weight");
            read_verified_2d_f32(&streamer, &sg, i_dim, h, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::SharedExpertGate,
                0,
                cfg.intermediate_dim,
                cfg.hidden_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::SharedExpertGate,
                    cfg.intermediate_dim,
                    cfg.hidden_dim,
                ),
            )?;

            let su = format!("{prefix}.layers.{l}.mlp.shared_expert.up_proj.weight");
            read_verified_2d_f32(&streamer, &su, i_dim, h, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::SharedExpertUp,
                0,
                cfg.intermediate_dim,
                cfg.hidden_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::SharedExpertUp,
                    cfg.intermediate_dim,
                    cfg.hidden_dim,
                ),
            )?;

            let sd = format!("{prefix}.layers.{l}.mlp.shared_expert.down_proj.weight");
            read_verified_2d_f32(&streamer, &sd, h, i_dim, &mut scratch_f32)?;
            hot_writer.write_linear_tensor(
                l,
                HotTensorRole::SharedExpertDown,
                0,
                cfg.hidden_dim,
                cfg.intermediate_dim,
                &scratch_f32,
                trunk_quant_for(
                    l,
                    HotTensorRole::SharedExpertDown,
                    cfg.hidden_dim,
                    cfg.intermediate_dim,
                ),
            )?;

            if layer_has_shared_scalar_gate[l_usize] {
                let sgate_name = format!("{prefix}.layers.{l}.mlp.shared_expert_gate.weight");
                read_verified_1d_f32(&streamer, &sgate_name, h, &mut scratch_f32)?;
                hot_writer.write_f32_tensor(
                    l,
                    HotTensorRole::SharedExpertScalarGate,
                    0,
                    1,
                    cfg.hidden_dim,
                    &scratch_f32,
                )?;
            }
        }

        let expert_src = &layer_expert_sources[l_usize];
        expert_src.verify_expert_ids(&streamer, &hot_ids, i_dim, h)?;

        // Hot experts (e < hot_count) -> I8RowScale into DHHOT002 (1 expert at a time)
        for &eid in &hot_ids {
            expert_src.read_expert_f32(
                &streamer,
                eid,
                i_dim,
                h,
                &mut exp_gate_buf,
                &mut exp_up_buf,
                &mut exp_down_buf,
            )?;
            hot_writer.write_i8_row_scale_tensor(
                l,
                HotTensorRole::HotExpertGate,
                eid,
                cfg.intermediate_dim,
                cfg.hidden_dim,
                &exp_gate_buf,
            )?;
            hot_writer.write_i8_row_scale_tensor(
                l,
                HotTensorRole::HotExpertUp,
                eid,
                cfg.intermediate_dim,
                cfg.hidden_dim,
                &exp_up_buf,
            )?;
            hot_writer.write_i8_row_scale_tensor(
                l,
                HotTensorRole::HotExpertDown,
                eid,
                cfg.hidden_dim,
                cfg.intermediate_dim,
                &exp_down_buf,
            )?;
        }

        // Cold experts (e >= hot_count) -> streamed in bounded batches (`<= 256 MiB` peak RAM)
        // as `Q4FF` (`IQ4_XS` 4.25 bpw / `Q4_K` 4.50 bpw) or legacy `VQ165` into `DHSLAB02`.
        slab_writer.write_layer_streaming_from_source(
            &streamer,
            expert_src,
            l,
            cfg.is_deltanet_layer(l),
            &cold_ids,
            cfg.intermediate_dim,
            cfg.hidden_dim,
            quant_opts.weight_quant,
        )?;
        if cfg.num_layers >= 8 && ((l + 1) % 4 == 0 || l + 1 == cfg.num_layers) {
            eprintln!(
                "[saebyeok-convert] layer {}/{} written (slab_quant=0x{:02x})",
                l + 1,
                cfg.num_layers,
                slab_quant_format,
            );
        }
    }

    // Release reusable layer scratch before streaming Host-Tail TokenEmbed.
    drop(scratch_f32);
    drop(scratch_q);
    drop(scratch_q_gate);
    drop(exp_gate_buf);
    drop(exp_up_buf);
    drop(exp_down_buf);

    // 3. Write Host-Tail `TokenEmbed` (`BF16`, `[V, H]`) LAST so `compute_hot_gpu_upload_end`
    //    excludes the ~970 MiB embedding table from GPU VRAM upload!
    let host_tail_embed_bytes = hot_writer.write_bf16_tensor_streaming(
        &streamer,
        &embed_name,
        HOT_LAYER_GLOBAL,
        HotTensorRole::TokenEmbed,
        0,
        cfg.vocab_size,
        cfg.hidden_dim,
    )?;

    // 4. Finalize and streamingly verify model.saebyeok-hot (DHHOT002) without fs::read()
    let (hot_file_bytes, hot_gpu_upload_bytes, hot_abi_version) = hot_writer.finish(&cfg)?;
    let verified_hot_hdr = verify_hot_weights_file_streaming(&hot_path, hot_file_bytes)?;
    if verified_hot_hdr.tensor_count as usize != expected_hot_tensors {
        return Err("DHHOT002 descriptor count mismatch after streaming verification".to_owned());
    }

    // 5. Finalize header + layer descriptor table and verify model.saebyeok-slab (DHSLAB02)
    let activation_elem_bytes = if (u64::from(cfg.hidden_dim)
        * u64::from(DEFAULT_ACTIVATION_ELEM_BYTES))
        % 64
        == 0
    {
        DEFAULT_ACTIVATION_ELEM_BYTES
    } else {
        4
    };
    let topology = ModelTopologySpec::new(
        cfg.hidden_dim,
        cfg.intermediate_dim,
        activation_elem_bytes,
        cfg.active_top_k,
    );
    let slab_file_bytes = slab_writer.finish_and_verify(topology)?;

    // 6. Copy validated tokenizer.json into out_dir
    let tokenizer_dst_path = out_dir.join("tokenizer.json");
    fs::write(&tokenizer_dst_path, tokenizer_str.as_bytes())
        .map_err(|e| format!("failed to write '{}': {e}", tokenizer_dst_path.display()))?;

    // 7. Auto-emit companion `model.saebyeok-vis` (`DHVIS001`) if `vision_config` + `model.visual.*` exist
    //    (single shard-header parse via `convert_safetensors_vision_with_streamer`).
    if config_root.get("vision_config").is_some() {
        let mut vis_streamer = SafetensorsDirectoryStreamer::open_vision_only(safetensors_dir)?;
        vis_streamer.set_fp8_weight_block_size(fp8_block_size);
        if vis_streamer.tensor_count() > 0 {
            let vcfg = crate::vision_stream::VisionModelConfig::from_config_json(&config_str)?;
            let _ = crate::vision_stream::convert_safetensors_vision_with_streamer(
                &vis_streamer,
                &vcfg,
                out_dir,
            )?;
        }
    }

    Ok(ConversionReport {
        num_layers: cfg.num_layers,
        deltanet_stride: cfg.deltanet_stride,
        experts_per_layer: cfg.experts_per_layer,
        hot_experts_per_layer: hot_count as u16,
        cold_experts_per_layer: cold_count as u16,
        hot_abi_version,
        slab_quant_format,
        hot_file_bytes,
        hot_gpu_upload_bytes,
        host_tail_embed_bytes,
        slab_file_bytes,
        vocab_size: cfg.vocab_size,
        hidden_dim: cfg.hidden_dim,
        intermediate_dim: cfg.intermediate_dim,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
        rotary_dim: cfg.rotary_dim,
        delta_num_k_heads: cfg.delta_num_k_heads,
        delta_num_v_heads: cfg.delta_num_v_heads,
        delta_head_dim: cfg.delta_head_dim,
        conv_kernel_dim: cfg.conv_kernel_dim,
    })
}

fn build_deterministic_4l_tokenizer_json() -> String {
    let b2u = build_byte_to_unicode();
    let mut vocab: Vec<(String, u32)> = Vec::with_capacity(512);
    let mut tok_to_id: HashMap<String, u32> = HashMap::with_capacity(512);
    for (b, &ch) in b2u.iter().enumerate() {
        let s = ch.to_string();
        vocab.push((s.clone(), b as u32));
        tok_to_id.insert(s, b as u32);
    }

    let mut merges: Vec<(String, String)> = Vec::new();
    let mut next_id: u32 = 256;
    // Reserve IDs 504..512 for the 8 special tokens (< 512 vocab ceiling).
    const MAX_MERGED_ID: u32 = 504;

    let mut register_word_merges = |word: &str| {
        let mut syms: Vec<String> = word
            .as_bytes()
            .iter()
            .map(|&b| b2u[usize::from(b)].to_string())
            .collect();
        if syms.len() < 2 {
            return;
        }
        let mut cur = syms.remove(0);
        for next in syms {
            let combined = format!("{cur}{next}");
            if !tok_to_id.contains_key(&combined) {
                if next_id >= MAX_MERGED_ID {
                    return;
                }
                merges.push((cur.clone(), next.clone()));
                tok_to_id.insert(combined.clone(), next_id);
                vocab.push((combined.clone(), next_id));
                next_id += 1;
            }
            cur = combined;
        }
    };

    let words = [
        "hello",
        " world",
        "system",
        "user",
        "assistant",
        "status",
        "probe",
        "SAEBYEOK",
        "BrainOS",
        "안녕",
        "하세요",
        "대한",
        " 대한",
        "상태",
        " 상태",
        "확인",
        " 확인",
        "합니다",
        "시스템",
        " 시스템",
        "메모리",
        "출력",
    ];
    for w in words {
        register_word_merges(w);
    }

    let vocab_json: Vec<String> = vocab
        .iter()
        .map(|(tok, id)| format!("{}: {id}", json_escape_str(tok)))
        .collect();
    let merges_json: Vec<String> = merges
        .iter()
        .map(|(a, b)| format!("[{}, {}]", json_escape_str(a), json_escape_str(b)))
        .collect();

    format!(
        r#"{{
  "version": "1.0",
  "model": {{
    "type": "BPE",
    "vocab": {{{vocab_body}}},
    "merges": [{merges_body}]
  }},
  "added_tokens": [
    {{"id": 504, "content": "<think>", "special": true}},
    {{"id": 505, "content": "</think>", "special": true}},
    {{"id": 506, "content": "<tool_call>", "special": true}},
    {{"id": 507, "content": "<|endoftext|>", "special": true}},
    {{"id": 508, "content": "<|im_start|>", "special": true}},
    {{"id": 509, "content": "<|im_end|>", "special": true}},
    {{"id": 510, "content": "<|tool_call|>", "special": true}},
    {{"id": 511, "content": "</tool_call>", "special": true}}
  ]
}}"#,
        vocab_body = vocab_json.join(", "),
        merges_body = merges_json.join(", ")
    )
}

/// Emit a deterministic decoupled Qwen3.6 `4L` (`3 DeltaNet + 1 GQA`, `8` experts/layer,
/// `H=256`, `I=256`, `num_heads=4`, `num_kv_heads=2`, `head_dim=128` (`attn_dim=512 != H`),
/// `rotary_dim=32` (`partial_rotary_factor=0.25`), `delta_k=4`, `delta_v=8`, `delta_head_dim=64`,
/// `conv_kernel_dim=4`, `vocab=512`, nested `text_config`, `model.language_model.*` prefix,
/// zero-centered `(1+w)` RMSNorms, fused interleaved `q_proj`, 3D fused `gate_up_proj`/`down_proj`,
/// and ignored `model.visual.*` + `mtp.*` auxiliary tensors) `.safetensors` (`BF16`) + `config.json`
/// + Byte-Level BPE `tokenizer.json` fixture into `fixture_dir`, returning the exact
/// `BF16`-roundtripped [`ReferenceModelWeights4L`] ground truth.
pub fn emit_deterministic_4l_fixture(
    fixture_dir: &Path,
) -> Result<ReferenceModelWeights4L, String> {
    let cfg = ReferenceModelConfig {
        vocab_size: 512,
        num_layers: 4,
        deltanet_stride: 4,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 128,
        rotary_dim: 32,
        delta_num_k_heads: 4,
        delta_num_v_heads: 8,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 8,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };

    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0xDAE4_A004);
    let h = cfg.hidden_dim;
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();
    let delta_v_dim = cfg.delta_value_dim();
    let delta_conv_dim = cfg.delta_conv_dim();
    let delta_v_heads = cfg.delta_num_v_heads;
    let k_conv = cfg.conv_kernel_dim;
    let prefix = "model.language_model";

    struct FixtureWriter {
        raw_data: Vec<u8>,
        header_entries: Vec<String>,
    }

    impl FixtureWriter {
        fn push_bf16(&mut self, name: String, shape: &[usize], weights: &mut [f32]) {
            let begin = self.raw_data.len() as u64;
            for w in weights.iter_mut() {
                let bf = f32_to_bf16_le(*w);
                self.raw_data.extend_from_slice(&bf);
                *w = bf16_le_to_f32(bf);
            }
            let end = self.raw_data.len() as u64;
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.header_entries.push(format!(
                "{}:{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{begin},{end}]}}",
                json_escape_str(&name)
            ));
        }

        fn push_zero_centered_rmsnorm_bf16(
            &mut self,
            name: String,
            shape: &[usize],
            eff_weights: &mut [f32],
        ) {
            let begin = self.raw_data.len() as u64;
            for w in eff_weights.iter_mut() {
                let stored = *w - 1.0;
                let bf = f32_to_bf16_le(stored);
                self.raw_data.extend_from_slice(&bf);
                *w = 1.0 + bf16_le_to_f32(bf);
            }
            let end = self.raw_data.len() as u64;
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.header_entries.push(format!(
                "{}:{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{begin},{end}]}}",
                json_escape_str(&name)
            ));
        }
    }

    let mut fw = FixtureWriter {
        raw_data: Vec::with_capacity(28 * 1024 * 1024),
        header_entries: Vec::with_capacity(128),
    };
    fw.header_entries.push(
        "\"__metadata__\":{\"format\":\"saebyeok-qwen36-fixture-4l\",\"seed\":\"0xdae4a004\"}"
            .to_owned(),
    );

    // Emit dummy visual & MTP tensors to verify they are cleanly ignored during text conversion.
    let mut dummy_visual = vec![0.25f32; 16];
    fw.push_bf16(
        "model.visual.patch_embed.proj.weight".to_owned(),
        &[4, 4],
        &mut dummy_visual,
    );
    let mut dummy_mtp = vec![-0.5f32; 8];
    fw.push_bf16("mtp.fc.weight".to_owned(), &[2, 4], &mut dummy_mtp);

    fw.push_bf16(
        format!("{prefix}.embed_tokens.weight"),
        &[cfg.vocab_size, h],
        &mut model.token_embed,
    );
    fw.push_zero_centered_rmsnorm_bf16(format!("{prefix}.norm.weight"), &[h], &mut model.final_norm);
    fw.push_bf16(
        "lm_head.weight".to_owned(),
        &[cfg.vocab_size, h],
        &mut model.lm_head,
    );

    for (l, layer) in model.layers.iter_mut().enumerate() {
        fw.push_zero_centered_rmsnorm_bf16(
            format!("{prefix}.layers.{l}.input_layernorm.weight"),
            &[h],
            &mut layer.attn_norm,
        );
        fw.push_zero_centered_rmsnorm_bf16(
            format!("{prefix}.layers.{l}.post_attention_layernorm.weight"),
            &[h],
            &mut layer.post_attn_norm,
        );

        match &mut layer.attn {
            ReferenceAttentionWeights::GatedDeltaNet {
                in_proj_qkv,
                conv1d_weight,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                gated_norm,
                out_proj,
            } => {
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.in_proj_qkv.weight"),
                    &[delta_conv_dim, h],
                    in_proj_qkv,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.conv1d.weight"),
                    &[delta_conv_dim, 1, k_conv],
                    conv1d_weight,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.in_proj_z.weight"),
                    &[delta_v_dim, h],
                    in_proj_z,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.in_proj_b.weight"),
                    &[delta_v_heads, h],
                    in_proj_b,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.in_proj_a.weight"),
                    &[delta_v_heads, h],
                    in_proj_a,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.A_log"),
                    &[delta_v_heads],
                    a_log,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.dt_bias"),
                    &[delta_v_heads],
                    dt_bias,
                );
                // RAW RMSNormGated weight (NOT zero-centered!)
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.norm.weight"),
                    &[cfg.delta_head_dim],
                    gated_norm,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.linear_attn.out_proj.weight"),
                    &[h, delta_v_dim],
                    out_proj,
                );
            }
            ReferenceAttentionWeights::Gqa {
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
            } => {
                // Interleave `[Q_h, Gate_h]` per head into Qwen3.6 fused `q_proj [2*attn_dim, H]`
                let head_block_elems = cfg.head_dim * h;
                let mut fused_q = vec![0.0f32; 2 * gqa_attn_dim * h];
                for head_idx in 0..cfg.num_heads {
                    let src_off = head_idx * head_block_elems;
                    let dst_q_off = (2 * head_idx) * head_block_elems;
                    let dst_g_off = (2 * head_idx + 1) * head_block_elems;
                    fused_q[dst_q_off..dst_q_off + head_block_elems]
                        .copy_from_slice(&q_proj[src_off..src_off + head_block_elems]);
                    fused_q[dst_g_off..dst_g_off + head_block_elems]
                        .copy_from_slice(&q_gate_proj[src_off..src_off + head_block_elems]);
                }
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.self_attn.q_proj.weight"),
                    &[2 * gqa_attn_dim, h],
                    &mut fused_q,
                );
                // Write BF16-roundtripped values back into reference `q_proj` & `q_gate_proj`
                for head_idx in 0..cfg.num_heads {
                    let dst_off = head_idx * head_block_elems;
                    let src_q_off = (2 * head_idx) * head_block_elems;
                    let src_g_off = (2 * head_idx + 1) * head_block_elems;
                    q_proj[dst_off..dst_off + head_block_elems]
                        .copy_from_slice(&fused_q[src_q_off..src_q_off + head_block_elems]);
                    q_gate_proj[dst_off..dst_off + head_block_elems]
                        .copy_from_slice(&fused_q[src_g_off..src_g_off + head_block_elems]);
                }

                fw.push_bf16(
                    format!("{prefix}.layers.{l}.self_attn.k_proj.weight"),
                    &[gqa_kv_dim, h],
                    k_proj,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.self_attn.v_proj.weight"),
                    &[gqa_kv_dim, h],
                    v_proj,
                );
                fw.push_zero_centered_rmsnorm_bf16(
                    format!("{prefix}.layers.{l}.self_attn.q_norm.weight"),
                    &[cfg.head_dim],
                    q_norm,
                );
                fw.push_zero_centered_rmsnorm_bf16(
                    format!("{prefix}.layers.{l}.self_attn.k_norm.weight"),
                    &[cfg.head_dim],
                    k_norm,
                );
                fw.push_bf16(
                    format!("{prefix}.layers.{l}.self_attn.o_proj.weight"),
                    &[h, gqa_attn_dim],
                    o_proj,
                );
            }
        }

        fw.push_bf16(
            format!("{prefix}.layers.{l}.mlp.gate.weight"),
            &[cfg.experts_per_layer, h],
            &mut layer.moe_router_gate,
        );

        if let Some(shared) = &mut layer.shared_expert {
            fw.push_bf16(
                format!("{prefix}.layers.{l}.mlp.shared_expert.gate_proj.weight"),
                &[i_dim, h],
                &mut shared.gate_proj,
            );
            fw.push_bf16(
                format!("{prefix}.layers.{l}.mlp.shared_expert.up_proj.weight"),
                &[i_dim, h],
                &mut shared.up_proj,
            );
            fw.push_bf16(
                format!("{prefix}.layers.{l}.mlp.shared_expert.down_proj.weight"),
                &[h, i_dim],
                &mut shared.down_proj,
            );
        }
        if let Some(sgate) = &mut layer.shared_expert_scalar_gate {
            fw.push_bf16(
                format!("{prefix}.layers.{l}.mlp.shared_expert_gate.weight"),
                &[1, h],
                sgate,
            );
        }

        // Pack all experts into Qwen3.6 3D fused `gate_up_proj [E, 2*I, H]` & `down_proj [E, H, I]`!
        let mat_elems = i_dim * h;
        let mut fused_gate_up = vec![0.0f32; cfg.experts_per_layer * 2 * mat_elems];
        let mut fused_down = vec![0.0f32; cfg.experts_per_layer * mat_elems];
        for (e, exp) in layer.experts.iter().enumerate() {
            let gu_base = e * 2 * mat_elems;
            fused_gate_up[gu_base..gu_base + mat_elems].copy_from_slice(&exp.gate_proj);
            fused_gate_up[gu_base + mat_elems..gu_base + 2 * mat_elems]
                .copy_from_slice(&exp.up_proj);
            let d_base = e * mat_elems;
            fused_down[d_base..d_base + mat_elems].copy_from_slice(&exp.down_proj);
        }
        fw.push_bf16(
            format!("{prefix}.layers.{l}.mlp.experts.gate_up_proj"),
            &[cfg.experts_per_layer, 2 * i_dim, h],
            &mut fused_gate_up,
        );
        fw.push_bf16(
            format!("{prefix}.layers.{l}.mlp.experts.down_proj"),
            &[cfg.experts_per_layer, h, i_dim],
            &mut fused_down,
        );
        for (e, exp) in layer.experts.iter_mut().enumerate() {
            let gu_base = e * 2 * mat_elems;
            exp.gate_proj
                .copy_from_slice(&fused_gate_up[gu_base..gu_base + mat_elems]);
            exp.up_proj
                .copy_from_slice(&fused_gate_up[gu_base + mat_elems..gu_base + 2 * mat_elems]);
            let d_base = e * mat_elems;
            exp.down_proj
                .copy_from_slice(&fused_down[d_base..d_base + mat_elems]);
        }
    }

    fs::create_dir_all(fixture_dir)
        .map_err(|e| format!("failed to create fixture dir '{}': {e}", fixture_dir.display()))?;

    let header_json = format!("{{{}}}", fw.header_entries.join(","));
    let header_bytes = header_json.as_bytes();
    let st_path = fixture_dir.join("model.safetensors");
    {
        let file = File::create(&st_path)
            .map_err(|e| format!("failed to create '{}': {e}", st_path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| format!("failed to write safetensors header length: {e}"))?;
        w.write_all(header_bytes)
            .map_err(|e| format!("failed to write safetensors header JSON: {e}"))?;
        w.write_all(&fw.raw_data)
            .map_err(|e| format!("failed to write safetensors tensor data: {e}"))?;
        w.flush()
            .map_err(|e| format!("failed to flush safetensors file: {e}"))?;
    }

    let config_json = format!(
        r#"{{
  "architectures": ["Qwen3_5MoeForConditionalGeneration"],
  "model_type": "qwen3_5_moe",
  "tie_word_embeddings": false,
  "text_config": {{
    "model_type": "qwen3_5_moe_text",
    "vocab_size": {},
    "num_hidden_layers": {},
    "hidden_size": {},
    "moe_intermediate_size": {},
    "shared_expert_intermediate_size": {},
    "num_attention_heads": {},
    "num_key_value_heads": {},
    "head_dim": {},
    "linear_num_key_heads": {},
    "linear_num_value_heads": {},
    "linear_key_head_dim": {},
    "linear_value_head_dim": {},
    "linear_conv_kernel_dim": {},
    "num_experts": {},
    "num_experts_per_tok": {},
    "full_attention_interval": {},
    "rms_norm_eps": 1e-6,
    "rope_parameters": {{
      "rope_theta": 10000000.0,
      "partial_rotary_factor": 0.25
    }}
  }}
}}"#,
        cfg.vocab_size,
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        cfg.intermediate_dim,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.delta_num_k_heads,
        cfg.delta_num_v_heads,
        cfg.delta_head_dim,
        cfg.delta_head_dim,
        cfg.conv_kernel_dim,
        cfg.experts_per_layer,
        cfg.active_top_k,
        cfg.deltanet_stride
    );
    fs::write(fixture_dir.join("config.json"), config_json.as_bytes())
        .map_err(|e| format!("failed to write fixture config.json: {e}"))?;

    let tokenizer_json = build_deterministic_4l_tokenizer_json();
    let _ = TokenizerCodec::from_tokenizer_json(&tokenizer_json)
        .map_err(|e| format!("generated fixture tokenizer.json failed self-check: {e}"))?;
    fs::write(
        fixture_dir.join("tokenizer.json"),
        tokenizer_json.as_bytes(),
    )
    .map_err(|e| format!("failed to write fixture tokenizer.json: {e}"))?;

    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd_avx2::Vq165LutDispatcher;
    use core::sync::atomic::{AtomicU64, Ordering};
    use saebyeok_contract::{validate_hot_weights_image, HotTensorRole, SUPERSLAB_ALIGN_BYTES};
    use saebyeok_core::{
        cosine_similarity_f32, matvec_f32, swiglu_f32, CHATML_ENDOFTEXT, CHATML_IM_END,
        CHATML_IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN,
        TOOL_CALL_OPEN_XML,
    };

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.tmp")
                .join(format!("test-checkpoint-stream-{label}-{pid}-{seq}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn test_emit_4l_fixture_streamer_and_tokenizer() {
        let dir = TempTestDir::new("fixture-stream");
        let model = emit_deterministic_4l_fixture(&dir.path).expect("emit 4L fixture");

        let streamer = SafetensorsDirectoryStreamer::open(&dir.path).expect("open streamer");
        assert_eq!(streamer.shard_count(), 1);
        // Visual and MTP tensors must be filtered out
        assert!(streamer
            .tensor_meta("model.visual.patch_embed.proj.weight")
            .is_none());
        assert!(streamer.tensor_meta("mtp.fc.weight").is_none());

        // Verify exact BF16-roundtripped tensor equality across global, GQA, and 3D fused experts
        let mut embed_got = vec![0.0f32; model.token_embed.len()];
        streamer
            .read_tensor_f32("model.language_model.embed_tokens.weight", &mut embed_got)
            .expect("read embed");
        assert_eq!(embed_got, model.token_embed);

        let gqa_kv_dim = model.config.gqa_kv_dim();
        let mut gqa_k_got = vec![0.0f32; gqa_kv_dim * model.config.hidden_dim];
        streamer
            .read_tensor_f32(
                "model.language_model.layers.3.self_attn.k_proj.weight",
                &mut gqa_k_got,
            )
            .expect("read gqa k_proj");
        match &model.layers[3].attn {
            ReferenceAttentionWeights::Gqa { k_proj, .. } => assert_eq!(&gqa_k_got, k_proj),
            _ => panic!("layer 3 must be GQA"),
        }

        // Verify 3D fused expert subrange seek reads exact expert 7 down_proj
        let mat_elems = model.config.hidden_dim * model.config.intermediate_dim;
        let mut exp_down = vec![0.0f32; mat_elems];
        streamer
            .read_tensor_subrange_f32(
                "model.language_model.layers.2.mlp.experts.down_proj",
                (7 * mat_elems) as u64,
                &mut exp_down,
            )
            .expect("read 3D expert 7 down_proj");
        assert_eq!(exp_down, model.layers[2].experts[7].down_proj);

        // Verify tokenizer.json covers all 8 special tokens < 512 and compacts Korean UTF-8 prompts
        let tok_json =
            fs::read_to_string(dir.path.join("tokenizer.json")).expect("read tokenizer.json");
        let codec = TokenizerCodec::from_tokenizer_json(&tok_json).expect("parse tokenizer.json");
        for special in [
            THINK_OPEN,
            THINK_CLOSE,
            TOOL_CALL_OPEN_XML,
            CHATML_ENDOFTEXT,
            CHATML_IM_START,
            CHATML_IM_END,
            TOOL_CALL_OPEN,
            TOOL_CALL_CLOSE,
        ] {
            let id = codec
                .token_to_id(special)
                .unwrap_or_else(|| panic!("missing special token {special}"));
            assert!(id < 512, "special token {special} id {id} >= 512");
            assert!(codec.is_special_id(id));
        }

        let korean = "안녕하세요 대한 시스템 상태 확인합니다 hello world";
        let ids = codec.encode(korean);
        assert!(
            ids.len() < korean.len(),
            "expected Korean+ASCII BPE merges to compact {} bytes, got {} tokens",
            korean.len(),
            ids.len()
        );
        assert!(ids.iter().all(|&id| id < 512));
        assert_eq!(codec.decode(&ids).expect("decode korean"), korean);
    }

    #[test]
    fn test_convert_4l_fixture_dhhot002_host_tail_bf16_and_cold_vq_cosine_parity() {
        let root = TempTestDir::new("convert-4l");
        let fixture_dir = root.path.join("fixture");
        let out_dir = root.path.join("saebyeok-out");

        let ref_model = emit_deterministic_4l_fixture(&fixture_dir).expect("emit fixture");
        let report =
            convert_safetensors_to_saebyeok(&fixture_dir, &out_dir, 0.5).expect("convert 4L");

        assert_eq!(report.num_layers, 4);
        assert_eq!(report.experts_per_layer, 8);
        assert_eq!(report.hot_experts_per_layer, 4);
        assert_eq!(report.cold_experts_per_layer, 4);
        assert_eq!(report.vocab_size, 512);
        assert_eq!(report.hidden_dim, 256);
        assert_eq!(report.intermediate_dim, 256);
        assert_eq!(report.head_dim, 128);
        assert_eq!(report.rotary_dim, 32);
        assert_eq!(report.delta_num_k_heads, 4);
        assert_eq!(report.delta_num_v_heads, 8);
        assert_eq!(report.delta_head_dim, 64);
        assert_eq!(report.conv_kernel_dim, 4);
        assert!(report.hot_file_bytes > report.hot_gpu_upload_bytes);
        assert_eq!(report.host_tail_embed_bytes, (512 * 256 * 2) as u64);
        assert_eq!(report.slab_file_bytes % SUPERSLAB_ALIGN_BYTES, 0);

        // Validate DHHOT002 hot file structure, Host-Tail BF16 TokenEmbed exclusion, & hot-only experts (0..4)
        let hot_bytes = fs::read(out_dir.join(crate::universal_import::DEFAULT_HOT_FILENAME))
            .expect("read hot");
        let (hot_hdr, hot_descs) =
            validate_hot_weights_image(&hot_bytes).expect("validate DHHOT002");
        assert_eq!(hot_hdr.num_layers, 4);
        assert_eq!(hot_hdr.head_dim, 128);
        assert_eq!(hot_hdr.rotary_dim, 32);
        assert_eq!(hot_hdr.delta_num_k_heads, 4);
        assert_eq!(hot_hdr.delta_num_v_heads, 8);
        assert_eq!(hot_hdr.delta_head_dim, 64);
        assert_eq!(hot_hdr.conv_kernel_dim, 4);
        assert!((hot_hdr.rope_theta_f32() - 10_000_000.0).abs() < 1.0);

        let token_embed_desc = hot_descs
            .iter()
            .find(|d| d.role_enum() == Some(HotTensorRole::TokenEmbed))
            .expect("TokenEmbed descriptor");
        assert_eq!(token_embed_desc.dtype_enum(), Some(HotTensorDtype::BF16));
        assert!(
            report.hot_gpu_upload_bytes <= token_embed_desc.data_offset,
            "Host-Tail BF16 TokenEmbed must sit after gpu_upload_end"
        );

        for d in &hot_descs {
            if matches!(
                d.role_enum(),
                Some(
                    HotTensorRole::HotExpertGate
                        | HotTensorRole::HotExpertUp
                        | HotTensorRole::HotExpertDown
                )
            ) {
                assert!(
                    d.expert_id < 4,
                    "cold expert {} should not be in DHHOT002",
                    d.expert_id
                );
            }
        }

        // Validate DHSLAB02 2 MiB HugePage-aligned SuperSlab & cold expert VQ-1.65b cosine >= 0.990
        let slab_bytes = fs::read(out_dir.join(crate::universal_import::DEFAULT_SLAB_FILENAME))
            .expect("read slab");
        let loaded = LoadedSuperSlabGeneration::from_bytes(&slab_bytes).expect("load DHSLAB02");
        assert!(loaded.is_hugepage_aligned());
        assert_eq!(loaded.layers().len(), 4);

        let dispatcher = Vq165LutDispatcher::new();
        let h = ref_model.config.hidden_dim;
        let i_dim = ref_model.config.intermediate_dim;

        let x_f32: Vec<f32> = (0..h)
            .map(|k| ((k as f32) * 0.173).sin() * 0.8 + ((k as f32) * 0.071).cos() * 0.4)
            .collect();
        let mut x_i8 = vec![0i8; h];
        let x_scale = quantize_row_symmetric_i8(&x_f32, &mut x_i8);

        let mut ref_gate = vec![0.0f32; i_dim];
        let mut ref_up = vec![0.0f32; i_dim];
        let mut ref_mid = vec![0.0f32; i_dim];
        let mut ref_out = vec![0.0f32; h];

        let mut scratch_gate = vec![0.0f32; i_dim];
        let mut scratch_up = vec![0.0f32; i_dim];
        let mut scratch_act_i8 = vec![0i8; i_dim];
        let mut cold_out = vec![0.0f32; h];

        let mut min_cos = 1.0f32;
        for l in 0..4usize {
            for hot_e in 0..4u32 {
                assert!(
                    loaded.layer_expert_slice(l, hot_e).is_none(),
                    "hot expert {hot_e} in layer {l} must be placeholder in DHSLAB02"
                );
            }
            for cold_e in 4..8u32 {
                let (_sub, cold_slice) = loaded
                    .layer_expert_slice(l, cold_e)
                    .expect("cold expert slice must exist");
                assert_eq!(
                    (cold_slice.as_ptr() as usize) % HOT_PAYLOAD_ALIGN,
                    0,
                    "cold expert slice must be 64B-aligned"
                );

                let _backend = eval_cold_expert_vq_ffn_slice(
                    cold_slice,
                    &dispatcher,
                    &x_i8,
                    x_scale,
                    &mut scratch_gate,
                    &mut scratch_up,
                    &mut scratch_act_i8,
                    &mut cold_out,
                )
                .expect("eval cold VQFF");

                let exp_ref = &ref_model.layers[l].experts[cold_e as usize];
                matvec_f32(&exp_ref.gate_proj, &x_f32, i_dim, h, &mut ref_gate);
                matvec_f32(&exp_ref.up_proj, &x_f32, i_dim, h, &mut ref_up);
                swiglu_f32(&ref_gate, &ref_up, &mut ref_mid);
                matvec_f32(&exp_ref.down_proj, &ref_mid, h, i_dim, &mut ref_out);

                let cos = cosine_similarity_f32(&cold_out, &ref_out);
                min_cos = min_cos.min(cos);
                assert!(
                    cos >= 0.990,
                    "layer {l} cold expert {cold_e} VQ-1.65b cosine {cos:.5} < 0.990"
                );
            }
        }
        assert!(min_cos >= 0.990);

        let out_tok = fs::read_to_string(out_dir.join("tokenizer.json")).expect("read out tok");
        let _ = TokenizerCodec::from_tokenizer_json(&out_tok).expect("valid out tokenizer");
    }

    #[test]
    fn test_adversarial_corrupt_safetensors_and_multi_shard_streaming() {
        let write_shard = |path: &Path, header: &str, payload: &[u8]| {
            let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
            bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(payload);
            fs::write(path, bytes).expect("write synthetic shard");
        };

        // 1. Out-of-bounds data_offsets must fail closed
        {
            let dir = TempTestDir::new("corrupt-oob");
            let hdr = r#"{"bad.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
            write_shard(&dir.path.join("model.safetensors"), hdr, &[0u8; 8]);
            assert!(SafetensorsDirectoryStreamer::open(&dir.path).is_err());
        }

        // 2. Overlapping data_offsets must fail closed
        {
            let dir = TempTestDir::new("corrupt-overlap");
            let hdr = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
            write_shard(&dir.path.join("model.safetensors"), hdr, &[0u8; 16]);
            assert!(SafetensorsDirectoryStreamer::open(&dir.path).is_err());
        }

        // 3. Duplicate tensor name across shards must fail closed
        {
            let dir = TempTestDir::new("dup-shard");
            let hdr = r#"{"dup.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
            write_shard(&dir.path.join("model-00001.safetensors"), hdr, &[0u8; 8]);
            write_shard(&dir.path.join("model-00002.safetensors"), hdr, &[0u8; 8]);
            assert!(SafetensorsDirectoryStreamer::open(&dir.path).is_err());
        }

        // 4. Valid 2-shard streaming via model.safetensors.index.json across F32 + BF16 + F16
        {
            let dir = TempTestDir::new("multi-shard-index-ok");
            let hdr1 = r#"{"t.f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
            let mut p1 = Vec::new();
            p1.extend_from_slice(&1.25f32.to_le_bytes());
            p1.extend_from_slice(&(-3.5f32).to_le_bytes());
            write_shard(&dir.path.join("model-00001.safetensors"), hdr1, &p1);

            let hdr2 = r#"{"t.bf16":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"t.f16":{"dtype":"F16","shape":[2],"data_offsets":[4,8]}}"#;
            let mut p2 = Vec::new();
            p2.extend_from_slice(&f32_to_bf16_le(2.5));
            p2.extend_from_slice(&f32_to_bf16_le(-0.5));
            p2.extend_from_slice(&0x3C00u16.to_le_bytes());
            p2.extend_from_slice(&0xC000u16.to_le_bytes());
            write_shard(&dir.path.join("model-00002.safetensors"), hdr2, &p2);

            let idx_json = r#"{"weight_map":{"t.f32":"model-00001.safetensors","t.bf16":"model-00002.safetensors","t.f16":"model-00002.safetensors"}}"#;
            fs::write(dir.path.join("model.safetensors.index.json"), idx_json).expect("write index");

            let streamer = SafetensorsDirectoryStreamer::open(&dir.path).expect("open 2 shards");
            assert_eq!(streamer.shard_count(), 2);
            assert_eq!(streamer.tensor_count(), 3);

            let mut v = [0.0f32; 2];
            streamer.read_tensor_f32("t.f32", &mut v).expect("read f32");
            assert_eq!(v, [1.25, -3.5]);
            streamer
                .read_tensor_f32("t.bf16", &mut v)
                .expect("read bf16");
            assert_eq!(v, [2.5, -0.5]);
            streamer.read_tensor_f32("t.f16", &mut v).expect("read f16");
            assert_eq!(v, [1.0, -2.0]);
        }

        // 5. Untrusted config.json claiming huge hidden_dim/intermediate_dim must fail closed
        //    BEFORE allocating any worker scratch buffers!
        {
            let dir = TempTestDir::new("huge-config-oom-guard");
            let hdr = r#"{"tiny.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
            write_shard(&dir.path.join("model.safetensors"), hdr, &[0u8; 8]);
            let streamer = SafetensorsDirectoryStreamer::open(&dir.path).expect("open tiny shard");
            let src = LayerExpertSource::PerExpert2D {
                layer_prefix: "model.layers.0".to_owned(),
            };
            let err =
                fit_layer_cold_experts_parallel(&streamer, &src, 0, 65_536, 65_536, &[0, 1]);
            assert!(err.is_err(), "huge unverified cold expert config must fail closed");
        }
    }

    #[test]
    fn test_config_json_qwen36_nested_and_cold_eval_guards() {
        let qwen36_json = r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "full_attention_interval": 4,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25
                }
            }
        }"#;
        let cfg = CheckpointModelConfig::from_config_json(qwen36_json).expect("parse Qwen3.6 config");
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_dim, 2048);
        assert_eq!(cfg.intermediate_dim, 512);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rotary_dim, 64);
        assert_eq!(cfg.delta_num_k_heads, 16);
        assert_eq!(cfg.delta_num_v_heads, 32);
        assert_eq!(cfg.delta_head_dim, 128);
        assert_eq!(cfg.conv_kernel_dim, 4);
        assert_eq!(cfg.experts_per_layer, 256);
        assert_eq!(cfg.active_top_k, 8);
        assert!(cfg.zero_centered_rmsnorm);
        assert_eq!(cfg.gqa_attn_dim(), 4096);
        assert_eq!(cfg.delta_conv_dim(), 8192);

        // Corrupt / truncated cold VQFF slice fails closed
        let dispatcher = Vq165LutDispatcher::new();
        let mut scratch_g = [0.0f32; 4];
        let mut scratch_u = [0.0f32; 4];
        let mut scratch_i8 = [0i8; 4];
        let mut out = [99.0f32; 4];
        let err = eval_cold_expert_vq_ffn_slice(
            &[0u8; 32],
            &dispatcher,
            &[0i8; 4],
            1.0,
            &mut scratch_g,
            &mut scratch_u,
            &mut scratch_i8,
            &mut out,
        );
        assert!(err.is_err());
        assert_eq!(out, [0.0f32; 4], "out_f32 must be zeroed at entry");

        // Non-multiple-of-4 DP4A dimensions must be rejected in CheckpointModelConfig
        let bad_dp4a_json = r#"{
            "vocab_size": 512,
            "num_layers": 4,
            "hidden_dim": 6,
            "intermediate_dim": 8,
            "num_heads": 1,
            "num_kv_heads": 1,
            "head_dim": 6,
            "experts_per_layer": 8,
            "active_top_k": 2
        }"#;
        assert!(CheckpointModelConfig::from_config_json(bad_dp4a_json).is_err());
    }

    #[test]
    fn test_shard_reader_cache_pread64_parallel_and_fp8_shared_scalar_cache() {
        use saebyeok_core::fp8_e4m3_to_f32;

        let write_shard = |path: &Path, entries: &[(&str, &str, &[usize], &[u8])]| {
            let mut hdr_parts = Vec::with_capacity(entries.len());
            let mut payload = Vec::new();
            for &(name, dtype, shape, bytes) in entries {
                let start = payload.len();
                payload.extend_from_slice(bytes);
                let end = payload.len();
                let shape_s = shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                hdr_parts.push(format!(
                    "{}:{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}",
                    json_escape_str(name)
                ));
            }
            let hdr = format!("{{{}}}", hdr_parts.join(","));
            let mut file_bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
            file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(hdr.as_bytes());
            file_bytes.extend_from_slice(&payload);
            fs::write(path, file_bytes).expect("write shard");
        };

        let dir = TempTestDir::new("pread64-fp8-cache");
        fs::write(
            dir.path.join("config.json"),
            r#"{"quantization_config":{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]}}"#,
        )
        .expect("write config.json");

        // Shard 1: holds shared PLE scalar scale `BF16 [1] = 0x3BA8` (`0.005126953125`) + 2D [256, 256] F8_E4M3 matrix
        let shared_scale_bf16 = 0x3BA8u16.to_le_bytes();
        let shared_scale_f32 = bf16_le_to_f32(shared_scale_bf16);
        assert_eq!(shared_scale_f32, 0.005_126_953_125);

        let rows_2d = 256usize;
        let cols_2d = 256usize;
        let raw_2d: Vec<u8> = (0..(rows_2d * cols_2d))
            .map(|i| {
                let b = ((i * 19 + 7) & 0xFF) as u8;
                if (b & 0x7F) == 0x7F { 0x38 } else { b }
            })
            .collect();
        let scales_2d = [0.125f32, 0.25f32, 0.5f32, 0.0625f32];
        let mut scales_2d_bytes = Vec::with_capacity(16);
        for s in scales_2d {
            scales_2d_bytes.extend_from_slice(&s.to_le_bytes());
        }

        write_shard(
            &dir.path.join("model-00001.safetensors"),
            &[
                (
                    "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
                    "BF16",
                    &[1],
                    &shared_scale_bf16,
                ),
                ("model.layers.0.proj.weight", "F8_E4M3", &[rows_2d, cols_2d], &raw_2d),
                (
                    "model.layers.0.proj.weight_scale_inv",
                    "F32",
                    &[2, 2],
                    &scales_2d_bytes,
                ),
            ],
        );

        // Shard 2 & Shard 3: PLE shards referencing Shard 1's shared scalar scale + 3D fused experts
        let ple_elems = 16 * 128usize;
        let ple_raw_0: Vec<u8> = (0..ple_elems)
            .map(|i| {
                let b = ((i * 13 + 3) & 0x7E) as u8;
                if b == 0x7F { 0x30 } else { b }
            })
            .collect();
        let ple_raw_1: Vec<u8> = (0..ple_elems)
            .map(|i| {
                let b = (((i * 29 + 11) & 0x7E) | 0x80) as u8;
                if (b & 0x7F) == 0x7F { 0xB0 } else { b }
            })
            .collect();

        let exp_e = 4usize;
        let exp_r = 256usize;
        let exp_c = 128usize;
        let raw_3d: Vec<u8> = (0..(exp_e * exp_r * exp_c))
            .map(|i| {
                let b = ((i * 31 + 5) & 0xFF) as u8;
                if (b & 0x7F) == 0x7F { 0x40 } else { b }
            })
            .collect();
        let scales_3d = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let mut scales_3d_bytes = Vec::with_capacity(scales_3d.len() * 4);
        for s in scales_3d {
            scales_3d_bytes.extend_from_slice(&s.to_le_bytes());
        }

        write_shard(
            &dir.path.join("model-00002.safetensors"),
            &[
                (
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    "F8_E4M3",
                    &[16, 128],
                    &ple_raw_0,
                ),
                (
                    "model.layers.0.mlp.experts.down_proj",
                    "F8_E4M3",
                    &[exp_e, exp_r, exp_c],
                    &raw_3d,
                ),
                (
                    "model.layers.0.mlp.experts.down_proj_scale_inv",
                    "F32",
                    &[exp_e, 2, 1],
                    &scales_3d_bytes,
                ),
            ],
        );

        write_shard(
            &dir.path.join("model-00003.safetensors"),
            &[(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                "F8_E4M3",
                &[16, 128],
                &ple_raw_1,
            )],
        );

        let idx_json = r#"{
            "weight_map": {
                "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": "model-00001.safetensors",
                "model.layers.0.proj.weight": "model-00001.safetensors",
                "model.layers.0.proj.weight_scale_inv": "model-00001.safetensors",
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00002.safetensors",
                "model.layers.0.mlp.experts.down_proj": "model-00002.safetensors",
                "model.layers.0.mlp.experts.down_proj_scale_inv": "model-00002.safetensors",
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "model-00003.safetensors"
            }
        }"#;
        fs::write(dir.path.join("model.safetensors.index.json"), idx_json).expect("write index");

        let streamer = SafetensorsDirectoryStreamer::open_all(&dir.path).expect("open_all");
        assert_eq!(streamer.fp8_weight_block_size(), Some((128, 128)));
        // Auxiliary `*_scale` / `*_scale_inv` tensors MUST be excluded from primary model tensor list
        assert_eq!(streamer.tensor_count(), 4);
        assert_eq!(streamer.scale_tensor_count(), 3);
        assert!(streamer
            .tensor_names()
            .all(|n| !is_fp8_scale_auxiliary_tensor(n)));

        // 1. 8-thread concurrent `pread64` stress on Shard 1 (2D subranges) + Shard 2 (3D experts):
        //    proves zero shared-FD `seek` offset race AND `<= 2` `File::open` calls total!
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for tid in 0..8usize {
                let st = &streamer;
                let r2d = &raw_2d;
                let r3d = &raw_3d;
                handles.push(scope.spawn(move || {
                    for iter in 0..24usize {
                        // Unaligned 2D subrange crossing 128x128 block boundaries
                        let start = (tid * 97 + iter * 131) % (rows_2d * cols_2d - 500);
                        let mut got_2d = [0.0f32; 500];
                        st.read_tensor_subrange_f32(
                            "model.layers.0.proj.weight",
                            start as u64,
                            &mut got_2d,
                        )
                        .expect("concurrent 2D FP8 pread64");
                        for (k, &val) in got_2d.iter().enumerate() {
                            let idx = start + k;
                            let r = idx / cols_2d;
                            let c = idx % cols_2d;
                            let s = scales_2d[(r / 128) * 2 + (c / 128)];
                            let expected = fp8_e4m3_to_f32(r2d[idx]) * s;
                            assert_eq!(val.to_bits(), expected.to_bits());
                        }

                        // Per-expert 3D subrange read on Shard 2
                        let eid = (tid + iter) % exp_e;
                        let plane = exp_r * exp_c;
                        let mut got_3d = vec![0.0f32; plane];
                        st.read_tensor_subrange_f32(
                            "model.layers.0.mlp.experts.down_proj",
                            (eid * plane) as u64,
                            &mut got_3d,
                        )
                        .expect("concurrent 3D FP8 pread64");
                        for (k, &val) in got_3d.iter().enumerate() {
                            let r = k / exp_c;
                            let s = scales_3d[eid * 2 + (r / 128)];
                            let expected = fp8_e4m3_to_f32(r3d[eid * plane + k]) * s;
                            assert_eq!(val.to_bits(), expected.to_bits());
                        }
                    }
                }));
            }
            for h in handles {
                h.join().expect("pread64 worker join");
            }
        });

        // 8 * 24 * 2 = 384 tensor reads + 2 scale reads across 2 shards opened ONLY 2 files!
        assert_eq!(
            streamer.shard_open_count(),
            2,
            "expected ShardReaderCache to open each of the 2 active shards once, got {}",
            streamer.shard_open_count()
        );

        // 2. Read PLE shard_0 (Shard 2), caching Shard 1's shared scalar scale, then drop FD cache
        //    and unlink `model-00001.safetensors` to prove PLE shard_1 (Shard 3) still succeeds!
        let mut ple0 = vec![0.0f32; ple_elems];
        streamer
            .read_tensor_f32(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                &mut ple0,
            )
            .expect("read PLE shard_0 via shared scalar scale");
        for (i, &v) in ple0.iter().enumerate() {
            let expected = fp8_e4m3_to_f32(ple_raw_0[i]) * shared_scale_f32;
            assert_eq!(v.to_bits(), expected.to_bits());
        }

        streamer.clear_shard_reader_cache();
        fs::remove_file(dir.path.join("model-00001.safetensors"))
            .expect("unlink model-00001 after scalar scale cached");

        let mut ple1 = vec![0.0f32; ple_elems];
        streamer
            .read_tensor_f32(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                &mut ple1,
            )
            .expect("read PLE shard_1 after model-00001 unlinked");
        for (i, &v) in ple1.iter().enumerate() {
            let expected = fp8_e4m3_to_f32(ple_raw_1[i]) * shared_scale_f32;
            assert_eq!(v.to_bits(), expected.to_bits());
        }

        // 3. Non-aligned `[300, 260]` 2D tail `128x128` block subrange stitching (`0` ULP) +
        //    fail-closed rejection of `0x7F` NaN FP8 byte, `<= 0.0` scale, and missing scale.
        let tail_dir = TempTestDir::new("fp8-tail-and-failclosed");
        fs::write(
            tail_dir.path.join("config.json"),
            r#"{"quantization_config":{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]}}"#,
        )
        .expect("write tail config");
        let tr = 300usize;
        let tc = 260usize;
        let tail_raw: Vec<u8> = (0..(tr * tc))
            .map(|i| {
                let b = ((i * 23 + 17) & 0xFF) as u8;
                if (b & 0x7F) == 0x7F { 0x38 } else { b }
            })
            .collect();
        let tail_scales: [f32; 9] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45];
        let mut tail_sc_bytes = Vec::with_capacity(36);
        for s in tail_scales {
            tail_sc_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let nan_fp8 = [0x38u8, 0x7F, 0x40, 0x20];
        let one_sc = 0.25f32.to_le_bytes();
        let zero_sc = 0.0f32.to_le_bytes();
        write_shard(
            &tail_dir.path.join("model.safetensors"),
            &[
                ("tail.weight", "F8_E4M3", &[tr, tc], &tail_raw),
                ("tail.weight_scale_inv", "F32", &[3, 3], &tail_sc_bytes),
                ("nan_byte.weight", "F8_E4M3", &[2, 2], &nan_fp8),
                ("nan_byte.weight_scale_inv", "F32", &[1, 1], &one_sc),
                ("bad_zero_sc.weight", "F8_E4M3", &[2, 2], &[0x38; 4]),
                ("bad_zero_sc.weight_scale_inv", "F32", &[1, 1], &zero_sc),
                ("no_scale.weight", "F8_E4M3", &[2, 2], &[0x38; 4]),
            ],
        );
        let tail_st = SafetensorsDirectoryStreamer::open_all(&tail_dir.path).expect("open tail");
        let mut full_tail = vec![0.0f32; tr * tc];
        tail_st
            .read_tensor_f32("tail.weight", &mut full_tail)
            .expect("full tail read");
        let mut stitched = vec![0.0f32; tr * tc];
        let mut pos = 0usize;
        for &step in [113usize, 409, 1021, 777, 2503].iter().cycle() {
            if pos >= stitched.len() {
                break;
            }
            let take = (stitched.len() - pos).min(step);
            tail_st
                .read_tensor_subrange_f32("tail.weight", pos as u64, &mut stitched[pos..pos + take])
                .expect("stitched tail subrange");
            pos += take;
        }
        for (a, b) in full_tail.iter().zip(stitched.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "tail subrange 0-ULP mismatch");
        }
        let mut small = [0.0f32; 4];
        assert!(
            tail_st.read_tensor_f32("nan_byte.weight", &mut small).is_err(),
            "0x7F NaN FP8 byte must fail closed"
        );
        assert!(
            tail_st.read_tensor_f32("bad_zero_sc.weight", &mut small).is_err(),
            "<= 0.0 FP8 scale must fail closed"
        );
        assert!(
            tail_st.read_tensor_f32("no_scale.weight", &mut small).is_err(),
            "missing FP8 scale tensor must fail closed"
        );
    }

    #[test]
    fn mixed_q4k_trunk_policy_protects_sensitive_projections_and_quantizes_middle_bulk() {
        let p = TrunkQuantPolicy::MixedQ4K;
        let num_layers = 40u16;

        assert_eq!(
            p.resolve_base_role(
                HOT_LAYER_GLOBAL,
                num_layers,
                HotTensorRole::LmHead,
                248_320,
                2048
            ),
            Some(WeightQuantKind::I8RowScale)
        );
        for boundary_l in [0u16, 39u16] {
            for role in [
                HotTensorRole::DeltaInProjQkv,
                HotTensorRole::DeltaInProjZ,
                HotTensorRole::DeltaOutProj,
                HotTensorRole::GqaQProj,
                HotTensorRole::GqaKProj,
                HotTensorRole::GqaVProj,
                HotTensorRole::GqaOProj,
                HotTensorRole::SharedExpertGate,
                HotTensorRole::SharedExpertUp,
                HotTensorRole::SharedExpertDown,
            ] {
                assert_eq!(
                    p.resolve_base_role(boundary_l, num_layers, role, 4096, 2048),
                    Some(WeightQuantKind::I8RowScale),
                    "boundary layer {boundary_l} {role:?} must remain I8RowScale"
                );
            }
        }
        for mid_l in [1u16, 3u16, 20u16, 38u16] {
            for (role, r, c) in [
                (HotTensorRole::SharedExpertGate, 512, 2048),
                (HotTensorRole::SharedExpertUp, 512, 2048),
                (HotTensorRole::SharedExpertDown, 2048, 512),
                (HotTensorRole::GqaQProj, 4096, 2048),
                (HotTensorRole::GqaQGateProj, 4096, 2048),
                (HotTensorRole::GqaKProj, 512, 2048),
                (HotTensorRole::GqaVProj, 512, 2048),
                (HotTensorRole::GqaOProj, 2048, 4096),
                (HotTensorRole::DeltaInProjQkv, 8192, 2048),
                (HotTensorRole::DeltaInProjZ, 4096, 2048),
                (HotTensorRole::DeltaOutProj, 2048, 4096),
            ] {
                assert_eq!(
                    p.resolve_base_role(mid_l, num_layers, role, r, c),
                    Some(WeightQuantKind::Q4K),
                    "middle layer {mid_l} {role:?} [{r}x{c}] must quantize to Q4K"
                );
            }
            for role in [
                HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate),
                HotTensorRoleV3::Base(HotTensorRole::DeltaInProjB),
                HotTensorRoleV3::Base(HotTensorRole::DeltaInProjA),
                HotTensorRoleV3::Base(HotTensorRole::DeltaConv1d),
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown),
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixUp),
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleKeyProj),
                HotTensorRoleV3::Ext(HotTensorRoleExt::QsaIndexQkProj),
            ] {
                assert_eq!(
                    p.resolve_v3_role(mid_l, num_layers, role, 2048, 2048),
                    Some(WeightQuantKind::I8RowScale),
                    "sensitive role {role:?} must stay I8RowScale"
                );
            }
            assert_eq!(
                p.resolve_base_role(mid_l, num_layers, HotTensorRole::GqaKProj, 128, 256),
                Some(WeightQuantKind::I8RowScale)
            );
            assert_eq!(
                p.resolve_base_role(mid_l, num_layers, HotTensorRole::GqaKProj, 512, 128),
                Some(WeightQuantKind::I8RowScale)
            );
        }
    }
}
