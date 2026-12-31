// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Streaming `.safetensors` -> `.saebyeok-vis` (`DHVIS001`) companion vision extractor for native
//! `Qwen/Qwen3.6-35B-A3B` `Qwen3_5MoeVisionModel` (`27L ViT` + `2x2` `PatchMerger`),
//! deterministic synthetic vision fixture emitter, and `FP32`-oracle builder (`0` `unsafe`,
//! `0` external crates, `<= 2 GiB` Peak Host RSS).

use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use saebyeok_contract::{
    compute_vision_tensor_payload_crc32c, crc32c_update, validate_vision_weights_image,
    validate_vision_weights_metadata, HotTensorDtype, VisionTensorDescriptor, VisionTensorRole,
    VisionWeightsHeader, QWEN36_IMAGE_TOKEN_ID, QWEN36_VISION_END_TOKEN_ID,
    QWEN36_VISION_START_TOKEN_ID, VISION_FLAG_USE_POSTSHUFFLE_NORM, VISION_LAYER_GLOBAL,
    VISION_PAYLOAD_ALIGN, VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::{
    f32_to_bf16_le, parse_json, quantize_row_symmetric_i8, JsonValue, VisionOracleConfig,
    VisionOracleWeights,
};

use crate::checkpoint_stream::SafetensorsDirectoryStreamer;

/// Parsed HuggingFace `vision_config` for `Qwen3_5MoeVisionModel` (`27L ViT` + `PatchMerger`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionModelConfig {
    pub depth: u16,
    pub hidden_size: u32,
    pub num_heads: u16,
    pub intermediate_size: u32,
    pub out_hidden_size: u32,
    pub num_position_embeddings: u32,
    pub in_channels: u16,
    pub patch_size: u16,
    pub temporal_patch_size: u16,
    pub spatial_merge_size: u16,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub use_postshuffle_norm: bool,
}

impl VisionModelConfig {
    /// Parse `vision_config` from HuggingFace `config.json`.
    pub fn from_config_json(config_json_str: &str) -> Result<Self, String> {
        let root = parse_json(config_json_str)
            .map_err(|e| format!("failed to parse config.json for vision_config: {e}"))?;
        let vis = root
            .get("vision_config")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "config.json missing 'vision_config' object".to_owned())?;

        let read_u64 = |key: &str, default: Option<u64>| -> Result<u64, String> {
            match vis.get(key) {
                Some(JsonValue::Int(i)) if *i >= 0 => Ok(*i as u64),
                Some(JsonValue::Float(f)) if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 => {
                    Ok(*f as u64)
                }
                Some(_) => Err(format!("vision_config.{key} must be a non-negative integer")),
                None => default.ok_or_else(|| format!("vision_config missing '{key}'")),
            }
        };

        let read_root_u32 = |key: &str, default: u32| -> u32 {
            root.get(key)
                .or_else(|| vis.get(key))
                .and_then(|v| match v {
                    JsonValue::Int(i) if *i >= 0 => u32::try_from(*i).ok(),
                    _ => None,
                })
                .unwrap_or(default)
        };

        let depth = u16::try_from(read_u64("depth", Some(27))?)
            .map_err(|_| "vision_config.depth overflows u16".to_owned())?;
        let hidden_size = u32::try_from(read_u64("hidden_size", Some(1152))?)
            .map_err(|_| "vision_config.hidden_size overflows u32".to_owned())?;
        let num_heads = u16::try_from(read_u64("num_heads", Some(16))?)
            .map_err(|_| "vision_config.num_heads overflows u16".to_owned())?;
        let intermediate_size = u32::try_from(read_u64("intermediate_size", Some(4304))?)
            .map_err(|_| "vision_config.intermediate_size overflows u32".to_owned())?;
        let out_hidden_size = u32::try_from(read_u64("out_hidden_size", Some(2048))?)
            .map_err(|_| "vision_config.out_hidden_size overflows u32".to_owned())?;
        let num_position_embeddings =
            u32::try_from(read_u64("num_position_embeddings", Some(2304))?)
                .map_err(|_| "vision_config.num_position_embeddings overflows u32".to_owned())?;
        let in_channels = u16::try_from(read_u64("in_channels", Some(3))?)
            .map_err(|_| "vision_config.in_channels overflows u16".to_owned())?;
        let patch_size = u16::try_from(read_u64("patch_size", Some(16))?)
            .map_err(|_| "vision_config.patch_size overflows u16".to_owned())?;
        let temporal_patch_size = u16::try_from(read_u64("temporal_patch_size", Some(2))?)
            .map_err(|_| "vision_config.temporal_patch_size overflows u16".to_owned())?;
        let spatial_merge_size = u16::try_from(read_u64("spatial_merge_size", Some(2))?)
            .map_err(|_| "vision_config.spatial_merge_size overflows u16".to_owned())?;
        let use_postshuffle_norm = matches!(
            vis.get("use_postshuffle_norm"),
            Some(JsonValue::Bool(true))
        );

        let vision_start_token_id =
            read_root_u32("vision_start_token_id", QWEN36_VISION_START_TOKEN_ID);
        let vision_end_token_id =
            read_root_u32("vision_end_token_id", QWEN36_VISION_END_TOKEN_ID);
        let image_token_id = read_root_u32("image_token_id", QWEN36_IMAGE_TOKEN_ID);

        Ok(Self {
            depth,
            hidden_size,
            num_heads,
            intermediate_size,
            out_hidden_size,
            num_position_embeddings,
            in_channels,
            patch_size,
            temporal_patch_size,
            spatial_merge_size,
            vision_start_token_id,
            vision_end_token_id,
            image_token_id,
            use_postshuffle_norm,
        })
    }

    #[must_use]
    pub const fn tensor_count(&self) -> u32 {
        9 + (self.depth as u32) * 12
    }

    #[must_use]
    pub fn to_header(&self) -> VisionWeightsHeader {
        let flags = if self.use_postshuffle_norm {
            VISION_FLAG_USE_POSTSHUFFLE_NORM
        } else {
            0
        };
        VisionWeightsHeader::new(
            self.depth,
            self.num_heads,
            self.hidden_size,
            self.intermediate_size,
            self.out_hidden_size,
            self.num_position_embeddings,
            self.in_channels,
            self.patch_size,
            self.temporal_patch_size,
            self.spatial_merge_size,
            self.vision_start_token_id,
            self.vision_end_token_id,
            self.image_token_id,
            flags,
            self.tensor_count(),
        )
    }
}

/// Summary report returned by [`convert_safetensors_vision_to_saebyeok`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionConversionReport {
    pub depth: u16,
    pub hidden_size: u32,
    pub num_heads: u16,
    pub intermediate_size: u32,
    pub out_hidden_size: u32,
    pub num_position_embeddings: u32,
    pub patch_size: u16,
    pub temporal_patch_size: u16,
    pub spatial_merge_size: u16,
    pub tensor_count: u32,
    pub vis_file_bytes: u64,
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

struct VisionWeightsFileWriter {
    writer: BufWriter<File>,
    descriptors: Vec<VisionTensorDescriptor>,
    expected_count: usize,
    cursor: u64,
}

impl VisionWeightsFileWriter {
    fn create(path: &Path, expected_count: usize) -> Result<Self, String> {
        let file = File::create(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        let meta_end =
            (VISION_WEIGHTS_HEADER_SIZE + expected_count * VISION_TENSOR_DESCRIPTOR_SIZE) as u64;
        let zeros = [0u8; 4096];
        let mut rem = meta_end;
        while rem > 0 {
            let n = (rem as usize).min(zeros.len());
            writer
                .write_all(&zeros[..n])
                .map_err(|e| format!("failed to reserve DHVIS001 metadata space: {e}"))?;
            rem -= n as u64;
        }
        Ok(Self {
            writer,
            descriptors: Vec::with_capacity(expected_count),
            expected_count,
            cursor: meta_end,
        })
    }

    fn align_cursor(&mut self) -> Result<(), String> {
        let aligned = align_up_u64(self.cursor, VISION_PAYLOAD_ALIGN as u64);
        let pad = (aligned - self.cursor) as usize;
        if pad > 0 {
            let zeros = [0u8; VISION_PAYLOAD_ALIGN];
            self.writer
                .write_all(&zeros[..pad])
                .map_err(|e| format!("failed to write DHVIS001 64B alignment pad: {e}"))?;
            self.cursor = aligned;
        }
        Ok(())
    }

    fn write_f32_tensor(
        &mut self,
        layer_idx: u16,
        role: VisionTensorRole,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), String> {
        let expected = (rows as usize) * (cols as usize);
        if values.len() != expected {
            return Err(format!(
                "vision F32 tensor {:?} len {} != {expected}",
                role,
                values.len()
            ));
        }
        self.align_cursor()?;
        let data_offset = self.cursor;
        let data_len = (expected as u64) * 4;
        let mut crc = 0u32;
        let mut chunk_buf = [0u8; 4096];
        let mut pos = 0usize;
        while pos < values.len() {
            let take = (values.len() - pos).min(chunk_buf.len() / 4);
            for i in 0..take {
                chunk_buf[i * 4..(i + 1) * 4].copy_from_slice(&values[pos + i].to_le_bytes());
            }
            let slice = &chunk_buf[..take * 4];
            crc = crc32c_update(crc, slice);
            self.writer
                .write_all(slice)
                .map_err(|e| format!("failed to write DHVIS001 F32 payload: {e}"))?;
            pos += take;
        }
        self.cursor += data_len;
        self.descriptors.push(VisionTensorDescriptor::new(
            layer_idx,
            role,
            HotTensorDtype::F32,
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

    fn write_i8_row_scale_tensor(
        &mut self,
        layer_idx: u16,
        role: VisionTensorRole,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), String> {
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let expected = r_usize * c_usize;
        if values.len() != expected {
            return Err(format!(
                "vision I8 tensor {:?} len {} != {expected}",
                role,
                values.len()
            ));
        }
        self.align_cursor()?;
        let data_offset = self.cursor;
        let data_len = expected as u64;
        let mut crc = 0u32;
        let mut row_i8 = vec![0i8; c_usize];
        let mut row_u8 = vec![0u8; c_usize];
        let mut scales = vec![0.0f32; r_usize];
        for r in 0..r_usize {
            let src_row = &values[r * c_usize..(r + 1) * c_usize];
            scales[r] = quantize_row_symmetric_i8(src_row, &mut row_i8);
            for (dst, &q) in row_u8.iter_mut().zip(row_i8.iter()) {
                *dst = q as u8;
            }
            crc = crc32c_update(crc, &row_u8);
            self.writer
                .write_all(&row_u8)
                .map_err(|e| format!("failed to write DHVIS001 I8 payload: {e}"))?;
        }
        self.cursor += data_len;

        self.align_cursor()?;
        let scale_offset = self.cursor;
        let scale_len = (r_usize as u64) * 4;
        let mut s_bytes = Vec::with_capacity(r_usize * 4);
        for &s in &scales {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        crc = crc32c_update(crc, &s_bytes);
        self.writer
            .write_all(&s_bytes)
            .map_err(|e| format!("failed to write DHVIS001 I8 scales: {e}"))?;
        self.cursor += scale_len;

        self.descriptors.push(VisionTensorDescriptor::new(
            layer_idx,
            role,
            HotTensorDtype::I8RowScale,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            crc,
        ));
        Ok(())
    }

    fn finish_and_verify(mut self, header: VisionWeightsHeader, path: &Path) -> Result<u64, String> {
        if self.descriptors.len() != self.expected_count {
            return Err(format!(
                "DHVIS001 descriptor count mismatch: wrote {}, expected {}",
                self.descriptors.len(),
                self.expected_count
            ));
        }
        self.writer
            .flush()
            .map_err(|e| format!("failed to flush DHVIS001 writer: {e}"))?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| format!("failed to finalize DHVIS001 writer: {e}"))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("failed to seek DHVIS001 header: {e}"))?;
        file.write_all(&header.to_le_bytes())
            .map_err(|e| format!("failed to write DHVIS001 header: {e}"))?;
        for desc in &self.descriptors {
            file.write_all(&desc.to_le_bytes())
                .map_err(|e| format!("failed to write DHVIS001 descriptor: {e}"))?;
        }
        file.flush()
            .map_err(|e| format!("failed to flush DHVIS001 file: {e}"))?;
        drop(file);

        // Fail-closed metadata + streaming CRC32C verification on written file.
        let mut verify_f =
            File::open(path).map_err(|e| format!("failed to reopen '{}': {e}", path.display()))?;
        let file_len = verify_f
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
            .len();
        let mut hdr_buf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
        verify_f
            .read_exact(&mut hdr_buf)
            .map_err(|e| format!("failed to read DHVIS001 header for verify: {e}"))?;
        let mut desc_bytes = vec![0u8; self.expected_count * VISION_TENSOR_DESCRIPTOR_SIZE];
        verify_f
            .read_exact(&mut desc_bytes)
            .map_err(|e| format!("failed to read DHVIS001 descriptors for verify: {e}"))?;
        let (_vhdr, vdescs) = validate_vision_weights_metadata(file_len, &hdr_buf, &desc_bytes)
            .map_err(|e| format!("DHVIS001 metadata self-verify failed: {e}"))?;
        let mut chunk = vec![0u8; 4 * 1024 * 1024];
        for (idx, desc) in vdescs.iter().enumerate() {
            let mut crc = 0u32;
            for &(off, len) in &[
                (desc.data_offset, desc.data_len),
                (desc.scale_offset, desc.scale_len),
            ] {
                if len == 0 {
                    continue;
                }
                verify_f
                    .seek(SeekFrom::Start(off))
                    .map_err(|e| format!("DHVIS001 verify seek failed: {e}"))?;
                let mut rem = len;
                while rem > 0 {
                    let take = (rem as usize).min(chunk.len());
                    verify_f
                        .read_exact(&mut chunk[..take])
                        .map_err(|e| format!("DHVIS001 verify read failed: {e}"))?;
                    crc = crc32c_update(crc, &chunk[..take]);
                    rem -= take as u64;
                }
            }
            if crc != desc.payload_crc32c {
                return Err(format!("DHVIS001 descriptor[{idx}] CRC self-verify mismatch"));
            }
        }
        Ok(file_len)
    }
}

fn resolve_vision_tensor_name(
    streamer: &SafetensorsDirectoryStreamer,
    suffix: &str,
) -> Result<String, String> {
    let pref1 = format!("model.visual.{suffix}");
    if streamer.tensor_meta(&pref1).is_some() {
        return Ok(pref1);
    }
    let pref2 = format!("visual.{suffix}");
    if streamer.tensor_meta(&pref2).is_some() {
        return Ok(pref2);
    }
    Err(format!(
        "missing required vision safetensors tensor '{pref1}' (or '{pref2}')"
    ))
}

fn read_vision_tensor_f32(
    streamer: &SafetensorsDirectoryStreamer,
    suffix: &str,
    expected_elems: usize,
) -> Result<Vec<f32>, String> {
    let name = resolve_vision_tensor_name(streamer, suffix)?;
    let mut buf = vec![0.0f32; expected_elems];
    streamer.read_tensor_f32(&name, &mut buf)?;
    Ok(buf)
}

///Stream ONLY `model.visual.*` tensors from an already-indexed [`SafetensorsDirectoryStreamer`]
/// into `out_dir/model.saebyeok-vis` (`DHVIS001`, `I8RowScale` linear projections + `F32`
/// norms/biases/`pos_embed`, `<= 2 GiB` RSS), avoiding redundant shard header re-parsing.
pub fn convert_safetensors_vision_with_streamer(
    streamer: &SafetensorsDirectoryStreamer,
    vcfg: &VisionModelConfig,
    out_dir: &Path,
) -> Result<VisionConversionReport, String> {
    let header = vcfg.to_header();
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create '{}': {e}", out_dir.display()))?;
    let out_path = out_dir.join(crate::universal_import::DEFAULT_VIS_FILENAME);
    let mut writer = VisionWeightsFileWriter::create(&out_path, header.tensor_count as usize)?;

    let h = vcfg.hidden_size;
    let inter = vcfg.intermediate_size;
    let out_h = vcfg.out_hidden_size;
    let patch_in = header.patch_input_dim() as u32;
    let merge_h = header.merger_hidden_dim() as u32;
    let pos_n = vcfg.num_position_embeddings;

    // Global PatchEmbed & PosEmbed
    let patch_w = read_vision_tensor_f32(
        streamer,
        "patch_embed.proj.weight",
        (h as usize) * (patch_in as usize),
    )?;
    writer.write_i8_row_scale_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjWeight,
        h,
        patch_in,
        &patch_w,
    )?;
    drop(patch_w);

    let patch_b = read_vision_tensor_f32(streamer, "patch_embed.proj.bias", h as usize)?;
    writer.write_f32_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjBias,
        h,
        1,
        &patch_b,
    )?;
    drop(patch_b);

    let pos_w = read_vision_tensor_f32(
        streamer,
        "pos_embed.weight",
        (pos_n as usize) * (h as usize),
    )?;
    writer.write_f32_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PosEmbedWeight,
        pos_n,
        h,
        &pos_w,
    )?;
    drop(pos_w);

    // 27 ViT Blocks streamed 1 block at a time (`< 50 MiB` working RAM!)
    for blk in 0..vcfg.depth {
        let p = format!("blocks.{blk}");
        let n1w = read_vision_tensor_f32(streamer, &format!("{p}.norm1.weight"), h as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockNorm1Weight, h, 1, &n1w)?;
        let n1b = read_vision_tensor_f32(streamer, &format!("{p}.norm1.bias"), h as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockNorm1Bias, h, 1, &n1b)?;

        let qkv_w = read_vision_tensor_f32(
            streamer,
            &format!("{p}.attn.qkv.weight"),
            3 * (h as usize) * (h as usize),
        )?;
        writer.write_i8_row_scale_tensor(blk, VisionTensorRole::BlockAttnQkvWeight, 3 * h, h, &qkv_w)?;
        drop(qkv_w);
        let qkv_b =
            read_vision_tensor_f32(streamer, &format!("{p}.attn.qkv.bias"), 3 * (h as usize))?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockAttnQkvBias, 3 * h, 1, &qkv_b)?;

        let proj_w = read_vision_tensor_f32(
            streamer,
            &format!("{p}.attn.proj.weight"),
            (h as usize) * (h as usize),
        )?;
        writer.write_i8_row_scale_tensor(blk, VisionTensorRole::BlockAttnProjWeight, h, h, &proj_w)?;
        drop(proj_w);
        let proj_b = read_vision_tensor_f32(streamer, &format!("{p}.attn.proj.bias"), h as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockAttnProjBias, h, 1, &proj_b)?;

        let n2w = read_vision_tensor_f32(streamer, &format!("{p}.norm2.weight"), h as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockNorm2Weight, h, 1, &n2w)?;
        let n2b = read_vision_tensor_f32(streamer, &format!("{p}.norm2.bias"), h as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockNorm2Bias, h, 1, &n2b)?;

        let fc1_w = read_vision_tensor_f32(
            streamer,
            &format!("{p}.mlp.linear_fc1.weight"),
            (inter as usize) * (h as usize),
        )?;
        writer.write_i8_row_scale_tensor(blk, VisionTensorRole::BlockMlpFc1Weight, inter, h, &fc1_w)?;
        drop(fc1_w);
        let fc1_b =
            read_vision_tensor_f32(streamer, &format!("{p}.mlp.linear_fc1.bias"), inter as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockMlpFc1Bias, inter, 1, &fc1_b)?;

        let fc2_w = read_vision_tensor_f32(
            streamer,
            &format!("{p}.mlp.linear_fc2.weight"),
            (h as usize) * (inter as usize),
        )?;
        writer.write_i8_row_scale_tensor(blk, VisionTensorRole::BlockMlpFc2Weight, h, inter, &fc2_w)?;
        drop(fc2_w);
        let fc2_b =
            read_vision_tensor_f32(streamer, &format!("{p}.mlp.linear_fc2.bias"), h as usize)?;
        writer.write_f32_tensor(blk, VisionTensorRole::BlockMlpFc2Bias, h, 1, &fc2_b)?;
    }

    // PatchMerger
    let m_norm_dim = if vcfg.use_postshuffle_norm { merge_h } else { h };
    let mnw = read_vision_tensor_f32(streamer, "merger.norm.weight", m_norm_dim as usize)?;
    writer.write_f32_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerNormWeight,
        m_norm_dim,
        1,
        &mnw,
    )?;
    let mnb = read_vision_tensor_f32(streamer, "merger.norm.bias", m_norm_dim as usize)?;
    writer.write_f32_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerNormBias,
        m_norm_dim,
        1,
        &mnb,
    )?;

    let mfc1_w = read_vision_tensor_f32(
        streamer,
        "merger.linear_fc1.weight",
        (merge_h as usize) * (merge_h as usize),
    )?;
    writer.write_i8_row_scale_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc1Weight,
        merge_h,
        merge_h,
        &mfc1_w,
    )?;
    drop(mfc1_w);
    let mfc1_b = read_vision_tensor_f32(streamer, "merger.linear_fc1.bias", merge_h as usize)?;
    writer.write_f32_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc1Bias,
        merge_h,
        1,
        &mfc1_b,
    )?;

    let mfc2_w = read_vision_tensor_f32(
        streamer,
        "merger.linear_fc2.weight",
        (out_h as usize) * (merge_h as usize),
    )?;
    writer.write_i8_row_scale_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc2Weight,
        out_h,
        merge_h,
        &mfc2_w,
    )?;
    drop(mfc2_w);
    let mfc2_b = read_vision_tensor_f32(streamer, "merger.linear_fc2.bias", out_h as usize)?;
    writer.write_f32_tensor(
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc2Bias,
        out_h,
        1,
        &mfc2_b,
    )?;

    let vis_file_bytes = writer.finish_and_verify(header, &out_path)?;
    Ok(VisionConversionReport {
        depth: vcfg.depth,
        hidden_size: vcfg.hidden_size,
        num_heads: vcfg.num_heads,
        intermediate_size: vcfg.intermediate_size,
        out_hidden_size: vcfg.out_hidden_size,
        num_position_embeddings: vcfg.num_position_embeddings,
        patch_size: vcfg.patch_size,
        temporal_patch_size: vcfg.temporal_patch_size,
        spatial_merge_size: vcfg.spatial_merge_size,
        tensor_count: header.tensor_count,
        vis_file_bytes,
    })
}

/// Returns `true` when `streamer` indexes at least one `model.visual.*` / `visual.*` root weight.
#[must_use]
pub(crate) fn streamer_has_vision_tensors(streamer: &SafetensorsDirectoryStreamer) -> bool {
    streamer
        .tensor_meta("model.visual.patch_embed.proj.weight")
        .is_some()
        || streamer
            .tensor_meta("visual.patch_embed.proj.weight")
            .is_some()
}

/// Stream ONLY `model.visual.*` tensors from `safetensors_dir` into `out_dir/model.saebyeok-vis`
/// (`DHVIS001`, `I8RowScale` linear projections + `F32` norms/biases/`pos_embed`, `<= 2 GiB` RSS).
pub fn convert_safetensors_vision_to_saebyeok(
    safetensors_dir: &Path,
    out_dir: &Path,
) -> Result<VisionConversionReport, String> {
    let cfg_path = safetensors_dir.join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("failed to read '{}': {e}", cfg_path.display()))?;
    let vcfg = VisionModelConfig::from_config_json(&cfg_str)?;

    let streamer = SafetensorsDirectoryStreamer::open_vision_only(safetensors_dir)?;
    if streamer.tensor_count() == 0 {
        return Err(format!(
            "no 'model.visual.*' tensors found in '{}'",
            safetensors_dir.display()
        ));
    }
    convert_safetensors_vision_with_streamer(&streamer, &vcfg, out_dir)
}

/// Build an in-memory validated `DHVIS001` binary image directly from [`VisionOracleWeights`]
/// (quantizing linear projections to `I8RowScale` when `use_i8_linear == true`, else `F32`)
/// for exact `E2` `FP32` oracle vs GPU/Sim numerical parity verification.
pub fn build_vision_image_from_oracle_weights(
    weights: &VisionOracleWeights,
    use_i8_linear: bool,
) -> Result<Vec<u8>, String> {
    let cfg = weights.config;
    let flags = if cfg.use_postshuffle_norm {
        VISION_FLAG_USE_POSTSHUFFLE_NORM
    } else {
        0
    };
    let tensor_count = 9 + (cfg.depth as u32) * 12;
    let header = VisionWeightsHeader::new(
        cfg.depth as u16,
        cfg.num_heads as u16,
        cfg.hidden_size as u32,
        cfg.intermediate_size as u32,
        cfg.out_hidden_size as u32,
        cfg.num_position_embeddings as u32,
        cfg.in_channels as u16,
        cfg.patch_size as u16,
        cfg.temporal_patch_size as u16,
        cfg.spatial_merge_size as u16,
        QWEN36_VISION_START_TOKEN_ID,
        QWEN36_VISION_END_TOKEN_ID,
        QWEN36_IMAGE_TOKEN_ID,
        flags,
        tensor_count,
    );

    let meta_end = VISION_WEIGHTS_HEADER_SIZE + (tensor_count as usize) * VISION_TENSOR_DESCRIPTOR_SIZE;
    let mut out = vec![0u8; meta_end];
    let mut descriptors = Vec::with_capacity(tensor_count as usize);

    let align_vec = |buf: &mut Vec<u8>| {
        let rem = buf.len() % VISION_PAYLOAD_ALIGN;
        if rem != 0 {
            buf.resize(buf.len() + (VISION_PAYLOAD_ALIGN - rem), 0);
        }
    };

    let push_f32 = |buf: &mut Vec<u8>,
                    descs: &mut Vec<VisionTensorDescriptor>,
                    layer: u16,
                    role: VisionTensorRole,
                    rows: usize,
                    cols: usize,
                    vals: &[f32]| {
        align_vec(buf);
        let data_offset = buf.len() as u64;
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let crc = compute_vision_tensor_payload_crc32c(&raw, &[]);
        buf.extend_from_slice(&raw);
        descs.push(VisionTensorDescriptor::new(
            layer,
            role,
            HotTensorDtype::F32,
            rows as u32,
            cols as u32,
            data_offset,
            raw.len() as u64,
            0,
            0,
            crc,
        ));
    };

    let push_linear = |buf: &mut Vec<u8>,
                       descs: &mut Vec<VisionTensorDescriptor>,
                       layer: u16,
                       role: VisionTensorRole,
                       rows: usize,
                       cols: usize,
                       vals: &[f32]| {
        if !use_i8_linear {
            push_f32(buf, descs, layer, role, rows, cols, vals);
            return;
        }
        align_vec(buf);
        let data_offset = buf.len() as u64;
        let mut q_u8 = vec![0u8; rows * cols];
        let mut row_i8 = vec![0i8; cols];
        let mut scales_le = Vec::with_capacity(rows * 4);
        for r in 0..rows {
            let s = quantize_row_symmetric_i8(&vals[r * cols..(r + 1) * cols], &mut row_i8);
            scales_le.extend_from_slice(&s.to_le_bytes());
            for c in 0..cols {
                q_u8[r * cols + c] = row_i8[c] as u8;
            }
        }
        let crc = compute_vision_tensor_payload_crc32c(&q_u8, &scales_le);
        buf.extend_from_slice(&q_u8);
        align_vec(buf);
        let scale_offset = buf.len() as u64;
        buf.extend_from_slice(&scales_le);
        descs.push(VisionTensorDescriptor::new(
            layer,
            role,
            HotTensorDtype::I8RowScale,
            rows as u32,
            cols as u32,
            data_offset,
            q_u8.len() as u64,
            scale_offset,
            scales_le.len() as u64,
            crc,
        ));
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let out_h = cfg.out_hidden_size;
    let patch_in = cfg.patch_input_dim();
    let merge_h = cfg.merger_hidden_dim();

    push_linear(
        &mut out,
        &mut descriptors,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjWeight,
        h,
        patch_in,
        &weights.patch_embed_proj_weight,
    );
    push_f32(
        &mut out,
        &mut descriptors,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjBias,
        h,
        1,
        &weights.patch_embed_proj_bias,
    );
    push_f32(
        &mut out,
        &mut descriptors,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PosEmbedWeight,
        cfg.num_position_embeddings,
        h,
        &weights.pos_embed_weight,
    );

    for (b_idx, blk) in weights.blocks.iter().enumerate() {
        let l = b_idx as u16;
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockNorm1Weight, h, 1, &blk.norm1_weight);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockNorm1Bias, h, 1, &blk.norm1_bias);
        push_linear(&mut out, &mut descriptors, l, VisionTensorRole::BlockAttnQkvWeight, 3 * h, h, &blk.attn_qkv_weight);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockAttnQkvBias, 3 * h, 1, &blk.attn_qkv_bias);
        push_linear(&mut out, &mut descriptors, l, VisionTensorRole::BlockAttnProjWeight, h, h, &blk.attn_proj_weight);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockAttnProjBias, h, 1, &blk.attn_proj_bias);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockNorm2Weight, h, 1, &blk.norm2_weight);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockNorm2Bias, h, 1, &blk.norm2_bias);
        push_linear(&mut out, &mut descriptors, l, VisionTensorRole::BlockMlpFc1Weight, inter, h, &blk.mlp_fc1_weight);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockMlpFc1Bias, inter, 1, &blk.mlp_fc1_bias);
        push_linear(&mut out, &mut descriptors, l, VisionTensorRole::BlockMlpFc2Weight, h, inter, &blk.mlp_fc2_weight);
        push_f32(&mut out, &mut descriptors, l, VisionTensorRole::BlockMlpFc2Bias, h, 1, &blk.mlp_fc2_bias);
    }

    let merger_norm_dim = if cfg.use_postshuffle_norm {
        merge_h
    } else {
        h
    };
    push_f32(&mut out, &mut descriptors, VISION_LAYER_GLOBAL, VisionTensorRole::MergerNormWeight, merger_norm_dim, 1, &weights.merger_norm_weight);
    push_f32(&mut out, &mut descriptors, VISION_LAYER_GLOBAL, VisionTensorRole::MergerNormBias, merger_norm_dim, 1, &weights.merger_norm_bias);
    push_linear(&mut out, &mut descriptors, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc1Weight, merge_h, merge_h, &weights.merger_fc1_weight);
    push_f32(&mut out, &mut descriptors, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc1Bias, merge_h, 1, &weights.merger_fc1_bias);
    push_linear(&mut out, &mut descriptors, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc2Weight, out_h, merge_h, &weights.merger_fc2_weight);
    push_f32(&mut out, &mut descriptors, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc2Bias, out_h, 1, &weights.merger_fc2_bias);

    out[0..VISION_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (idx, desc) in descriptors.iter().enumerate() {
        let off = VISION_WEIGHTS_HEADER_SIZE + idx * VISION_TENSOR_DESCRIPTOR_SIZE;
        out[off..off + VISION_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }

    validate_vision_weights_image(&out)
        .map_err(|e| format!("built DHVIS001 image failed validation: {e}"))?;
    Ok(out)
}

/// Emit a compact deterministic HuggingFace-style vision fixture directory (`config.json` with
/// `vision_config` + `model.safetensors` containing `model.visual.*` BF16 tensors) matching
/// `out_hidden_size` (e.g. `256` for the `4L` text fixture).
pub fn emit_deterministic_vision_fixture(
    out_dir: &Path,
    depth: usize,
    out_hidden_size: usize,
) -> Result<VisionOracleWeights, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create vision fixture dir '{}': {e}", out_dir.display()))?;
    let cfg = VisionOracleConfig {
        depth,
        hidden_size: 32,
        num_heads: 4,
        intermediate_size: 64,
        out_hidden_size,
        num_position_embeddings: 16,
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        use_postshuffle_norm: false,
    };
    let weights = VisionOracleWeights::new_synthetic(cfg, 0xD3A4_03B1);

    let config_json = format!(
        "{{\n\
         \x20 \"model_type\": \"qwen3_5_moe\",\n\
         \x20 \"vision_start_token_id\": {QWEN36_VISION_START_TOKEN_ID},\n\
         \x20 \"vision_end_token_id\": {QWEN36_VISION_END_TOKEN_ID},\n\
         \x20 \"image_token_id\": {QWEN36_IMAGE_TOKEN_ID},\n\
         \x20 \"vision_config\": {{\n\
         \x20   \"depth\": {},\n\
         \x20   \"hidden_size\": {},\n\
         \x20   \"num_heads\": {},\n\
         \x20   \"intermediate_size\": {},\n\
         \x20   \"out_hidden_size\": {},\n\
         \x20   \"num_position_embeddings\": {},\n\
         \x20   \"in_channels\": {},\n\
         \x20   \"patch_size\": {},\n\
         \x20   \"temporal_patch_size\": {},\n\
         \x20   \"spatial_merge_size\": {},\n\
         \x20   \"use_postshuffle_norm\": false\n\
         \x20 }}\n\
         }}\n",
        cfg.depth,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.intermediate_size,
        cfg.out_hidden_size,
        cfg.num_position_embeddings,
        cfg.in_channels,
        cfg.patch_size,
        cfg.temporal_patch_size,
        cfg.spatial_merge_size,
    );
    fs::write(out_dir.join("config.json"), config_json.as_bytes())
        .map_err(|e| format!("failed to write vision fixture config.json: {e}"))?;

    let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add_bf16 = |name: String, shape: Vec<usize>, vals: &[f32]| {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            raw.extend_from_slice(&f32_to_bf16_le(v));
        }
        entries.push((name, shape, raw));
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let merge_h = cfg.merger_hidden_dim();

    add_bf16(
        "model.visual.patch_embed.proj.weight".to_owned(),
        vec![h, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size],
        &weights.patch_embed_proj_weight,
    );
    add_bf16(
        "model.visual.patch_embed.proj.bias".to_owned(),
        vec![h],
        &weights.patch_embed_proj_bias,
    );
    add_bf16(
        "model.visual.pos_embed.weight".to_owned(),
        vec![cfg.num_position_embeddings, h],
        &weights.pos_embed_weight,
    );

    for (i, blk) in weights.blocks.iter().enumerate() {
        let p = format!("model.visual.blocks.{i}");
        add_bf16(format!("{p}.norm1.weight"), vec![h], &blk.norm1_weight);
        add_bf16(format!("{p}.norm1.bias"), vec![h], &blk.norm1_bias);
        add_bf16(format!("{p}.attn.qkv.weight"), vec![3 * h, h], &blk.attn_qkv_weight);
        add_bf16(format!("{p}.attn.qkv.bias"), vec![3 * h], &blk.attn_qkv_bias);
        add_bf16(format!("{p}.attn.proj.weight"), vec![h, h], &blk.attn_proj_weight);
        add_bf16(format!("{p}.attn.proj.bias"), vec![h], &blk.attn_proj_bias);
        add_bf16(format!("{p}.norm2.weight"), vec![h], &blk.norm2_weight);
        add_bf16(format!("{p}.norm2.bias"), vec![h], &blk.norm2_bias);
        add_bf16(format!("{p}.mlp.linear_fc1.weight"), vec![inter, h], &blk.mlp_fc1_weight);
        add_bf16(format!("{p}.mlp.linear_fc1.bias"), vec![inter], &blk.mlp_fc1_bias);
        add_bf16(format!("{p}.mlp.linear_fc2.weight"), vec![h, inter], &blk.mlp_fc2_weight);
        add_bf16(format!("{p}.mlp.linear_fc2.bias"), vec![h], &blk.mlp_fc2_bias);
    }

    add_bf16("model.visual.merger.norm.weight".to_owned(), vec![h], &weights.merger_norm_weight);
    add_bf16("model.visual.merger.norm.bias".to_owned(), vec![h], &weights.merger_norm_bias);
    add_bf16(
        "model.visual.merger.linear_fc1.weight".to_owned(),
        vec![merge_h, merge_h],
        &weights.merger_fc1_weight,
    );
    add_bf16("model.visual.merger.linear_fc1.bias".to_owned(), vec![merge_h], &weights.merger_fc1_bias);
    add_bf16(
        "model.visual.merger.linear_fc2.weight".to_owned(),
        vec![cfg.out_hidden_size, merge_h],
        &weights.merger_fc2_weight,
    );
    add_bf16(
        "model.visual.merger.linear_fc2.bias".to_owned(),
        vec![cfg.out_hidden_size],
        &weights.merger_fc2_bias,
    );

    let mut header_parts = Vec::with_capacity(entries.len());
    let mut data_section = Vec::new();
    for (name, shape, raw) in entries {
        let start = data_section.len();
        data_section.extend_from_slice(&raw);
        let end = data_section.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header_json = format!("{{{}}}", header_parts.join(","));
    let header_bytes = header_json.as_bytes();
    let mut sf = Vec::with_capacity(8 + header_bytes.len() + data_section.len());
    sf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    sf.extend_from_slice(header_bytes);
    sf.extend_from_slice(&data_section);
    fs::write(out_dir.join("model.safetensors"), &sf)
        .map_err(|e| format!("failed to write vision fixture model.safetensors: {e}"))?;

    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_vision_fixture_convert_and_verify() {
        let base = std::env::current_dir()
            .unwrap()
            .join(".tmp")
            .join(format!("vis_stream_test_{}", std::process::id()));
        let src = base.join("hf_src");
        let out = base.join("saebyeok_out");
        let _ = fs::remove_dir_all(&base);

        let _oracle = emit_deterministic_vision_fixture(&src, 4, 256).expect("emit fixture");
        let rep = convert_safetensors_vision_to_saebyeok(&src, &out).expect("convert vision");
        assert_eq!(rep.depth, 4);
        assert_eq!(rep.out_hidden_size, 256);
        assert_eq!(rep.tensor_count, 9 + 4 * 12);
        assert!(out.join(crate::universal_import::DEFAULT_VIS_FILENAME).is_file());

        let vis_bytes = fs::read(out.join(crate::universal_import::DEFAULT_VIS_FILENAME)).unwrap();
        let (hdr, descs) = validate_vision_weights_image(&vis_bytes).expect("validate DHVIS001");
        assert_eq!(hdr.depth, 4);
        assert_eq!(descs.len(), 9 + 4 * 12);

        let _ = fs::remove_dir_all(&base);
    }
}
