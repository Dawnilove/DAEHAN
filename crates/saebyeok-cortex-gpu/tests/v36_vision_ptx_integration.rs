// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Integration tests for GPU-resident batched `27L ViT` + `PatchMerger` and dedicated
//! 0-spill PTX 7.0 kernels (`saebyeok_vis_gelu_tanh_inplace_f32`, `saebyeok_vis_gelu_erf_inplace_f32`,
//! `saebyeok_vis_bias_add_2d_f32`) including before/after per-patch sync vs batched GPU-resident
//! speedup measurement (`0` `unsafe`, `0` external crates).

use std::time::Instant;

use saebyeok_contract::{
    crc32c, HotTensorDtype, VisionTensorDescriptor, VisionTensorRole, VisionWeightsHeader,
    MAX_HOT_PTX_KERNEL_REGS, QWEN36_IMAGE_TOKEN_ID, QWEN36_VISION_END_TOKEN_ID,
    QWEN36_VISION_START_TOKEN_ID, VISION_FLAG_USE_POSTSHUFFLE_NORM, VISION_LAYER_GLOBAL,
    VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::forward_oracle::{
    cosine_similarity_f32, quantize_matrix_symmetric_i8, quantize_row_symmetric_i8,
};
use saebyeok_core::vision::{
    compute_vision_2d_rope_cos_sin, forward_vision_oracle_f32, gelu_exact_f32,
    gelu_pytorch_tanh_f32, preprocess_image_to_patches, PreprocessedVisionPatches, RgbImage,
    VisionOracleConfig, VisionOracleWeights, VISION_LAYERNORM_EPS, VISION_ROPE_THETA,
};
use saebyeok_cortex_gpu::vision_ptx::{
    BUILTIN_VISION_BATCHED_PTX_MODULES, BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
    BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID, BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
    BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
};
use saebyeok_cortex_gpu::{
    load_builtin_vision_kernels, unreleased_vision_runtime_drop_count, CortexBackendKind,
    CortexError, CortexPipelineConfig, CudaDriverCortex, HotCortexPort, KernelArg,
    KernelLaunchSpec, SimHotCortex, VisionGpuModelRuntime, BUILTIN_GEGLU_F32_MODULE_ID,
    BUILTIN_HOT_PTX_MODULES, BUILTIN_LAYERNORM_F32_MODULE_ID, BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
    BUILTIN_VISION_EXTRA_PTX_MODULES, BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
    BUILTIN_VIS_GELU_ERF_F32_MODULE_ID, BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
    BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
};

fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

fn f32_to_le_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_f32_slice_le(src: &[f32], dst: &mut [u8]) {
    for (&v, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

fn read_f32_slice_le(src: &[u8], dst: &mut [f32]) {
    for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
        *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
}

fn le_bytes_to_f32(src: &[u8]) -> Vec<f32> {
    src.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn build_dhvis001_image(weights: &VisionOracleWeights, quantize_i8: bool) -> Vec<u8> {
    let cfg = weights.config;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let out_h = cfg.out_hidden_size;
    let patch_in = cfg.patch_input_dim();
    let merge_h = cfg.merger_hidden_dim();
    let merger_norm_dim = if cfg.use_postshuffle_norm { merge_h } else { h };

    struct Entry {
        layer_idx: u16,
        role: VisionTensorRole,
        dtype: HotTensorDtype,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
        scales: Vec<u8>,
    }

    let mut entries: Vec<Entry> = Vec::with_capacity(9 + cfg.depth * 12);
    let push_f32 = |entries: &mut Vec<Entry>,
                    layer_idx: u16,
                    role: VisionTensorRole,
                    rows: usize,
                    cols: usize,
                    vals: &[f32]| {
        entries.push(Entry {
            layer_idx,
            role,
            dtype: HotTensorDtype::F32,
            rows: rows as u32,
            cols: cols as u32,
            data: f32_to_le_bytes(vals),
            scales: Vec::new(),
        });
    };
    let push_linear = |entries: &mut Vec<Entry>,
                       layer_idx: u16,
                       role: VisionTensorRole,
                       rows: usize,
                       cols: usize,
                       vals: &[f32]| {
        if quantize_i8 {
            let (q, scales) = quantize_matrix_symmetric_i8(vals, rows, cols);
            entries.push(Entry {
                layer_idx,
                role,
                dtype: HotTensorDtype::I8RowScale,
                rows: rows as u32,
                cols: cols as u32,
                data: q.into_iter().map(|v| v as u8).collect(),
                scales: f32_to_le_bytes(&scales),
            });
        } else {
            push_f32(entries, layer_idx, role, rows, cols, vals);
        }
    };

    push_linear(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjWeight,
        h,
        patch_in,
        &weights.patch_embed_proj_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjBias,
        1,
        h,
        &weights.patch_embed_proj_bias,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PosEmbedWeight,
        cfg.num_position_embeddings,
        h,
        &weights.pos_embed_weight,
    );
    for (idx, blk) in weights.blocks.iter().enumerate() {
        let l = idx as u16;
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm1Weight, 1, h, &blk.norm1_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm1Bias, 1, h, &blk.norm1_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockAttnQkvWeight, 3 * h, h, &blk.attn_qkv_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockAttnQkvBias, 1, 3 * h, &blk.attn_qkv_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockAttnProjWeight, h, h, &blk.attn_proj_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockAttnProjBias, 1, h, &blk.attn_proj_bias);
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm2Weight, 1, h, &blk.norm2_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm2Bias, 1, h, &blk.norm2_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockMlpFc1Weight, inter, h, &blk.mlp_fc1_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockMlpFc1Bias, 1, inter, &blk.mlp_fc1_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockMlpFc2Weight, h, inter, &blk.mlp_fc2_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockMlpFc2Bias, 1, h, &blk.mlp_fc2_bias);
    }
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerNormWeight,
        1,
        merger_norm_dim,
        &weights.merger_norm_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerNormBias,
        1,
        merger_norm_dim,
        &weights.merger_norm_bias,
    );
    push_linear(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc1Weight,
        merge_h,
        merge_h,
        &weights.merger_fc1_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc1Bias,
        1,
        merge_h,
        &weights.merger_fc1_bias,
    );
    push_linear(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc2Weight,
        out_h,
        merge_h,
        &weights.merger_fc2_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc2Bias,
        1,
        out_h,
        &weights.merger_fc2_bias,
    );

    let flags = if cfg.use_postshuffle_norm {
        VISION_FLAG_USE_POSTSHUFFLE_NORM
    } else {
        0
    };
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
        entries.len() as u32,
    );

    let mut payload_offset = align_up_64(
        VISION_WEIGHTS_HEADER_SIZE + entries.len() * VISION_TENSOR_DESCRIPTOR_SIZE,
    );
    let mut descs = Vec::with_capacity(entries.len());
    for e in &entries {
        let data_off = payload_offset;
        payload_offset = align_up_64(data_off + e.data.len());
        let (scale_off, scale_len) = if e.scales.is_empty() {
            (0usize, 0usize)
        } else {
            let s_off = payload_offset;
            payload_offset = align_up_64(s_off + e.scales.len());
            (s_off, e.scales.len())
        };
        let mut combined = Vec::with_capacity(e.data.len() + e.scales.len());
        combined.extend_from_slice(&e.data);
        combined.extend_from_slice(&e.scales);
        let crc = crc32c(&combined);
        descs.push(VisionTensorDescriptor::new(
            e.layer_idx,
            e.role,
            e.dtype,
            e.rows,
            e.cols,
            data_off as u64,
            e.data.len() as u64,
            scale_off as u64,
            scale_len as u64,
            crc,
        ));
    }

    let mut image = vec![0u8; payload_offset];
    image[..VISION_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = VISION_WEIGHTS_HEADER_SIZE + i * VISION_TENSOR_DESCRIPTOR_SIZE;
        image[off..off + VISION_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
        let e = &entries[i];
        let d_off = d.data_offset as usize;
        image[d_off..d_off + e.data.len()].copy_from_slice(&e.data);
        if !e.scales.is_empty() {
            let s_off = d.scale_offset as usize;
            image[s_off..s_off + e.scales.len()].copy_from_slice(&e.scales);
        }
    }
    image
}

#[test]
fn test_v36_vision_ptx_gelu_and_bias_add_2d_numerical_and_bounds_parity() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_vision_kernels(&mut cortex).expect("load builtin vision kernels");

    // Dense [-20.0, 20.0] sweep including boundary points, +/-10 saturation thresholds, -0.0, 0.0.
    let mut xs: Vec<f32> = (-200..=200).map(|k| (k as f32) * 0.1).collect();
    xs.extend_from_slice(&[
        -20.0, -15.5, -10.001, -10.0, -9.999, -1e-5, -0.0, 0.0, 1e-5, 9.999, 10.0, 10.001, 15.5,
        20.0,
    ]);
    let len = xs.len();
    let bytes = len * 4;
    let buf = cortex.alloc_device_buffer(bytes).expect("alloc gelu buf");

    // 1. saebyeok_vis_gelu_tanh_inplace_f32 vs gelu_pytorch_tanh_f32 (<= 1e-5)
    cortex
        .upload_device_buffer(buf, 0, &f32_to_le_bytes(&xs))
        .expect("upload tanh input");
    let spec_tanh = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        (len as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &spec_tanh,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: 0,
                },
                KernelArg::U32(len as u32),
            ],
        )
        .expect("launch vis gelu tanh");
    let mut out_raw = vec![0u8; bytes];
    cortex
        .download_device_buffer(buf, 0, &mut out_raw)
        .expect("download tanh output");
    let got_tanh = le_bytes_to_f32(&out_raw);
    let mut max_err_tanh = 0.0f32;
    for (&x, &got) in xs.iter().zip(got_tanh.iter()) {
        assert!(got.is_finite(), "tanh gelu produced non-finite for x={x}");
        let exp = gelu_pytorch_tanh_f32(x);
        max_err_tanh = max_err_tanh.max((got - exp).abs());
    }
    assert!(
        max_err_tanh <= 1e-5,
        "saebyeok_vis_gelu_tanh_inplace_f32 max_err {max_err_tanh} > 1e-5"
    );

    // 2. saebyeok_vis_gelu_erf_inplace_f32 vs gelu_exact_f32 (<= 1e-5)
    cortex
        .upload_device_buffer(buf, 0, &f32_to_le_bytes(&xs))
        .expect("upload erf input");
    let spec_erf = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        (len as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &spec_erf,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: 0,
                },
                KernelArg::U32(len as u32),
            ],
        )
        .expect("launch vis gelu erf");
    cortex
        .download_device_buffer(buf, 0, &mut out_raw)
        .expect("download erf output");
    let got_erf = le_bytes_to_f32(&out_raw);
    let mut max_err_erf = 0.0f32;
    for (&x, &got) in xs.iter().zip(got_erf.iter()) {
        assert!(got.is_finite(), "erf gelu produced non-finite for x={x}");
        let exp = gelu_exact_f32(x);
        max_err_erf = max_err_erf.max((got - exp).abs());
    }
    assert!(
        max_err_erf <= 1e-5,
        "saebyeok_vis_gelu_erf_inplace_f32 max_err {max_err_erf} > 1e-5"
    );

    // 3. saebyeok_vis_bias_add_2d_f32 single-launch 2D row-broadcast parity
    let num_rows = 13usize;
    let cols = 37usize;
    let total = num_rows * cols;
    let mat: Vec<f32> = (0..total)
        .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.25)
        .collect();
    let bias: Vec<f32> = (0..cols)
        .map(|c| (((c * 11 + 3) % 41) as f32 - 20.0) * 0.125)
        .collect();
    let mat_buf = cortex.alloc_device_buffer(total * 4).expect("alloc mat");
    let bias_buf = cortex.alloc_device_buffer(cols * 4).expect("alloc bias");
    cortex
        .upload_device_buffer(mat_buf, 0, &f32_to_le_bytes(&mat))
        .expect("upload mat");
    cortex
        .upload_device_buffer(bias_buf, 0, &f32_to_le_bytes(&bias))
        .expect("upload bias");
    let spec_bias = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
        (total as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &spec_bias,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: mat_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: bias_buf,
                    byte_offset: 0,
                },
                KernelArg::U32(num_rows as u32),
                KernelArg::U32(cols as u32),
            ],
        )
        .expect("launch vis bias add 2d");
    let mut mat_raw = vec![0u8; total * 4];
    cortex
        .download_device_buffer(mat_buf, 0, &mut mat_raw)
        .expect("download biased mat");
    let got_mat = le_bytes_to_f32(&mat_raw);
    let mut max_err_bias = 0.0f32;
    for r in 0..num_rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let exp = mat[idx] + bias[c];
            max_err_bias = max_err_bias.max((got_mat[idx] - exp).abs());
        }
    }
    assert!(
        max_err_bias <= 1e-6,
        "saebyeok_vis_bias_add_2d_f32 max_err {max_err_bias} > 1e-6"
    );

    // 4. Negative fail-closed contract checks (zero len, read-only target, OOB)
    assert_eq!(
        cortex.launch_kernel_with_args(
            &spec_tanh,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: 0,
                },
                KernelArg::U32(0),
            ],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert!(cortex
        .launch_kernel_with_args(
            &spec_erf,
            &[KernelArg::LayerActIn { layer_idx: 0 }, KernelArg::U32(4)],
        )
        .is_err());
    assert!(matches!(
        cortex.launch_kernel_with_args(
            &spec_bias,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: mat_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: bias_buf,
                    byte_offset: 0,
                },
                KernelArg::U32((num_rows + 1) as u32),
                KernelArg::U32(cols as u32),
            ],
        ),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));

    cortex.free_device_buffer(buf).expect("free gelu buf");
    cortex.free_device_buffer(mat_buf).expect("free mat buf");
    cortex.free_device_buffer(bias_buf).expect("free bias buf");
    assert_eq!(
        cortex.allocated_device_bytes(),
        0,
        "all temporary test buffers must release to 0 B"
    );
}

#[test]
fn test_v36_batched_27l_vit_oracle_parity_both_norm_modes_zero_leak_and_zero_spill() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    let unreleased_before = unreleased_vision_runtime_drop_count();

    let img = RgbImage::deterministic_test_pattern(16, 16, 29);

    for (mode_idx, &use_postshuffle_norm) in [false, true].iter().enumerate() {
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
            use_postshuffle_norm,
        };
        let oracle_w = VisionOracleWeights::new_synthetic(cfg, 0x2026_3600 + mode_idx as u64);
        let oracle_out = forward_vision_oracle_f32(&oracle_w, &img).expect("FP32 vision oracle");
        let prep = preprocess_image_to_patches(
            &img,
            cfg.patch_size,
            cfg.temporal_patch_size,
            cfg.spatial_merge_size,
        )
        .expect("preprocess image patches");

        // FP32 batched GPU-resident encode_patches vs FP32 oracle (<= 1e-4 max abs error)
        let vis_f32 = build_dhvis001_image(&oracle_w, false);
        let mut vis_rt =
            VisionGpuModelRuntime::load_from_bytes(&mut cortex, &vis_f32).expect("load F32 DHVIS");
        assert!(cortex.allocated_device_bytes() > 0);
        let gpu_out = vis_rt
            .encode_patches(&mut cortex, &prep)
            .expect("batched 27L ViT encode_patches");
        assert_eq!(gpu_out.merged_tokens, oracle_out.merged_tokens);
        assert_eq!(gpu_out.out_hidden_size, oracle_out.out_hidden_size);
        let mut max_abs_err = 0.0f32;
        for (&a, &b) in gpu_out
            .visual_embeds
            .iter()
            .zip(oracle_out.visual_embeds.iter())
        {
            assert!(a.is_finite());
            max_abs_err = max_abs_err.max((a - b).abs());
        }
        assert!(
            max_abs_err <= 1e-4,
            "use_postshuffle_norm={use_postshuffle_norm}: max_abs_err {max_abs_err} > 1e-4"
        );
        vis_rt.release(&mut cortex).expect("release F32 vis");
        assert_eq!(
            cortex.allocated_device_bytes(),
            0,
            "VRAM leak after F32 encode_patches + release (use_postshuffle_norm={use_postshuffle_norm})"
        );

        // Quantized I8RowScale batched GPU-resident encode_patches vs FP32 oracle (cosine >= 0.995)
        let vis_i8 = build_dhvis001_image(&oracle_w, true);
        let mut vis_rt_i8 =
            VisionGpuModelRuntime::load_from_bytes(&mut cortex, &vis_i8).expect("load I8 DHVIS");
        let gpu_i8_out = vis_rt_i8
            .encode_patches(&mut cortex, &prep)
            .expect("batched 27L ViT I8 encode_patches");
        let cos = cosine_similarity_f32(&gpu_i8_out.visual_embeds, &oracle_out.visual_embeds);
        assert!(
            cos >= 0.995,
            "use_postshuffle_norm={use_postshuffle_norm}: I8 cosine_sim {cos:.6} < 0.995"
        );
        vis_rt_i8.release(&mut cortex).expect("release I8 vis");
        assert_eq!(
            cortex.allocated_device_bytes(),
            0,
            "VRAM leak after I8 encode_patches + release (use_postshuffle_norm={use_postshuffle_norm})"
        );
    }
    assert_eq!(unreleased_vision_runtime_drop_count(), unreleased_before);

    // Verify dedicated vision PTX kernels were actively dispatched and legacy GeGLU workaround was NEVER used.
    assert!(
        cortex.module_launch_count(BUILTIN_VIS_GELU_TANH_F32_MODULE_ID) >= 27 * 4,
        "expected dedicated unary tanh-GELU launches across 27L ViT"
    );
    assert!(
        cortex.module_launch_count(BUILTIN_VIS_GELU_ERF_F32_MODULE_ID) >= 4,
        "expected dedicated unary erf-GELU launches for GPU-resident PatchMerger"
    );
    assert!(
        cortex.module_launch_count(BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID) >= (1 + 27 * 4 + 2) * 4,
        "expected single-launch 2D bias add across PatchEmbed, 27L ViT, and PatchMerger"
    );
    assert_eq!(
        cortex.module_launch_count(BUILTIN_GEGLU_F32_MODULE_ID),
        0,
        "legacy GeGLU + ones_off workaround must be completely retired from vision encode_patches"
    );

    // Verify all 7 dedicated + batched vision PTX modules are registered in BUILTIN_HOT_PTX_MODULES (self-verify audit table)
    // and every vision + hot PTX module passes the 0-spill <=128-reg gate.
    for &(mod_id, _, _) in BUILTIN_VISION_EXTRA_PTX_MODULES
        .iter()
        .chain(BUILTIN_VISION_BATCHED_PTX_MODULES.iter())
    {
        assert!(
            BUILTIN_HOT_PTX_MODULES.iter().any(|&(id, _, _)| id == mod_id),
            "{mod_id} must be registered in BUILTIN_HOT_PTX_MODULES for self-verify zero-spill audit"
        );
    }
    let audit_attrs = cortex
        .audit_hot_kernels_zero_spill()
        .expect("audit_hot_kernels_zero_spill must pass for all hot + vision PTX modules");
    assert!(audit_attrs.len() >= BUILTIN_HOT_PTX_MODULES.len() + 2);
    for &mod_id in &[
        BUILTIN_LAYERNORM_F32_MODULE_ID,
        BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
        BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
        BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
        BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
        BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
    ] {
        let attr = cortex
            .query_kernel_jit_attr(mod_id)
            .expect("query vision kernel jit attr");
        assert_eq!(attr.local_size_bytes, 0, "{mod_id} incurred local spill");
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "{mod_id} regs {} > {MAX_HOT_PTX_KERNEL_REGS}",
            attr.num_regs
        );
        assert!(
            attr.passes_zero_spill_gate(),
            "{mod_id} failed passes_zero_spill_gate()"
        );
    }

    // Verify single-launch batched ViT kernels were used across all 4 runs (2 norm modes x {F32, I8}).
    assert_eq!(
        cortex.module_launch_count(BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID),
        27 * 4,
        "expected exactly 1 QKV-split-RoPE-2D launch per ViT block"
    );
    assert_eq!(
        cortex.module_launch_count(BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID),
        27 * 4,
        "expected exactly 1 batched MHA launch per ViT block"
    );
    assert_eq!(
        cortex.module_launch_count(BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID),
        (1 + 27 * 4 + 2) * 2,
        "expected exactly 1 batched F32 GEMM launch per linear across both F32 runs"
    );
    assert_eq!(
        cortex.module_launch_count(BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID),
        (1 + 27 * 4 + 2) * 2,
        "expected exactly 1 batched DP4A GEMM launch per linear across both I8 runs"
    );
}

fn verify_batched_vit_parity_on_cortex(
    cortex: &mut dyn HotCortexPort,
    backend_label: &str,
    cfg: VisionOracleConfig,
    img: &RgbImage,
    seed: u64,
) {
    let oracle_w = VisionOracleWeights::new_synthetic(cfg, seed);
    let oracle_out = forward_vision_oracle_f32(&oracle_w, img).expect("FP32 vision oracle");
    let prep = preprocess_image_to_patches(
        img,
        cfg.patch_size,
        cfg.temporal_patch_size,
        cfg.spatial_merge_size,
    )
    .expect("preprocess image patches");

    let vis_f32 = build_dhvis001_image(&oracle_w, false);
    let mut vis_rt =
        VisionGpuModelRuntime::load_from_bytes(cortex, &vis_f32).expect("load F32 DHVIS");
    let gpu_out = vis_rt
        .encode_patches(cortex, &prep)
        .expect("encode_patches F32");
    assert_eq!(gpu_out.merged_tokens, oracle_out.merged_tokens);
    assert_eq!(gpu_out.out_hidden_size, oracle_out.out_hidden_size);
    let mut max_abs_err = 0.0f32;
    for (&a, &b) in gpu_out
        .visual_embeds
        .iter()
        .zip(oracle_out.visual_embeds.iter())
    {
        assert!(a.is_finite(), "{backend_label}: non-finite output {a}");
        max_abs_err = max_abs_err.max((a - b).abs());
    }
    println!(
        "[{backend_label}] seq_len={} head_dim={} depth={} F32 max_abs_diff={max_abs_err:.6e}",
        prep.seq_len,
        cfg.head_dim(),
        cfg.depth
    );
    assert!(
        max_abs_err <= 1e-4,
        "{backend_label} (seq_len={}, head_dim={}): F32 max_abs_err {max_abs_err} > 1e-4",
        prep.seq_len,
        cfg.head_dim()
    );
    vis_rt.release(cortex).expect("release F32 vis");

    let vis_i8 = build_dhvis001_image(&oracle_w, true);
    let mut vis_rt_i8 =
        VisionGpuModelRuntime::load_from_bytes(cortex, &vis_i8).expect("load I8 DHVIS");
    let gpu_i8_out = vis_rt_i8
        .encode_patches(cortex, &prep)
        .expect("encode_patches I8");
    let cos = cosine_similarity_f32(&gpu_i8_out.visual_embeds, &oracle_out.visual_embeds);
    println!(
        "[{backend_label}] seq_len={} head_dim={} depth={} I8 cosine_sim={cos:.6}",
        prep.seq_len,
        cfg.head_dim(),
        cfg.depth
    );
    assert!(
        cos >= 0.995,
        "{backend_label} (seq_len={}, head_dim={}): I8 cosine_sim {cos:.6} < 0.995",
        prep.seq_len,
        cfg.head_dim()
    );
    vis_rt_i8.release(cortex).expect("release I8 vis");
}

#[test]
fn test_v36_batched_vit_hd72_seq320_non_div8_and_hd_gt_128_fallback_sim_and_live_cuda() {
    // Case A: Non-power-of-two head_dim = 72 (not a multiple of 32!) + seq_len = 320 (320x256 @ patch=16).
    let cfg_hd72_seq320 = VisionOracleConfig {
        depth: 3,
        hidden_size: 288,
        num_heads: 4,
        intermediate_size: 576,
        out_hidden_size: 192,
        num_position_embeddings: 64,
        in_channels: 3,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        use_postshuffle_norm: false,
    };
    let img_320x256 = RgbImage::deterministic_test_pattern(320, 256, 73);

    // Case B: Non-divisible-by-8 seq_len = 12, merged_tokens = 3 (not divisible by 8!).
    let cfg_non_div8 = VisionOracleConfig {
        depth: 4,
        hidden_size: 216,
        num_heads: 3,
        intermediate_size: 304,
        out_hidden_size: 144,
        num_position_embeddings: 16,
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        use_postshuffle_norm: true,
    };
    let img_non_div8 = RgbImage::deterministic_test_pattern(24, 8, 41);

    // Case C: Fallback head_dim > 128 (`head_dim = 136`, `num_heads = 2`, `hidden_size = 272`).
    let cfg_hd136_fallback = VisionOracleConfig {
        depth: 2,
        hidden_size: 272,
        num_heads: 2,
        intermediate_size: 384,
        out_hidden_size: 128,
        num_position_embeddings: 16,
        in_channels: 3,
        patch_size: 8,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        use_postshuffle_norm: false,
    };
    let img_hd136 = RgbImage::deterministic_test_pattern(48, 32, 19);

    // 1. Verify on SimHotCortex
    {
        let mut sim = SimHotCortex::new(4).expect("open SimHotCortex");
        sim.wake_p0_if_needed().expect("wake sim P0");
        verify_batched_vit_parity_on_cortex(
            &mut sim,
            "SimHotCortex/hd72_seq320",
            cfg_hd72_seq320,
            &img_320x256,
            0x3600_0072,
        );
        verify_batched_vit_parity_on_cortex(
            &mut sim,
            "SimHotCortex/hd72_seq12_m3",
            cfg_non_div8,
            &img_non_div8,
            0x3600_0012,
        );
        let fallback_before = sim.module_launch_count(BUILTIN_VIT_MHA_STEP_F32_MODULE_ID);
        verify_batched_vit_parity_on_cortex(
            &mut sim,
            "SimHotCortex/hd136_fallback",
            cfg_hd136_fallback,
            &img_hd136,
            0x3600_0136,
        );
        assert!(
            sim.module_launch_count(BUILTIN_VIT_MHA_STEP_F32_MODULE_ID) > fallback_before,
            "head_dim > 128 must exercise fallback saebyeok_vit_mha_step_f32"
        );
        assert_eq!(sim.allocated_device_bytes(), 0);
    }

    // 2. Verify on live CUDA GPU (`CudaDriverCortex`) when available on host!
    let cfg_pipe = CortexPipelineConfig::default_for_layers(4).expect("pipeline cfg");
    if let Ok(mut cuda) = CudaDriverCortex::try_open_with_config(0, cfg_pipe) {
        assert_eq!(cuda.backend_kind(), CortexBackendKind::CudaDriver);
        cuda.wake_p0_if_needed().expect("wake CUDA P0");
        load_builtin_vision_kernels(&mut cuda).expect("load builtin vision kernels on CUDA");

        // Live GPU zero-spill & <= 128-reg hardware gate audit across all vision PTX kernels!
        let _ = cuda
            .audit_hot_kernels_zero_spill()
            .expect("live CUDA audit_hot_kernels_zero_spill must pass");
        for &(mod_id, _, entry_sym) in BUILTIN_VISION_EXTRA_PTX_MODULES
            .iter()
            .chain(BUILTIN_VISION_BATCHED_PTX_MODULES.iter())
        {
            let attr = cuda
                .query_kernel_jit_attr(mod_id)
                .expect("live CUDA query_kernel_jit_attr");
            println!(
                "[LiveCUDA JIT] {entry_sym} ({mod_id}): regs={} local_bytes={} shared_bytes={} max_threads={}",
                attr.num_regs,
                attr.local_size_bytes,
                attr.shared_size_bytes,
                attr.max_threads_per_block
            );
            assert_eq!(
                attr.local_size_bytes, 0,
                "live CUDA {mod_id} incurred local memory spill ({} B)",
                attr.local_size_bytes
            );
            assert!(
                attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
                "live CUDA {mod_id} used {} regs > {MAX_HOT_PTX_KERNEL_REGS}",
                attr.num_regs
            );
            assert!(attr.passes_zero_spill_gate());
        }

        verify_batched_vit_parity_on_cortex(
            &mut cuda,
            "LiveCUDA/hd72_seq320",
            cfg_hd72_seq320,
            &img_320x256,
            0x3600_0072,
        );
        verify_batched_vit_parity_on_cortex(
            &mut cuda,
            "LiveCUDA/hd72_seq12_m3",
            cfg_non_div8,
            &img_non_div8,
            0x3600_0012,
        );
        verify_batched_vit_parity_on_cortex(
            &mut cuda,
            "LiveCUDA/hd136_fallback",
            cfg_hd136_fallback,
            &img_hd136,
            0x3600_0136,
        );
        assert_eq!(cuda.allocated_device_bytes(), 0);
    }
}

#[test]
fn test_v36_batched_ptx_direct_kernel_edge_cases_sim_and_live_cuda() {
    fn run_direct_edge_cases(cortex: &mut dyn HotCortexPort, label: &str) {
        cortex.wake_p0_if_needed().expect("wake P0");
        load_builtin_vision_kernels(cortex).expect("load builtin vision kernels");

        // 1. Direct F32 batched GEMM with odd cols=37 (scalar branch) and aligned cols=64 (v4 branch),
        //    and non-divisible-by-8 num_rows = 13 (2 M=8 tiles: 8 + 5).
        for &(rows, cols, num_rows) in &[(19usize, 37usize, 13usize), (72usize, 64usize, 9usize)] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.05)
                .collect();
            let x: Vec<f32> = (0..num_rows * cols)
                .map(|i| (((i * 13 + 7) % 71) as f32 - 35.0) * 0.05)
                .collect();
            let w_buf = cortex.alloc_device_buffer(w.len() * 4).expect("alloc w");
            let x_buf = cortex.alloc_device_buffer(x.len() * 4).expect("alloc x");
            let o_buf = cortex
                .alloc_device_buffer(num_rows * rows * 4)
                .expect("alloc o");
            cortex
                .upload_device_buffer(w_buf, 0, &f32_to_le_bytes(&w))
                .expect("upload w");
            cortex
                .upload_device_buffer(x_buf, 0, &f32_to_le_bytes(&x))
                .expect("upload x");

            let warps_per_block = 4u32;
            let row_blocks = (rows as u32).div_ceil(warps_per_block);
            let num_tiles = (num_rows as u32).div_ceil(8);
            let spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
                num_tiles * row_blocks,
                warps_per_block * 32,
                0,
            );
            cortex
                .launch_kernel_with_args(
                    &spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: x_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: o_buf,
                            byte_offset: 0,
                        },
                        KernelArg::U32(rows as u32),
                        KernelArg::U32(cols as u32),
                        KernelArg::U32(num_rows as u32),
                        KernelArg::U32(cols as u32),
                        KernelArg::U32(rows as u32),
                    ],
                )
                .expect("launch vis f32 gemm batched");
            let mut raw = vec![0u8; num_rows * rows * 4];
            cortex
                .download_device_buffer(o_buf, 0, &mut raw)
                .expect("download o");
            let got = le_bytes_to_f32(&raw);
            let mut max_diff = 0.0f32;
            for t in 0..num_rows {
                for r in 0..rows {
                    let mut exp = 0.0f64;
                    for c in 0..cols {
                        exp += f64::from(w[r * cols + c]) * f64::from(x[t * cols + c]);
                    }
                    max_diff = max_diff.max((got[t * rows + r] - (exp as f32)).abs());
                }
            }
            assert!(
                max_diff <= 1e-5,
                "{label} F32 GEMM ({rows}x{cols}, M={num_rows}) max_diff {max_diff} > 1e-5"
            );
            cortex.free_device_buffer(w_buf).expect("free w");
            cortex.free_device_buffer(x_buf).expect("free x");
            cortex.free_device_buffer(o_buf).expect("free o");
        }

        // 2. Direct DP4A batched GEMM with cols=36 (non-multiple-of-16 scalar4 branch) & cols=64 (v4 branch),
        //    and non-divisible-by-8 num_rows = 11 (2 M=8 tiles: 8 + 3) and num_rows = 1.
        for &(rows, cols, num_rows) in &[(23usize, 36usize, 11usize), (68usize, 64usize, 1usize)] {
            let w_f32: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 29 + 11) % 101) as f32 - 50.0) * 0.04)
                .collect();
            let (w_i8, w_scales) = quantize_matrix_symmetric_i8(&w_f32, rows, cols);
            let x_i8: Vec<i8> = (0..num_rows * cols)
                .map(|i| (((i * 19 + 5) % 121) as i32 - 60) as i8)
                .collect();
            let x_scales: Vec<f32> = (0..num_rows).map(|t| 0.02 + (t as f32) * 0.003).collect();

            let w_bytes: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
            let x_bytes: Vec<u8> = x_i8.iter().map(|&v| v as u8).collect();
            let w_buf = cortex.alloc_device_buffer(w_bytes.len()).expect("alloc w");
            let ws_buf = cortex
                .alloc_device_buffer(w_scales.len() * 4)
                .expect("alloc ws");
            let x_buf = cortex.alloc_device_buffer(x_bytes.len()).expect("alloc x");
            let xs_buf = cortex
                .alloc_device_buffer(x_scales.len() * 4)
                .expect("alloc xs");
            let o_buf = cortex
                .alloc_device_buffer(num_rows * rows * 4)
                .expect("alloc o");

            cortex.upload_device_buffer(w_buf, 0, &w_bytes).expect("up w");
            cortex
                .upload_device_buffer(ws_buf, 0, &f32_to_le_bytes(&w_scales))
                .expect("up ws");
            cortex.upload_device_buffer(x_buf, 0, &x_bytes).expect("up x");
            cortex
                .upload_device_buffer(xs_buf, 0, &f32_to_le_bytes(&x_scales))
                .expect("up xs");

            let warps_per_block = 4u32;
            let row_blocks = (rows as u32).div_ceil(warps_per_block);
            let num_tiles = (num_rows as u32).div_ceil(8);
            let spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
                num_tiles * row_blocks,
                warps_per_block * 32,
                0,
            );
            cortex
                .launch_kernel_with_args(
                    &spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: ws_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: x_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: xs_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: o_buf,
                            byte_offset: 0,
                        },
                        KernelArg::U32(rows as u32),
                        KernelArg::U32(cols as u32),
                        KernelArg::U32(num_rows as u32),
                        KernelArg::U32(cols as u32),
                        KernelArg::U32(rows as u32),
                    ],
                )
                .expect("launch vis dp4a gemm batched");
            let mut raw = vec![0u8; num_rows * rows * 4];
            cortex
                .download_device_buffer(o_buf, 0, &mut raw)
                .expect("download o");
            let got = le_bytes_to_f32(&raw);
            let mut max_diff = 0.0f32;
            for t in 0..num_rows {
                for r in 0..rows {
                    let mut acc: i32 = 0;
                    for c in 0..cols {
                        acc += i32::from(w_i8[r * cols + c]) * i32::from(x_i8[t * cols + c]);
                    }
                    let exp = (acc as f32) * (w_scales[r] * x_scales[t]);
                    max_diff = max_diff.max((got[t * rows + r] - exp).abs());
                }
            }
            assert!(
                max_diff <= 1e-5,
                "{label} DP4A GEMM ({rows}x{cols}, M={num_rows}) max_diff {max_diff} > 1e-5"
            );
            cortex.free_device_buffer(w_buf).expect("free w");
            cortex.free_device_buffer(ws_buf).expect("free ws");
            cortex.free_device_buffer(x_buf).expect("free x");
            cortex.free_device_buffer(xs_buf).expect("free xs");
            cortex.free_device_buffer(o_buf).expect("free o");
        }
        assert_eq!(cortex.allocated_device_bytes(), 0);
    }

    let mut sim = SimHotCortex::new(4).expect("open sim");
    run_direct_edge_cases(&mut sim, "SimHotCortex");

    let cfg_pipe = CortexPipelineConfig::default_for_layers(4).expect("pipeline cfg");
    if let Ok(mut cuda) = CudaDriverCortex::try_open_with_config(0, cfg_pipe) {
        run_direct_edge_cases(&mut cuda, "LiveCUDA");
    }
}

/// Fast `27L` `DHVIS001` builder that synthesizes 1 full-dimension Qwen3.6 block (`H=1152`,
/// `heads=16`, `head_dim=72`, `inter=4304`) and replicates its serialized payload across all `depth`
/// layers so realistic `27L` GPU benchmarks build in `< 0.5s` instead of `> 60s` on CPU.
fn build_fast_repeated_dhvis001_image(
    cfg: VisionOracleConfig,
    seed: u64,
    quantize_i8: bool,
) -> Vec<u8> {
    let mut cfg_1l = cfg;
    cfg_1l.depth = 1;
    let w1 = VisionOracleWeights::new_synthetic(cfg_1l, seed);
    let blk0 = w1.blocks[0].clone();
    let full_w = VisionOracleWeights {
        config: cfg,
        patch_embed_proj_weight: w1.patch_embed_proj_weight,
        patch_embed_proj_bias: w1.patch_embed_proj_bias,
        pos_embed_weight: w1.pos_embed_weight,
        blocks: (0..cfg.depth).map(|_| blk0.clone()).collect(),
        merger_norm_weight: w1.merger_norm_weight,
        merger_norm_bias: w1.merger_norm_bias,
        merger_fc1_weight: w1.merger_fc1_weight,
        merger_fc1_bias: w1.merger_fc1_bias,
        merger_fc2_weight: w1.merger_fc2_weight,
        merger_fc2_bias: w1.merger_fc2_bias,
    };
    build_dhvis001_image(&full_w, quantize_i8)
}

/// Measure the pre-Wave-2B2 legacy per-patch synchronous host-GPU roundtrip `I8RowScale` ViT
/// execution time across `depth` full-dimension Qwen3.6 blocks (`H=1152`, `heads=16`,
/// `head_dim=72`, `inter=4304`, `seq_len=320`) on live `CudaDriverCortex`.
fn measure_legacy_per_patch_sync_vit_i8_ms(
    cortex: &mut dyn HotCortexPort,
    cfg: VisionOracleConfig,
    prep: &PreprocessedVisionPatches,
) -> Result<f64, CortexError> {
    load_builtin_vision_kernels(cortex)?;
    let seq_len = prep.seq_len;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let num_heads = cfg.num_heads;
    let head_dim = cfg.head_dim();
    let half = head_dim / 2;
    let max_vec = inter.max(3 * h).max(prep.patch_dim).max(64);

    // Allocate compact weight buffer holding 1 block of I8 weights + scales + LayerNorm params.
    let qkv_w_bytes = 3 * h * h;
    let qkv_s_bytes = 3 * h * 4;
    let proj_w_bytes = h * h;
    let proj_s_bytes = h * 4;
    let fc1_w_bytes = inter * h;
    let fc1_s_bytes = inter * 4;
    let fc2_w_bytes = h * inter;
    let fc2_s_bytes = h * 4;
    let ln_bytes = h * 4;

    let mut w_cursor = 0usize;
    let mut span_w = |bytes: usize| -> usize {
        let off = w_cursor;
        w_cursor = align_up_64(off + bytes.max(64));
        off
    };
    let norm1_w_off = span_w(ln_bytes);
    let norm1_b_off = span_w(ln_bytes);
    let qkv_w_off = span_w(qkv_w_bytes);
    let qkv_s_off = span_w(qkv_s_bytes);
    let proj_w_off = span_w(proj_w_bytes);
    let proj_s_off = span_w(proj_s_bytes);
    let norm2_w_off = span_w(ln_bytes);
    let norm2_b_off = span_w(ln_bytes);
    let fc1_w_off = span_w(fc1_w_bytes);
    let fc1_s_off = span_w(fc1_s_bytes);
    let fc2_w_off = span_w(fc2_w_bytes);
    let fc2_s_off = span_w(fc2_s_bytes);

    let w_buf = cortex.alloc_device_buffer(w_cursor)?;
    let mut host_init = vec![1u8; w_cursor];
    let ones_f32 = f32_to_le_bytes(&vec![0.015625f32; inter]);
    host_init[norm1_w_off..norm1_w_off + ln_bytes].copy_from_slice(&ones_f32[..ln_bytes]);
    host_init[norm1_b_off..norm1_b_off + ln_bytes].fill(0);
    host_init[qkv_s_off..qkv_s_off + qkv_s_bytes].copy_from_slice(&ones_f32[..qkv_s_bytes]);
    host_init[proj_s_off..proj_s_off + proj_s_bytes].copy_from_slice(&ones_f32[..proj_s_bytes]);
    host_init[norm2_w_off..norm2_w_off + ln_bytes].copy_from_slice(&ones_f32[..ln_bytes]);
    host_init[norm2_b_off..norm2_b_off + ln_bytes].fill(0);
    host_init[fc1_s_off..fc1_s_off + fc1_s_bytes].copy_from_slice(&ones_f32[..fc1_s_bytes]);
    host_init[fc2_s_off..fc2_s_off + fc2_s_bytes].copy_from_slice(&ones_f32[..fc2_s_bytes]);
    cortex.upload_device_buffer(w_buf, 0, &host_init)?;

    let mut s_cursor = 0usize;
    let mut span_s = |bytes: usize| -> usize {
        let off = s_cursor;
        s_cursor = align_up_64(off + bytes.max(64));
        off
    };
    let x_f32_off = span_s(max_vec * 4);
    let out_f32_off = span_s(max_vec * 4);
    let x_i8_off = span_s(max_vec);
    let rope_cos_off = span_s(half * 4);
    let rope_sin_off = span_s(half * 4);
    let q_all_off = span_s(seq_len * h * 4);
    let k_all_off = span_s(seq_len * h * 4);
    let v_all_off = span_s(seq_len * h * 4);
    let mha_scores_off = span_s(num_heads * seq_len * 4);
    let scratch_buf = match cortex.alloc_device_buffer(s_cursor) {
        Ok(id) => id,
        Err(e) => {
            let _ = cortex.free_device_buffer(w_buf);
            return Err(e);
        }
    };

    let run_res = (|| -> Result<f64, CortexError> {
        let (cos_tbl, sin_tbl) = compute_vision_2d_rope_cos_sin(
            head_dim,
            prep.grid_t,
            prep.grid_h,
            prep.grid_w,
            cfg.spatial_merge_size,
            VISION_ROPE_THETA,
        );
        let mut x = vec![0.125f32; seq_len * h];
        let mut norm_vec = vec![0.0f32; h];
        let mut tmp_vec = vec![0.0f32; max_vec];
        let mut mlp_hid = vec![0.0f32; inter];
        let mut host_i8 = vec![0i8; max_vec];
        let mut host_u8 = vec![0u8; max_vec];
        let mut host_bytes = vec![0u8; max_vec * 4];
        let h_bytes = h * 4;
        let half_bytes = half * 4;
        let rope_pairs = (num_heads * half) as u32;
        let rope_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
            rope_pairs.max(1).div_ceil(64),
            64,
            0,
        );
        let ln_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_LAYERNORM_F32_MODULE_ID, 1, 32, 0);
        let mha_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
            num_heads as u32,
            32,
            0,
        );

        let linear_sync = |cortex: &mut dyn HotCortexPort,
                           w_off: usize,
                           s_off: usize,
                           rows: usize,
                           cols: usize,
                           x_in: &[f32],
                           out_host: &mut [f32],
                           host_i8: &mut [i8],
                           host_u8: &mut [u8],
                           host_bytes: &mut [u8]|
         -> Result<(), CortexError> {
            let act_scale = quantize_row_symmetric_i8(&x_in[..cols], &mut host_i8[..cols]);
            for (dst, &q) in host_u8[..cols].iter_mut().zip(host_i8[..cols].iter()) {
                *dst = q as u8;
            }
            cortex.upload_device_buffer(scratch_buf, x_i8_off, &host_u8[..cols])?;
            let spec = KernelLaunchSpec::for_dp4a_gemv(rows as u32, 0);
            cortex.launch_kernel_with_args(
                &spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: w_buf,
                        byte_offset: w_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: w_buf,
                        byte_offset: s_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: x_i8_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: out_f32_off,
                    },
                    KernelArg::U32(rows as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::F32(act_scale),
                ],
            )?;
            cortex.download_device_buffer(scratch_buf, out_f32_off, &mut host_bytes[..rows * 4])?;
            read_f32_slice_le(&host_bytes[..rows * 4], &mut out_host[..rows]);
            Ok(())
        };

        let t0 = Instant::now();
        for _ in 0..cfg.depth {
            for t in 0..seq_len {
                write_f32_slice_le(&x[t * h..(t + 1) * h], &mut host_bytes[..h_bytes]);
                cortex.upload_device_buffer(scratch_buf, x_f32_off, &host_bytes[..h_bytes])?;
                cortex.launch_kernel_with_args(
                    &ln_spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: x_f32_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: norm1_w_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: norm1_b_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: out_f32_off,
                        },
                        KernelArg::U32(1),
                        KernelArg::U32(h as u32),
                        KernelArg::F32(VISION_LAYERNORM_EPS),
                    ],
                )?;
                cortex.download_device_buffer(scratch_buf, out_f32_off, &mut host_bytes[..h_bytes])?;
                read_f32_slice_le(&host_bytes[..h_bytes], &mut norm_vec);

                linear_sync(
                    cortex,
                    qkv_w_off,
                    qkv_s_off,
                    3 * h,
                    h,
                    &norm_vec,
                    &mut tmp_vec[..3 * h],
                    &mut host_i8,
                    &mut host_u8,
                    &mut host_bytes,
                )?;

                let tok_off = t * h_bytes;
                write_f32_slice_le(&tmp_vec[0..h], &mut host_bytes[..h_bytes]);
                cortex.upload_device_buffer(scratch_buf, q_all_off + tok_off, &host_bytes[..h_bytes])?;
                write_f32_slice_le(&tmp_vec[h..2 * h], &mut host_bytes[..h_bytes]);
                cortex.upload_device_buffer(scratch_buf, k_all_off + tok_off, &host_bytes[..h_bytes])?;
                write_f32_slice_le(&tmp_vec[2 * h..3 * h], &mut host_bytes[..h_bytes]);
                cortex.upload_device_buffer(scratch_buf, v_all_off + tok_off, &host_bytes[..h_bytes])?;

                write_f32_slice_le(&cos_tbl[t * half..(t + 1) * half], &mut host_bytes[..half_bytes]);
                cortex.upload_device_buffer(scratch_buf, rope_cos_off, &host_bytes[..half_bytes])?;
                write_f32_slice_le(&sin_tbl[t * half..(t + 1) * half], &mut host_bytes[..half_bytes]);
                cortex.upload_device_buffer(scratch_buf, rope_sin_off, &host_bytes[..half_bytes])?;

                for target_off in [q_all_off + tok_off, k_all_off + tok_off] {
                    cortex.launch_kernel_with_args(
                        &rope_spec,
                        &[
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: target_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: rope_cos_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: rope_sin_off,
                            },
                            KernelArg::U32(num_heads as u32),
                            KernelArg::U32(head_dim as u32),
                            KernelArg::U32(head_dim as u32),
                        ],
                    )?;
                }
            }

            for t in 0..seq_len {
                let tok_off = t * h_bytes;
                cortex.launch_kernel_with_args(
                    &mha_spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: q_all_off + tok_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: k_all_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: v_all_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: out_f32_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: mha_scores_off,
                        },
                        KernelArg::U32(seq_len as u32),
                        KernelArg::U32(num_heads as u32),
                        KernelArg::U32(head_dim as u32),
                    ],
                )?;
                cortex.download_device_buffer(scratch_buf, out_f32_off, &mut host_bytes[..h_bytes])?;
                read_f32_slice_le(&host_bytes[..h_bytes], &mut tmp_vec[..h]);

                linear_sync(
                    cortex,
                    proj_w_off,
                    proj_s_off,
                    h,
                    h,
                    &tmp_vec[..h],
                    &mut norm_vec,
                    &mut host_i8,
                    &mut host_u8,
                    &mut host_bytes,
                )?;
                let x_tok = &mut x[t * h..(t + 1) * h];
                for d in 0..h {
                    x_tok[d] += norm_vec[d];
                }

                write_f32_slice_le(x_tok, &mut host_bytes[..h_bytes]);
                cortex.upload_device_buffer(scratch_buf, x_f32_off, &host_bytes[..h_bytes])?;
                cortex.launch_kernel_with_args(
                    &ln_spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: x_f32_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: norm2_w_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: norm2_b_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: scratch_buf,
                            byte_offset: out_f32_off,
                        },
                        KernelArg::U32(1),
                        KernelArg::U32(h as u32),
                        KernelArg::F32(VISION_LAYERNORM_EPS),
                    ],
                )?;
                cortex.download_device_buffer(scratch_buf, out_f32_off, &mut host_bytes[..h_bytes])?;
                read_f32_slice_le(&host_bytes[..h_bytes], &mut norm_vec);

                linear_sync(
                    cortex,
                    fc1_w_off,
                    fc1_s_off,
                    inter,
                    h,
                    &norm_vec,
                    &mut mlp_hid,
                    &mut host_i8,
                    &mut host_u8,
                    &mut host_bytes,
                )?;
                for v in &mut mlp_hid {
                    *v = gelu_pytorch_tanh_f32(*v);
                }
                linear_sync(
                    cortex,
                    fc2_w_off,
                    fc2_s_off,
                    h,
                    inter,
                    &mlp_hid,
                    &mut norm_vec,
                    &mut host_i8,
                    &mut host_u8,
                    &mut host_bytes,
                )?;
                for d in 0..h {
                    x_tok[d] += norm_vec[d];
                }
            }
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    })();

    let _ = cortex.free_device_buffer(scratch_buf);
    let _ = cortex.free_device_buffer(w_buf);
    run_res
}

#[test]
fn test_v36_live_cuda_27l_qwen36_vit_320x256_benchmark_and_parity() {
    let mut cfg_2l = VisionOracleConfig::qwen36_27l();
    cfg_2l.depth = 2;
    let img = RgbImage::deterministic_test_pattern(320, 256, 2026);

    // 1. Full Qwen3.6 geometry (H=1152, heads=16, head_dim=72, inter=4304, out_h=2048, seq_len=320)
    //    exact CPU reference oracle parity (`<= 1e-4`) on SimHotCortex (and LiveCUDA below).
    {
        let mut sim = SimHotCortex::new(4).expect("open sim");
        sim.wake_p0_if_needed().expect("wake sim P0");
        verify_batched_vit_parity_on_cortex(
            &mut sim,
            "SimHotCortex/qwen36_full_dim_seq320_2l",
            cfg_2l,
            &img,
            0x2026_1152,
        );
        assert_eq!(sim.allocated_device_bytes(), 0);
    }

    let cfg_pipe = CortexPipelineConfig::default_for_layers(4).expect("pipeline cfg");
    let Ok(mut cuda) = CudaDriverCortex::try_open_with_config(0, cfg_pipe) else {
        println!("[Skip] Live CUDA driver not present on this host; skipping 27L GPU benchmark.");
        return;
    };
    cuda.wake_p0_if_needed().expect("wake CUDA P0");

    verify_batched_vit_parity_on_cortex(
        &mut cuda,
        "LiveCUDA/qwen36_full_dim_seq320_2l",
        cfg_2l,
        &img,
        0x2026_1152,
    );

    // 2. Realistic full 27L Qwen3.6 ViT (`seq_len = 320`, `H = 1152`, `heads = 16`, `head_dim = 72`,
    //    `inter = 4304`, `out_h = 2048`) live GPU benchmark for both FP32 and I8RowScale (`dp4a`).
    let cfg_27l = VisionOracleConfig::qwen36_27l();
    assert_eq!(cfg_27l.depth, 27);
    let prep = preprocess_image_to_patches(
        &img,
        cfg_27l.patch_size,
        cfg_27l.temporal_patch_size,
        cfg_27l.spatial_merge_size,
    )
    .expect("preprocess 320x256 patches");
    assert_eq!(prep.seq_len, 320);

    // Measure before-optimization legacy per-patch sync latency on 3 full-dim layers (scaled 9x -> 27L).
    let mut cfg_3l = cfg_27l;
    cfg_3l.depth = 3;
    let legacy_3l_ms = measure_legacy_per_patch_sync_vit_i8_ms(&mut cuda, cfg_3l, &prep)
        .expect("measure legacy 3L per-patch sync");
    let legacy_27l_est_ms = legacy_3l_ms * 9.0;
    assert_eq!(cuda.allocated_device_bytes(), 0);

    let vis_f32 = build_fast_repeated_dhvis001_image(cfg_27l, 0x2026_0027, false);
    let ref_27l_f32_opt = match VisionGpuModelRuntime::load_from_bytes(&mut cuda, &vis_f32) {
        Ok(mut vis_rt_f32) => {
            let ref_27l_f32 = vis_rt_f32
                .encode_patches(&mut cuda, &prep)
                .expect("warmup 27L F32");
            let iters_f32 = 5usize;
            let t0_f32 = Instant::now();
            for _ in 0..iters_f32 {
                let out = vis_rt_f32
                    .encode_patches(&mut cuda, &prep)
                    .expect("bench 27L F32");
                assert_eq!(out.merged_tokens, 80);
            }
            let avg_f32_ms = t0_f32.elapsed().as_secs_f64() * 1000.0 / (iters_f32 as f64);
            println!(
                "[LiveCUDA 27L ViT 320x256 FP32] seq_len=320 merged=80 avg_latency_ms={avg_f32_ms:.3}"
            );
            vis_rt_f32.release(&mut cuda).expect("release 27L F32");
            assert_eq!(cuda.allocated_device_bytes(), 0);
            Some(ref_27l_f32)
        }
        Err(CortexError::CudaCallFailed { code: 2, .. }) => {
            println!(
                "[Skip 27L FP32] < 2 GiB free VRAM due to concurrent GPU tenant; proceeding with 27L I8RowScale benchmark."
            );
            assert_eq!(cuda.allocated_device_bytes(), 0);
            None
        }
        Err(e) => panic!("load 27L F32: {e:?}"),
    };

    let vis_i8 = build_fast_repeated_dhvis001_image(cfg_27l, 0x2026_0027, true);
    let mut vis_rt_i8 = match VisionGpuModelRuntime::load_from_bytes(&mut cuda, &vis_i8) {
        Ok(rt) => rt,
        Err(CortexError::CudaCallFailed { code: 2, .. }) => {
            println!("[Skip 27L I8RowScale] < 512 MiB free VRAM due to concurrent GPU tenant.");
            assert_eq!(cuda.allocated_device_bytes(), 0);
            return;
        }
        Err(e) => panic!("load 27L I8: {e:?}"),
    };
    let warm_i8 = vis_rt_i8
        .encode_patches(&mut cuda, &prep)
        .expect("warmup 27L I8");
    let iters_i8 = 10usize;
    let t0_i8 = Instant::now();
    for _ in 0..iters_i8 {
        let out = vis_rt_i8
            .encode_patches(&mut cuda, &prep)
            .expect("bench 27L I8");
        assert_eq!(out.merged_tokens, 80);
    }
    let avg_i8_ms = t0_i8.elapsed().as_secs_f64() * 1000.0 / (iters_i8 as f64);
    let speedup_x = legacy_27l_est_ms / avg_i8_ms.max(1e-6);
    println!(
        "[LiveCUDA 27L ViT 320x256 Before/After] legacy_3l_ms={legacy_3l_ms:.2} legacy_27l_ms={legacy_27l_est_ms:.2} batched_27l_i8_ms={avg_i8_ms:.3} speedup={speedup_x:.2}x"
    );
    if let Some(ref_27l_f32) = ref_27l_f32_opt {
        let cos_27l = cosine_similarity_f32(&warm_i8.visual_embeds, &ref_27l_f32.visual_embeds);
        println!(
            "[LiveCUDA 27L ViT 320x256 I8RowScale] seq_len=320 merged=80 avg_latency_ms={avg_i8_ms:.3} cosine_vs_f32={cos_27l:.6}"
        );
        assert!(
            cos_27l >= 0.995,
            "27L I8RowScale live CUDA cosine_vs_f32 {cos_27l:.6} < 0.995"
        );
    } else {
        println!(
            "[LiveCUDA 27L ViT 320x256 I8RowScale] seq_len=320 merged=80 avg_latency_ms={avg_i8_ms:.3}"
        );
    }
    assert!(
        speedup_x > 10.0,
        "expected batched GPU-resident 27L ViT speedup > 10x over per-patch sync, got {speedup_x:.2}x"
    );
    vis_rt_i8.release(&mut cuda).expect("release 27L I8");
    assert_eq!(cuda.allocated_device_bytes(), 0);
}
