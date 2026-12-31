// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! End-to-end integration verification suite for SAEBYEOK v3.5/v3.6 GPU PTX (`saebyeok-cortex-gpu`):
//! - PTX JIT `0-Spill` (`local_size_bytes == 0`, `num_regs <= 128`) & `SOL%` roofline hard gate
//! - Planar `RHT_INT8` Walsh-Hadamard KV cache (`D in {64, 128, 256, 512}`, `-74.6%` VRAM at `D=256`,
//!   cosine `> 0.999`, `|x| >= 2^119` extreme-exponent guard, `NaN`/`scale==0` atomic `F32` fallback,
//!   and `PrefixStateSnapshot` CRC32C round-trip in both `RhtInt8` and `F32` modes)
//! - Fused trunk epilogues (`ResidualAdd -> RMSNorm -> Q8_1` & `SwiGLU -> Q8_1`) with `0`-ULP parity
//!   and `0`-LSB `Q24.40` downstream MoE parity (`M = 1..=4`)
//! - Pre-allocated `GpuParallelSampler` (`post_init_alloc_bytes == 0`, `T <= 1e-6` exact greedy
//!   lowest-index argmax parity, and `T > 0` `top_p`/`min_p`/penalties deterministic `xorshift64*`)
//! - `[G-OPT-4]` 16B-aligned `ld.global.v4.u32` 128-bit vector load vs `u32` fallback `0-ULP`/`0-LSB`
//!   parity on real CUDA PTX (`open_hot_cortex_auto(false, 4)`) + `SimHotCortex`, `[G-OPT-5]`
//!   leading `SharedExpert` stream overlap + `2 KiB + 4 B` `post_norm_i8` download parity, and
//!   `[G-OPT-7]` on-device `ZERO_F32` fast `reset_state`.

use std::time::Instant;

use saebyeok_contract::{
    compute_hot_tensor_payload_crc32c, GpuDeviceCaps, HotTensorDescriptor, HotTensorDtype,
    HotTensorRole, HotWeightsHeader, KvQuantMode, WeightQuantKind, HOT_LAYER_GLOBAL,
    HOT_PAYLOAD_ALIGN, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
    MAX_HOT_PTX_KERNEL_REGS, RHT_SUPPORTED_HEAD_DIMS,
};
use saebyeok_cortex_gpu::{
    compute_device_sol_report, f32_kv_token_bytes, gpu_sample_token_reference_f32,
    kv_mode_byte_savings_fraction, launch_fused_residual_rmsnorm_q8_1_f32,
    launch_fused_swiglu_q8_1_f32, launch_rht_kv_write_planar_i8_f32, launch_rht_transform_f32,
    load_builtin_hot_kernels, open_hot_cortex_auto, planar_rht_kv_token_bytes, q4_superblock_dp4a,
    CortexError, GpuParallelSampler, GpuSamplerParams, HotCortexPort, HotGpuModelRuntime,
    KernelArg, KernelLaunchSpec, SimHotCortex, BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
    BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
    BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID, BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
    BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID, BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
    BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID, BUILTIN_HOT_PTX_MODULES,
    BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID, BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
    BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID, BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
    BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID, BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
    BUILTIN_RHT_TRANSFORM_F32_MODULE_ID, BUILTIN_RMSNORM_F32_MODULE_ID,
    BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID, BUILTIN_SWIGLU_F32_MODULE_ID,
    BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID, Q8_1_BLOCK_BYTES, RHT_FALLBACK_SCALE_SENTINEL,
};

fn f32s_to_le(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_to_f32s(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn le_to_i64s(raw: &[u8]) -> Vec<i64> {
    raw.chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-18)
}

/// Deterministic minimal 1-layer pure-GQA hot model builder (`head_dim = 256`) for testing
/// `HotGpuModelRuntime` KV VRAM savings (`RhtInt8` vs `F32`) and `PrefixStateSnapshot` CRC32C.
fn build_minimal_gqa_hot_image(head_dim: usize, num_heads: usize, num_kv_heads: usize) -> Vec<u8> {
    build_minimal_gqa_hot_image_with_shared(head_dim, num_heads, num_kv_heads, false)
}

fn build_minimal_gqa_hot_image_with_shared(
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    with_shared_expert: bool,
) -> Vec<u8> {
    let h_dim = 64usize;
    let i_dim = 64usize;
    let vocab_size = 32usize;
    let experts = 2usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;

    struct Pending {
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
    }

    let det_vec = |seed: usize, len: usize, scale: f32| -> Vec<u8> {
        let mut vals = Vec::with_capacity(len);
        for i in 0..len {
            let v = (((seed * 37 + i * 19 + 7) % 101) as f32 - 50.0) * scale;
            vals.push(v);
        }
        f32s_to_le(&vals)
    };

    let mut pending: Vec<Pending> = Vec::new();
    let mut push = |layer_idx: u16,
                    role: HotTensorRole,
                    expert_id: u32,
                    rows: usize,
                    cols: usize,
                    seed: usize,
                    scale: f32| {
        pending.push(Pending {
            layer_idx,
            role,
            expert_id,
            rows: rows as u32,
            cols: cols as u32,
            data: det_vec(seed, rows * cols, scale),
        });
    };

    // Layer 0 (GQA): deltanet_stride = 1 makes layer 0 satisfy (0 + 1) % 1 == 0 -> GQA!
    push(0, HotTensorRole::LayerAttnNorm, 0, 1, h_dim, 1, 0.02);
    push(0, HotTensorRole::LayerPostAttnNorm, 0, 1, h_dim, 2, 0.02);
    push(0, HotTensorRole::GqaQProj, 0, gqa_attn_dim, h_dim, 3, 0.01);
    push(
        0,
        HotTensorRole::GqaQGateProj,
        0,
        gqa_attn_dim,
        h_dim,
        4,
        0.01,
    );
    push(0, HotTensorRole::GqaKProj, 0, gqa_kv_dim, h_dim, 5, 0.01);
    push(0, HotTensorRole::GqaVProj, 0, gqa_kv_dim, h_dim, 6, 0.01);
    push(0, HotTensorRole::GqaQNorm, 0, 1, head_dim, 7, 0.02);
    push(0, HotTensorRole::GqaKNorm, 0, 1, head_dim, 8, 0.02);
    push(0, HotTensorRole::GqaOProj, 0, h_dim, gqa_attn_dim, 9, 0.01);
    push(0, HotTensorRole::MoeRouterGate, 0, experts, h_dim, 10, 0.02);
    if with_shared_expert {
        push(0, HotTensorRole::SharedExpertGate, 0, i_dim, h_dim, 11, 0.01);
        push(0, HotTensorRole::SharedExpertUp, 0, i_dim, h_dim, 12, 0.01);
        push(0, HotTensorRole::SharedExpertDown, 0, h_dim, i_dim, 13, 0.01);
        push(
            0,
            HotTensorRole::SharedExpertScalarGate,
            0,
            1,
            h_dim,
            14,
            0.02,
        );
    }
    for e in 0..experts as u32 {
        push(
            0,
            HotTensorRole::HotExpertGate,
            e,
            i_dim,
            h_dim,
            20 + e as usize,
            0.01,
        );
        push(
            0,
            HotTensorRole::HotExpertUp,
            e,
            i_dim,
            h_dim,
            30 + e as usize,
            0.01,
        );
        push(
            0,
            HotTensorRole::HotExpertDown,
            e,
            h_dim,
            i_dim,
            40 + e as usize,
            0.01,
        );
    }
    // Global tensors (TokenEmbed last = Host-Tail)
    push(
        HOT_LAYER_GLOBAL,
        HotTensorRole::FinalNorm,
        0,
        1,
        h_dim,
        50,
        0.02,
    );
    push(
        HOT_LAYER_GLOBAL,
        HotTensorRole::LmHead,
        0,
        vocab_size,
        h_dim,
        51,
        0.01,
    );
    push(
        HOT_LAYER_GLOBAL,
        HotTensorRole::TokenEmbed,
        0,
        vocab_size,
        h_dim,
        52,
        0.02,
    );

    let align_up = |n: usize| (n + HOT_PAYLOAD_ALIGN - 1) & !(HOT_PAYLOAD_ALIGN - 1);
    let table_end = HOT_WEIGHTS_HEADER_SIZE + pending.len() * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut cursor = align_up(table_end);
    let mut descs = Vec::with_capacity(pending.len());
    let mut chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(pending.len());

    for p in pending {
        let off = cursor;
        let len = p.data.len();
        let crc = compute_hot_tensor_payload_crc32c(&p.data, &[]);
        descs.push(HotTensorDescriptor::new(
            p.layer_idx,
            p.role,
            HotTensorDtype::F32,
            p.expert_id,
            p.rows,
            p.cols,
            off as u64,
            len as u64,
            0,
            0,
            crc,
        ));
        chunks.push((off, p.data));
        cursor = align_up(off + len);
    }

    let mut image = vec![0u8; cursor];
    for (off, data) in chunks {
        image[off..off + data.len()].copy_from_slice(&data);
    }
    let header = HotWeightsHeader::new(
        vocab_size as u32,
        1, // num_layers
        1, // deltanet_stride -> layer 0 is GQA!
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        64, // rotary_dim
        2,  // delta_num_k_heads
        2,  // delta_num_v_heads
        32, // delta_head_dim
        4,  // conv_kernel_dim
        experts as u16,
        1,        // active_top_k
        10_000.0, // rope_theta
        1,        // rms_eps_micro (1e-6)
        descs.len() as u32,
    );
    image[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + i * HOT_TENSOR_DESCRIPTOR_SIZE;
        image[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    image
}

#[test]
fn test_v35_ptx_jit_zero_spill_gate_and_sol_report() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load all built-in + v3.5/v3.6 PTX kernels");

    // 1. Every single built-in + new v3.5/v3.6 hot PTX module MUST pass zero-spill & <=128-reg gate!
    let report = cortex
        .audit_hot_kernels_zero_spill()
        .expect("all built-in + v3.5/v3.6 PTX modules must pass 0-spill <=128-reg gate");
    assert!(report.len() >= BUILTIN_HOT_PTX_MODULES.len());
    for attr in &report {
        assert_eq!(
            attr.local_size_bytes, 0,
            "kernel '{}' incurred local spill {} B",
            attr.module_name, attr.local_size_bytes
        );
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "kernel '{}' regs {} > {}",
            attr.module_name, attr.num_regs, MAX_HOT_PTX_KERNEL_REGS
        );
        assert!(attr.max_threads_per_block > 0);
        assert!(attr.passes_zero_spill_gate());
    }

    for &mod_id in &[
        BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
        BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
        BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
        BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
        BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
        BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
    ] {
        let attr = cortex
            .query_kernel_jit_attr(mod_id)
            .expect("query v3.5 kernel jit attr");
        assert_eq!(attr.local_size_bytes, 0);
        assert!(attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS);
        assert!(attr.passes_zero_spill_gate());
    }

    // 2. Negative fail-closed check: PTX with `.local` spill MUST fail at load time!
    let mut bad_local = SimHotCortex::new(2).expect("open bad_local sim");
    let spilling_ptx = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry bad_spill_k() {\n\
    .local .align 4 .b8 __local_depot0[64];\n\
    ret;\n\
}\n\0";
    assert!(matches!(
        bad_local.load_module_image("bad_spill_mod", spilling_ptx, "bad_spill_k"),
        Err(CortexError::PtxKernelZeroSpillGateFailed {
            local_size_bytes: 64,
            ..
        })
    ));

    // 3. Negative fail-closed check: PTX exceeding 128 physical regs MUST fail at load time!
    let mut bad_regs = SimHotCortex::new(2).expect("open bad_regs sim");
    let bloated_ptx = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry bad_regs_k() {\n\
    .reg .b32 %r<260>;\n\
    ret;\n\
}\n\0";
    assert!(matches!(
        bad_regs.load_module_image("bad_regs_mod", bloated_ptx, "bad_regs_k"),
        Err(CortexError::PtxKernelZeroSpillGateFailed { num_regs, .. }) if num_regs > MAX_HOT_PTX_KERNEL_REGS
    ));

    // 4. `compute_device_sol_report` finite bounds + fail-closed zero on invalid elapsed_s.
    let caps = GpuDeviceCaps::simulated_default();
    let sol = compute_device_sol_report(&caps, 504_000_000, 1_000_000_000, 0.002);
    assert!(sol.achieved_gbps.is_finite() && sol.achieved_gbps > 0.0);
    assert!(sol.peak_bw_gbps.is_finite() && sol.peak_bw_gbps > 0.0);
    assert!(sol.peak_tflops.is_finite() && sol.peak_tflops > 0.0);
    assert!(sol.bw_sol_pct.is_finite() && sol.bw_sol_pct > 0.0 && sol.bw_sol_pct <= 100.0);
    assert!(sol.effective_sol_pct >= sol.bw_sol_pct);

    let zero_sol = compute_device_sol_report(&caps, 1_000_000, 1_000_000, 0.0);
    assert_eq!(zero_sol.effective_sol_pct, 0.0);
    let nan_sol = compute_device_sol_report(&caps, 1_000_000, 1_000_000, f64::NAN);
    assert_eq!(nan_sol.effective_sol_pct, 0.0);
}

#[test]
fn test_v35_rht_int8_kv_all_dims_extreme_fallback_and_snapshot_roundtrip() {
    // 1. Exact planar byte savings at D=256: 260 B vs 1024 B = -74.609%!
    let rht_b = planar_rht_kv_token_bytes(4, 256);
    let f32_b = f32_kv_token_bytes(4, 256);
    assert_eq!(rht_b, 4 * 260);
    assert_eq!(f32_b, 4 * 1024);
    let savings = kv_mode_byte_savings_fraction(KvQuantMode::RhtInt8, 256);
    assert!((savings - 0.74609375).abs() < 1e-6);

    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load kernels");

    // 2. Test all D in {64, 128, 256, 512}: rotated attention cosine > 0.999 vs exact F32 GQA!
    for &d in &RHT_SUPPORTED_HEAD_DIMS {
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let seq_len = 8usize;
        let q_len = num_heads * d;
        let kv_dim = num_kv_heads * d;

        let mut q_raw = vec![0.0f32; q_len];
        let mut q_gate = vec![0.0f32; q_len];
        let mut k_seq = vec![0.0f32; seq_len * kv_dim];
        let mut v_seq = vec![0.0f32; seq_len * kv_dim];
        for i in 0..q_len {
            q_raw[i] = (((i * 29 + 7) % 103) as f32 - 51.0) * 0.03;
            q_gate[i] = (((i * 13 + 5) % 41) as f32 - 20.0) * 0.05;
        }
        for i in 0..seq_len * kv_dim {
            k_seq[i] = (((i * 17 + 11) % 97) as f32 - 48.0) * 0.025;
            v_seq[i] = (((i * 23 + 3) % 89) as f32 - 44.0) * 0.025;
        }
        k_seq[5] = 18.0;
        k_seq[kv_dim + d - 1] = -14.5;
        v_seq[2 * kv_dim + 11] = 12.0;

        let buf_q_ref = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_qg = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_k_ref = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_v_ref = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_out_ref = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_sc = cortex.alloc_device_buffer(num_heads * seq_len * 4).unwrap();
        cortex
            .upload_device_buffer(buf_q_ref, 0, &f32s_to_le(&q_raw))
            .unwrap();
        cortex
            .upload_device_buffer(buf_qg, 0, &f32s_to_le(&q_gate))
            .unwrap();
        cortex
            .upload_device_buffer(buf_k_ref, 0, &f32s_to_le(&k_seq))
            .unwrap();
        cortex
            .upload_device_buffer(buf_v_ref, 0, &f32s_to_le(&v_seq))
            .unwrap();

        let ref_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
            num_heads as u32,
            32,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &ref_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_q_ref,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_qg,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_k_ref,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_v_ref,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_out_ref,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_sc,
                        byte_offset: 0,
                    },
                    KernelArg::U32(seq_len as u32),
                    KernelArg::U32(num_heads as u32),
                    KernelArg::U32(num_kv_heads as u32),
                    KernelArg::U32(d as u32),
                    KernelArg::U32(kv_dim as u32),
                ],
            )
            .expect("launch F32 GQA ref");
        let mut raw_ref = vec![0u8; q_len * 4];
        cortex
            .download_device_buffer(buf_out_ref, 0, &mut raw_ref)
            .unwrap();
        let out_ref = le_to_f32s(&raw_ref);

        let buf_q_rot = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_k_codes = cortex.alloc_device_buffer(seq_len * kv_dim).unwrap();
        let buf_k_scales = cortex.alloc_device_buffer(seq_len * num_kv_heads * 4).unwrap();
        let buf_k_fb = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_v_codes = cortex.alloc_device_buffer(seq_len * kv_dim).unwrap();
        let buf_v_scales = cortex.alloc_device_buffer(seq_len * num_kv_heads * 4).unwrap();
        let buf_v_fb = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_out_rht = cortex.alloc_device_buffer(q_len * 4).unwrap();

        launch_rht_transform_f32(
            &mut cortex,
            buf_q_ref,
            0,
            buf_q_rot,
            0,
            num_heads,
            d,
            false,
            0,
        )
        .expect("forward RHT Q");
        for t in 0..seq_len {
            let off = t * kv_dim * 4;
            launch_rht_kv_write_planar_i8_f32(
                &mut cortex,
                buf_k_ref,
                off,
                buf_k_codes,
                0,
                buf_k_scales,
                0,
                buf_k_fb,
                0,
                t,
                num_kv_heads,
                d,
                seq_len,
                0,
            )
            .expect("write planar RHT K");
            launch_rht_kv_write_planar_i8_f32(
                &mut cortex,
                buf_v_ref,
                off,
                buf_v_codes,
                0,
                buf_v_scales,
                0,
                buf_v_fb,
                0,
                t,
                num_kv_heads,
                d,
                seq_len,
                0,
            )
            .expect("write planar RHT V");
        }
        let rht_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
            num_heads as u32,
            32,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &rht_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_q_rot,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_qg,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_k_codes,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_k_scales,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_k_fb,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_v_codes,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_v_scales,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_v_fb,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_out_rht,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_sc,
                        byte_offset: 0,
                    },
                    KernelArg::U32(seq_len as u32),
                    KernelArg::U32(num_heads as u32),
                    KernelArg::U32(num_kv_heads as u32),
                    KernelArg::U32(d as u32),
                    KernelArg::U32((1u32 << 16) | (seq_len as u32)),
                ],
            )
            .expect("launch RHT_INT8 GQA");
        let mut raw_rht = vec![0u8; q_len * 4];
        cortex
            .download_device_buffer(buf_out_rht, 0, &mut raw_rht)
            .unwrap();
        let out_rht = le_to_f32s(&raw_rht);

        let cos = cosine_sim(&out_ref, &out_rht);
        assert!(
            cos > 0.999,
            "D={d}: RHT_INT8 attention cosine {cos} <= 0.999"
        );

        for b in [
            buf_q_ref,
            buf_qg,
            buf_k_ref,
            buf_v_ref,
            buf_out_ref,
            buf_sc,
            buf_q_rot,
            buf_k_codes,
            buf_k_scales,
            buf_k_fb,
            buf_v_codes,
            buf_v_scales,
            buf_v_fb,
            buf_out_rht,
        ] {
            cortex.free_device_buffer(b).unwrap();
        }
    }

    // 3. Extreme exponent `|x_i| >= 2^119` AND `NaN` / `scale == 0.0` atomic F32 fallback!
    let d = 64usize;
    let buf_in = cortex.alloc_device_buffer(d * 4).unwrap();
    let buf_out = cortex.alloc_device_buffer(d * 4).unwrap();
    let buf_codes = cortex.alloc_device_buffer(4 * d).unwrap();
    let buf_scales = cortex.alloc_device_buffer(4 * 4).unwrap();
    let buf_fb = cortex.alloc_device_buffer(4 * d * 4).unwrap();

    let mut ext_vec = vec![0.0f32; d];
    ext_vec[0] = 2.0f32.powi(119);
    ext_vec[31] = -1.5f32 * 2.0f32.powi(119);
    cortex
        .upload_device_buffer(buf_in, 0, &f32s_to_le(&ext_vec))
        .unwrap();
    launch_rht_transform_f32(&mut cortex, buf_in, 0, buf_out, 0, 1, d, false, 0).unwrap();
    let mut ext_rot_raw = vec![0u8; d * 4];
    cortex
        .download_device_buffer(buf_out, 0, &mut ext_rot_raw)
        .unwrap();
    let ext_rot = le_to_f32s(&ext_rot_raw);
    assert!(
        ext_rot.iter().all(|v| v.is_finite()),
        "|x|>=2^119 RHT overflowed to non-finite"
    );

    launch_rht_kv_write_planar_i8_f32(
        &mut cortex,
        buf_in,
        0,
        buf_codes,
        0,
        buf_scales,
        0,
        buf_fb,
        0,
        0,
        1,
        d,
        4,
        0,
    )
    .unwrap();

    let mut nan_vec = vec![1.0f32; d];
    nan_vec[7] = f32::NAN;
    cortex
        .upload_device_buffer(buf_in, 0, &f32s_to_le(&nan_vec))
        .unwrap();
    launch_rht_kv_write_planar_i8_f32(
        &mut cortex,
        buf_in,
        0,
        buf_codes,
        0,
        buf_scales,
        0,
        buf_fb,
        0,
        1,
        1,
        d,
        4,
        0,
    )
    .unwrap();

    let zero_vec = vec![0.0f32; d];
    cortex
        .upload_device_buffer(buf_in, 0, &f32s_to_le(&zero_vec))
        .unwrap();
    launch_rht_kv_write_planar_i8_f32(
        &mut cortex,
        buf_in,
        0,
        buf_codes,
        0,
        buf_scales,
        0,
        buf_fb,
        0,
        2,
        1,
        d,
        4,
        0,
    )
    .unwrap();

    let mut scales_raw = vec![0u8; 4 * 4];
    cortex
        .download_device_buffer(buf_scales, 0, &mut scales_raw)
        .unwrap();
    let scales = le_to_f32s(&scales_raw);
    assert!(
        scales[0].is_finite() && scales[0] > 0.0,
        "2^119 slot should quantize cleanly"
    );
    assert_eq!(
        scales[1], RHT_FALLBACK_SCALE_SENTINEL,
        "NaN slot must write atomic -1.0 sentinel"
    );
    assert_eq!(
        scales[2], RHT_FALLBACK_SCALE_SENTINEL,
        "scale==0 slot must write atomic -1.0 sentinel"
    );

    let mut fb_slot1_raw = vec![0u8; d * 4];
    cortex
        .download_device_buffer(buf_fb, d * 4, &mut fb_slot1_raw)
        .unwrap();
    let fb_slot1 = le_to_f32s(&fb_slot1_raw);
    assert_eq!(fb_slot1[7], 0.0);
    assert_eq!(fb_slot1[0], 1.0);
    for b in [buf_in, buf_out, buf_codes, buf_scales, buf_fb] {
        cortex.free_device_buffer(b).unwrap();
    }

    // 4. HotGpuModelRuntime KV VRAM savings (~74.6% at D=256) + PrefixStateSnapshot CRC32C round-trip!
    let hot_img = build_minimal_gqa_hot_image(256, 4, 2);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut cortex, &hot_img, 64)
        .expect("load minimal GQA HotGpuModelRuntime");
    assert_eq!(rt.kv_quant_mode(), KvQuantMode::RhtInt8);
    let rht_kv_bytes = rt.kv_cache_allocated_bytes();

    let mut hidden = vec![0.0f32; 64];
    let mut post_norm = vec![0.0f32; 64];
    let mut router = vec![0.0f32; 2];
    let mut shared = vec![0.0f32; 64];
    let mut logits_before = vec![0.0f32; 32];
    for (pos, &tok) in [1u32, 5, 9].iter().enumerate() {
        rt.begin_token_hidden(tok, &mut hidden).unwrap();
        rt.run_layer_attention_and_router(
            &mut cortex,
            0,
            pos,
            &mut hidden,
            &mut post_norm,
            &mut router,
            &mut shared,
        )
        .unwrap();
    }
    let snap_rht = rt
        .snapshot_prefix_state(&mut cortex, &[1, 5, 9], &[], &hidden)
        .expect("snapshot RhtInt8 prefix");
    assert_eq!(snap_rht.kv_quant_mode, KvQuantMode::RhtInt8);
    assert!(snap_rht.verify_crc32c());
    assert_eq!(snap_rht.gqa_kv_scales.len(), 1);

    let mut tampered = snap_rht.clone();
    tampered.kv_quant_mode = KvQuantMode::F32;
    assert!(!tampered.verify_crc32c());

    let mut hidden_live = vec![0.0f32; 64];
    rt.begin_token_hidden(12, &mut hidden_live).unwrap();
    rt.run_layer_attention_and_router(
        &mut cortex,
        0,
        3,
        &mut hidden_live,
        &mut post_norm,
        &mut router,
        &mut shared,
    )
    .unwrap();
    rt.run_final_lm_head(&mut cortex, &hidden_live, &mut logits_before)
        .unwrap();

    rt.reset_state(&mut cortex).unwrap();
    rt.restore_prefix_state(&mut cortex, &snap_rht)
        .expect("restore RhtInt8 snapshot");
    let mut hidden_restored = vec![0.0f32; 64];
    let mut logits_after = vec![0.0f32; 32];
    rt.begin_token_hidden(12, &mut hidden_restored).unwrap();
    rt.run_layer_attention_and_router(
        &mut cortex,
        0,
        3,
        &mut hidden_restored,
        &mut post_norm,
        &mut router,
        &mut shared,
    )
    .unwrap();
    rt.run_final_lm_head(&mut cortex, &hidden_restored, &mut logits_after)
        .unwrap();
    assert_eq!(
        logits_before, logits_after,
        "RhtInt8 snapshot restore must be bit-exact"
    );

    rt.set_kv_quant_mode(&mut cortex, KvQuantMode::F32)
        .expect("switch to F32");
    assert_eq!(rt.kv_quant_mode(), KvQuantMode::F32);
    let f32_kv_bytes = rt.kv_cache_allocated_bytes();
    let realized_savings = 1.0 - (rht_kv_bytes as f64) / (f32_kv_bytes as f64);
    assert!(
        (realized_savings - 0.74609375).abs() < 0.01,
        "expected ~74.6% KV VRAM savings at D=256, got {:.4}% ({rht_kv_bytes} vs {f32_kv_bytes})",
        realized_savings * 100.0
    );
    assert!(rt.restore_prefix_state(&mut cortex, &snap_rht).is_err());

    rt.begin_token_hidden(1, &mut hidden).unwrap();
    rt.run_layer_attention_and_router(
        &mut cortex,
        0,
        0,
        &mut hidden,
        &mut post_norm,
        &mut router,
        &mut shared,
    )
    .unwrap();
    let snap_f32 = rt
        .snapshot_prefix_state(&mut cortex, &[1], &[], &hidden)
        .expect("snapshot F32");
    assert_eq!(snap_f32.kv_quant_mode, KvQuantMode::F32);
    assert!(snap_f32.verify_crc32c());
    assert!(snap_f32.gqa_kv_scales.is_empty());
    rt.reset_state(&mut cortex).unwrap();
    rt.restore_prefix_state(&mut cortex, &snap_f32)
        .expect("restore F32 snapshot");
    rt.release(&mut cortex).unwrap();
}

#[test]
fn test_v35_fused_epilogue_zero_ulp_parity_and_q24_40_moe() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load kernels");

    let h_dim = 512usize;
    let m_width = 4usize;
    let blocks = h_dim / 256;
    let q8_stride = blocks * Q8_1_BLOCK_BYTES;
    let eps = 1e-6f32;

    let hidden_init: Vec<f32> = (0..m_width * h_dim)
        .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.04)
        .collect();
    let delta: Vec<f32> = (0..m_width * h_dim)
        .map(|i| (((i * 31 + 13) % 83) as f32 - 41.0) * 0.03)
        .collect();
    let weight: Vec<f32> = (0..h_dim)
        .map(|i| 0.8 + ((i * 11 + 3) % 29) as f32 * 0.015)
        .collect();

    for &zero_centered in &[false, true] {
        let b_h_u = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_d = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_w = cortex.alloc_device_buffer(h_dim * 4).unwrap();
        let b_n_u = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_q_u = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
        cortex
            .upload_device_buffer(b_h_u, 0, &f32s_to_le(&hidden_init))
            .unwrap();
        cortex
            .upload_device_buffer(b_d, 0, &f32s_to_le(&delta))
            .unwrap();
        cortex
            .upload_device_buffer(b_w, 0, &f32s_to_le(&weight))
            .unwrap();

        let res_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
            ((m_width * h_dim) as u32).div_ceil(128),
            128,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &res_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: b_h_u,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_d,
                        byte_offset: 0,
                    },
                    KernelArg::U32((m_width * h_dim) as u32),
                    KernelArg::F32(1.0),
                ],
            )
            .unwrap();

        let norm_mod = if zero_centered {
            BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID
        } else {
            BUILTIN_RMSNORM_F32_MODULE_ID
        };
        let norm_spec = KernelLaunchSpec::single_layer_1d(norm_mod, m_width as u32, 32, 0);
        cortex
            .launch_kernel_with_args(
                &norm_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: b_h_u,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_w,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_n_u,
                        byte_offset: 0,
                    },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(h_dim as u32),
                    KernelArg::F32(eps),
                ],
            )
            .unwrap();

        let q8_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
            blocks as u32,
            m_width as u32,
            32,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &q8_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: b_n_u,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_q_u,
                        byte_offset: 0,
                    },
                    KernelArg::U32(h_dim as u32),
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(h_dim as u32),
                    KernelArg::U32(q8_stride as u32),
                ],
            )
            .unwrap();

        let b_h_f = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_n_f = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_q_f = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
        cortex
            .upload_device_buffer(b_h_f, 0, &f32s_to_le(&hidden_init))
            .unwrap();

        launch_fused_residual_rmsnorm_q8_1_f32(
            &mut cortex,
            b_h_f,
            0,
            b_d,
            0,
            b_w,
            0,
            b_n_f,
            0,
            b_q_f,
            0,
            h_dim,
            m_width,
            q8_stride,
            eps,
            zero_centered,
            1.0,
            0,
        )
        .expect("launch fused residual+rmsnorm+q8_1");

        let mut h_u = vec![0u8; m_width * h_dim * 4];
        let mut h_f = vec![0u8; m_width * h_dim * 4];
        let mut n_u = vec![0u8; m_width * h_dim * 4];
        let mut n_f = vec![0u8; m_width * h_dim * 4];
        let mut q_u = vec![0u8; m_width * q8_stride];
        let mut q_f = vec![0u8; m_width * q8_stride];
        cortex.download_device_buffer(b_h_u, 0, &mut h_u).unwrap();
        cortex.download_device_buffer(b_h_f, 0, &mut h_f).unwrap();
        cortex.download_device_buffer(b_n_u, 0, &mut n_u).unwrap();
        cortex.download_device_buffer(b_n_f, 0, &mut n_f).unwrap();
        cortex.download_device_buffer(b_q_u, 0, &mut q_u).unwrap();
        cortex.download_device_buffer(b_q_f, 0, &mut q_f).unwrap();

        assert_eq!(
            h_u, h_f,
            "zero_centered={zero_centered}: residual 0-ULP mismatch"
        );
        assert_eq!(
            n_u, n_f,
            "zero_centered={zero_centered}: rmsnorm 0-ULP mismatch"
        );
        assert_eq!(
            q_u, q_f,
            "zero_centered={zero_centered}: Q8_1 0-ULP mismatch"
        );

        for b in [b_h_u, b_d, b_w, b_n_u, b_q_u, b_h_f, b_n_f, b_q_f] {
            cortex.free_device_buffer(b).unwrap();
        }
    }

    // 2. Fused SwiGLU -> Q8_1 vs unfused SwiGLU + Quantize_Q8_1 (0-ULP + 0-LSB Q24.40 parity)
    let b_gate = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
    let b_up = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
    let b_act = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
    let b_q_unfused = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
    let b_q_fused = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
    cortex
        .upload_device_buffer(b_gate, 0, &f32s_to_le(&hidden_init))
        .unwrap();
    cortex
        .upload_device_buffer(b_up, 0, &f32s_to_le(&delta))
        .unwrap();

    let sw_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_SWIGLU_F32_MODULE_ID,
        ((m_width * h_dim) as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &sw_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: b_gate,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: b_up,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: b_act,
                    byte_offset: 0,
                },
                KernelArg::U32((m_width * h_dim) as u32),
            ],
        )
        .unwrap();
    let q8_spec = KernelLaunchSpec::single_layer_2d(
        BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
        blocks as u32,
        m_width as u32,
        32,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &q8_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: b_act,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: b_q_unfused,
                    byte_offset: 0,
                },
                KernelArg::U32(h_dim as u32),
                KernelArg::U32(m_width as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::U32(q8_stride as u32),
            ],
        )
        .unwrap();

    launch_fused_swiglu_q8_1_f32(
        &mut cortex,
        b_gate,
        0,
        b_up,
        0,
        b_q_fused,
        0,
        h_dim,
        m_width,
        h_dim,
        q8_stride,
        0,
    )
    .expect("launch fused swiglu+q8_1");

    let mut q_unfused = vec![0u8; m_width * q8_stride];
    let mut q_fused = vec![0u8; m_width * q8_stride];
    cortex
        .download_device_buffer(b_q_unfused, 0, &mut q_unfused)
        .unwrap();
    cortex
        .download_device_buffer(b_q_fused, 0, &mut q_fused)
        .unwrap();
    assert_eq!(
        q_unfused, q_fused,
        "fused SwiGLU->Q8_1 must have 0-ULP parity"
    );

    let w_row_f32: Vec<f32> = (0..h_dim).map(|i| ((i % 37) as f32 - 18.0) * 0.02).collect();
    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let w_q4 =
            q4_superblock_dp4a::quantize_f32_matrix_q4(quant, &w_row_f32, 1, h_dim).unwrap();
        for m in 0..m_width {
            let off = m * q8_stride;
            let acc_u = q4_superblock_dp4a::q4_row_dot_q24_40_exact(
                quant,
                &w_q4,
                &q_unfused[off..off + q8_stride],
                blocks,
            );
            let acc_f = q4_superblock_dp4a::q4_row_dot_q24_40_exact(
                quant,
                &w_q4,
                &q_fused[off..off + q8_stride],
                blocks,
            );
            assert_eq!(
                acc_u, acc_f,
                "Q24.40 downstream 0-LSB parity failed for {quant:?} m={m}"
            );
        }
    }

    for b in [b_gate, b_up, b_act, b_q_unfused, b_q_fused] {
        cortex.free_device_buffer(b).unwrap();
    }
}

#[test]
fn test_v35_gpu_parallel_sampler_zero_alloc_greedy_and_stochastic_parity() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load kernels");

    let vocab = 512usize;
    let mut sampler = GpuParallelSampler::init(&mut cortex, vocab).expect("init sampler");
    assert_eq!(sampler.vocab_size(), vocab);
    assert_eq!(sampler.init_alloc_bytes(), vocab * 8 + 4);
    assert_eq!(sampler.post_init_alloc_bytes(), 0);

    let buf_logits = cortex.alloc_device_buffer(vocab * 4).unwrap();
    let baseline_alloc = cortex.live_allocated_bytes();

    let mut logits = vec![-2.0f32; vocab];
    logits[17] = 5.5;
    logits[99] = 5.5; // exact tie -> lowest index (17) MUST win!
    logits[3] = f32::NAN;
    logits[4] = f32::INFINITY;
    cortex
        .upload_device_buffer(buf_logits, 0, &f32s_to_le(&logits))
        .unwrap();

    for temp in [0.0f32, 1e-7f32, 1e-6f32] {
        let params = GpuSamplerParams {
            temperature: temp,
            ..GpuSamplerParams::greedy()
        };
        let tok = sampler
            .sample_from_device_logits(&mut cortex, buf_logits, 0, &params, 0)
            .expect("greedy sample");
        assert_eq!(tok, 17, "T={temp} must match lowest-index argmax (17)");
    }

    sampler
        .record_token(&mut cortex, 17)
        .expect("record tok 17");
    let pen_params = GpuSamplerParams::greedy().with_penalties(0.5, 0.25, 1.2);
    let tok_after_pen = sampler
        .sample_from_device_logits(&mut cortex, buf_logits, 0, &pen_params, 0)
        .expect("penalized greedy sample");
    assert_eq!(
        tok_after_pen, 99,
        "penalties on token 17 must promote token 99"
    );
    sampler.reset_history(&mut cortex).expect("reset history");

    let mut stoch_logits = vec![-8.0f32; vocab];
    stoch_logits[10] = 4.0;
    stoch_logits[20] = 3.7;
    stoch_logits[30] = 3.4;
    stoch_logits[40] = 1.0;
    cortex
        .upload_device_buffer(buf_logits, 0, &f32s_to_le(&stoch_logits))
        .unwrap();
    sampler.record_token(&mut cortex, 10).unwrap();
    sampler.record_token(&mut cortex, 10).unwrap();

    let mut counts_ref = vec![0u32; vocab];
    counts_ref[10] = 2;
    let mut probs_scratch = vec![0.0f32; vocab];

    let mut seen_tokens = std::collections::BTreeSet::new();
    for step in 0..32u64 {
        let params = GpuSamplerParams::stochastic(0.85, 0.90, 0.05, 0xABCD_0000 + step)
            .with_penalties(0.2, 0.15, 1.1);
        let tok_a = sampler
            .sample_from_device_logits(&mut cortex, buf_logits, 0, &params, 0)
            .expect("stochastic draw A");
        let tok_b = sampler
            .sample_from_device_logits(&mut cortex, buf_logits, 0, &params, 0)
            .expect("stochastic draw B");
        let tok_ref = gpu_sample_token_reference_f32(
            &stoch_logits,
            &counts_ref,
            &mut probs_scratch,
            &params,
        )
        .expect("ref draw");
        assert_eq!(tok_a, tok_b, "same seed MUST produce identical token");
        assert_eq!(
            tok_a, tok_ref,
            "GPU sampler MUST match reference bit-for-bit"
        );
        assert!(
            matches!(tok_a, 10 | 20 | 30),
            "top_p/min_p nucleus must keep only high-mass tokens, got {tok_a}"
        );
        seen_tokens.insert(tok_a);
    }
    assert!(
        seen_tokens.len() >= 2,
        "diverse seeds must sample multiple nucleus tokens"
    );

    assert_eq!(sampler.post_init_alloc_bytes(), 0);
    assert_eq!(
        cortex.live_allocated_bytes(),
        baseline_alloc,
        "GpuParallelSampler must allocate 0 B after init"
    );

    cortex.free_device_buffer(buf_logits).unwrap();
    sampler.release(&mut cortex).unwrap();
}

#[test]
fn test_v35_w2_subnormal_scale_fallback_multi_slots_and_sampler_penalty_guard() {
    use saebyeok_cortex_gpu::{
        gqa_attn_step_rht_i8_kv_reference_f32, rht_kv_write_head_planar_i8_f32,
        GQA_ATTN_STEP_RHT_I8_KV_F32_PTX, RHT_KV_WRITE_PLANAR_I8_F32_PTX,
        RHT_RUNTIME_FALLBACK_SLOTS, RHT_TRANSFORM_F32_PTX,
    };

    let d = 64usize;
    let subnormal_vec = vec![1.0e-38f32; d];
    let mut codes = vec![0i8; d];
    let mut scale = 0.0f32;
    let mut fb = vec![0.0f32; d];
    let mut rot = vec![0.0f32; d];
    let quantized =
        rht_kv_write_head_planar_i8_f32(&subnormal_vec, &mut codes, &mut scale, &mut fb, &mut rot)
            .expect("subnormal rht write");
    assert!(
        !quantized,
        "subnormal scale where 1/scale=+Inf MUST fall back to F32"
    );
    assert_eq!(scale, RHT_FALLBACK_SCALE_SENTINEL);
    assert!(fb.iter().all(|v| v.is_finite()));

    assert!(RHT_RUNTIME_FALLBACK_SLOTS >= 64);
    let seq_len = 4usize;
    let num_heads = 1usize;
    let num_kv_heads = 1usize;
    let mut k_codes = vec![0i8; seq_len * d];
    let mut k_scales = vec![0.0f32; seq_len];
    let mut k_fb = vec![0.0f32; RHT_RUNTIME_FALLBACK_SLOTS * d];
    let mut v_codes = vec![0i8; seq_len * d];
    let mut v_scales = vec![0.0f32; seq_len];
    let mut v_fb = vec![0.0f32; RHT_RUNTIME_FALLBACK_SLOTS * d];
    for t in 0..seq_len {
        let mut src_k = vec![0.0f32; d];
        let mut src_v = vec![(t as f32 + 1.0) * 0.25; d];
        src_k[t] = f32::NAN;
        src_k[(t + 1) % d] = (t as f32 + 1.0) * 0.5;
        src_v[t] = f32::NAN;
        let qk = rht_kv_write_head_planar_i8_f32(
            &src_k,
            &mut k_codes[t * d..(t + 1) * d],
            &mut k_scales[t],
            &mut k_fb[t * d..(t + 1) * d],
            &mut rot,
        )
        .unwrap();
        let qv = rht_kv_write_head_planar_i8_f32(
            &src_v,
            &mut v_codes[t * d..(t + 1) * d],
            &mut v_scales[t],
            &mut v_fb[t * d..(t + 1) * d],
            &mut rot,
        )
        .unwrap();
        assert!(!qk && !qv);
    }
    assert!((k_fb[1] - 0.5).abs() < 1e-6);
    assert!((k_fb[2 * d + 3] - 1.5).abs() < 1e-6);
    assert!((k_fb[3 * d + 4] - 2.0).abs() < 1e-6);

    let q_rot = vec![0.1f32; d];
    let q_gate = vec![0.0f32; d];
    let mut out = vec![0.0f32; d];
    let mut scores = vec![0.0f32; seq_len];
    gqa_attn_step_rht_i8_kv_reference_f32(
        &q_rot,
        &q_gate,
        &k_codes,
        &k_scales,
        &k_fb,
        &v_codes,
        &v_scales,
        &v_fb,
        &mut out,
        &mut scores,
        seq_len,
        num_heads,
        num_kv_heads,
        d,
        RHT_RUNTIME_FALLBACK_SLOTS,
        false,
    )
    .expect("gqa with 4 fallback tokens");
    assert!(out.iter().all(|v| v.is_finite()));

    let ptx_t = std::str::from_utf8(RHT_TRANSFORM_F32_PTX).unwrap();
    let ptx_w = std::str::from_utf8(RHT_KV_WRITE_PLANAR_I8_F32_PTX).unwrap();
    let ptx_a = std::str::from_utf8(GQA_ATTN_STEP_RHT_I8_KV_F32_PTX).unwrap();
    assert!(ptx_t.contains("setp.eq.u32 %p1, %r3, 512;"));
    assert!(ptx_w.contains("setp.eq.u32 %p0, %r5, 0; @%p0 bra L_done;"));
    assert!(ptx_a.contains("setp.eq.u32 %p0, %r6, 0; @%p0 bra L_done;"));
    assert!(
        ptx_a.contains("0f7A000000")
            && ptx_a.contains("0f3B000000")
            && ptx_a.contains("0f44000000")
    );
    assert!(ptx_a.contains("setp.gt.f32 %p1, %f10, %f0;"));

    let vocab = 64usize;
    let mut logits = vec![-5.0f32; vocab];
    logits[5] = -f32::MAX;
    logits[12] = 3.0;
    let mut counts = vec![0u32; vocab];
    counts[5] = 1;
    let mut probs = vec![0.0f32; vocab];
    let params = GpuSamplerParams::stochastic(0.5, 0.9, 0.0, 42).with_penalties(0.0, 0.0, 2.0);
    let tok =
        gpu_sample_token_reference_f32(&logits, &counts, &mut probs, &params).expect("sample");
    assert_eq!(
        tok, 12,
        "post-penalty -Inf token 5 MUST be excluded from softmax, got {tok}"
    );
    assert_eq!(
        probs[5], 0.0,
        "overflowed token probability must be strictly 0.0"
    );
}

#[test]
fn test_v36_g_opt_4_5_7_real_gpu_zero_spill_i8_2d_v4_parity_and_fast_reset_state() {
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open_hot_cortex_auto(false, 4)");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut *cortex).expect("load all 66 built-in PTX modules on auto cortex");

    // 1. Real CUDA JIT (or Sim fallback) 0-spill & <=128-reg audit across ALL 66+ modules!
    let report = cortex
        .audit_hot_kernels_zero_spill()
        .expect("all 66+ PTX modules must pass 0-spill <=128-reg gate");
    assert!(report.len() >= BUILTIN_HOT_PTX_MODULES.len());
    let mut max_regs_seen = 0u32;
    for attr in &report {
        assert_eq!(
            attr.local_size_bytes, 0,
            "backend={:?} kernel '{}' incurred local spill {} B",
            cortex.backend_kind(),
            attr.module_name,
            attr.local_size_bytes
        );
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "backend={:?} kernel '{}' regs {} > {}",
            cortex.backend_kind(),
            attr.module_name,
            attr.num_regs,
            MAX_HOT_PTX_KERNEL_REGS
        );
        max_regs_seen = max_regs_seen.max(attr.num_regs);
    }

    for &key_mod in &[
        BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
        BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
        BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
        BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
        BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
        BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID,
    ] {
        let attr = cortex
            .query_kernel_jit_attr(key_mod)
            .expect("query key v3.6 kernel JIT attr");
        println!(
            "[PTX-JIT {:?}] {} -> regs={}, local_spill={}B, max_threads={}",
            cortex.backend_kind(),
            key_mod,
            attr.num_regs,
            attr.local_size_bytes,
            attr.max_threads_per_block
        );
        assert_eq!(attr.local_size_bytes, 0);
        assert!(attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS);
    }
    println!(
        "[PTX-JIT {:?}] audited {} modules: max_regs={}/128, max_local_spill=0B",
        cortex.backend_kind(),
        report.len(),
        max_regs_seen
    );

    // 2. [G-OPT-4] Direct PTX 16B-aligned `ld.global.v4.u32` fast path (`shift = 0`) vs 4B-shifted
    // `L_scalar4_entry` fallback path (`shift = 4`) vs `SimHotCortex` oracle:
    // MUST match with 0-ULP (`I8_2D_GATE_UP_SWIGLU_F32`) and 0-LSB (`I8_2D_DOWN_Q24_40_ADD`)!
    let i_dim = 64usize;
    let h_dim = 256usize;
    let num_pairs = 2usize;

    let gate_w: Vec<u8> = (0..num_pairs * i_dim * h_dim)
        .map(|i| (((i * 29 + 11) % 251) as i16 - 125) as i8 as u8)
        .collect();
    let up_w: Vec<u8> = (0..num_pairs * i_dim * h_dim)
        .map(|i| (((i * 17 + 7) % 241) as i16 - 120) as i8 as u8)
        .collect();
    let down_w: Vec<u8> = (0..num_pairs * h_dim * i_dim)
        .map(|i| (((i * 31 + 13) % 239) as i16 - 119) as i8 as u8)
        .collect();
    let gate_s: Vec<f32> = (0..num_pairs * i_dim)
        .map(|i| 0.005 + (i % 19) as f32 * 0.0005)
        .collect();
    let up_s: Vec<f32> = (0..num_pairs * i_dim)
        .map(|i| 0.004 + (i % 23) as f32 * 0.0004)
        .collect();
    let down_s: Vec<f32> = (0..num_pairs * h_dim)
        .map(|i| 0.006 + (i % 17) as f32 * 0.0005)
        .collect();
    let act_h_i8: Vec<u8> = (0..h_dim)
        .map(|i| (((i * 13 + 5) % 233) as i16 - 116) as i8 as u8)
        .collect();
    let act_i_i8: Vec<u8> = (0..i_dim)
        .map(|i| (((i * 19 + 3) % 227) as i16 - 113) as i8 as u8)
        .collect();
    let act_scale_bytes = f32s_to_le(&[0.0125f32]);

    let run_i8_2d_pair = |ctx: &mut dyn HotCortexPort, shift: usize| -> (Vec<f32>, Vec<i64>, f64) {
        let gw_len = i_dim * h_dim;
        let dw_len = h_dim * i_dim;
        let b_gw = ctx.alloc_device_buffer(num_pairs * gw_len + 16).unwrap();
        let b_uw = ctx.alloc_device_buffer(num_pairs * gw_len + 16).unwrap();
        let b_dw = ctx.alloc_device_buffer(num_pairs * dw_len + 16).unwrap();
        let b_gs = ctx.alloc_device_buffer(num_pairs * i_dim * 4).unwrap();
        let b_us = ctx.alloc_device_buffer(num_pairs * i_dim * 4).unwrap();
        let b_ds = ctx.alloc_device_buffer(num_pairs * h_dim * 4).unwrap();
        let b_ah = ctx.alloc_device_buffer(h_dim + 16).unwrap();
        let b_ai = ctx.alloc_device_buffer(i_dim + 16).unwrap();
        let b_as = ctx.alloc_device_buffer(4).unwrap();
        let b_pt_gu = ctx.alloc_device_buffer(num_pairs * 48).unwrap();
        let b_pt_dn = ctx.alloc_device_buffer(num_pairs * 32).unwrap();
        let b_meta = ctx.alloc_device_buffer(num_pairs * 8).unwrap();
        let b_out_gu = ctx.alloc_device_buffer(num_pairs * i_dim * 4).unwrap();
        let b_accum = ctx.alloc_device_buffer(h_dim * 8).unwrap();

        ctx.upload_device_buffer(b_gw, shift, &gate_w).unwrap();
        ctx.upload_device_buffer(b_uw, shift, &up_w).unwrap();
        ctx.upload_device_buffer(b_dw, shift, &down_w).unwrap();
        ctx.upload_device_buffer(b_gs, 0, &f32s_to_le(&gate_s))
            .unwrap();
        ctx.upload_device_buffer(b_us, 0, &f32s_to_le(&up_s))
            .unwrap();
        ctx.upload_device_buffer(b_ds, 0, &f32s_to_le(&down_s))
            .unwrap();
        ctx.upload_device_buffer(b_ah, shift, &act_h_i8).unwrap();
        ctx.upload_device_buffer(b_ai, shift, &act_i_i8).unwrap();
        ctx.upload_device_buffer(b_as, 0, &act_scale_bytes).unwrap();
        ctx.upload_device_buffer(b_accum, 0, &vec![0u8; h_dim * 8])
            .unwrap();

        let mut meta_bytes = Vec::with_capacity(num_pairs * 8);
        for (p, &rw) in [0.65f32, 0.35f32].iter().enumerate() {
            let _ = p;
            meta_bytes.extend_from_slice(&rw.to_le_bytes());
            meta_bytes.extend_from_slice(&0u32.to_le_bytes());
        }
        ctx.upload_device_buffer(b_meta, 0, &meta_bytes).unwrap();

        let mut gu_entries = Vec::with_capacity(num_pairs * 6);
        let mut dn_entries = Vec::with_capacity(num_pairs * 4);
        for p in 0..num_pairs {
            gu_entries.push((b_gw, shift + p * gw_len, gw_len));
            gu_entries.push((b_gs, p * i_dim * 4, i_dim * 4));
            gu_entries.push((b_uw, shift + p * gw_len, gw_len));
            gu_entries.push((b_us, p * i_dim * 4, i_dim * 4));
            gu_entries.push((b_ah, shift, h_dim));
            gu_entries.push((b_as, 0, 4));

            dn_entries.push((b_dw, shift + p * dw_len, dw_len));
            dn_entries.push((b_ds, p * h_dim * 4, h_dim * 4));
            dn_entries.push((b_ai, shift, i_dim));
            dn_entries.push((b_as, 0, 4));
        }
        ctx.stage_typed_ptr_table_async(b_pt_gu, 0, &gu_entries, 0)
            .unwrap();
        ctx.stage_typed_ptr_table_async(b_pt_dn, 0, &dn_entries, 1)
            .unwrap();

        let gu_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            (i_dim as u32).div_ceil(8),
            num_pairs as u32,
            256,
            0,
        );
        let gu_args = [
            KernelArg::DeviceBuffer {
                buffer_id: b_pt_gu,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_out_gu,
                byte_offset: 0,
            },
            KernelArg::U32(i_dim as u32),
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(num_pairs as u32),
            KernelArg::U32(i_dim as u32),
        ];
        let dn_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
            (h_dim as u32).div_ceil(8),
            num_pairs as u32,
            256,
            0,
        );
        let dn_args = [
            KernelArg::DeviceBuffer {
                buffer_id: b_pt_dn,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_meta,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_accum,
                byte_offset: 0,
            },
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(i_dim as u32),
            KernelArg::U32(num_pairs as u32),
            KernelArg::U32(1),
            KernelArg::U32(h_dim as u32),
        ];

        // Single exact launch for 0-ULP / 0-LSB verification
        ctx.launch_kernel_with_args(&gu_spec, &gu_args).unwrap();
        ctx.launch_kernel_with_args(&dn_spec, &dn_args).unwrap();
        let mut raw_gu = vec![0u8; num_pairs * i_dim * 4];
        let mut raw_dn = vec![0u8; h_dim * 8];
        ctx.download_device_buffer(b_out_gu, 0, &mut raw_gu)
            .unwrap();
        ctx.download_device_buffer(b_accum, 0, &mut raw_dn).unwrap();

        // Microbenchmark 32 back-to-back gu+down launches + sync download
        let t0 = Instant::now();
        for _ in 0..32 {
            ctx.launch_kernel_with_args(&gu_spec, &gu_args).unwrap();
            ctx.launch_kernel_with_args(&dn_spec, &dn_args).unwrap();
        }
        let mut sink = [0u8; 8];
        ctx.download_device_buffer(b_accum, 0, &mut sink).unwrap();
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / 32.0;

        for id in [
            b_gw, b_uw, b_dw, b_gs, b_us, b_ds, b_ah, b_ai, b_as, b_pt_gu, b_pt_dn, b_meta,
            b_out_gu, b_accum,
        ] {
            ctx.free_device_buffer(id).unwrap();
        }
        (le_to_f32s(&raw_gu), le_to_i64s(&raw_dn), avg_us)
    };

    let (gu_v4, dn_v4, us_v4) = run_i8_2d_pair(&mut *cortex, 0);
    let (gu_u32, dn_u32, us_u32) = run_i8_2d_pair(&mut *cortex, 4);

    let mut sim_oracle = SimHotCortex::new(4).unwrap();
    sim_oracle.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut sim_oracle).unwrap();
    let (gu_sim_v4, dn_sim_v4, _) = run_i8_2d_pair(&mut sim_oracle, 0);
    let (gu_sim_u32, dn_sim_u32, _) = run_i8_2d_pair(&mut sim_oracle, 4);
    assert_eq!(gu_sim_v4, gu_sim_u32);
    assert_eq!(dn_sim_v4, dn_sim_u32);

    for idx in 0..gu_v4.len() {
        assert_eq!(
            gu_v4[idx].to_bits(),
            gu_u32[idx].to_bits(),
            "I8_2D_GATE_UP_SWIGLU v4.u32 vs u32 fallback drift at {idx}: {} vs {}",
            gu_v4[idx],
            gu_u32[idx]
        );
        assert!(
            (gu_v4[idx] - gu_sim_v4[idx]).abs() <= 1e-5,
            "I8_2D_GATE_UP_SWIGLU GPU vs Sim drift at {idx}: {} vs {}",
            gu_v4[idx],
            gu_sim_v4[idx]
        );
    }
    assert_eq!(
        dn_v4, dn_u32,
        "I8_2D_DOWN_Q24_40_ADD v4.u32 vs u32 fallback Q24.40 0-LSB mismatch"
    );
    for idx in 0..dn_v4.len() {
        let f_gpu = (dn_v4[idx] as f64) / ((1u64 << 40) as f64);
        let f_sim = (dn_sim_v4[idx] as f64) / ((1u64 << 40) as f64);
        assert!(
            (f_gpu - f_sim).abs() <= 1e-5,
            "I8_2D_DOWN_Q24_40_ADD GPU vs Sim drift at {idx}: {f_gpu} vs {f_sim}"
        );
    }
    println!(
        "[G-OPT-4 {:?}] I8_2D gu+down 0-ULP/0-LSB verified: v4.u32={:.2} us vs u32_fallback={:.2} us",
        cortex.backend_kind(),
        us_v4,
        us_u32
    );

    // 3. [G-OPT-5] & [G-OPT-7] on real auto cortex: leading SharedExpert stream launch parity +
    // fast on-device ZERO_F32 `reset_state` latency measurement!
    let hot_shared = build_minimal_gqa_hot_image_with_shared(256, 4, 2, true);
    let mut rt_base = HotGpuModelRuntime::load_from_bytes(&mut *cortex, &hot_shared, 512).unwrap();
    let mut rt_opt = HotGpuModelRuntime::load_from_bytes(&mut *cortex, &hot_shared, 512).unwrap();

    let mut h_tok0 = vec![0.0f32; 64];
    let mut h_tok1 = vec![0.0f32; 64];
    rt_base.begin_token_hidden(2, &mut h_tok0).unwrap();
    rt_base.begin_token_hidden(7, &mut h_tok1).unwrap();
    let h_batch: [&[f32]; 2] = [&h_tok0, &h_tok1];
    let pos_batch = [[0u32, 0, 0], [1, 1, 1]];

    rt_base
        .begin_token_batch_on_device(&mut *cortex, &h_batch, &pos_batch, 2)
        .unwrap();
    let mut ids_b = [[0u32; 16]; 4];
    let mut ws_b = [[0.0f32; 16]; 4];
    let mut disp_b = [0.0f32; 4];
    rt_base
        .run_layer_attn_and_router_topk_batch_on_device(
            &mut *cortex,
            0,
            0,
            2,
            1,
            &mut ids_b,
            &mut ws_b,
            &mut disp_b,
        )
        .unwrap();
    let p0_b = [(ids_b[0][0], ws_b[0][0])];
    let p1_b = [(ids_b[1][0], ws_b[1][0])];
    rt_base
        .enqueue_layer_gpu_experts_2d_q24_40_on_device(
            &mut *cortex,
            0,
            2,
            &[&p0_b[..], &p1_b[..]],
            true,
        )
        .unwrap();
    rt_base
        .enqueue_commit_layer_q24_40_on_device(&mut *cortex, 0, 2, None, 0)
        .unwrap();
    let mut logits_b = vec![0.0f32; 64];
    rt_base
        .run_final_lm_head_batch_logits_on_device(&mut *cortex, 2, &mut logits_b)
        .unwrap();

    rt_opt
        .begin_token_batch_on_device(&mut *cortex, &h_batch, &pos_batch, 2)
        .unwrap();
    let mut ids_o = [[0u32; 16]; 4];
    let mut ws_o = [[0.0f32; 16]; 4];
    let mut disp_o = [0.0f32; 4];
    rt_opt
        .run_layer_attn_shared_and_router_topk_batch_on_device(
            &mut *cortex,
            0,
            0,
            2,
            1,
            &mut ids_o,
            &mut ws_o,
            &mut disp_o,
        )
        .unwrap();
    assert_eq!(ids_o, ids_b);
    let mut pn_i8_a = vec![0i8; 64];
    let mut pn_i8_b = vec![0i8; 64];
    let mut pn_sc = [0.0f32; 4];
    {
        let mut refs: [&mut [i8]; 2] = [&mut pn_i8_a, &mut pn_i8_b];
        rt_opt
            .download_layer_post_norm_i8_batch_on_demand(
                &mut *cortex,
                0,
                2,
                0b0011,
                &mut refs,
                &mut pn_sc,
            )
            .unwrap();
    }
    assert!(pn_sc[0] > 0.0 && pn_sc[1] > 0.0);
    rt_opt
        .enqueue_layer_gpu_experts_2d_q24_40_on_device(
            &mut *cortex,
            0,
            2,
            &[&p0_b[..], &p1_b[..]],
            true,
        )
        .unwrap();
    rt_opt
        .enqueue_commit_layer_q24_40_on_device(&mut *cortex, 0, 2, None, 0)
        .unwrap();
    let mut logits_o = vec![0.0f32; 64];
    rt_opt
        .run_final_lm_head_batch_logits_on_device(&mut *cortex, 2, &mut logits_o)
        .unwrap();
    for (idx, (&b, &o)) in logits_b.iter().zip(logits_o.iter()).enumerate() {
        assert_eq!(
            o.to_bits(),
            b.to_bits(),
            "[G-OPT-5] real cortex leading SharedExpert drift at {idx}: {o} vs {b}"
        );
    }

    let t_rst = Instant::now();
    for _ in 0..16 {
        rt_opt.reset_state(&mut *cortex).unwrap();
    }
    // Force synchronization by snapshotting 1 token after 16 resets
    let snap_after_rst = rt_opt
        .snapshot_prefix_state(&mut *cortex, &[2], &[], &[])
        .unwrap();
    let avg_reset_us = t_rst.elapsed().as_secs_f64() * 1e6 / 16.0;
    for (_, k_bytes, v_bytes) in &snap_after_rst.gqa_kv_layers {
        assert!(k_bytes.iter().all(|&b| b == 0));
        assert!(v_bytes.iter().all(|&b| b == 0));
    }
    println!(
        "[G-OPT-7 {:?}] on-device ZERO_F32 reset_state (seq=512, kv_bytes={}) avg={:.2} us",
        cortex.backend_kind(),
        rt_opt.kv_cache_allocated_bytes(),
        avg_reset_us
    );

    rt_base.release(&mut *cortex).unwrap();
    rt_opt.release(&mut *cortex).unwrap();
}
