// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Integration contract tests for `saebyeok-contract` + `saebyeok-cortex-gpu` v3.5/v3.6 telemetry,
//! `SOL%` roofline reporting, live `allocated_device_bytes` tracking, and `cuFuncGetAttribute` /
//! static PTX `0`-spill (`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`) JIT gate (`0` `unsafe`).

use saebyeok_contract::{
    compute_sol_pct, rht_sign_f32, GatewayHealthSnapshot, KvQuantMode, OpenAiErrorCode,
    PtxKernelJitAttr, SolPctReport, SpecWidthBucket, TurnTimingsReport, MAX_HOT_PTX_KERNEL_REGS,
    RHT_EXTREME_EXP_THRESHOLD_F32, RHT_EXTREME_POSTSCALE_F32, RHT_EXTREME_PRESCALE_F32,
    RHT_SIGN_MASK_512, RHT_SUPPORTED_HEAD_DIMS,
};
use saebyeok_cortex_gpu::{
    compute_device_sol_report, load_builtin_vision_kernels, CortexError, CortexPipelineConfig,
    CudaDriverCortex, HotCortexPort, SimHotCortex, BUILTIN_HOT_PTX_MODULES,
};

#[test]
fn rht_sign_mask_and_constants_match_locked_spec() {
    assert_eq!(
        RHT_SIGN_MASK_512,
        [
            0x9E37_79B9_7F4A_7C15,
            0xBF58_476D_1CE4_E5B9,
            0x94D0_49BB_1331_11EB,
            0xD6E8_FEB8_6659_FD93,
            0xA5A3_5625_E79F_C31D,
            0x517C_C1B7_2722_0A95,
            0x2545_F491_4F6C_DD1D,
            0xC6BC_2796_92B5_C323,
        ]
    );
    assert_eq!(RHT_SUPPORTED_HEAD_DIMS, [64, 128, 256, 512]);
    assert_eq!(RHT_EXTREME_EXP_THRESHOLD_F32.to_bits(), 0x7A00_0000);
    assert_eq!(RHT_EXTREME_PRESCALE_F32, 1.0 / 512.0);
    assert_eq!(RHT_EXTREME_POSTSCALE_F32, 512.0);
    assert_eq!(RHT_EXTREME_PRESCALE_F32 * RHT_EXTREME_POSTSCALE_F32, 1.0);
    assert!(2.0_f32.powi(119) >= RHT_EXTREME_EXP_THRESHOLD_F32);
    assert!((512.0_f32 * RHT_EXTREME_EXP_THRESHOLD_F32).is_finite());

    let mut neg_count = 0usize;
    let mut pos_count = 0usize;
    for i in 0..512 {
        let bit = (RHT_SIGN_MASK_512[i >> 6] >> (i & 63)) & 1;
        let expected = if bit != 0 { -1.0_f32 } else { 1.0_f32 };
        let got = rht_sign_f32(i);
        assert_eq!(got, expected, "mismatch at index {i}");
        if got < 0.0 {
            neg_count += 1;
        } else {
            pos_count += 1;
        }
    }
    assert_eq!(neg_count + pos_count, 512);
    assert!(neg_count > 200 && pos_count > 200);
}

#[test]
#[should_panic(expected = "rht_sign_f32 index out of range 0..512")]
fn rht_sign_f32_rejects_out_of_range_index() {
    let _ = rht_sign_f32(512);
}

#[test]
fn kv_quant_mode_roundtrip_and_fail_closed_parse() {
    assert_eq!(KvQuantMode::default(), KvQuantMode::RhtInt8);
    assert_eq!(KvQuantMode::RhtInt8 as u8, 1);
    assert_eq!(KvQuantMode::F32 as u8, 2);

    assert_eq!(KvQuantMode::RhtInt8.as_str(), "rht_int8");
    assert_eq!(KvQuantMode::F32.as_str(), "f32");

    assert_eq!(KvQuantMode::parse_str("rht_int8"), Ok(KvQuantMode::RhtInt8));
    assert_eq!(KvQuantMode::parse_str("  f32 \n"), Ok(KvQuantMode::F32));
    assert!(KvQuantMode::parse_str("fp16").is_err());
    assert!(KvQuantMode::parse_str("RHT_INT8").is_err());
    assert!(KvQuantMode::parse_str("").is_err());
}

#[test]
fn ptx_kernel_jit_attr_zero_spill_and_reg_ceiling_gate() {
    assert_eq!(MAX_HOT_PTX_KERNEL_REGS, 128);

    let ok = PtxKernelJitAttr {
        module_name: "rht_kv_quant_i8".to_string(),
        num_regs: 128,
        local_size_bytes: 0,
        shared_size_bytes: 4096,
        max_threads_per_block: 512,
    };
    assert!(ok.passes_zero_spill_gate());

    let spilled = PtxKernelJitAttr {
        local_size_bytes: 4,
        ..ok.clone()
    };
    assert!(!spilled.passes_zero_spill_gate());

    let too_many_regs = PtxKernelJitAttr {
        num_regs: 129,
        ..ok.clone()
    };
    assert!(!too_many_regs.passes_zero_spill_gate());

    let zero_threads = PtxKernelJitAttr {
        max_threads_per_block: 0,
        ..ok
    };
    assert!(!zero_threads.passes_zero_spill_gate());
}

#[test]
fn compute_sol_pct_reports_roofline_and_handles_invalid_inputs_fail_closed() {
    let rep: SolPctReport = compute_sol_pct(1_000_000_000, 1_000_000_000_000, 0.004, 500.0, 40.0);
    assert!((rep.achieved_gbps - 250.0).abs() < 1e-9);
    assert!((rep.bw_sol_pct - 50.0).abs() < 1e-9);
    assert!((rep.achieved_tflops - 250.0).abs() < 1e-9);
    assert!((rep.compute_sol_pct - 625.0).abs() < 1e-9);
    assert!((rep.effective_sol_pct - 625.0).abs() < 1e-9);

    let bw_bound = compute_sol_pct(415_000_000, 100_000_000, 0.001, 504.05, 35.5);
    assert!((bw_bound.achieved_gbps - 415.0).abs() < 1e-9);
    assert!(bw_bound.bw_sol_pct > 82.0 && bw_bound.bw_sol_pct < 83.0);
    assert_eq!(bw_bound.effective_sol_pct, bw_bound.bw_sol_pct);

    for bad_elapsed in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let r = compute_sol_pct(1_000_000, 1_000_000, bad_elapsed, 500.0, 35.0);
        assert_eq!(r.achieved_gbps, 0.0);
        assert_eq!(r.achieved_tflops, 0.0);
        assert_eq!(r.bw_sol_pct, 0.0);
        assert_eq!(r.compute_sol_pct, 0.0);
        assert_eq!(r.effective_sol_pct, 0.0);
    }
    let zero_peaks = compute_sol_pct(1_000_000, 1_000_000, 0.001, 0.0, f64::NAN);
    assert_eq!(zero_peaks.bw_sol_pct, 0.0);
    assert_eq!(zero_peaks.compute_sol_pct, 0.0);
    assert_eq!(zero_peaks.effective_sol_pct, 0.0);
}

#[test]
fn spec_width_bucket_mappings_and_fail_closed_fallback() {
    assert_eq!(SpecWidthBucket::default(), SpecWidthBucket::M1);
    assert_eq!(
        SpecWidthBucket::ALL,
        [SpecWidthBucket::M1, SpecWidthBucket::M2, SpecWidthBucket::M4]
    );
    let expected_widths = [1usize, 2, 4];
    for (idx, (&bucket, &width)) in SpecWidthBucket::ALL
        .iter()
        .zip(expected_widths.iter())
        .enumerate()
    {
        assert_eq!(bucket.as_width(), width);
        assert_eq!(bucket.as_index(), idx);
        assert_eq!(SpecWidthBucket::from_index(idx), bucket);
    }
    assert_eq!(SpecWidthBucket::from_index(3), SpecWidthBucket::M1);
    assert_eq!(SpecWidthBucket::from_index(usize::MAX), SpecWidthBucket::M1);
}

#[test]
fn openai_error_code_strings_and_http_statuses() {
    let cases = [
        (
            OpenAiErrorCode::ContextLengthExceeded,
            "context_length_exceeded",
            400u16,
        ),
        (
            OpenAiErrorCode::CapacityExhausted,
            "capacity_exhausted",
            503u16,
        ),
        (OpenAiErrorCode::ModelNotFound, "model_not_found", 404u16),
        (
            OpenAiErrorCode::DaemonUnavailable,
            "daemon_unavailable",
            503u16,
        ),
        (OpenAiErrorCode::InvalidRequest, "invalid_request", 400u16),
        (
            OpenAiErrorCode::UnsupportedModality,
            "unsupported_modality",
            400u16,
        ),
    ];
    for (code, expected_str, expected_status) in cases {
        assert_eq!(code.as_str(), expected_str);
        assert_eq!(code.http_status(), expected_status);
    }
}

#[test]
fn turn_timings_and_gateway_health_snapshot_defaults_and_fields() {
    let t_def = TurnTimingsReport::default();
    assert_eq!(t_def.ttft_ms, 0.0);
    assert_eq!(t_def.cached_prompt_tokens, 0);
    assert_eq!(t_def.reasoning_tokens, 0);

    let t = TurnTimingsReport {
        ttft_ms: 14.2,
        prefill_tok_s: 1850.0,
        decode_tok_s: 118.4,
        spec_proposed: 64,
        spec_accepted: 48,
        gpu_hit_pct: 84.5,
        sol_pct: 81.2,
        cached_prompt_tokens: 1024,
        reasoning_tokens: 192,
    };
    assert_eq!(t.spec_accepted, 48);
    assert_eq!(t.cached_prompt_tokens, 1024);
    assert_eq!(t.reasoning_tokens, 192);

    let h_def = GatewayHealthSnapshot::default();
    assert!(!h_def.ready);
    assert!(!h_def.draining);
    assert_eq!(h_def.kv_quant, KvQuantMode::RhtInt8);

    let h = GatewayHealthSnapshot {
        ready: true,
        draining: false,
        free_slots: 12,
        total_slots: 16,
        kv_free_pct: 75.5,
        queued_requests: 2,
        generation_epoch: 7,
        kv_quant: KvQuantMode::F32,
    };
    assert!(h.ready && !h.draining);
    assert_eq!(h.free_slots, 12);
    assert_eq!(h.generation_epoch, 7);
    assert_eq!(h.kv_quant, KvQuantMode::F32);
}

#[test]
fn compute_device_sol_report_and_allocated_device_bytes_contract() {
    fn check_cortex(cortex: &mut dyn HotCortexPort) {
        cortex.wake_p0_if_needed().expect("wake P0");
        assert_eq!(cortex.allocated_device_bytes(), 0);

        let rep = compute_device_sol_report(cortex.device_caps(), 400_000_000, 2_000_000_000, 0.001);
        assert!(rep.achieved_gbps > 0.0);
        assert!(rep.effective_sol_pct > 0.0 && rep.effective_sol_pct.is_finite());

        let b1 = cortex.alloc_device_buffer(4096).expect("alloc 4 KiB");
        assert_eq!(cortex.allocated_device_bytes(), 4096);
        let b2 = cortex.alloc_device_buffer(16384).expect("alloc 16 KiB");
        assert_eq!(cortex.allocated_device_bytes(), 20480);

        cortex.free_device_buffer(b1).expect("free b1");
        assert_eq!(cortex.allocated_device_bytes(), 16384);
        cortex.free_device_buffer(b2).expect("free b2");
        assert_eq!(cortex.allocated_device_bytes(), 0);

        for _ in 0..64 {
            let tmp = cortex.alloc_device_buffer(8192).expect("reuse slot alloc");
            assert_eq!(cortex.allocated_device_bytes(), 8192);
            cortex.free_device_buffer(tmp).expect("reuse slot free");
            assert_eq!(cortex.allocated_device_bytes(), 0);
        }
    }

    let mut sim = SimHotCortex::new(4).expect("open SimHotCortex");
    check_cortex(&mut sim);

    let cfg = CortexPipelineConfig::default_for_layers(4).expect("pipeline cfg");
    if let Ok(mut cuda) = CudaDriverCortex::try_open_with_config(0, cfg) {
        check_cortex(&mut cuda);
    }
}

#[test]
fn all_builtin_ptx_kernels_pass_zero_spill_gate_and_reject_local_spill_ptx() {
    let spilling_ptx = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_test_spilling_kernel(.param .u64 p_out, .param .u32 p_idx)\n\
{\n\
    .local .align 4 .b8 l_buf[64];\n\
    .reg .u32 %r<4>;\n\
    .reg .u64 %rd<5>;\n\
    ld.param.u64 %rd1, [p_out];\n\
    ld.param.u32 %r1, [p_idx];\n\
    cvta.to.global.u64 %rd2, %rd1;\n\
    cvt.u64.u32 %rd3, %r1;\n\
    and.b64 %rd3, %rd3, 60;\n\
    st.local.u32 [l_buf+0], %r1;\n\
    mov.u64 %rd4, l_buf;\n\
    add.u64 %rd4, %rd4, %rd3;\n\
    ld.local.u32 %r2, [%rd4];\n\
    st.global.u32 [%rd2], %r2;\n\
    ret;\n\
}\n\0";

    fn verify_zero_spill_audit(cortex: &mut dyn HotCortexPort, label: &str) {
        cortex.wake_p0_if_needed().expect("wake P0");
        load_builtin_vision_kernels(cortex).expect("load all builtin hot + vision PTX kernels");

        let report = cortex
            .audit_hot_kernels_zero_spill()
            .expect("all builtin PTX kernels must pass zero-spill gate");
        assert!(
            report.len() >= BUILTIN_HOT_PTX_MODULES.len() + 2,
            "{label}: expected >= {} audited modules, got {}",
            BUILTIN_HOT_PTX_MODULES.len() + 2,
            report.len()
        );
        let mut max_regs = 0u32;
        for attr in &report {
            assert_eq!(
                attr.local_size_bytes, 0,
                "{label}: module {} spilled {} B to .local",
                attr.module_name, attr.local_size_bytes
            );
            assert!(
                attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
                "{label}: module {} used {} regs > {MAX_HOT_PTX_KERNEL_REGS}",
                attr.module_name,
                attr.num_regs
            );
            assert!(attr.passes_zero_spill_gate());
            max_regs = max_regs.max(attr.num_regs);
        }
        println!(
            "[{label} Zero-Spill Audit] audited_kernels={} max_regs={} all_local_size_bytes=0",
            report.len(),
            max_regs
        );
    }

    let mut sim = SimHotCortex::new(4).expect("open SimHotCortex");
    verify_zero_spill_audit(&mut sim, "SimHotCortex");
    assert!(matches!(
        sim.load_module_image(
            "__test_spilling_mod",
            spilling_ptx,
            "saebyeok_test_spilling_kernel"
        ),
        Err(CortexError::PtxKernelZeroSpillGateFailed {
            local_size_bytes,
            ..
        }) if local_size_bytes > 0
    ));

    let cfg = CortexPipelineConfig::default_for_layers(4).expect("pipeline cfg");
    if let Ok(mut cuda) = CudaDriverCortex::try_open_with_config(0, cfg) {
        verify_zero_spill_audit(&mut cuda, "LiveCUDA");
        assert!(matches!(
            cuda.load_module_image(
                "__test_spilling_mod",
                spilling_ptx,
                "saebyeok_test_spilling_kernel"
            ),
            Err(CortexError::PtxKernelZeroSpillGateFailed {
                local_size_bytes,
                ..
            }) if local_size_bytes > 0
        ));
    }
}
