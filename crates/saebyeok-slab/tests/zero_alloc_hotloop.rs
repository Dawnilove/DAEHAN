#![allow(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Integration test enforcing `post_init_alloc_bytes == 0` across 10,000 `DHSLAB02` SuperSlab
//! cold-cortex inference (`1.65-bit` VQ-LUT + `1.58-bit` L3 sentinel + `KvPrefixRing` + `10 ms`
//! 4-Queue Lyapunov endocrine controller) steps using a global `CountingAlloc` wrapper.

use core::hint::black_box;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::{Arc, Mutex};

use saebyeok_contract::{
    ElasticHugePagePolicy, PsiSample, QUANT_FORMAT_TERNARY_PACKED_1_58B,
    QUANT_FORMAT_TERNARY_TILED_1_58B, QUANT_FORMAT_VQ_1_65B,
};
use saebyeok_core::{
    distill_sleep_micro_expert_slot_i8, endocrine_controller_step, eval_sleep_micro_expert_into_f32,
    pack_trits_into, quantize_row_symmetric_i8, vq165_pack_row_into, vq165_packed_row_bytes,
    CausalOnlineRidgeGate, CausalSuffixAutomatonDrafter, GlobalWTinyLfuTracker,
    LyapunovDeficitQueues, STEP_WCET_MS,
};
use saebyeok_slab::{
    deserialize_dhsleep1_generation, lut_scratch_len, pack_cold_expert_vq_ffn,
    pack_gemv_tiled_into, packed_gemv_tiled_len, serialize_dhslab02,
    serialize_dhsleep1_generation, serialize_single_layer_dhslab02, AlignedArena,
    ColdExpertBuildEntry, ColdExpertWorkerPool, ElasticPoolController, EpochSlabStore,
    EpochSleepBankStore, KvPrefixRing, LayerSuperSlabBuildEntry, LoadedSuperSlabGeneration,
    SleepGenerationSlot, TernaryLutDispatcher, Vq165LutDispatcher, MAX_SPEC_BATCH_TOKENS,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);
static POST_INIT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static POST_INIT_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());

// SAFETY: Delegates directly to `std::alloc::System` while recording atomic allocation stats.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            POST_INIT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            POST_INIT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            POST_INIT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            POST_INIT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            POST_INIT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            POST_INIT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl TrackingGuard {
    fn start() -> Self {
        POST_INIT_ALLOC_BYTES.store(0, Ordering::SeqCst);
        POST_INIT_ALLOC_COUNT.store(0, Ordering::SeqCst);
        TRACKING_ACTIVE.store(true, Ordering::SeqCst);
        Self
    }

    fn snapshot_and_stop(self) -> (usize, usize) {
        TRACKING_ACTIVE.store(false, Ordering::SeqCst);
        let bytes = POST_INIT_ALLOC_BYTES.load(Ordering::SeqCst);
        let count = POST_INIT_ALLOC_COUNT.load(Ordering::SeqCst);
        core::mem::forget(self);
        (bytes, count)
    }
}

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING_ACTIVE.store(false, Ordering::SeqCst);
    }
}

#[test]
fn test_zero_alloc_dhslab02_hotloop_10k_steps() {
    let _serial = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // --- Init phase (allocations permitted strictly here) ---
    const ROWS: usize = 32;
    const COLS: usize = 256;

    let mut codebook_64 = [0i8; 64];
    for (i, slot) in codebook_64.iter_mut().enumerate() {
        *slot = (i as i8 * 2) - 63;
    }

    let vq_row_bytes = vq165_packed_row_bytes(COLS);
    let mut vq_matrix = vec![0u8; ROWS * vq_row_bytes];
    let mut idx_buf = [0u8; COLS];
    for r in 0..ROWS {
        for (c, slot) in idx_buf.iter_mut().enumerate() {
            *slot = ((r * 17 + c * 5) & 0x3F) as u8;
        }
        let start = r * vq_row_bytes;
        vq165_pack_row_into(&idx_buf, COLS, &mut vq_matrix[start..start + vq_row_bytes]);
    }
    let row_scales = [0.015625f32; ROWS];

    let mut raw_trits = vec![0i8; ROWS * COLS];
    for (i, w) in raw_trits.iter_mut().enumerate() {
        *w = match i % 3 {
            0 => 1,
            1 => -1,
            _ => 0,
        };
    }
    let tiled_len = packed_gemv_tiled_len(ROWS, COLS);
    let mut tiled_buf = vec![0u8; tiled_len];
    pack_gemv_tiled_into(&raw_trits, ROWS, COLS, &mut tiled_buf);

    let mut row_packed = vec![0u8; COLS.div_ceil(4)];
    pack_trits_into(&raw_trits[..COLS], &mut row_packed);

    let l0_experts = [
        ColdExpertBuildEntry {
            expert_id: 0,
            rows: ROWS as u32,
            cols: COLS as u32,
            quant_format: QUANT_FORMAT_VQ_1_65B,
            flags: 0,
            codebook_crc32c: 0,
            payload: &vq_matrix,
        },
        ColdExpertBuildEntry {
            expert_id: 1,
            rows: ROWS as u32,
            cols: COLS as u32,
            quant_format: QUANT_FORMAT_TERNARY_TILED_1_58B,
            flags: 0,
            codebook_crc32c: 0,
            payload: &tiled_buf,
        },
    ];
    let l1_experts = [ColdExpertBuildEntry {
        expert_id: 2,
        rows: 1,
        cols: COLS as u32,
        quant_format: QUANT_FORMAT_TERNARY_PACKED_1_58B,
        flags: 0,
        codebook_crc32c: 0,
        payload: &row_packed,
    }];
    let layers = [
        LayerSuperSlabBuildEntry::new(true, &l0_experts),
        LayerSuperSlabBuildEntry::new(false, &l1_experts),
    ];

    let slab_arena = serialize_dhslab02(&layers, 16, 256, 0.97, 0).expect("serialize DHSLAB02");
    let generation =
        LoadedSuperSlabGeneration::from_aligned_arena(slab_arena).expect("load DHSLAB02");
    let store = EpochSlabStore::new(generation, 32);

    let mut kv_ring = KvPrefixRing::new(16, 512).expect("kv ring");
    let kv_payload = [0x42u8; 256];
    for slot_id in 0u64..8 {
        kv_ring
            .insert(0xCAFE_0000 + slot_id, 128, &kv_payload, slot_id < 2)
            .expect("pre-populate kv");
    }

    let mut activations = [0i8; COLS];
    for (i, x) in activations.iter_mut().enumerate() {
        *x = ((i as i32 * 13 - 128) as i8).clamp(-128, 127);
    }
    let mut out_f32 = [0.0f32; ROWS];
    let mut out_i32 = [0i32; ROWS];
    let mut lut_scratch_arena =
        AlignedArena::new_cacheline_aligned(lut_scratch_len(COLS)).expect("lut scratch");
    let lut_scratch = lut_scratch_arena.as_mut_slice();

    let vq_dispatcher = Vq165LutDispatcher::new();
    let ternary_dispatcher = TernaryLutDispatcher::new();
    let mut pool_ctrl = ElasticPoolController::new(ElasticHugePagePolicy::for_host_ram_gb(32));
    let mut queues = LyapunovDeficitQueues::default();

    // 5. Phase 4 DHSLEEP1 EpochSleepBankStore + pre-allocated scratch (`0 B` hot-loop heap alloc)
    const SLEEP_DIM: usize = 32;
    const SLEEP_RANK: usize = 8;
    let mut sleep_fail_h = [0.0f32; SLEEP_DIM];
    sleep_fail_h[0] = 0.92;
    sleep_fail_h[1] = 0.39;
    let mut sleep_corr = [0.0f32; SLEEP_DIM];
    sleep_corr[2] = 0.75;
    sleep_corr[3] = 0.66;
    let mut sleep_anchor = [0.0f32; SLEEP_DIM];
    sleep_anchor[SLEEP_DIM - 1] = 1.0;
    let sleep_slot = distill_sleep_micro_expert_slot_i8(
        7,
        1,
        SLEEP_RANK,
        &[&sleep_fail_h],
        &[&sleep_corr],
        &[&sleep_anchor],
    )
    .expect("distill sleep slot");
    let sleep_arena = serialize_dhsleep1_generation(
        1,
        39,
        40,
        SLEEP_DIM as u32,
        SLEEP_RANK as u32,
        4,
        &[sleep_slot],
    )
    .expect("serialize DHSLEEP1");
    let sleep_gen = Arc::new(
        deserialize_dhsleep1_generation(sleep_arena.as_slice(), SleepGenerationSlot::GenA)
            .expect("deserialize DHSLEEP1"),
    );
    let sleep_store = EpochSleepBankStore::with_generation(sleep_gen);
    let mut sleep_scratch = [0.0f32; SLEEP_RANK];
    let mut sleep_delta = [0.0f32; SLEEP_DIM];
    let mut sleep_fire_hits: u64 = 0;

    // --- Hot loop: 10,000 steps MUST perform ZERO heap allocations ---
    let guard = TrackingGuard::start();
    let mut checksum: i64 = 0;

    for step in 0u64..10_000 {
        let reader = store.acquire_reader().expect("reader");
        let gen = reader.generation().expect("active generation");

        // 1. 1.65-bit VQ-LUT GEMV (AVX-512 VBMI+VNNI -> AVX2 -> Scalar ladder) on 64B-aligned subslice
        let (_, vq_slice) = gen.layer_expert_slice(0, 0).expect("layer 0 expert 0");
        let _backend = vq_dispatcher.gemv_checked(
            vq_slice,
            &codebook_64,
            &row_scales,
            0.0625,
            &activations,
            ROWS,
            COLS,
            &mut out_f32,
            None,
        );
        checksum = checksum.wrapping_add(out_f32[(step as usize) % ROWS] as i64);

        // 2. 1.58-bit L3 sentinel ternary GEMV + packed dot
        let (_, tern_slice) = gen.layer_expert_slice(0, 1).expect("layer 0 expert 1");
        let used_avx2 = ternary_dispatcher.gemv_tiled_checked(
            tern_slice,
            &activations,
            ROWS,
            COLS,
            &mut out_i32,
            lut_scratch,
            None,
            1.0,
        );
        checksum = checksum.wrapping_add(i64::from(out_i32[(step as usize) % ROWS]));
        checksum = checksum.wrapping_add(i64::from(used_avx2));

        let (_, dot_slice) = gen.layer_expert_slice(1, 2).expect("layer 1 expert 2");
        let (dot_val, _) =
            ternary_dispatcher.dot_packed_checked(dot_slice, &activations, None, 1.0);
        checksum = checksum.wrapping_add(i64::from(dot_val));

        // 3. DeltaNet footer zero-alloc read + KV-Prefix ring lookup
        if let Some(footer) = gen.layer_deltanet_footer(0) {
            checksum = checksum.wrapping_add(i64::from(footer.is_deltanet_layer));
        }
        let key = 0xCAFE_0000 + (step & 7);
        if let Some((toks, kv_slice)) = kv_ring.lookup(key) {
            checksum = checksum.wrapping_add(i64::from(toks) + i64::from(kv_slice[0]));
        }
        if (step & 1023) == 512 {
            let _ = kv_ring.insert(0xCAFE_0007, 128, &kv_payload, false);
        }

        // 4. 10ms 4-Queue Lyapunov Endocrine step (0 exp(), 0 alloc) + Elastic pool tick
        let action = endocrine_controller_step(
            1.2,
            queues.q_vram,
            queues.q_bus,
            queues.q_dram,
            queues.q_tbw,
            2.5,
            0.78,
            20.0,
            false,
        );
        queues.update_tick(&action, 0.85, 1.40, 1.60, 0.25, 0.10);
        let decision = pool_ctrl.evaluate(&PsiSample {
            cpu_some_pct: 4.0,
            mem_some_pct: 2.0,
            cpu_total_us: step * 10,
            mem_total_us: step * 5,
            sample_mono_ms: step * 10,
            mem_available_mb: 16384,
        });
        checksum = checksum
            .wrapping_add(i64::from(action.k_active) + i64::from(decision.target_pool_mb));

        // 5. Phase 4 DHSLEEP1 EpochSleepBankStore snapshot + Post-Attn(40) micro-expert eval (`0 B` alloc)
        if let Some(sgen) = sleep_store.load_generation() {
            for s in sgen.slots() {
                if eval_sleep_micro_expert_into_f32(
                    &sleep_fail_h,
                    s,
                    &mut sleep_scratch,
                    &mut sleep_delta,
                    1.5,
                ) {
                    sleep_fire_hits += 1;
                    checksum = checksum.wrapping_add((sleep_delta[2] * 1000.0) as i64);
                }
            }
        }
    }

    let (post_init_alloc_bytes, post_init_alloc_count) = guard.snapshot_and_stop();
    let final_checksum = black_box(checksum);

    assert_eq!(
        post_init_alloc_bytes, 0,
        "hot loop allocated {post_init_alloc_bytes} bytes ({post_init_alloc_count} calls) post-init!"
    );
    assert_eq!(post_init_alloc_count, 0);
    assert_ne!(final_checksum, 0);
    assert_eq!(vq_dispatcher.fallback_count(), 0);
    assert_eq!(ternary_dispatcher.fallback_count(), 0);
    assert_eq!(kv_ring.hits(), 10_000);
    assert_eq!(sleep_fire_hits, 10_000);
}

#[test]
fn test_zero_alloc_cold_expert_worker_pool_1k_steps() {
    let _serial = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // --- Init phase (allocations permitted strictly here) ---
    const HIDDEN_DIM: usize = 256;
    const INTERMEDIATE_DIM: usize = 256;
    const NUM_EXPERTS: u32 = 8;

    let make_weights = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed ^ 0x517C_C1B7_2722_0A95;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push((((s & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.2);
        }
        v
    };

    let mut payloads: Vec<(u32, Vec<u8>, u32)> = Vec::with_capacity(NUM_EXPERTS as usize);
    for eid in 0..NUM_EXPERTS {
        let base = 0xBEEF_0000u64 + u64::from(eid) * 997;
        let gate = make_weights(INTERMEDIATE_DIM * HIDDEN_DIM, base + 1);
        let up = make_weights(INTERMEDIATE_DIM * HIDDEN_DIM, base + 2);
        let down = make_weights(HIDDEN_DIM * INTERMEDIATE_DIM, base + 3);
        let (bytes, crc) = pack_cold_expert_vq_ffn(
            HIDDEN_DIM as u32,
            INTERMEDIATE_DIM as u32,
            &gate,
            &up,
            &down,
            2,
        )
        .expect("pack cold VQFF");
        payloads.push((eid, bytes, crc));
    }

    let entries: Vec<ColdExpertBuildEntry<'_>> = payloads
        .iter()
        .map(|(eid, bytes, crc)| ColdExpertBuildEntry {
            expert_id: *eid,
            rows: INTERMEDIATE_DIM as u32,
            cols: HIDDEN_DIM as u32,
            quant_format: QUANT_FORMAT_VQ_1_65B,
            flags: 0,
            codebook_crc32c: *crc,
            payload: bytes.as_slice(),
        })
        .collect();

    let slab_arena =
        serialize_single_layer_dhslab02(&entries, NUM_EXPERTS, 256, 0.97).expect("serialize");
    let generation =
        LoadedSuperSlabGeneration::from_aligned_arena(slab_arena).expect("load generation");
    let store = Arc::new(EpochSlabStore::new(generation, 32));

    let pool = ColdExpertWorkerPool::new(Arc::clone(&store), HIDDEN_DIM, INTERMEDIATE_DIM, 4)
        .expect("construct 4-worker ColdExpertWorkerPool");
    assert_eq!(pool.num_workers(), 4);

    let x_f32: Vec<f32> = (0..HIDDEN_DIM)
        .map(|i| ((i as f32) * 0.11).sin() * 1.5)
        .collect();
    let mut act_i8 = [0i8; HIDDEN_DIM];
    let act_scale = quantize_row_symmetric_i8(&x_f32, &mut act_i8);
    let mut out_accum = [0.0f32; HIDDEN_DIM];

    let selected_cold: [(u32, f32); 8] = [
        (0, 0.125),
        (1, 0.150),
        (2, 0.100),
        (3, 0.175),
        (4, 0.080),
        (5, 0.120),
        (6, 0.110),
        (7, 0.140),
    ];

    // --- Hot loop: 1,000 multi-expert calls under active-turn spin MUST perform ZERO heap allocations ---
    let guard = TrackingGuard::start();
    let mut checksum: f64 = 0.0;

    {
        let _spin = pool.enter_active_turn();
        for step in 0..1_000usize {
            let backend = pool
                .eval_layer_cold_experts_into(0, &selected_cold, &act_i8, act_scale, &mut out_accum)
                .expect("cold pool eval");
            assert!(backend.is_some());
            checksum += f64::from(out_accum[step % HIDDEN_DIM]);
        }
    }

    let (post_init_alloc_bytes, post_init_alloc_count) = guard.snapshot_and_stop();
    let final_checksum = black_box(checksum);

    assert_eq!(
        post_init_alloc_bytes, 0,
        "cold worker pool hot loop allocated {post_init_alloc_bytes} bytes ({post_init_alloc_count} calls) post-init!"
    );
    assert_eq!(post_init_alloc_count, 0);
    assert!(final_checksum.is_finite() && final_checksum != 0.0);

    drop(pool);
}

#[test]
fn test_zero_alloc_cold_expert_row_stripe_1_2_4_batches() {
    let _serial = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // --- Init phase (allocations permitted strictly here) ---
    const HIDDEN_DIM: usize = 256;
    const INTERMEDIATE_DIM: usize = 256;
    const NUM_EXPERTS: u32 = 4;

    let make_weights = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push((((s & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.2);
        }
        v
    };

    let mut payloads: Vec<(u32, Vec<u8>, u32)> = Vec::with_capacity(NUM_EXPERTS as usize);
    for eid in 0..NUM_EXPERTS {
        let base = 0xC01D_5000u64 + u64::from(eid) * 1_009;
        let gate = make_weights(INTERMEDIATE_DIM * HIDDEN_DIM, base + 1);
        let up = make_weights(INTERMEDIATE_DIM * HIDDEN_DIM, base + 2);
        let down = make_weights(HIDDEN_DIM * INTERMEDIATE_DIM, base + 3);
        let (bytes, crc) = pack_cold_expert_vq_ffn(
            HIDDEN_DIM as u32,
            INTERMEDIATE_DIM as u32,
            &gate,
            &up,
            &down,
            2,
        )
        .expect("pack cold VQFF");
        payloads.push((eid, bytes, crc));
    }

    let entries: Vec<ColdExpertBuildEntry<'_>> = payloads
        .iter()
        .map(|(eid, bytes, crc)| ColdExpertBuildEntry {
            expert_id: *eid,
            rows: INTERMEDIATE_DIM as u32,
            cols: HIDDEN_DIM as u32,
            quant_format: QUANT_FORMAT_VQ_1_65B,
            flags: 0,
            codebook_crc32c: *crc,
            payload: bytes.as_slice(),
        })
        .collect();

    let slab_arena =
        serialize_single_layer_dhslab02(&entries, NUM_EXPERTS, 256, 0.97).expect("serialize");
    let generation =
        LoadedSuperSlabGeneration::from_aligned_arena(slab_arena).expect("load generation");
    let store = Arc::new(EpochSlabStore::new(generation, 32));

    let pool = ColdExpertWorkerPool::new(Arc::clone(&store), HIDDEN_DIM, INTERMEDIATE_DIM, 8)
        .expect("construct 8-worker ColdExpertWorkerPool");
    assert_eq!(pool.num_workers(), 8);

    let x_f32: Vec<f32> = (0..HIDDEN_DIM)
        .map(|i| ((i as f32) * 0.17).sin() * 1.4)
        .collect();
    let mut act_i8 = [0i8; HIDDEN_DIM];
    let act_scale = quantize_row_symmetric_i8(&x_f32, &mut act_i8);
    let mut out_accum = [0.0f32; HIDDEN_DIM];

    let batch_1: [(u32, f32); 1] = [(2, 0.75)];
    let batch_2: [(u32, f32); 2] = [(0, 0.45), (3, 0.55)];
    let batch_4: [(u32, f32); 4] = [(0, 0.20), (1, 0.30), (2, 0.25), (3, 0.25)];
    let batches: [&[(u32, f32)]; 3] = [&batch_1, &batch_2, &batch_4];

    // --- Hot loop: 1, 2 (row-striped) and 4 (whole-expert) MUST perform ZERO heap allocations ---
    for &selected_cold in &batches {
        let guard = TrackingGuard::start();
        let mut checksum: f64 = 0.0;

        {
            let _spin = pool.enter_active_turn();
            for step in 0..250usize {
                let backend = pool
                    .eval_layer_cold_experts_into(
                        0,
                        selected_cold,
                        &act_i8,
                        act_scale,
                        &mut out_accum,
                    )
                    .expect("cold pool eval");
                assert!(backend.is_some());
                checksum += f64::from(out_accum[step % HIDDEN_DIM]);
            }
        }

        let (post_init_alloc_bytes, post_init_alloc_count) = guard.snapshot_and_stop();
        let final_checksum = black_box(checksum);

        assert_eq!(
            post_init_alloc_bytes, 0,
            "cold worker pool (len={}) allocated {post_init_alloc_bytes} bytes ({post_init_alloc_count} calls) post-init!",
            selected_cold.len()
        );
        assert_eq!(
            post_init_alloc_count, 0,
            "cold worker pool (len={}) made {post_init_alloc_count} heap allocations post-init!",
            selected_cold.len()
        );
        assert!(final_checksum.is_finite() && final_checksum != 0.0);
    }

    drop(pool);
}

#[test]
fn test_zero_alloc_union_batch_q24_40_and_general_90tps_policy_hotloop() {
    let _serial = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // --- Init phase (allocations permitted strictly here) ---
    const HIDDEN_DIM: usize = 256;
    const INTERMEDIATE_DIM: usize = 256;
    const NUM_EXPERTS: u32 = 8;

    let make_weights = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed ^ 0xA076_1D64_78BD_642F;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push((((s & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.22);
        }
        v
    };

    let mut payloads: Vec<(u32, Vec<u8>, u32)> = Vec::with_capacity(NUM_EXPERTS as usize);
    for eid in 0..NUM_EXPERTS {
        let base = 0x9090_0000u64 + u64::from(eid) * 1_013;
        let gate = make_weights(INTERMEDIATE_DIM * HIDDEN_DIM, base + 1);
        let up = make_weights(INTERMEDIATE_DIM * HIDDEN_DIM, base + 2);
        let down = make_weights(HIDDEN_DIM * INTERMEDIATE_DIM, base + 3);
        let (bytes, crc) = pack_cold_expert_vq_ffn(
            HIDDEN_DIM as u32,
            INTERMEDIATE_DIM as u32,
            &gate,
            &up,
            &down,
            2,
        )
        .expect("pack cold VQFF");
        payloads.push((eid, bytes, crc));
    }

    let entries: Vec<ColdExpertBuildEntry<'_>> = payloads
        .iter()
        .map(|(eid, bytes, crc)| ColdExpertBuildEntry {
            expert_id: *eid,
            rows: INTERMEDIATE_DIM as u32,
            cols: HIDDEN_DIM as u32,
            quant_format: QUANT_FORMAT_VQ_1_65B,
            flags: 0,
            codebook_crc32c: *crc,
            payload: bytes.as_slice(),
        })
        .collect();

    let slab_arena =
        serialize_single_layer_dhslab02(&entries, NUM_EXPERTS, 256, 0.97).expect("serialize");
    let generation =
        LoadedSuperSlabGeneration::from_aligned_arena(slab_arena).expect("load generation");
    let store = Arc::new(EpochSlabStore::new(generation, 32));

    let pool_1 = ColdExpertWorkerPool::new(Arc::clone(&store), HIDDEN_DIM, INTERMEDIATE_DIM, 1)
        .expect("construct 1-worker ColdExpertWorkerPool");
    let pool_8 = ColdExpertWorkerPool::new(Arc::clone(&store), HIDDEN_DIM, INTERMEDIATE_DIM, 8)
        .expect("construct 8-worker ColdExpertWorkerPool");

    let mut acts_i8 = [[0i8; HIDDEN_DIM]; MAX_SPEC_BATCH_TOKENS];
    let mut act_scales = [0.0f32; MAX_SPEC_BATCH_TOKENS];
    for m in 0..MAX_SPEC_BATCH_TOKENS {
        let x_f32: Vec<f32> = (0..HIDDEN_DIM)
            .map(|i| (((i + m * 19) as f32) * 0.13).sin() * (1.25 + 0.15 * (m as f32)))
            .collect();
        act_scales[m] = quantize_row_symmetric_i8(&x_f32, &mut acts_i8[m]);
    }
    let act_refs: [&[i8]; MAX_SPEC_BATCH_TOKENS] = [
        &acts_i8[0],
        &acts_i8[1],
        &acts_i8[2],
        &acts_i8[3],
    ];

    let mut out1_bufs = [[0i64; HIDDEN_DIM]; MAX_SPEC_BATCH_TOKENS];
    let mut out8_bufs = [[0i64; HIDDEN_DIM]; MAX_SPEC_BATCH_TOKENS];

    let m1_t0: [(u32, f32); 1] = [(2, 0.80)];
    let m2_t0: [(u32, f32); 2] = [(0, 0.40), (3, 0.60)];
    let m2_t1: [(u32, f32); 2] = [(3, 0.35), (0, 0.65)];
    let m4_t0: [(u32, f32); 3] = [(0, 0.30), (1, 0.40), (2, 0.30)];
    let m4_t1: [(u32, f32); 3] = [(2, 0.25), (3, 0.50), (4, 0.25)];
    let m4_t2: [(u32, f32); 3] = [(4, 0.35), (5, 0.45), (0, 0.20)];
    let m4_t3: [(u32, f32); 3] = [(5, 0.40), (1, 0.35), (3, 0.25)];

    let mut wtlfu = GlobalWTinyLfuTracker::new(40, 256);
    let mut sam = CausalSuffixAutomatonDrafter::with_capacity(64, 160);
    let mut ridge = CausalOnlineRidgeGate::default();
    let mut draft_buf = [0u32; 4];

    // Verify 0 LSB exact parity between 1-worker and 8-worker pools BEFORE zero-alloc hotloop,
    // then run steady-state zero-alloc loop across M=1 (U=1), M=2 (U=2), M=4 (U=6) + policy core.
    let guard = TrackingGuard::start();
    let mut checksum: i64 = 0;

    {
        let _spin = pool_8.enter_active_turn();

        for step in 0..80usize {
            // M = 1, U = 1 (row-striped on 8 workers)
            {
                let per_cold: [&[(u32, f32)]; 1] = [&m1_t0];
                let [ref mut o1_0, ..] = out1_bufs;
                let [ref mut o8_0, ..] = out8_bufs;
                let (b1, u1, c1) = pool_1
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        1,
                        &per_cold,
                        &act_refs[..1],
                        &act_scales[..1],
                        &mut [o1_0.as_mut_slice()],
                    )
                    .expect("pool_1 M=1 U=1");
                let (b8, u8_cnt, c8) = pool_8
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        1,
                        &per_cold,
                        &act_refs[..1],
                        &act_scales[..1],
                        &mut [o8_0.as_mut_slice()],
                    )
                    .expect("pool_8 M=1 U=1");
                assert_eq!((b1, u1, c1), (b8, u8_cnt, c8));
                assert_eq!(u8_cnt, 1);
                assert_eq!(o1_0, o8_0);
                checksum = checksum.wrapping_add(o8_0[step % HIDDEN_DIM]);
            }

            // M = 2, U = 2 (row-striped across both active tokens on 8 workers)
            {
                let per_cold: [&[(u32, f32)]; 2] = [&m2_t0, &m2_t1];
                let [ref mut o1_0, ref mut o1_1, ..] = out1_bufs;
                let [ref mut o8_0, ref mut o8_1, ..] = out8_bufs;
                let (b1, u1, c1) = pool_1
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        2,
                        &per_cold,
                        &act_refs[..2],
                        &act_scales[..2],
                        &mut [o1_0.as_mut_slice(), o1_1.as_mut_slice()],
                    )
                    .expect("pool_1 M=2 U=2");
                let (b8, u8_cnt, c8) = pool_8
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        2,
                        &per_cold,
                        &act_refs[..2],
                        &act_scales[..2],
                        &mut [o8_0.as_mut_slice(), o8_1.as_mut_slice()],
                    )
                    .expect("pool_8 M=2 U=2");
                assert_eq!((b1, u1, c1), (b8, u8_cnt, c8));
                assert_eq!(u8_cnt, 2);
                assert_eq!(o1_0, o8_0);
                assert_eq!(o1_1, o8_1);
                checksum = checksum.wrapping_add(o8_1[step % HIDDEN_DIM]);
            }

            // M = 4, U = 6 (whole-expert parallel sweep across 8 workers)
            {
                let per_cold: [&[(u32, f32)]; 4] = [&m4_t0, &m4_t1, &m4_t2, &m4_t3];
                let [ref mut o1_0, ref mut o1_1, ref mut o1_2, ref mut o1_3] = out1_bufs;
                let [ref mut o8_0, ref mut o8_1, ref mut o8_2, ref mut o8_3] = out8_bufs;
                let (b1, u1, c1) = pool_1
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        4,
                        &per_cold,
                        &act_refs,
                        &act_scales,
                        &mut [
                            o1_0.as_mut_slice(),
                            o1_1.as_mut_slice(),
                            o1_2.as_mut_slice(),
                            o1_3.as_mut_slice(),
                        ],
                    )
                    .expect("pool_1 M=4 U=6");
                let (b8, u8_cnt, c8) = pool_8
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        4,
                        &per_cold,
                        &act_refs,
                        &act_scales,
                        &mut [
                            o8_0.as_mut_slice(),
                            o8_1.as_mut_slice(),
                            o8_2.as_mut_slice(),
                            o8_3.as_mut_slice(),
                        ],
                    )
                    .expect("pool_8 M=4 U=6");
                assert_eq!((b1, u1, c1), (b8, u8_cnt, c8));
                assert_eq!(u8_cnt, 6);
                assert_eq!(o1_0, o8_0);
                assert_eq!(o1_1, o8_1);
                assert_eq!(o1_2, o8_2);
                assert_eq!(o1_3, o8_3);
                checksum = checksum.wrapping_add(o8_3[step % HIDDEN_DIM]);
            }

            // Also verify 0 B heap allocation in GlobalWTinyLfuTracker, SAM drafter (including ring reset),
            // and CausalOnlineRidgeGate in steady-state hot loops!
            let (freq, _) = wtlfu.record_route(step % 40, (step * 7) % 256, 840);
            sam.insert_token((step % 11) as u32);
            let (slen, dcnt) = sam.query_draft_into(3, 8, &mut draft_buf);
            let (m_sel, _, z_opt) = ridge.select_m(slen, dcnt, 0.85, 0.78, false, STEP_WCET_MS, false);
            if let Some(z) = z_opt {
                ridge.update(&z, if step % 3 == 0 { 0.75 } else { 0.5 }, false);
            }
            checksum = checksum.wrapping_add(i64::from(freq) + (m_sel as i64));
        }
    }

    let (post_init_alloc_bytes, post_init_alloc_count) = guard.snapshot_and_stop();
    let final_checksum = black_box(checksum);

    assert_eq!(
        post_init_alloc_bytes, 0,
        "union batch / general_90tps hotloop allocated {post_init_alloc_bytes} bytes ({post_init_alloc_count} calls) post-init!"
    );
    assert_eq!(post_init_alloc_count, 0);
    assert_ne!(final_checksum, 0);

    drop(pool_8);
    drop(pool_1);
}

#[test]
fn test_zero_alloc_ple_direct_store_and_dense_ffn_hotloop() {
    use saebyeok_contract::{
        FfnKind, PleQuantKind, PLE_HEAD_DIM, PLE_QWEN4_LAYER_MULTIPLIERS, PLE_TOTAL_HEADS,
    };
    use saebyeok_core::quantize_matrix_symmetric_i8;
    use saebyeok_slab::{
        eval_dense_ffn_multi_token_i8_into, eval_dense_geglu_i8_into, eval_dense_swiglu_i8_into,
        write_dhple001_file, DenseFfnScratch, DenseI8MatrixView, PleDirectStore,
    };

    struct FileCleanup(std::path::PathBuf);
    impl Drop for FileCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let _serial = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // --- Init phase (allocations permitted strictly here) ---
    let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let ple_path = tmp_dir.join(format!(
        "zero_alloc_ple_hotloop_{}.saebyeok-ple",
        std::process::id()
    ));
    let _cleanup = FileCleanup(ple_path.clone());

    // 16 heads * 32 rows/head = 512 total rows (4 shards x 128 rows)
    let head_primes = [31u64; PLE_TOTAL_HEADS];
    let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
    for h in 0..PLE_TOTAL_HEADS {
        head_offsets[h] = (h as u64) * 32;
    }
    let mut rows = vec![[0.0f32; PLE_HEAD_DIM]; 512];
    for (r, row) in rows.iter_mut().enumerate() {
        for (d, slot) in row.iter_mut().enumerate() {
            let a = ((r * 11 + d * 7) as f32) * 0.04;
            *slot = a.sin() * 0.45 + (a * 0.25).cos() * 0.15;
        }
    }
    write_dhple001_file(
        &ple_path,
        PleQuantKind::Nf4G32,
        1,
        4,
        128,
        248_044,
        248_320,
        PLE_QWEN4_LAYER_MULTIPLIERS,
        head_primes,
        head_offsets,
        &rows,
    )
    .expect("write DHPLE001 fixture");

    // Small 64-slot bounded W-TinyLFU cache forces both warm hits AND cold 4 KiB misses in the hot loop!
    let mut ple_store = PleDirectStore::open_read_only(
        &ple_path,
        false,
        31_744.0,
        22_405.12,
        0.0,
        Some(64),
    )
    .expect("open PleDirectStore");

    let mut ple_out = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];

    // DenseSwiGlu & DenseGeGlu pre-allocated scratch + packed I8 weights
    const DENSE_H: usize = 64;
    const DENSE_I: usize = 128;
    let mk = |n: usize, seed: f32| -> Vec<f32> {
        (0..n).map(|i| (((i as f32) * 0.11 + seed).sin()) * 0.25).collect()
    };
    let (gq, gs) = quantize_matrix_symmetric_i8(&mk(DENSE_I * DENSE_H, 0.2), DENSE_I, DENSE_H);
    let (uq, us) = quantize_matrix_symmetric_i8(&mk(DENSE_I * DENSE_H, 1.3), DENSE_I, DENSE_H);
    let (dq, ds) = quantize_matrix_symmetric_i8(&mk(DENSE_H * DENSE_I, 2.4), DENSE_H, DENSE_I);
    let gw: Vec<u8> = gq.into_iter().map(|v| v as u8).collect();
    let uw: Vec<u8> = uq.into_iter().map(|v| v as u8).collect();
    let dw: Vec<u8> = dq.into_iter().map(|v| v as u8).collect();
    let gs_le: Vec<u8> = gs.into_iter().flat_map(f32::to_le_bytes).collect();
    let us_le: Vec<u8> = us.into_iter().flat_map(f32::to_le_bytes).collect();
    let ds_le: Vec<u8> = ds.into_iter().flat_map(f32::to_le_bytes).collect();

    let gate_v = DenseI8MatrixView { weights_u8: &gw, row_scales_le: &gs_le, rows: DENSE_I, cols: DENSE_H };
    let up_v = DenseI8MatrixView { weights_u8: &uw, row_scales_le: &us_le, rows: DENSE_I, cols: DENSE_H };
    let down_v = DenseI8MatrixView { weights_u8: &dw, row_scales_le: &ds_le, rows: DENSE_H, cols: DENSE_I };
    let mut dense_scratch = DenseFfnScratch::new(DENSE_H, DENSE_I).expect("dense scratch");
    let dense_in = [0.25f32; DENSE_H];
    let mut dense_out0 = [0.0f32; DENSE_H];
    let mut dense_out1 = [0.0f32; DENSE_H];
    let mut dense_out2 = [0.0f32; DENSE_H];
    let mut dense_out3 = [0.0f32; DENSE_H];

    // --- Hot loop: 200 mixed PLE (hits + cold 4 KiB misses) + DenseSwiGlu/GeGlu steps MUST allocate 0 B ---
    let guard = TrackingGuard::start();
    let mut total_hits = 0usize;
    let mut total_misses = 0usize;
    let mut checksum = 0.0f64;

    for step in 0u64..200 {
        // Alternate hot repeated token (hits) and varying tokens (cold misses + W-TinyLFU evictions)
        let w_curr = if step % 2 == 0 { 1512 } else { 2000 + (step % 37) };
        let w_prev1 = if step % 2 == 0 { 999 } else { 1500 + (step % 29) };
        let w_prev2 = if step % 2 == 0 { 888 } else { 1000 + (step % 23) };
        let stats = ple_store
            .lookup_token_ple_into(w_curr, w_prev1, w_prev2, 2, &mut ple_out)
            .expect("zero-alloc PLE lookup");
        total_hits += stats.cache_hits;
        total_misses += stats.cache_misses;
        checksum += f64::from(ple_out[(step as usize) % ple_out.len()]);

        let _ = eval_dense_swiglu_i8_into(
            &gate_v,
            &up_v,
            &down_v,
            &dense_in,
            &mut dense_scratch,
            &mut dense_out0,
        )
        .expect("zero-alloc DenseSwiGlu");
        let _ = eval_dense_geglu_i8_into(
            &gate_v,
            &up_v,
            &down_v,
            &dense_in,
            &mut dense_scratch,
            &mut dense_out1,
        )
        .expect("zero-alloc DenseGeGlu");

        let mut outs_arr: [&mut [f32]; 4] = [
            &mut dense_out0,
            &mut dense_out1,
            &mut dense_out2,
            &mut dense_out3,
        ];
        let _ = eval_dense_ffn_multi_token_i8_into(
            FfnKind::DenseSwiGlu,
            &gate_v,
            &up_v,
            &down_v,
            2,
            [&dense_in, &dense_in, &dense_in, &dense_in],
            &mut dense_scratch,
            &mut outs_arr,
        )
        .expect("zero-alloc multi-token DenseSwiGlu");
        checksum += f64::from(dense_out0[0]) + f64::from(dense_out1[0]);
    }

    let (post_init_alloc_bytes, post_init_alloc_count) = guard.snapshot_and_stop();
    let final_checksum = black_box(checksum);

    assert_eq!(
        post_init_alloc_bytes, 0,
        "PleDirectStore + DenseFfn hotloop allocated {post_init_alloc_bytes} bytes ({post_init_alloc_count} calls) post-init!"
    );
    assert_eq!(post_init_alloc_count, 0);
    assert!(total_hits > 0, "expected warm W-TinyLFU cache hits");
    assert!(total_misses > 0, "expected cold 4 KiB sector misses");
    assert!(final_checksum.is_finite());
}

#[test]
fn test_zero_alloc_q4ff_vnni_caller_pinning_untiled_vq165_and_scoped_ple_hotloop() {
    use saebyeok_contract::{
        WeightQuantKind, PLE_NF4_CODEBOOK_F32, Q4_SUPERBLOCK_WEIGHTS,
    };
    use saebyeok_core::Nf4G32Quantizer;
    use saebyeok_slab::{
        current_scoped_ple_budget_cap_mib, dequantize_nf4_g32_row_128_fast,
        eval_cold_expert_vq_ffn_slice, pack_cold_expert_q4_ffn, quantize_f32_slice_to_q8_sb_into,
        with_scoped_ple_budget_cap_mib, MultiSlotSensoryRing, Q4SimdDispatcher, Q8SuperBlock256,
        DEFAULT_SENSORY_SLOT_NAMES, F16_ONE_BITS,
    };

    struct FileCleanup(std::path::PathBuf);
    impl Drop for FileCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let _serial = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // --- Init phase (allocations permitted strictly here) ---
    const H: usize = 256;
    const I: usize = 256;
    const NUM_EXPERTS: u32 = 4;
    const Q8_BLOCKS: usize = H / Q4_SUPERBLOCK_WEIGHTS;

    let make_weights = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push((((s & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.25);
        }
        v
    };

    // Build mixed IQ4_XS + Q4_K Q4FF SuperSlab plus one VQFF slice for untiled eval check
    let mut q4_payloads: Vec<(u32, WeightQuantKind, Vec<u8>, u32)> =
        Vec::with_capacity(NUM_EXPERTS as usize);
    for eid in 0..NUM_EXPERTS {
        let quant = if eid % 2 == 0 {
            WeightQuantKind::Iq4Xs
        } else {
            WeightQuantKind::Q4K
        };
        let base = 0x4400_0000u64 + u64::from(eid) * 1_031;
        let gate = make_weights(I * H, base + 1);
        let up = make_weights(I * H, base + 2);
        let down = make_weights(H * I, base + 3);
        let (bytes, crc) = pack_cold_expert_q4_ffn(H as u32, I as u32, quant, &gate, &up, &down)
            .expect("pack Q4FF");
        q4_payloads.push((eid, quant, bytes, crc));
    }
    let entries: Vec<ColdExpertBuildEntry<'_>> = q4_payloads
        .iter()
        .map(|(eid, quant, bytes, _crc)| match quant {
            WeightQuantKind::Iq4Xs => {
                ColdExpertBuildEntry::iq4_xs(*eid, I as u32, H as u32, 0, bytes)
            }
            WeightQuantKind::Q4K => {
                ColdExpertBuildEntry::q4_k(*eid, I as u32, H as u32, 0, bytes)
            }
            _ => unreachable!(),
        })
        .collect();

    let slab_arena =
        serialize_single_layer_dhslab02(&entries, NUM_EXPERTS, 256, 0.97).expect("serialize Q4FF");
    let generation =
        LoadedSuperSlabGeneration::from_aligned_arena(slab_arena).expect("load Q4FF generation");
    let store = Arc::new(EpochSlabStore::new(generation, 32));
    let pool = ColdExpertWorkerPool::new(Arc::clone(&store), H, I, 4)
        .expect("construct 4-worker Q4FF ColdExpertWorkerPool");

    let (vq_slice, _) = pack_cold_expert_vq_ffn(
        H as u32,
        I as u32,
        &make_weights(I * H, 11),
        &make_weights(I * H, 22),
        &make_weights(H * I, 33),
        2,
    )
    .expect("pack untiled VQFF fixture");
    let vq_disp = Vq165LutDispatcher::new();
    let q4_disp = Q4SimdDispatcher::new();
    let iq4_row =
        saebyeok_slab::iq4_xs_quantize_matrix(&make_weights(H, 77), 1, H).expect("iq4 row");
    let q4k_row =
        saebyeok_slab::q4_k_quantize_matrix(&make_weights(H, 88), 1, H).expect("q4k row");

    let mut acts_f32 = [[0.0f32; H]; MAX_SPEC_BATCH_TOKENS];
    let mut acts_i8 = [[0i8; H]; MAX_SPEC_BATCH_TOKENS];
    let mut act_scales = [0.0f32; MAX_SPEC_BATCH_TOKENS];
    let mut acts_q8 = [[Q8SuperBlock256::default(); Q8_BLOCKS]; MAX_SPEC_BATCH_TOKENS];
    for m in 0..MAX_SPEC_BATCH_TOKENS {
        for (i, slot) in acts_f32[m].iter_mut().enumerate() {
            *slot = (((i + m * 17) as f32) * 0.09).sin() * 1.3;
        }
        act_scales[m] = quantize_row_symmetric_i8(&acts_f32[m], &mut acts_i8[m]);
        quantize_f32_slice_to_q8_sb_into(&acts_f32[m], &mut acts_q8[m]).expect("quantize Q8_SB");
    }
    let f32_refs: [&[f32]; MAX_SPEC_BATCH_TOKENS] =
        [&acts_f32[0], &acts_f32[1], &acts_f32[2], &acts_f32[3]];
    let i8_refs: [&[i8]; MAX_SPEC_BATCH_TOKENS] =
        [&acts_i8[0], &acts_i8[1], &acts_i8[2], &acts_i8[3]];
    let q8_refs: [&[Q8SuperBlock256]; MAX_SPEC_BATCH_TOKENS] =
        [&acts_q8[0], &acts_q8[1], &acts_q8[2], &acts_q8[3]];

    let mut out_q24 = [[0i64; H]; MAX_SPEC_BATCH_TOKENS];
    let mut scratch_gate = [0.0f32; I];
    let mut scratch_up = [0.0f32; I];
    let mut scratch_mid_i8 = [0i8; I];
    let mut vq_out = [0.0f32; H];

    let mut nf4_packed = [0u8; 68];
    let mut nf4_src = [0.0f32; 128];
    for (i, slot) in nf4_src.iter_mut().enumerate() {
        *slot = ((i as f32) * 0.07).cos() * 0.4;
    }
    let _ = Nf4G32Quantizer::quantize_row_128(&nf4_src, &mut nf4_packed);
    let mut nf4_out = [0.0f32; 128];

    let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let ring_path = tmp_dir.join(format!("zero_alloc_dhsens02_{}.ring", std::process::id()));
    let _ring_cleanup = FileCleanup(ring_path.clone());
    let ring =
        MultiSlotSensoryRing::create_or_open(&ring_path, &DEFAULT_SENSORY_SLOT_NAMES[..3], 512)
            .expect("create DHSENS02 ring");
    ring.publish_rgb24("ext", 4, 4, &[0x5Au8; 48], 777)
        .expect("publish initial frame");
    let mut sensory_dst = [0u8; 64];

    let m1_cold: [(u32, f32); 1] = [(0, 0.75)];
    let m4_t0: [(u32, f32); 2] = [(0, 0.50), (1, 0.50)];
    let m4_t1: [(u32, f32); 2] = [(1, 0.40), (2, 0.60)];
    let m4_t2: [(u32, f32); 2] = [(2, 0.45), (3, 0.55)];
    let m4_t3: [(u32, f32); 2] = [(3, 0.35), (0, 0.65)];

    // --- Hot loop: CallerThreadAffinityGuard + Q4FF AVX-VNNI + Untiled VQ165 + NF4 AVX2 + DHSENS02 ---
    let guard = TrackingGuard::start();
    let mut checksum: i64 = 0;

    for step in 0..80usize {
        // 1. CallerThreadAffinityGuard (`cpu8` 5.4 GHz pinning + RAII restore) MUST allocate 0 B!
        let _turn = pool.enter_active_turn();

        // 2. Q4SimdDispatcher direct IQ4_XS & Q4_K AVX-VNNI row dots
        let (q_iq4, _) =
            q4_disp.iq4_xs_row_dot_q24_40(&iq4_row, &acts_i8[0], act_scales[0], F16_ONE_BITS);
        let (q_q4k, _) =
            q4_disp.q4_k_row_dot_q24_40(&q4k_row, &acts_i8[1], act_scales[1], F16_ONE_BITS);
        checksum = checksum.wrapping_add(q_iq4 ^ q_q4k);

        // 3. ColdExpertWorkerPool Q4FF M=1 (U=1 fused GateAndUpFused row-stripe) & M=4 (U=4 pre-quantized Q8_SB)
        {
            let per_m1: [&[(u32, f32)]; 1] = [&m1_cold];
            let [ref mut o0, ..] = out_q24;
            let (_, u_cnt, _) = pool
                .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                    0,
                    1,
                    &per_m1,
                    &f32_refs[..1],
                    &mut [o0.as_mut_slice()],
                )
                .expect("Q4FF M=1 f32");
            assert_eq!(u_cnt, 1);
            checksum = checksum.wrapping_add(o0[step % H]);
        }
        {
            let per_m4: [&[(u32, f32)]; 4] = [&m4_t0, &m4_t1, &m4_t2, &m4_t3];
            let [ref mut o0, ref mut o1, ref mut o2, ref mut o3] = out_q24;
            let (_, u_cnt, _) = pool
                .eval_layer_cold_experts_union_batch_q24_40_q8_sb_into(
                    0,
                    4,
                    &per_m4,
                    &i8_refs,
                    &act_scales,
                    &q8_refs,
                    &mut [
                        o0.as_mut_slice(),
                        o1.as_mut_slice(),
                        o2.as_mut_slice(),
                        o3.as_mut_slice(),
                    ],
                )
                .expect("Q4FF M=4 pre-quantized Q8_SB");
            assert_eq!(u_cnt, 4);
            checksum = checksum.wrapping_add(o3[step % H]);
        }

        // 4. Untiled VQ165 cold FFN evaluation + AVX2 NF4_G32 zero-copy dequantization
        let _ = eval_cold_expert_vq_ffn_slice(
            &vq_slice,
            &vq_disp,
            &acts_i8[0],
            act_scales[0],
            &mut scratch_gate,
            &mut scratch_up,
            &mut scratch_mid_i8,
            &mut vq_out,
        )
        .expect("untiled VQFF eval");
        dequantize_nf4_g32_row_128_fast(&nf4_packed, &PLE_NF4_CODEBOOK_F32, &mut nf4_out);
        checksum = checksum.wrapping_add(((vq_out[0] + nf4_out[0]) * 1024.0) as i64);

        // 5. ScopedPleBudgetCapGuard + DHSENS02 zero-alloc SeqLock read
        {
            let _cap_guard = with_scoped_ple_budget_cap_mib(Some(512.0));
            assert_eq!(current_scoped_ple_budget_cap_mib(), Some(512.0));
        }
        assert_eq!(current_scoped_ple_budget_cap_mib(), None);
        let (seq_r, _, _, _, len_r) = ring
            .read_rgb24_into("ext", &mut sensory_dst)
            .expect("zero-alloc DHSENS02 read");
        checksum = checksum.wrapping_add((seq_r as i64) + (len_r as i64));
    }

    let (post_init_alloc_bytes, post_init_alloc_count) = guard.snapshot_and_stop();
    let final_checksum = black_box(checksum);

    assert_eq!(
        post_init_alloc_bytes, 0,
        "Q4FF/CallerPin/UntiledVQ/DHSENS02 hotloop allocated {post_init_alloc_bytes} bytes ({post_init_alloc_count} calls) post-init!"
    );
    assert_eq!(post_init_alloc_count, 0);
    assert_ne!(final_checksum, 0);

    drop(pool);
}
