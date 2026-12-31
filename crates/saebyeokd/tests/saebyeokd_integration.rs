// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use saebyeok_gate::SimulatedCrashPoint;
use saebyeokd::{
    fg_p99_tail_inflation_ms, run_dual_daemon_crash_isolation, run_soak_test,
    validate_dual_daemon_oom_priority, IpcError, IpcRing, PsiScheduler, SoakConfig,
    SUBMIT_DEADLINE_NS,
};

static SAEBYEOKD_TEST_SEQ: AtomicU64 = AtomicU64::new(1);
/// Serializes process-wide `/proc/self/fd` accounting across concurrent filesystem WAL tests.
static FS_FD_TEST_LOCK: Mutex<()> = Mutex::new(());

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = SAEBYEOKD_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test tempdir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn ipc_ring_timeout_250ms_and_dead_client_never_deadlock() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut ring = IpcRing::new(16);
    assert_eq!(ring.max_slots_per_client(), 4);

    // Slow-loris client claims 4 slots at t=0 and never submits.
    for _ in 0..4 {
        ring.claim_slot(7, 7007, 123, 0).unwrap();
    }
    assert!(matches!(
        ring.claim_slot(7, 7007, 123, 0),
        Err(IpcError::Busy429(_))
    ));

    // At t = 200ms (< 250ms deadline), still active if alive.
    let r_early = ring.reap_expired_and_dead(200_000_000, |_, _| true);
    assert_eq!(r_early.newly_quarantined, 0);

    // At t = 250ms + 1ns (> 250ms non-spoofable deadline), all 4 slots move to Quarantined!
    let r_exp = ring.reap_expired_and_dead(SUBMIT_DEADLINE_NS + 1, |_, _| true);
    assert_eq!(r_exp.newly_quarantined, 4);
    assert_eq!(ring.quarantined_slot_count(), 4);

    // Next sweep completes grace epoch -> all 4 slots Free!
    let r_free = ring.reap_expired_and_dead(SUBMIT_DEADLINE_NS + 10_000_000, |_, _| true);
    assert_eq!(r_free.released_from_quarantine, 4);
    assert_eq!(ring.quarantined_slot_count(), 0);
}

#[test]
fn psi_scheduler_bounds_foreground_p99_and_respects_mem_floor() {
    let mut sched = PsiScheduler::new(16, 12, 10);
    let _ = sched.step_from_total_us(0, 0, 4096, 0);

    // Sudden MemAvailable drop below 1,536 MB floor must trigger K=1, half workers, and 400 MB reclaim.
    let dec = sched.step_from_total_us(500, 200, 1200, 10);
    assert_eq!(dec.worker_concurrency, 8);
    assert_eq!(dec.k_max, 1);
    assert!(dec.reclaim_slabs);
    assert_eq!(dec.target_pool_mb, 400);
    assert!(dec.estimated_settle_ms <= 25.0);

    let unthrottled_p99 = fg_p99_tail_inflation_ms(0.92, 0.0, 4.0);
    let controlled_p99 = fg_p99_tail_inflation_ms(0.554, dec.estimated_settle_ms, 4.0);
    assert!(controlled_p99 < 30.0, "controlled p99={controlled_p99}");
    assert!(unthrottled_p99 > 200.0, "unthrottled p99={unthrottled_p99}");
}

#[test]
fn dual_daemon_crash_isolation_restores_100_pct_under_1s() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("dual_daemon_crash");
    let report = run_dual_daemon_crash_isolation(
        tmp.path(),
        16,
        4,
        SimulatedCrashPoint::AfterHalfMutateBeforeCommit,
        true, // real strict fsync WAL
    )
    .expect("dual daemon crash isolation");

    assert!(report.all_preimages_intact);
    assert!(report.all_tombstones_unlinked);
    assert_eq!(report.recovery.reverted_open, 1);
    assert_eq!(report.recovery.restored_existed, 16);
    assert!(
        report.recovery.elapsed_ms < 1000.0,
        "recovery took {:.2} ms >= 1000 ms",
        report.recovery.elapsed_ms
    );
}

#[test]
fn compressed_10000_cycle_24x7_os_soak_zero_leaks_and_zero_deadlocks() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("soak_10k");
    let cfg = SoakConfig {
        cycles: 10_000,
        ring_slots: 16,
        seed: 20261213,
        fs_wal_interval: 50,
        wal_crash_every: 10,
        client_crash_every: 25,
        strict_fsync: false,
    };
    let report = run_soak_test(tmp.path(), &cfg).expect("10k soak run");

    assert_eq!(report.cycles_completed, 10_000);
    assert_eq!(report.open_handle_delta, 0);
    assert_eq!(report.deadlocks, 0);
    assert!(report.max_active_snapshots <= 32);
    assert!(report.max_pinned_snapshots <= 8);
    assert_eq!(report.tx_rollback_failures, 0);
    assert!((report.rollback_success_rate - 1.0).abs() < f64::EPSILON);
    assert!(report.reclaimed_dead_leases > 0);
    assert!(report.busy429_events > 0);
    assert!(report.psi_reclaim_events > 0);
}

#[test]
fn systemd_dual_daemon_contract_valid() {
    validate_dual_daemon_oom_priority().expect("valid systemd OOM priority");
}

#[test]
fn raw_hippocampus_guard_lookahead_and_heterogeneous_40x8kb_step() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::path::Path;

    use saebyeok_core::LyapunovDeficitQueues;
    use saebyeok_cortex_gpu::{SimHotCortex, DEFAULT_PIPELINE_LAYERS, LAYER_ACTIVATION_DMA_BYTES};
    use saebyeokd::{
        execute_heterogeneous_token_step, prefetch_lookahead_pair,
        validate_raw_hippocampus_device_path, VolatileSensoryRing,
        DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL,
    };

    // Raw partition paths accepted; whole-disk, formatted FS UUID, and Btrfs regular-file paths rejected!
    assert!(
        validate_raw_hippocampus_device_path(Path::new(DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL)).is_ok()
    );
    assert!(validate_raw_hippocampus_device_path(Path::new(
        "/dev/disk/by-partuuid/aaaf6565-6381-4e3c-a382-ba769b57bb58"
    ))
    .is_ok());
    assert!(validate_raw_hippocampus_device_path(Path::new("/dev/nvme0n1")).is_err());
    assert!(validate_raw_hippocampus_device_path(Path::new("/dev/nvme0")).is_err());
    assert!(validate_raw_hippocampus_device_path(Path::new("/dev/disk/by-uuid/1234")).is_err());
    assert!(
        validate_raw_hippocampus_device_path(Path::new("/var/lib/saebyeok/hippocampus.img")).is_err()
    );

    // Gen3 NVMe O_DIRECT lookahead l -> [l+3, l+4]
    assert_eq!(prefetch_lookahead_pair(0, 40), [Some(3), Some(4)]);
    assert_eq!(prefetch_lookahead_pair(36, 40), [Some(39), None]);
    assert_eq!(prefetch_lookahead_pair(38, 40), [None, None]);

    // Volatile RAM sensory kill-switch + 3-turn reflection cap
    let mut sensory = VolatileSensoryRing::new(256);
    assert_eq!(sensory.ingest_volatile_frame(&[0xAB; 64]).unwrap(), 64);
    assert!(sensory.try_begin_reflection_turn());
    assert!(sensory.try_begin_reflection_turn());
    assert!(sensory.try_begin_reflection_turn());
    assert!(!sensory.try_begin_reflection_turn());
    sensory.engage_kill_switch();
    assert!(sensory.is_killed());
    assert!(sensory.volatile_buffer().iter().all(|&b| b == 0));
    assert!(sensory.ingest_volatile_frame(&[0x11; 16]).is_err());

    // Coordinated 10ms endocrine + 40x8KB pipelined DMA step
    let mut cortex = SimHotCortex::new(DEFAULT_PIPELINE_LAYERS).unwrap();
    let mut queues = LyapunovDeficitQueues::default();
    let act_8kb = [0x3Cu8; LAYER_ACTIVATION_DMA_BYTES];
    let mut out_buf = vec![0u8; DEFAULT_PIPELINE_LAYERS * LAYER_ACTIVATION_DMA_BYTES];
    let rep = execute_heterogeneous_token_step(
        &mut cortex,
        &mut queues,
        1.1,
        2.0,
        0.72,
        &act_8kb,
        &mut out_buf,
    )
    .expect("heterogeneous token step");
    assert_eq!(rep.pipeline_telemetry.queued_layers, 40);
    assert_eq!(rep.pipeline_telemetry.stream_sync_calls, 1);
    assert_eq!(rep.lookahead_l0, [Some(3), Some(4)]);

    // Unified GPU Hot-Cortex + CPU DHSLAB02 Cold-Cortex step
    use saebyeok_core::{vq165_pack_row_into, vq165_packed_row_bytes};
    use saebyeok_slab::{
        serialize_single_layer_dhslab02, ColdExpertBuildEntry, EpochSlabStore,
        LoadedSuperSlabGeneration, Vq165LutDispatcher,
    };
    let rows = 8usize;
    let cols = 256usize;
    let row_bytes = vq165_packed_row_bytes(cols);
    let mut packed = vec![0u8; rows * row_bytes];
    let idx_row = [7u8; 256];
    for r in 0..rows {
        vq165_pack_row_into(&idx_row, cols, &mut packed[r * row_bytes..(r + 1) * row_bytes]);
    }
    let ce = [ColdExpertBuildEntry::vq165(0, rows as u32, cols as u32, &packed)];
    let arena = serialize_single_layer_dhslab02(&ce, 16, 256, 0.97).unwrap();
    let gen = LoadedSuperSlabGeneration::from_aligned_arena(arena).unwrap();
    let store = EpochSlabStore::new(gen, 32);
    let disp = Vq165LutDispatcher::new();
    let codebook = [3i8; 64];
    let scales = [0.0625f32; 8];
    let cold_acts = [2i8; 256];
    let mut cold_out = [0.0f32; 8];
    let full_rep = saebyeokd::execute_full_brain_token_step(
        &mut cortex,
        &store,
        &disp,
        &mut queues,
        1.1,
        2.0,
        0.72,
        &act_8kb,
        &mut out_buf,
        0,
        0,
        &codebook,
        &scales,
        0.5,
        &cold_acts,
        &mut cold_out,
    )
    .expect("full brain token step");
    assert_eq!(full_rep.cold_slab_epoch, 1);
    assert!(full_rep.cold_hugepage_aligned);
    assert!((cold_out[0] - 48.0).abs() < 1e-4);
}

#[test]
fn phase2_dynamic_topology_adaptive_lookahead_and_2mib_coalescing() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_contract::{EndocrineControlAction, ModelTopologySpec};
    use saebyeok_core::{vq165_pack_row_into, vq165_packed_row_bytes, LyapunovDeficitQueues};
    use saebyeok_cortex_gpu::open_hot_cortex_from_header;
    use saebyeok_slab::{
        serialize_dhslab02_with_topology, ColdExpertBuildEntry, EpochSlabStore,
        LayerSuperSlabBuildEntry, LoadedSuperSlabGeneration, Vq165LutDispatcher,
    };
    use saebyeokd::{
        discover_hippocampus_device, execute_full_brain_token_step, AdaptiveLookaheadPolicy,
        CoalescingWriteStagingRing, DailyTbwBudgetGuard, StagingFlushError, COALESCE_EXTENT_BYTES,
        DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME,
    };

    // 1. Dynamic non-40L / non-8KB model manifest (12 layers, d_model=3072, FP16 -> 6,144 B/layer)
    let custom_topo = ModelTopologySpec::new(3072, 1536, 2, 4);
    let rows = 8usize;
    let cols = 256usize;
    let row_bytes = vq165_packed_row_bytes(cols);
    let mut packed = vec![0u8; rows * row_bytes];
    let idx_row = [5u8; 256];
    for r in 0..rows {
        vq165_pack_row_into(&idx_row, cols, &mut packed[r * row_bytes..(r + 1) * row_bytes]);
    }
    let ce = [ColdExpertBuildEntry::vq165(0, rows as u32, cols as u32, &packed)];
    let layers: Vec<LayerSuperSlabBuildEntry<'_>> = (0..12)
        .map(|l| LayerSuperSlabBuildEntry::new(l % 4 != 3, &ce))
        .collect();
    let slab_arena =
        serialize_dhslab02_with_topology(&layers, 16, 256, 0.96, 0, custom_topo).unwrap();
    let gen = LoadedSuperSlabGeneration::from_aligned_arena(slab_arena).unwrap();
    assert_eq!(gen.topology(), custom_topo);
    assert_eq!(gen.layer_activation_bytes(), 6144);

    let mut cortex = open_hot_cortex_from_header(true, gen.header()).unwrap();
    assert_eq!(cortex.num_layers(), 12);
    assert_eq!(cortex.layer_activation_bytes(), 6144);

    let store = EpochSlabStore::new(gen, 16);
    let disp = Vq165LutDispatcher::new();
    let mut queues = LyapunovDeficitQueues::default();
    let act_6kb = vec![0x22u8; 6144];
    let mut out_pipeline = vec![0u8; 12 * 6144];
    let codebook = [2i8; 64];
    let scales = [0.125f32; 8];
    let cold_acts = [3i8; 256];
    let mut cold_out = [0.0f32; 8];

    let rep = execute_full_brain_token_step(
        &mut *cortex,
        &store,
        &disp,
        &mut queues,
        1.15,
        3.0,
        0.70,
        &act_6kb,
        &mut out_pipeline,
        11,
        0,
        &codebook,
        &scales,
        0.5,
        &cold_acts,
        &mut cold_out,
    )
    .expect("dynamic 12x6KB full brain step");
    assert_eq!(rep.hot_step.pipeline_telemetry.queued_layers, 12);

    // 2. Adaptive lookahead adapts from fast compute (lead=6) to slower compute (lead=2)
    let mut policy = AdaptiveLookaheadPolicy::new(1.20, 0.20, 3);
    assert_eq!(policy.lead_distance(), 6);
    let (win_fast, cnt_fast) = policy.window(2, 12);
    assert_eq!(cnt_fast, 3);
    assert_eq!(&win_fast[..3], &[Some(8), Some(9), Some(10)]);

    let policy_slow = AdaptiveLookaheadPolicy::new(0.40, 0.25, 2);
    assert_eq!(policy_slow.lead_distance(), 2);
    policy.observe_timings(0.40, 0.25);
    assert!(policy.lead_distance() <= 6);

    // 3. 2 MiB write-coalescing staging ring + Zero-Drift Post-Attn(N) guard + Daily TBW cap
    let mut staging = CoalescingWriteStagingRing::new().unwrap();
    // Pre-final layer persisted micro-expert MUST fail closed!
    assert!(matches!(
        staging.stage_persisted_micro_expert(10, 12, 1, &[0xAA; 128]),
        Err(StagingFlushError::Placement(_))
    ));
    // Final layer (11 of 12) succeeds and pads to 64B cacheline
    let used = staging
        .stage_persisted_micro_expert(11, 12, 1, &[0xAA; 100])
        .unwrap();
    assert_eq!(used, 128);
    assert_eq!(staging.staged_records(), 1);

    let mut tbw = DailyTbwBudgetGuard::new((COALESCE_EXTENT_BYTES as u64) + 1024);
    let blocked_action = EndocrineControlAction::BRAINSTEM_CLAMP; // sleep_flush_ok == 0
    assert_eq!(
        staging.flush_extent_if_authorized(&blocked_action, &mut tbw, |_| Ok(())),
        Err(StagingFlushError::SleepFlushBlockedByEndocrine)
    );

    let flush_ok_action = EndocrineControlAction {
        k_active: 8,
        b_ssd: 2,
        tau_ret: 0.35,
        sleep_flush_ok: 1,
    };
    let mut flushed_len = 0usize;
    let n = staging
        .flush_extent_if_authorized(&flush_ok_action, &mut tbw, |ext| {
            flushed_len = ext.len();
            Ok(())
        })
        .unwrap();
    assert_eq!(n, COALESCE_EXTENT_BYTES);
    assert_eq!(flushed_len, COALESCE_EXTENT_BYTES);

    // Second 2 MiB flush exceeds tight test TBW cap and MUST fail closed!
    staging
        .stage_persisted_micro_expert(11, 12, 2, &[0xBB; 64])
        .unwrap();
    assert!(matches!(
        staging.flush_extent_if_authorized(&flush_ok_action, &mut tbw, |_| Ok(())),
        Err(StagingFlushError::DailyTbwCapExceeded { .. })
    ));

    // 4. Dynamic PARTLABEL / sysfs discovery rejects Btrfs regular file and probes raw path safely
    assert!(discover_hippocampus_device(
        Some(std::path::Path::new("/tmp/btrfs_trap.slab")),
        DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME
    )
    .is_err());
    let dev_info =
        discover_hippocampus_device(None, DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME).expect("discover ok");
    assert!(dev_info.logical_block_bytes >= 512);
}

#[test]
fn direct_writer_2mib_staging_roundtrip_and_raw_device_guards() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_contract::EndocrineControlAction;
    use saebyeok_slab::{AlignedArena, DirectArenaReader, DirectArenaWriter, DirectReadReq};
    use saebyeokd::{
        decode_and_verify_staged_record, CoalescingWriteStagingRing, DailyTbwBudgetGuard,
        StagingFlushError, COALESCE_EXTENT_BYTES,
    };

    let tmp = TempDirGuard::new("hippo_direct_writer");
    let backing_path = tmp.path().join("hippo_4mib.bin");
    fs::write(&backing_path, vec![0u8; 2 * COALESCE_EXTENT_BYTES]).expect("prealloc 4 MiB file");

    let mut staging = CoalescingWriteStagingRing::new().expect("staging ring");
    let payload = [0xA5u8; 512];
    let staged_len = staging
        .stage_persisted_micro_expert(39, 40, 7, &payload)
        .expect("stage Post-Attn(40) micro-expert");
    assert_eq!(staged_len, 576); // 16B header + 512B payload = 528B -> 64B-aligned 576B

    let flush_ok = EndocrineControlAction {
        k_active: 8,
        b_ssd: 2,
        tau_ret: 0.35,
        sleep_flush_ok: 1,
    };
    let mut tbw = DailyTbwBudgetGuard::new(2 * (COALESCE_EXTENT_BYTES as u64));

    // 1. Btrfs regular-file path MUST be rejected before opening or consuming TBW quota.
    assert!(matches!(
        staging.flush_extent_to_raw_hippocampus(&backing_path, 0, &flush_ok, &mut tbw),
        Err(StagingFlushError::InvalidDevicePath(_))
    ));
    assert_eq!(tbw.bytes_written_today(), 0);
    assert_eq!(staging.staged_records(), 1);

    // 2. Non-1 endocrine sleep_flush_ok and unaligned device offset MUST be rejected without consuming TBW.
    let mut writer =
        DirectArenaWriter::open_existing(&backing_path, 4, false, true, COALESCE_EXTENT_BYTES)
            .expect("open direct writer");
    let bogus_action = EndocrineControlAction {
        k_active: 8,
        b_ssd: 2,
        tau_ret: 0.35,
        sleep_flush_ok: 2,
    };
    assert_eq!(
        staging.flush_extent_to_direct_writer(&mut writer, 0, &bogus_action, &mut tbw),
        Err(StagingFlushError::SleepFlushBlockedByEndocrine)
    );
    assert_eq!(tbw.bytes_written_today(), 0);
    assert_eq!(
        staging.flush_extent_to_direct_writer(&mut writer, 4096, &flush_ok, &mut tbw),
        Err(StagingFlushError::UnalignedDeviceOffset {
            offset_bytes: 4096,
            align_bytes: COALESCE_EXTENT_BYTES,
        })
    );
    assert_eq!(tbw.bytes_written_today(), 0);

    // 3. Aligned 2 MiB flush at Extent 1 (file_offset = 2 MiB) succeeds and resets staging ring.
    let w_telem = staging
        .flush_extent_to_direct_writer(
            &mut writer,
            COALESCE_EXTENT_BYTES as u64,
            &flush_ok,
            &mut tbw,
        )
        .expect("aligned 2 MiB direct flush");
    assert_eq!(w_telem.total_bytes_written, COALESCE_EXTENT_BYTES);
    assert!(w_telem.dsync_active);
    assert_eq!(staging.staged_bytes(), 0);
    assert_eq!(staging.staged_records(), 0);
    assert_eq!(staging.flushed_extents(), 1);
    assert_eq!(tbw.bytes_written_today(), COALESCE_EXTENT_BYTES as u64);
    drop(writer);

    // 4. Fresh DirectArenaReader readback + decode_and_verify_staged_record integrity check.
    let mut reader = DirectArenaReader::open_read_only(&backing_path, 4, false, 4096)
        .expect("open direct reader");
    let mut readback =
        AlignedArena::new_hugepage_aligned(COALESCE_EXTENT_BYTES).expect("2 MiB readback arena");
    let r_telem = reader
        .read_batch_into_arena(
            &[DirectReadReq {
                file_offset: COALESCE_EXTENT_BYTES as u64,
                arena_offset: 0,
                byte_len: COALESCE_EXTENT_BYTES,
            }],
            &mut readback,
        )
        .expect("2 MiB readback");
    assert_eq!(r_telem.total_bytes_read, COALESCE_EXTENT_BYTES);

    let (layer_idx, expert_id, decoded_payload) =
        decode_and_verify_staged_record(readback.as_slice(), 0).expect("decode staged record");
    assert_eq!(layer_idx, 39);
    assert_eq!(expert_id, 7);
    assert_eq!(decoded_payload, &payload);
    assert!(
        readback.as_slice()[staged_len..].iter().all(|&b| b == 0),
        "trailing bytes in 2 MiB extent must be zero-filled"
    );

    // Corrupting one payload byte must fail CRC32C verification.
    readback.as_mut_slice()[20] ^= 0x01;
    assert!(decode_and_verify_staged_record(readback.as_slice(), 0).is_err());

    // 5. Live /proc/mounts & /proc/swaps fail-closed guard
    use saebyeokd::ensure_device_not_mounted_or_swap;
    use std::path::Path;
    let target = Path::new("/dev/disk/by-partlabel/saebyeok-hippocampus");
    let disjoint_mounts = "/dev/sda2 / btrfs rw,relatime,compress=zstd:1 0 0\n\
                           /dev/sda1 /boot/efi vfat rw 0 0\n";
    let disjoint_swaps = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n\
                          /dev/sda3                               partition\t8388604\t\t0\t\t-2\n";
    assert!(ensure_device_not_mounted_or_swap(target, disjoint_mounts, disjoint_swaps).is_ok());

    let mounted_target = "/dev/sda2 / btrfs rw 0 0\n\
                          /dev/disk/by-partlabel/saebyeok-hippocampus /mnt/hippo ext4 rw 0 0\n";
    let err_m = ensure_device_not_mounted_or_swap(target, mounted_target, disjoint_swaps)
        .expect_err("mounted target must be rejected");
    assert!(err_m.contains("/proc/mounts"));

    let swap_target = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n\
                       /dev/disk/by-partlabel/saebyeok-hippocampus partition\t1048572\t\t0\t\t-2\n";
    let err_s = ensure_device_not_mounted_or_swap(target, disjoint_mounts, swap_target)
        .expect_err("active swap target must be rejected");
    assert!(err_s.contains("/proc/swaps"));

    // Verify \040 space unescaping on mount spec
    let spaced_target = Path::new("/dev/disk/by-partlabel/saebyeok hippo");
    let spaced_mounts = "/dev/disk/by-partlabel/saebyeok\\040hippo /mnt/spaced ext4 rw 0 0\n";
    assert!(ensure_device_not_mounted_or_swap(spaced_target, spaced_mounts, disjoint_swaps).is_err());
}

#[test]
fn phase3a_heterogeneous_engine_4l_oracle_parity_ipc_roundtrip_and_tool_gate() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_contract::IpcPromptPacket;
    use saebyeok_core::{
        cosine_similarity_f32, forward_reference_token_f32, ReferenceModelState4L,
    };
    use saebyeok_cortex_gpu::CortexBackendKind;
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::{
        serve_ipc_ring_turn, submit_prompt_over_ipc_ring, validate_tool_calls_in_text,
        HeterogeneousInferenceEngine, IpcRing,
    };

    let tmp = TempDirGuard::new("phase3a_engine");
    let fixture_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");

    let ref_model = emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L fixture");
    let conv = convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");
    assert_eq!(conv.num_layers, 4);
    assert_eq!(conv.deltanet_stride, 4);
    assert_eq!(conv.hot_experts_per_layer, 4);
    assert_eq!(conv.cold_experts_per_layer, 4);
    assert_eq!(conv.head_dim, 128);
    assert_eq!(conv.rotary_dim, 32);
    assert_eq!(conv.delta_num_k_heads, 4);
    assert_eq!(conv.delta_num_v_heads, 8);
    assert_eq!(conv.delta_head_dim, 64);
    assert_eq!(conv.conv_kernel_dim, 4);
    assert_eq!(conv.host_tail_embed_bytes, 512 * 256 * 2);
    assert!(conv.hot_gpu_upload_bytes < conv.hot_file_bytes);

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load HeterogeneousInferenceEngine (sim)");
    assert_eq!(engine.backend_kind(), CortexBackendKind::SimFallback);
    assert_eq!(engine.host_tail_embed_bytes(), 512 * 256 * 2);
    assert_eq!(engine.gpu_upload_bytes() as u64, conv.hot_gpu_upload_bytes);
    assert_eq!(engine.header().head_dim, 128);
    assert_eq!(engine.header().rotary_dim, 32);
    assert_eq!(engine.header().delta_num_k_heads, 4);
    assert_eq!(engine.header().delta_num_v_heads, 8);
    assert_eq!(engine.header().delta_head_dim, 64);
    assert_eq!(engine.header().conv_kernel_dim, 4);

    // 1. Single-token heterogeneous logits vs pure FP32 reference oracle (`cosine_sim >= 0.990`).
    let mut ref_state = ReferenceModelState4L::new(&ref_model.config);
    let test_tok_id = engine
        .tokenizer()
        .encode("SAEBYEOK")
        .first()
        .copied()
        .unwrap_or(65);
    let ref_logits = forward_reference_token_f32(&ref_model, &mut ref_state, test_tok_id);
    let got_logits = engine
        .forward_token_logits(test_tok_id)
        .expect("forward_token_logits")
        .to_vec();
    assert_eq!(got_logits.len(), ref_logits.len());
    let cos = cosine_similarity_f32(&got_logits, &ref_logits);
    assert!(
        cos >= 0.990,
        "4L heterogeneous single-token logit cosine {cos:.5} < 0.990"
    );

    // 1b. Auto-backend (CudaDriver on RTX 4070 SUPER, SimFallback on Windows) vs Sim parity.
    let mut auto_engine = HeterogeneousInferenceEngine::load(&model_dir, false, 64)
        .expect("load HeterogeneousInferenceEngine (auto)");
    let auto_logits = auto_engine
        .forward_token_logits(test_tok_id)
        .expect("auto forward_token_logits")
        .to_vec();
    let cos_auto_vs_sim = cosine_similarity_f32(&auto_logits, &got_logits);
    let max_err_auto_vs_sim = auto_logits
        .iter()
        .zip(got_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        cos_auto_vs_sim >= 0.999,
        "auto ({:?}) vs sim 1-token cosine {cos_auto_vs_sim:.6} < 0.999 (max_abs_err={max_err_auto_vs_sim:.6e})",
        auto_engine.backend_kind()
    );
    assert!(
        max_err_auto_vs_sim <= 1e-4,
        "auto ({:?}) vs sim 1-token max_abs_err {max_err_auto_vs_sim:.6e} > 1e-4",
        auto_engine.backend_kind()
    );
    // Also check pos=1..3 (multi-step Conv1D + 2:1 DeltaNet recurrence + GQA KV-cache + Partial RoPE)
    for (step_idx, &tok) in [65u32, 66, 67].iter().enumerate() {
        let r_l = forward_reference_token_f32(&ref_model, &mut ref_state, tok);
        let s_l = engine.forward_token_logits(tok).expect("sim step").to_vec();
        let a_l = auto_engine.forward_token_logits(tok).expect("auto step").to_vec();
        let c_ref = cosine_similarity_f32(&s_l, &r_l);
        assert!(
            c_ref >= 0.980,
            "pos={} sim vs FP32 oracle cosine={c_ref:.6} < 0.980",
            step_idx + 1
        );
        let c = cosine_similarity_f32(&a_l, &s_l);
        let me = a_l
            .iter()
            .zip(s_l.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            c >= 0.999 && me <= 1e-4,
            "pos={} cosine={c:.8} max_err={me:.6e}",
            step_idx + 1
        );
    }

    // 2. Full Korean+English UTF-8 prompt turn + zero-disk episode staging.
    let turn = engine
        .run_prompt_turn(None, "안녕하세요 SAEBYEOK", 6, 0.0, false)
        .expect("run_prompt_turn");
    assert_eq!(turn.backend_kind, CortexBackendKind::SimFallback);
    assert!(turn.prompt_tokens > 0);
    assert!(turn.generated_tokens <= 6);
    assert!(turn.hot_expert_evals + turn.cold_expert_evals > 0);
    assert!(turn.adaptive_lead_layers >= 1);
    assert!(turn.reflection_turns <= 3);
    assert_eq!(turn.first_token_logits.len(), 512);
    assert_eq!(engine.staging_ring().staged_records(), 1);

    // 3. Full IpcRing wire round-trip (`IpcPromptPacket` -> `serve_ipc_ring_turn` -> `IpcResponsePacket`).
    let mut ring = IpcRing::new(8);
    let prompt_pkt = IpcPromptPacket {
        request_id: 77,
        max_new_tokens: 6,
        temperature_milli: 0,
        tainted: true,
        prompt_utf8: "안녕하세요 SAEBYEOK".to_owned(),
    };
    let ticket =
        submit_prompt_over_ipc_ring(&mut ring, &prompt_pkt, 1, 1001, 42, 10_000).expect("submit");
    let (resp, ipc_report) =
        serve_ipc_ring_turn(&mut engine, &mut ring, ticket.slot_idx, None, 20_000).expect("serve");
    assert_eq!(resp.request_id, 77);
    assert!(resp.tainted);
    assert_eq!(usize::from(resp.tokens_generated), ipc_report.generated_tokens);
    assert_eq!(ipc_report.generated_ids, turn.generated_ids);
    assert_eq!(resp.text_utf8, turn.response_text);

    // 4. Fail-closed tool-call gate blocks raw shell (`bash -c id`) 100% for BOTH `<|tool_call|>`
    //    and Qwen3.6 native `<tool_call>` XML tags, plus rejects unclosed tags.
    let sh_bin = ["ba", "sh"].concat();
    let shell_attack = format!("실행합니다 <|tool_call|>{sh_bin} -c id</tool_call>");
    let (valid_calls, blocked_calls) = validate_tool_calls_in_text(&shell_attack, false);
    assert!(valid_calls.is_empty(), "shell call must never validate");
    assert_eq!(blocked_calls.len(), 1);
    let (valid_tainted, blocked_tainted) = validate_tool_calls_in_text(&shell_attack, true);
    assert!(valid_tainted.is_empty());
    assert_eq!(blocked_tainted.len(), 1);

    let xml_shell_attack = format!("실행합니다 <tool_call>{sh_bin} -c id</tool_call>");
    let (valid_xml, blocked_xml) = validate_tool_calls_in_text(&xml_shell_attack, false);
    assert!(valid_xml.is_empty());
    assert_eq!(blocked_xml.len(), 1);

    let unclosed_xml = "실행합니다 <tool_call>uname";
    let (valid_unclosed, blocked_unclosed) = validate_tool_calls_in_text(unclosed_xml, false);
    assert!(valid_unclosed.is_empty());
    assert_eq!(blocked_unclosed.len(), 1);

    // 5. DHHOT002 / DHSLAB02 topology mismatch (hidden_dim divergence) MUST fail closed at load.
    {
        use saebyeok_contract::{SuperSlabHeader, SUPERSLAB_HEADER_SIZE};
        let bad_dir = tmp.path().join("model_4l_bad_topo");
        fs::create_dir_all(&bad_dir).expect("mkdir bad_dir");
        fs::copy(model_dir.join("tokenizer.json"), bad_dir.join("tokenizer.json")).expect("copy tok");
        fs::copy(
            model_dir.join("model.saebyeok-hot"),
            bad_dir.join("model.saebyeok-hot"),
        )
        .expect("copy hot");
        let mut slab_bytes =
            fs::read(model_dir.join("model.saebyeok-slab")).expect("read model.saebyeok-slab");
        let mut hdr_arr = [0u8; SUPERSLAB_HEADER_SIZE];
        hdr_arr.copy_from_slice(&slab_bytes[..SUPERSLAB_HEADER_SIZE]);
        let mut shdr = SuperSlabHeader::from_le_bytes(&hdr_arr);
        shdr.hidden_dim = 128; // diverges from DHHOT002 hidden_dim = 256
        shdr.header_crc32c = shdr.compute_crc32c();
        slab_bytes[..SUPERSLAB_HEADER_SIZE].copy_from_slice(&shdr.to_le_bytes());
        fs::write(bad_dir.join("model.saebyeok-slab"), &slab_bytes).expect("write bad slab");

        let err = HeterogeneousInferenceEngine::load(&bad_dir, true, 64)
            .err()
            .expect("mismatched DHHOT002/DHSLAB02 topology must fail closed");
        assert!(
            err.contains("topology mismatch"),
            "unexpected error for topology mismatch: {err}"
        );
    }
}

#[test]
fn phase3b_vit_27l_and_mrope_11_11_10_oracle_parity() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_core::{
        cosine_similarity_f32, forward_reference_hidden_f32, forward_vision_oracle_f32,
        mrope_pair_axis, mrope_sections_for_half, ReferenceModelState4L, RgbImage,
        VisionOracleConfig, VisionOracleWeights, MROPE_SECTIONS_QWEN36,
    };
    use saebyeok_cortex_gpu::{open_hot_cortex_auto, VisionGpuModelRuntime};
    use saebyeok_slab::{
        build_vision_image_from_oracle_weights, convert_safetensors_to_saebyeok,
        emit_deterministic_4l_fixture,
    };
    use saebyeokd::HeterogeneousInferenceEngine;

    // 1. Verify exact M-RoPE [11, 11, 10] pair distribution (11 T + 11 H + 10 W = 32 pairs)
    let sections = mrope_sections_for_half(32);
    assert_eq!(sections, MROPE_SECTIONS_QWEN36);
    let mut axis_counts = [0usize; 3];
    for p in 0..32 {
        axis_counts[mrope_pair_axis(p, sections)] += 1;
    }
    assert_eq!(axis_counts, [11, 11, 10]);

    // 2. Full 27-layer ViT (`depth = 27`, `use_postshuffle_norm = false`, `2x2` PatchMerger)
    let vcfg = VisionOracleConfig {
        depth: 27,
        hidden_size: 32,
        num_heads: 4,
        intermediate_size: 64,
        out_hidden_size: 64,
        num_position_embeddings: 16,
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        use_postshuffle_norm: false,
    };
    let oracle_w = VisionOracleWeights::new_synthetic(vcfg, 0x2026_3B27);
    let img = RgbImage::deterministic_test_pattern(16, 16, 13);
    let oracle_out = forward_vision_oracle_f32(&oracle_w, &img).expect("27L FP32 oracle");

    // 2a. FP32 DHVIS001 vs FP32 Oracle (`max_abs_err <= 1e-4`)
    let vis_f32_bytes =
        build_vision_image_from_oracle_weights(&oracle_w, false).expect("build F32 DHVIS001");
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open cortex");
    let _ = cortex.wake_p0_if_needed().expect("wake P0");
    let mut vis_rt_f32 =
        VisionGpuModelRuntime::load_from_bytes(&mut *cortex, &vis_f32_bytes).expect("load F32 vis");
    let gpu_f32_out = vis_rt_f32
        .encode_image(&mut *cortex, &img)
        .expect("encode F32 vis");
    assert_eq!(gpu_f32_out.merged_tokens, oracle_out.merged_tokens);
    let mut max_abs_err = 0.0f32;
    for (&a, &b) in gpu_f32_out
        .visual_embeds
        .iter()
        .zip(oracle_out.visual_embeds.iter())
    {
        max_abs_err = max_abs_err.max((a - b).abs());
    }
    assert!(
        max_abs_err <= 1e-4,
        "27L ViT FP32 GPU/Sim vs Oracle max_abs_err {max_abs_err} > 1e-4"
    );
    vis_rt_f32.release(&mut *cortex).expect("release F32 vis");

    // 2b. Quantized I8RowScale DHVIS001 vs FP32 Oracle (`cosine_sim >= 0.995`)
    let vis_i8_bytes =
        build_vision_image_from_oracle_weights(&oracle_w, true).expect("build I8 DHVIS001");
    let mut vis_rt_i8 =
        VisionGpuModelRuntime::load_from_bytes(&mut *cortex, &vis_i8_bytes).expect("load I8 vis");
    let gpu_i8_out = vis_rt_i8
        .encode_image(&mut *cortex, &img)
        .expect("encode I8 vis");
    let cos_27l = cosine_similarity_f32(&gpu_i8_out.visual_embeds, &oracle_out.visual_embeds);
    assert!(
        cos_27l >= 0.995,
        "27L ViT I8RowScale vs FP32 Oracle cosine_sim {cos_27l:.6} < 0.995"
    );
    vis_rt_i8.release(&mut *cortex).expect("release I8 vis");

    // 3. Multimodal 3D M-RoPE hidden-state step parity vs FP32 reference oracle
    let tmp = TempDirGuard::new("phase3b_mrope_parity");
    let fix_dir = tmp.path().join("fix");
    let mod_dir = tmp.path().join("mod");
    let ref_model = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_saebyeok(&fix_dir, &mod_dir, 0.5).expect("convert 4L");

    let mut engine = HeterogeneousInferenceEngine::load(&mod_dir, true, 64).expect("load engine");
    let mut ref_state = ReferenceModelState4L::new(&ref_model.config);
    let vis_emb: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
    let pos_thw = [2u32, 3u32, 4u32];
    let ref_logits = forward_reference_hidden_f32(&ref_model, &mut ref_state, &vis_emb, pos_thw);
    let got_logits = engine
        .forward_hidden_logits(&vis_emb, pos_thw)
        .expect("forward_hidden_logits M-RoPE")
        .to_vec();
    let cos_mrope = cosine_similarity_f32(&got_logits, &ref_logits);
    assert!(
        cos_mrope >= 0.990,
        "3D M-RoPE hidden-state logit cosine {cos_mrope:.5} < 0.990"
    );
}

#[test]
fn phase3b_resident_saebyeokd_shared_ipc_multimodal_sentinel_and_sensory_off() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::time::Duration;

    use saebyeok_contract::{IpcControlOp, IpcControlPacket, IpcPromptPacket};
    use saebyeok_core::RgbImage;
    use saebyeok_slab::{
        convert_safetensors_to_saebyeok, convert_safetensors_vision_to_saebyeok,
        emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
    };
    use saebyeokd::{
        run_resident_daemon, send_control_over_shared_ipc, send_prompt_over_shared_ipc,
        ResidentDaemonConfig, SharedSensoryRing, DEFAULT_SENSORY_FRAME_CAPACITY,
        MAX_REFLECTION_TURNS,
    };

    let tmp = TempDirGuard::new("phase3b_resident_daemon");
    let fix_text = tmp.path().join("fix_4l");
    let fix_vis = tmp.path().join("fix_vis");
    let model_dir = tmp.path().join("model_mm");
    let ipc_ring_path = tmp.path().join("saebyeok_ipc.ring");
    let ppm_path = tmp.path().join("frame.ppm");

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[cfg(target_os = "linux")]
    let sensory_ring_guard = {
        // Verify persistent disk filesystem is strictly rejected via fstatfs(fd) on Linux!
        let disk_forbidden = tmp.path().join("disk_forbidden_sensory.ring");
        assert!(
            SharedSensoryRing::create_or_open(&disk_forbidden, DEFAULT_SENSORY_FRAME_CAPACITY)
                .is_err(),
            "SharedSensoryRing MUST reject persistent disk filesystem on Linux"
        );
        let _ = fs::remove_file(&disk_forbidden);

        let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .or_else(|| {
                let status = fs::read_to_string("/proc/self/status").ok()?;
                let uid_line = status.lines().find(|l| l.starts_with("Uid:"))?;
                let uid = uid_line.split_whitespace().nth(1)?;
                let p = PathBuf::from(format!("/run/user/{uid}"));
                p.is_dir().then_some(p)
            })
            .unwrap_or_else(|| PathBuf::from("/run"));
        TempFileGuard(runtime_dir.join(format!(
            "saebyeok_test_sensory_{}_{}.ring",
            std::process::id(),
            SAEBYEOKD_TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        )))
    };
    #[cfg(not(target_os = "linux"))]
    let sensory_ring_guard = TempFileGuard(tmp.path().join("saebyeok_sensory.ring"));
    let sensory_ring_path = sensory_ring_guard.0.clone();

    // 1. Convert Phase 3A text/MoE + Phase 3B companion vision image (`model.saebyeok-vis`)
    let _ = emit_deterministic_4l_fixture(&fix_text).expect("emit 4L text");
    let _ = convert_safetensors_to_saebyeok(&fix_text, &model_dir, 0.5).expect("convert text");
    let _ = emit_deterministic_vision_fixture(&fix_vis, 2, 256).expect("emit vis fixture");
    let vis_rep = convert_safetensors_vision_to_saebyeok(&fix_vis, &model_dir).expect("convert vis");
    assert_eq!(vis_rep.depth, 2);
    assert!(model_dir.join("model.saebyeok-hot").is_file());
    assert!(model_dir.join("model.saebyeok-slab").is_file());
    assert!(model_dir.join("model.saebyeok-vis").is_file());

    let img = RgbImage::deterministic_test_pattern(16, 16, 5);
    fs::write(&ppm_path, img.to_ppm_p6_bytes()).expect("write PPM");

    // 2. Launch resident daemon in background thread (loads weights ONCE, 0 per-request reload)
    let cfg = ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ipc_ring_path.clone(),
        sensory_ring_path: Some(sensory_ring_path.clone()),
        gate_agent_sock: None,
        prefer_sim: true,
        max_seq_len: 128,
        l3_bytes: 16 * 1024 * 1024,
        idle_deepsleep_sec: 1800.0,
        scanout_active: true,
        num_slots: 8,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = std::thread::spawn(move || run_resident_daemon(&cfg));

    // Wait for daemon to create and initialize SharedIpcRing
    let wait_deadline = std::time::Instant::now() + Duration::from_secs(15);
    let ping_pkt = IpcControlPacket {
        op: IpcControlOp::Ping,
        request_id: 10,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (ping_resp, _) = loop {
        match send_control_over_shared_ipc(&ipc_ring_path, &ping_pkt, Duration::from_millis(500)) {
            Ok(res) => break res,
            Err(e) => {
                if std::time::Instant::now() >= wait_deadline {
                    panic!("resident saebyeokd failed to come up in time: {e}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    };
    assert_eq!(ping_resp.request_id, 10);
    assert!(ping_resp.text_utf8.contains("\"vision_loaded\":true"));
    assert!(ping_resp.text_utf8.contains("\"sensory_killed\":false"));

    // 3. Static frames pushed into SharedSensoryRing -> L3 1.58-bit sentinel suppresses with 0 wakeups
    let sring = SharedSensoryRing::open_existing(&sensory_ring_path, DEFAULT_SENSORY_FRAME_CAPACITY)
        .expect("attach sensory ring");
    let static_img = RgbImage::from_raw_rgb24(16, 16, vec![64u8; 16 * 16 * 3]).unwrap();
    for _ in 0..3 {
        let _ = sring.publish_rgb_frame(&static_img).expect("publish static");
        std::thread::sleep(Duration::from_millis(20));
    }

    // 4. Text prompt round-trip over MAP_SHARED IPC
    let text_pkt = IpcPromptPacket {
        request_id: 11,
        max_new_tokens: 4,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: "SAEBYEOK".to_owned(),
    };
    let (text_resp, _rtt1) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &text_pkt, Duration::from_secs(10))
            .expect("text IPC infer");
    assert_eq!(text_resp.request_id, 11);
    assert!(text_resp.reflection_turns <= MAX_REFLECTION_TURNS);

    // 5. Multimodal `--image` PPM round-trip over MAP_SHARED IPC (0 weight reload!)
    let mm_pkt = IpcControlPacket {
        op: IpcControlOp::MultimodalInfer,
        request_id: 12,
        max_new_tokens: 4,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: "Describe".to_owned(),
        image_path_utf8: ppm_path.display().to_string(),
    };
    let (mm_resp, _rtt2) =
        send_control_over_shared_ipc(&ipc_ring_path, &mm_pkt, Duration::from_secs(10))
            .expect("multimodal IPC infer");
    assert_eq!(mm_resp.request_id, 12);
    assert!(!mm_resp.text_utf8.starts_with("ERROR:"), "got {}", mm_resp.text_utf8);
    assert!(mm_resp.reflection_turns <= MAX_REFLECTION_TURNS);

    // 6. Engage `sensory-off` over IPC -> atomically zeroes & locks SharedSensoryRing
    let off_pkt = IpcControlPacket {
        op: IpcControlOp::SensoryOff,
        request_id: 13,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (off_resp, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &off_pkt, Duration::from_secs(5))
            .expect("sensory-off IPC");
    assert!(off_resp.text_utf8.contains("\"sensory_killed\":true"));
    assert!(sring.is_killed());
    assert!(sring.publish_rgb_frame(&img).is_err());

    // 7. Clean graceful shutdown via `daemon-stop`
    let stop_pkt = IpcControlPacket {
        op: IpcControlOp::DaemonStop,
        request_id: 14,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (stop_resp, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &stop_pkt, Duration::from_secs(5))
            .expect("daemon-stop IPC");
    assert!(stop_resp.text_utf8.contains("\"stopping\":true"));

    let summary = daemon_handle
        .join()
        .expect("daemon thread join")
        .expect("daemon exited cleanly");
    assert!(summary.vision_loaded);
    assert!(summary.sensory_killed);
    assert!(summary.requests_served >= 5);
    assert_eq!(summary.sentinel_wakeup_frames, 0);
}

#[test]
fn phase4_zero_drift_post_attn_moe_and_anchor_invariance() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    use saebyeok_contract::{BoundedGuiOp, MotorSurfaceMode};
    use saebyeok_gate::{sha256, FileMutationOp, QuotaPolicy, TxJournal};
    use saebyeok_slab::{
        convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture, SleepGenerationSlot,
        DEFAULT_SLEEP_BANK_FILENAME,
    };
    use saebyeokd::{
        ClosedLoopSleepCoordinator, HeterogeneousInferenceEngine, MotorStepRequest,
    };

    let tmp = TempDirGuard::new("phase4_zero_drift");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).expect("sandbox dir");
    fs::write(sandbox.join("target.conf"), b"safe=1\n").expect("write seed file");

    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let hot_hash_before = sha256(&fs::read(model_dir.join("model.saebyeok-hot")).unwrap());
    let slab_hash_before = sha256(&fs::read(model_dir.join("model.saebyeok-slab")).unwrap());

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 64).expect("load engine");
    let h_dim = engine.header().hidden_dim as usize;
    let num_layers = u32::from(engine.header().num_layers);

    // 1. Capture baseline multi-token trajectory (`L0..L3` KV/DeltaNet states -> final `post_norm`)
    let seq = [1u32, 2u32, 3u32];
    let mut baseline_post_norms = Vec::new();
    let mut baseline_logits = Vec::new();
    for &tok in &seq {
        let logits = engine.forward_token_logits(tok).expect("baseline step").to_vec();
        baseline_post_norms.push(engine.last_final_post_norm().to_vec());
        baseline_logits.push(logits);
    }

    // Build an anchor vector orthogonal to the failure vector `baseline_post_norms[2]` so
    // conformal calibration guarantees `0.0` interference on anchor queries.
    let fail_h = baseline_post_norms[2].clone();
    let mut anchor_h = vec![0.0f32; h_dim];
    // Construct vector strictly orthogonal to `fail_h` via Gram-Schmidt against e_0 / e_1.
    anchor_h[0] = 1.0;
    let dot_fa: f64 = fail_h
        .iter()
        .zip(anchor_h.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let norm_f_sq: f64 = fail_h
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .max(1e-8);
    for i in 0..h_dim {
        anchor_h[i] -= ((dot_fa / norm_f_sq) * f64::from(fail_h[i])) as f32;
    }

    let mut corr_dir = vec![0.0f32; h_dim];
    corr_dir[0] = 0.75;
    corr_dir[1] = -0.66;

    // 2. Closed-loop motor action -> < 240 ms TxJournal rollback -> RAM FailureEpisodeRecord
    let mut journal =
        TxJournal::open(&sandbox, &state, QuotaPolicy::default()).expect("open TxJournal");
    let mut coord = ClosedLoopSleepCoordinator::new(&model_dir, num_layers, h_dim as u32, 16, 4)
        .expect("create sleep coordinator");
    coord.record_anchor_hidden(&anchor_h);

    let req = MotorStepRequest {
        tx_label: "tx-phase4-fail",
        session_id: "sess-phase4",
        cluster_tag: 101,
        surface_mode: MotorSurfaceMode::VirtWayland,
        gui_op: BoundedGuiOp::ButtonClick {
            button: 1,
            x_px: 320,
            y_px: 240,
        },
        is_virtual_self_event: false,
        human_evdev_delta_ms: 5000.0,
        holdoff_cooldown_ms: 1200.0,
        pressed_key_count: 0,
        epoll_dispatch_us: 100.0,
        post_exit_code: 1,
        visual_prediction_err: 0.45,
        tau_vis_err: 0.25,
        logit_norm_entropy: 0.85,
        hippocampus_grounded_sim: 0.15,
        hidden_post_norm: fail_h.clone(),
        correction_dir: corr_dir.clone(),
    };
    let ops = [FileMutationOp::WriteFile {
        rel_path: "target.conf".into(),
        contents: b"safe=0_corrupt\n".to_vec(),
        mode: Some(0o644),
    }];
    let rb = coord
        .execute_motor_step_with_rollback(&req, Some(&mut journal), &ops, 1000)
        .expect("closed-loop rollback");
    assert!(rb.within_240ms_sla, "rollback took {:.2}ms >= 240ms", rb.rollback_elapsed_ms);
    assert_eq!(rb.restored_existed, 1);
    assert_eq!(fs::read(sandbox.join("target.conf")).unwrap(), b"safe=1\n");
    assert_eq!(coord.queued_episodes(), 1);

    // 3. Consolidate epoch 1 (GenA) and epoch 2 (GenB) under DailyTbwBudgetGuard
    let rep1 = coord
        .consolidate_queued_episodes(&mut engine, None, false, None)
        .expect("consolidate epoch 1")
        .expect("epoch 1 report");
    assert_eq!(rep1.generation_epoch, 1);
    assert_eq!(rep1.active_gen, SleepGenerationSlot::GenA);
    assert_eq!(rep1.active_slots, 1);
    assert_eq!(rep1.kv_drift, 0.0);
    assert_eq!(rep1.anchor_interference, 0.0);

    // Second consolidation updates same cluster_tag -> GenB ping-pong
    let _ = coord
        .execute_motor_step_with_rollback(&req, Some(&mut journal), &ops, 2000)
        .expect("second rollback");
    let rep2 = coord
        .consolidate_queued_episodes(&mut engine, None, false, None)
        .expect("consolidate epoch 2")
        .expect("epoch 2 report");
    assert_eq!(rep2.generation_epoch, 2);
    assert_eq!(rep2.active_gen, SleepGenerationSlot::GenB);
    assert_eq!(rep2.active_slots, 1);
    assert_eq!(rep2.kv_drift, 0.0);
    assert_eq!(rep2.anchor_interference, 0.0);
    assert!(model_dir.join(DEFAULT_SLEEP_BANK_FILENAME).is_file());

    // 4. Bit-exact L1..L4 KV/DeltaNet Zero-Drift check:
    // Re-running the exact token sequence produces BIT-EXACT identical final `post_norm`
    // at EVERY token step (proving 0.0 KV/DeltaNet drift across all layers!), while firing
    // the sleep micro-expert at step 2 (`fail_h`) and modifying step 2 logits!
    engine.reset_turn_state().expect("reset state");
    let mut sleep_logits = Vec::new();
    for (idx, &tok) in seq.iter().enumerate() {
        let logits = engine.forward_token_logits(tok).expect("post-sleep step").to_vec();
        assert_eq!(
            engine.last_final_post_norm(),
            baseline_post_norms[idx].as_slice(),
            "non-zero KV/DeltaNet drift detected in final post_norm at step {idx}!"
        );
        sleep_logits.push(logits);
    }
    assert!(
        engine.total_sleep_micro_expert_hits() >= 1,
        "expected sleep micro-expert to fire on failure-cone hidden state"
    );
    assert_ne!(
        sleep_logits[2], baseline_logits[2],
        "expected final logits at failure step to be corrected by DHSLEEP1 micro-expert"
    );

    // 5. Immutable base checkpoint invariant: 0 bytes mutated in model.saebyeok-hot / model.saebyeok-slab!
    assert_eq!(
        sha256(&fs::read(model_dir.join("model.saebyeok-hot")).unwrap()),
        hot_hash_before,
        "model.saebyeok-hot MUST remain 100% immutable"
    );
    assert_eq!(
        sha256(&fs::read(model_dir.join("model.saebyeok-slab")).unwrap()),
        slab_hash_before,
        "model.saebyeok-slab MUST remain 100% immutable"
    );

    // 6. Fresh startup reload automatically recovers GenB epoch 2 from model.saebyeok-sleep!
    let reloaded = HeterogeneousInferenceEngine::load(&model_dir, true, 64).expect("reload engine");
    let st = reloaded.sleep_bank_telemetry();
    assert_eq!(st.generation_epoch, 2);
    assert_eq!(st.active_gen, Some(SleepGenerationSlot::GenB));
    assert_eq!(st.active_slots, 1);
    assert_eq!(st.target_layer_idx + 1, st.model_num_layers);
}

#[test]
fn phase4_resident_saebyeokd_ipc_sleep_distill_and_motor_reflex_status() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::time::Duration;

    use saebyeok_contract::{IpcControlOp, IpcControlPacket};
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::{run_resident_daemon, send_control_over_shared_ipc, ResidentDaemonConfig};

    let tmp = TempDirGuard::new("phase4_resident_ipc");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    let ipc_ring_path = tmp.path().join("saebyeok_p4.ring");

    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    let _ = convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let cfg = ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ipc_ring_path.clone(),
        sensory_ring_path: None,
        gate_agent_sock: None,
        prefer_sim: true,
        max_seq_len: 128,
        l3_bytes: 16 * 1024 * 1024,
        idle_deepsleep_sec: 1800.0,
        scanout_active: true,
        num_slots: 8,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let handle = std::thread::spawn(move || run_resident_daemon(&cfg));

    // Wait for resident daemon readiness via MotorReflexStatus RPC
    let status_pkt = IpcControlPacket {
        op: IpcControlOp::MotorReflexStatus,
        request_id: 101,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let (st_resp, _) = loop {
        match send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_millis(500))
        {
            Ok(res) => break res,
            Err(e) => {
                if std::time::Instant::now() >= deadline {
                    panic!("resident saebyeokd failed to come up in time: {e}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    };
    assert!(st_resp.text_utf8.contains("\"default_surface\":\"VirtWayland\""));
    assert!(st_resp.text_utf8.contains("\"virtual_seat\":\"seat_saebyeok\""));
    assert!(st_resp.text_utf8.contains("\"virtual_input_id\":\"0xDAE4:0x0001\""));
    assert!(st_resp.text_utf8.contains("\"within_10ms_sla\":true"));
    assert!(st_resp.text_utf8.contains("\"rollback_sla_ms\":240.0"));
    assert!(st_resp.text_utf8.contains("\"kv_drift\":0.0"));

    // Trigger SleepDistill #1 -> epoch 1 on GenA
    let distill1 = IpcControlPacket {
        op: IpcControlOp::SleepDistill,
        request_id: 102,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: "episode-cluster-alpha".to_owned(),
        image_path_utf8: String::new(),
    };
    let (d1_resp, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &distill1, Duration::from_secs(10))
            .expect("SleepDistill #1");
    assert!(d1_resp.text_utf8.contains("\"status\":\"ok\""), "got {}", d1_resp.text_utf8);
    assert!(d1_resp.text_utf8.contains("\"generation_epoch\":1"));
    assert!(d1_resp.text_utf8.contains("\"active_gen\":\"GenA\""));
    assert!(d1_resp.text_utf8.contains("\"target_layer_idx\":3"));
    assert!(d1_resp.text_utf8.contains("\"model_num_layers\":4"));
    assert!(d1_resp.text_utf8.contains("\"kv_drift\":0.0"));

    // Trigger SleepDistill #2 -> epoch 2 on GenB ping-pong
    let distill2 = IpcControlPacket {
        op: IpcControlOp::SleepDistill,
        request_id: 103,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: "episode-cluster-beta".to_owned(),
        image_path_utf8: String::new(),
    };
    let (d2_resp, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &distill2, Duration::from_secs(10))
            .expect("SleepDistill #2");
    assert!(d2_resp.text_utf8.contains("\"status\":\"ok\""), "got {}", d2_resp.text_utf8);
    assert!(d2_resp.text_utf8.contains("\"generation_epoch\":2"));
    assert!(d2_resp.text_utf8.contains("\"active_gen\":\"GenB\""));
    assert!(d2_resp.text_utf8.contains("\"active_slots\":2"));

    // Verify MotorReflexStatus reflects updated sleep_epoch=2 & sleep_active_slots=2
    let (st_resp2, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_secs(5))
            .expect("MotorReflexStatus #2");
    assert!(st_resp2.text_utf8.contains("\"sleep_epoch\":2"));
    assert!(st_resp2.text_utf8.contains("\"sleep_active_slots\":2"));

    // Graceful shutdown
    let stop_pkt = IpcControlPacket {
        op: IpcControlOp::DaemonStop,
        request_id: 104,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (stop_resp, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &stop_pkt, Duration::from_secs(5))
            .expect("DaemonStop");
    assert!(stop_resp.text_utf8.contains("\"stopping\":true"));

    let summary = handle
        .join()
        .expect("join daemon")
        .expect("daemon clean exit");
    assert_eq!(summary.sleep_epoch, 2);
    assert_eq!(summary.sleep_active_slots, 2);
}

#[test]
fn phase4_resident_anchor_invariance_and_fail_closed_conformal_guard() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::time::Duration;

    use saebyeok_contract::{FailureEpisodeRecord, IpcControlOp, IpcControlPacket, IpcPromptPacket};
    use saebyeok_gate::{sha256, to_hex};
    use saebyeok_slab::{
        convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture, DEFAULT_SLEEP_BANK_FILENAME,
    };
    use saebyeokd::{
        run_resident_daemon, send_control_over_shared_ipc, send_prompt_over_shared_ipc,
        ClosedLoopSleepCoordinator, HeterogeneousInferenceEngine, ResidentDaemonConfig,
    };

    let tmp = TempDirGuard::new("phase4_d301_regression");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    let ipc_ring_path = tmp.path().join("saebyeok_d301.ring");

    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    let _ = convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    // 1. Verify full-turn prefill+decode trace & fail-closed conformal guard on anchor collision.
    {
        let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load");
        let rep = engine
            .run_prompt_turn(
                None,
                "Systems programming requires deterministic memory layout.",
                8,
                0.0,
                false,
            )
            .expect("clean anchor turn");
        let (trace, count, h_dim) = engine.turn_final_post_norms();
        assert!(
            count >= rep.prompt_tokens,
            "expected full prefill+decode trace count {count} >= prompt_tokens {}",
            rep.prompt_tokens
        );
        assert_eq!(trace.len(), count * h_dim);

        let guard_dir = tmp.path().join("guard_only");
        fs::create_dir_all(&guard_dir).expect("guard dir");
        let mut coord = ClosedLoopSleepCoordinator::new(
            &guard_dir,
            u32::from(engine.header().num_layers),
            engine.header().hidden_dim,
            16,
            4,
        )
        .expect("coord");
        let colliding_anchor = trace[..h_dim].to_vec();
        coord.record_anchor_hidden(&colliding_anchor);
        let mut corr = vec![0.0f32; h_dim];
        corr[0] = 0.8;
        corr[1] = 0.6;
        let ep = FailureEpisodeRecord::new(
            "tx-collide",
            "sess-collide",
            u32::from(engine.header().num_layers) - 1,
            u32::from(engine.header().num_layers),
            77,
            1,
            10,
            1000,
            colliding_anchor,
            corr,
        )
        .expect("colliding episode");
        let _ = coord.enqueue_failure_episode(ep).expect("enqueue colliding");
        let err = coord
            .consolidate_queued_episodes(&mut engine, None, false, None)
            .expect_err("conformal zero-drift guard MUST fail closed on colliding anchor");
        assert!(
            err.contains("conformal zero-drift guard rejected"),
            "unexpected error: {err}"
        );
        assert!(
            !guard_dir.join(DEFAULT_SLEEP_BANK_FILENAME).exists(),
            "failed consolidation must not commit model.saebyeok-sleep"
        );
    }

    // 2. Reproduce exact bare-metal sequence over resident daemon:
    //    clean anchor infer -> 2x empty-queue sleep-distill (GenA -> GenB) -> same anchor infer
    let cfg = ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ipc_ring_path.clone(),
        sensory_ring_path: None,
        gate_agent_sock: None,
        prefer_sim: true,
        max_seq_len: 256,
        l3_bytes: 16 * 1024 * 1024,
        idle_deepsleep_sec: 1800.0,
        scanout_active: true,
        num_slots: 8,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let handle = std::thread::spawn(move || run_resident_daemon(&cfg));

    let ping_pkt = IpcControlPacket {
        op: IpcControlOp::Ping,
        request_id: 200,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        match send_control_over_shared_ipc(&ipc_ring_path, &ping_pkt, Duration::from_millis(500)) {
            Ok(_) => break,
            Err(e) => {
                if std::time::Instant::now() >= deadline {
                    panic!("resident saebyeokd failed to come up: {e}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }

    let anchor_prompt = "Systems programming requires deterministic memory layout.";
    let before_pkt = IpcPromptPacket {
        request_id: 201,
        max_new_tokens: 8,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: anchor_prompt.to_owned(),
    };
    let (before_resp, _) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &before_pkt, Duration::from_secs(10))
            .expect("before anchor infer");
    let before_sha = to_hex(&sha256(before_resp.text_utf8.as_bytes()));

    for (req_id, expected_epoch, expected_gen) in [(202u64, 1u64, "GenA"), (203u64, 2u64, "GenB")] {
        let distill = IpcControlPacket {
            op: IpcControlOp::SleepDistill,
            request_id: req_id,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: "saebyeokctl-sleep-distill".to_owned(),
            image_path_utf8: String::new(),
        };
        let (d_resp, _) =
            send_control_over_shared_ipc(&ipc_ring_path, &distill, Duration::from_secs(10))
                .expect("sleep-distill");
        assert!(
            d_resp.text_utf8.contains("\"status\":\"ok\""),
            "sleep-distill failed: {}",
            d_resp.text_utf8
        );
        assert!(d_resp
            .text_utf8
            .contains(&format!("\"generation_epoch\":{expected_epoch}")));
        assert!(d_resp
            .text_utf8
            .contains(&format!("\"active_gen\":\"{expected_gen}\"")));
        assert!(
            d_resp.text_utf8.contains("\"anchor_interference\":0.000000"),
            "non-zero anchor_interference: {}",
            d_resp.text_utf8
        );
        assert!(d_resp.text_utf8.contains("\"kv_drift\":0.0"));
    }

    let after_pkt = IpcPromptPacket {
        request_id: 204,
        ..before_pkt
    };
    let (after_resp, _) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &after_pkt, Duration::from_secs(10))
            .expect("after anchor infer");
    let after_sha = to_hex(&sha256(after_resp.text_utf8.as_bytes()));
    assert_eq!(after_resp.tokens_generated, before_resp.tokens_generated);
    assert_eq!(after_resp.text_utf8, before_resp.text_utf8);
    assert_eq!(after_sha, before_sha);

    let status_pkt = IpcControlPacket {
        op: IpcControlOp::MotorReflexStatus,
        request_id: 205,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (st_resp, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_secs(5))
            .expect("gate-status");
    assert!(st_resp.text_utf8.contains("\"sleep_epoch\":2"), "got {}", st_resp.text_utf8);
    assert!(st_resp.text_utf8.contains("\"sleep_hits\":0"), "got {}", st_resp.text_utf8);

    let stop_pkt = IpcControlPacket {
        op: IpcControlOp::DaemonStop,
        request_id: 206,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let _ = send_control_over_shared_ipc(&ipc_ring_path, &stop_pkt, Duration::from_secs(5))
        .expect("daemon-stop");
    let summary = handle.join().expect("join").expect("clean exit");
    assert_eq!(summary.sleep_epoch, 2);
    assert!(summary.sleep_active_slots >= 1);
    assert_eq!(summary.sleep_hits, 0);
}

struct ChildProcessGuard {
    child: Option<std::process::Child>,
}

impl ChildProcessGuard {
    fn new(child: std::process::Child) -> Self {
        Self { child: Some(child) }
    }

    fn wait_with_output(mut self) -> std::io::Result<std::process::Output> {
        let child = self.child.take().expect("child still present");
        child.wait_with_output()
    }
}

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

struct ShortSocketDirGuard(PathBuf);

impl ShortSocketDirGuard {
    fn new(prefix: &str) -> Self {
        let id = SAEBYEOKD_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        #[cfg(unix)]
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        #[cfg(not(unix))]
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp");
        let dir = base.join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create short socket dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for ShortSocketDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn phase5_systemd_timeout_start_sec_and_sd_notify_lifecycle() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    use saebyeok_contract::{IpcControlOp, IpcControlPacket};
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::{send_control_over_shared_ipc, SystemdServiceContract};

    let unit = SystemdServiceContract::saebyeokd_contract();
    unit.validate().expect("valid saebyeokd contract");
    let rendered = unit.render_unit_file();
    assert!(rendered.contains("Type=notify"), "got:\n{rendered}");
    assert!(rendered.contains("TimeoutStartSec=300s"), "got:\n{rendered}");
    assert!(rendered.contains("WatchdogSec=15s"), "got:\n{rendered}");
    assert!(rendered.contains("OOMScoreAdjust=300"), "got:\n{rendered}");

    let tmp = TempDirGuard::new("p5_sd_notify");
    let sock_dir = ShortSocketDirGuard::new("dhn");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    let ipc_ring_path = tmp.path().join("saebyeokd_notify.ring");

    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    let _ = convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    #[cfg(unix)]
    let notify_sock_path = sock_dir.path().join("notify.sock");
    #[cfg(unix)]
    let notify_rx = {
        use std::os::unix::net::UnixDatagram;
        let rx = UnixDatagram::bind(&notify_sock_path).expect("bind test NOTIFY_SOCKET");
        rx.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        rx
    };
    #[cfg(not(unix))]
    let _ = &sock_dir;

    let saebyeokd_bin = env!("CARGO_BIN_EXE_saebyeokd");
    let mut cmd = Command::new(saebyeokd_bin);
    cmd.args([
        "--model-dir",
        model_dir.to_str().unwrap(),
        "--ipc-ring",
        ipc_ring_path.to_str().unwrap(),
        "--sim",
        "--max-seq-len",
        "128",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(unix)]
    cmd.env("NOTIFY_SOCKET", &notify_sock_path);

    let daemon_guard = ChildProcessGuard::new(cmd.spawn().expect("spawn saebyeokd"));

    #[cfg(unix)]
    {
        let mut buf = [0u8; 128];
        let n1 = notify_rx.recv(&mut buf).expect("recv EXTEND_TIMEOUT_USEC");
        assert_eq!(&buf[..n1], b"EXTEND_TIMEOUT_USEC=240000000");

        let n2 = notify_rx.recv(&mut buf).expect("recv READY=1");
        assert_eq!(&buf[..n2], b"READY=1");
    }

    let ping_pkt = IpcControlPacket {
        op: IpcControlOp::Ping,
        request_id: 501,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let deadline = Instant::now() + Duration::from_secs(15);
    let (ping_resp, _) = loop {
        match send_control_over_shared_ipc(&ipc_ring_path, &ping_pkt, Duration::from_millis(500)) {
            Ok(res) => break res,
            Err(e) => {
                if Instant::now() >= deadline {
                    panic!("saebyeokd failed to answer Ping: {e}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    };
    assert!(ping_resp.text_utf8.contains("\"gate_connected\":false"));
    assert!(ping_resp.text_utf8.contains("\"gate_agent_sock\":null"));

    let stop_pkt = IpcControlPacket {
        op: IpcControlOp::DaemonStop,
        request_id: 502,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let _ = send_control_over_shared_ipc(&ipc_ring_path, &stop_pkt, Duration::from_secs(5))
        .expect("send DaemonStop");

    #[cfg(unix)]
    {
        let mut buf = [0u8; 128];
        loop {
            let n = notify_rx.recv(&mut buf).expect("recv STOPPING=1");
            if &buf[..n] == b"WATCHDOG=1" {
                continue;
            }
            assert_eq!(&buf[..n], b"STOPPING=1");
            break;
        }
    }

    let out = daemon_guard.wait_with_output().expect("wait saebyeokd");
    assert!(
        out.status.success(),
        "saebyeokd exited non-zero: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("saebyeokd clean shutdown"));
}

enum GateRuntimeGuard {
    Child(Option<ChildProcessGuard>),
    Thread {
        shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<Result<saebyeok_gate::GateServerSummary, String>>>,
    },
}

impl GateRuntimeGuard {
    fn finish(mut self) {
        match &mut self {
            GateRuntimeGuard::Child(c_opt) => {
                if let Some(c) = c_opt.take() {
                    let out = c.wait_with_output().expect("wait saebyeok-gated");
                    assert!(
                        out.status.success(),
                        "saebyeok-gated failed: stdout={} stderr={}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
            GateRuntimeGuard::Thread { shutdown, handle } => {
                shutdown.store(true, Ordering::SeqCst);
                if let Some(h) = handle.take() {
                    let sum = h.join().expect("gate thread join").expect("gate clean exit");
                    assert!(sum.stopped_cleanly);
                }
            }
        }
    }
}

impl Drop for GateRuntimeGuard {
    fn drop(&mut self) {
        if let GateRuntimeGuard::Thread { shutdown, handle } = self {
            shutdown.store(true, Ordering::SeqCst);
            if let Some(h) = handle.take() {
                let _ = h.join();
            }
        }
    }
}

fn extract_kv_token<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    text.split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
}

#[test]
fn phase5_dual_daemon_live_closed_loop_rollback_sleep_and_taint_approval() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::process::{Command, Stdio};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use saebyeok_contract::{IpcControlOp, IpcControlPacket, IpcPromptPacket};
    use saebyeok_gate::{
        run_gate_server_with_shutdown, sha256, to_hex, ActionPacket, ApproveChannel,
        FileMutationOp, GateOutcome, GateServerConfig, GateSocketClient,
    };
    use saebyeok_slab::{
        convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture, DEFAULT_SLEEP_BANK_FILENAME,
    };
    use saebyeokd::{send_control_over_shared_ipc, send_prompt_over_shared_ipc};

    let tmp = TempDirGuard::new("p5_dual_closed_loop");
    let sock_dir = ShortSocketDirGuard::new("dhp5");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    let sandbox_dir = tmp.path().join("sandbox");
    let state_dir = tmp.path().join("state");
    let ipc_ring_path = tmp.path().join("saebyeokd_p5.ring");
    let run_dir = sock_dir.path().join("run");
    let agent_sock = run_dir.join("agent.sock");
    let approve_sock = run_dir.join("approve.sock");

    fs::create_dir_all(&sandbox_dir).unwrap();
    fs::create_dir_all(&state_dir).unwrap();
    let preimage = b"saebyeok_service_mode=healthy_preimage\n";
    let service_cfg = sandbox_dir.join("service.cfg");
    fs::write(&service_cfg, preimage).unwrap();

    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    let _ = convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let key = sha256(b"saebyeok-phase5-w2-dual-daemon-hmac-key");
    let key_hex = to_hex(&key);
    let hmac_key_file = state_dir.join("operator_hmac.key");
    fs::write(&hmac_key_file, format!("{key_hex}\n")).expect("write hmac key file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&hmac_key_file, fs::Permissions::from_mode(0o600))
            .expect("chmod 0600 hmac key file");
    }

    #[cfg(all(target_os = "linux", feature = "desktop-motor"))]
    let helper_bin_opt: Option<(PathBuf, PathBuf)> = {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf();
        let probe_src = workspace_root.join("probes").join("linux_motor_wayland_probe.c");
        let helper_bin = sock_dir.path().join("saebyeok_motor_helper");
        let runtime_dir = sock_dir.path().join("xdg");
        let gcc_out = Command::new("gcc")
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o"])
            .arg(&helper_bin)
            .arg(&probe_src)
            .output()
            .expect("compile C11 --daemon-helper");
        assert!(
            gcc_out.status.success(),
            "gcc failed: {}",
            String::from_utf8_lossy(&gcc_out.stderr)
        );
        Some((helper_bin, runtime_dir))
    };
    #[cfg(not(all(target_os = "linux", feature = "desktop-motor")))]
    let helper_bin_opt: Option<(PathBuf, PathBuf)> = None;

    let saebyeokd_bin = PathBuf::from(env!("CARGO_BIN_EXE_saebyeokd"));
    let gated_bin = saebyeokd_bin
        .parent()
        .expect("bin dir")
        .join(format!("saebyeok-gated{}", std::env::consts::EXE_SUFFIX));

    // 1. Spawn real `saebyeok-gated --serve` process (or fallback thread if built in single-crate mode)
    let gate_guard = if gated_bin.is_file() {
        let mut gcmd = Command::new(&gated_bin);
        gcmd.arg("--serve")
            .arg("--sandbox-root")
            .arg(&sandbox_dir)
            .arg("--state-root")
            .arg(&state_dir)
            .arg("--agent-sock")
            .arg(&agent_sock)
            .arg("--approve-sock")
            .arg(&approve_sock)
            .arg("--hmac-key-file")
            .arg(&hmac_key_file)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some((ref hbin, ref rdir)) = helper_bin_opt {
            gcmd.arg("--helper-bin")
                .arg(hbin)
                .arg("--runtime-dir")
                .arg(rdir)
                .arg("--wayland-display")
                .arg("saebyeok-virt-5");
        }
        GateRuntimeGuard::Child(Some(ChildProcessGuard::new(
            gcmd.spawn().expect("spawn saebyeok-gated --serve"),
        )))
    } else {
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let mut scfg = GateServerConfig::new(
            sandbox_dir.clone(),
            state_dir.clone(),
            agent_sock.clone(),
            approve_sock.clone(),
            key,
        );
        if let Some((ref hbin, ref rdir)) = helper_bin_opt {
            scfg.helper_bin = Some(hbin.clone());
            scfg.runtime_dir = Some(rdir.clone());
            scfg.wayland_display = "saebyeok-virt-5".to_owned();
        }
        let handle =
            std::thread::spawn(move || run_gate_server_with_shutdown(&scfg, Some(shutdown_clone)));
        GateRuntimeGuard::Thread {
            shutdown,
            handle: Some(handle),
        }
    };

    // Wait for saebyeok-gated agent.sock + approve.sock readiness
    let gate_deadline = Instant::now() + Duration::from_secs(10);
    let (mut agent_client, mut approve_client) = loop {
        if let (Ok(mut a), Ok(ap)) = (
            GateSocketClient::connect_agent(&agent_sock, Duration::from_secs(2)),
            GateSocketClient::connect_approve(&approve_sock, Duration::from_secs(2)),
        ) {
            if a.ping_status().is_ok() {
                break (a, ap);
            }
        }
        if Instant::now() >= gate_deadline {
            panic!("saebyeok-gated failed to become ready in time");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    // 2. Spawn real resident `saebyeokd --gate-sock <agent_sock>` process
    let saebyeokd_guard = ChildProcessGuard::new(
        Command::new(&saebyeokd_bin)
            .args([
                "--model-dir",
                model_dir.to_str().unwrap(),
                "--ipc-ring",
                ipc_ring_path.to_str().unwrap(),
                "--gate-sock",
                agent_sock.to_str().unwrap(),
                "--sim",
                "--max-seq-len",
                "256",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn saebyeokd --gate-sock"),
    );

    // Wait for saebyeokd readiness & verify live gate_connected == true in Ping and MotorReflexStatus
    let ping_pkt = IpcControlPacket {
        op: IpcControlOp::Ping,
        request_id: 600,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let d_deadline = Instant::now() + Duration::from_secs(15);
    let (ping_resp, _) = loop {
        match send_control_over_shared_ipc(&ipc_ring_path, &ping_pkt, Duration::from_millis(500)) {
            Ok(res) => break res,
            Err(e) => {
                if Instant::now() >= d_deadline {
                    panic!("saebyeokd failed to come up: {e}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    };
    assert!(
        ping_resp.text_utf8.contains("\"gate_connected\":true"),
        "expected gate_connected:true in Ping: {}",
        ping_resp.text_utf8
    );

    // 3. Establish clean anchor baseline before any rollback / sleep consolidation
    let anchor_prompt = "Systems programming requires deterministic memory layout.";
    let anchor_pkt = IpcPromptPacket {
        request_id: 601,
        max_new_tokens: 6,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: anchor_prompt.to_owned(),
    };
    let (anchor_before, _) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &anchor_pkt, Duration::from_secs(10))
            .expect("clean anchor turn before rollback");

    // 4. Trigger faulting mutation through `saebyeokd` -> `saebyeok-gated` -> <240ms rollback -> RAM queue
    let fault_mutate_pkt = IpcPromptPacket {
        request_id: 602,
        max_new_tokens: 4,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8:
            "Apply config update <action_mutate path=\"service.cfg\" fault=\"1\">corrupt_state=1\n</action_mutate>"
                .to_owned(),
    };
    let (fault_resp, _) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &fault_mutate_pkt, Duration::from_secs(10))
            .expect("faulting mutation turn");
    assert!(
        fault_resp.text_utf8.contains("GATE_ROLLBACK rolled_back=true"),
        "expected live GATE_ROLLBACK in response, got: {}",
        fault_resp.text_utf8
    );
    assert!(
        fault_resp.text_utf8.contains("within_240ms=true"),
        "expected within_240ms=true, got: {}",
        fault_resp.text_utf8
    );
    assert!(
        fault_resp.text_utf8.contains("episode_enqueued=true"),
        "expected episode_enqueued=true, got: {}",
        fault_resp.text_utf8
    );
    // Pre-image SHA-256 restored 100%!
    assert_eq!(fs::read(&service_cfg).unwrap(), preimage);

    // 5. Wait for automatic 10 ms idle endocrine tick to distill & commit DHSLEEP1 Gen A!
    let status_pkt = IpcControlPacket {
        op: IpcControlOp::MotorReflexStatus,
        request_id: 603,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let sleep_deadline = Instant::now() + Duration::from_secs(5);
    let st_after_gen_a = loop {
        std::thread::sleep(Duration::from_millis(80));
        let (st, _) =
            send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_secs(5))
                .expect("MotorReflexStatus");
        if st.text_utf8.contains("\"sleep_epoch\":1") {
            break st.text_utf8;
        }
        if Instant::now() >= sleep_deadline {
            panic!(
                "saebyeokd did not auto-consolidate DHSLEEP1 Gen A on idle tick: {}",
                st.text_utf8
            );
        }
    };
    assert!(st_after_gen_a.contains("\"gate_connected\":true"), "{st_after_gen_a}");
    assert!(st_after_gen_a.contains("\"queued_episodes\":0"), "{st_after_gen_a}");
    assert!(st_after_gen_a.contains("\"kv_drift\":0.0"), "{st_after_gen_a}");
    assert!(model_dir.join(DEFAULT_SLEEP_BANK_FILENAME).is_file());

    // Clean anchor prompt must remain bit-identical (0.0 kv_drift, 0.0 anchor_interference -> 0 sleep_hits)
    let (anchor_after, _) = send_prompt_over_shared_ipc(
        &ipc_ring_path,
        &IpcPromptPacket {
            request_id: 604,
            ..anchor_pkt.clone()
        },
        Duration::from_secs(10),
    )
    .expect("clean anchor turn after automatic sleep");
    assert_eq!(anchor_after.text_utf8, anchor_before.text_utf8);
    assert_eq!(anchor_after.tokens_generated, anchor_before.tokens_generated);
    let (st_after_anchor1, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_secs(5))
            .expect("MotorReflexStatus after anchor 1");
    assert!(
        st_after_anchor1.text_utf8.contains("\"sleep_hits\":0"),
        "expected 0 sleep_hits on clean anchor turn: {}",
        st_after_anchor1.text_utf8
    );

    // 6. Trigger faulting `<tool_call>git status nonexistent_repo_dir</tool_call>` -> Gen B (epoch 2)
    let fault_tool_pkt = IpcPromptPacket {
        request_id: 605,
        max_new_tokens: 4,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: "Check status <tool_call>git status nonexistent_repo_dir</tool_call>".to_owned(),
    };
    let (tool_resp, _) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &fault_tool_pkt, Duration::from_secs(10))
            .expect("faulting tool_call turn");
    assert!(
        tool_resp.text_utf8.contains("GATE_ROLLBACK rolled_back=true"),
        "expected rollback on faulting <tool_call>, got: {}",
        tool_resp.text_utf8
    );
    assert!(
        tool_resp.text_utf8.contains("episode_enqueued=true"),
        "expected episode_enqueued=true on faulting <tool_call>, got: {}",
        tool_resp.text_utf8
    );

    let sleep_b_deadline = Instant::now() + Duration::from_secs(5);
    let st_after_gen_b = loop {
        std::thread::sleep(Duration::from_millis(80));
        let (st, _) =
            send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_secs(5))
                .expect("MotorReflexStatus Gen B");
        if st.text_utf8.contains("\"sleep_epoch\":2") {
            break st.text_utf8;
        }
        if Instant::now() >= sleep_b_deadline {
            panic!(
                "saebyeokd did not auto-consolidate DHSLEEP1 Gen B on idle tick: {}",
                st.text_utf8
            );
        }
    };
    assert!(st_after_gen_b.contains("\"sleep_active_slots\":2"), "{st_after_gen_b}");
    assert!(st_after_gen_b.contains("\"kv_drift\":0.0"), "{st_after_gen_b}");

    // Re-running clean anchor after Gen B MUST remain bit-identical with 0 additional sleep_hits!
    let hits_before_anchor2 = st_after_gen_b
        .split("\"sleep_hits\":")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|n| n.parse::<u64>().ok())
        .expect("parse sleep_hits before anchor 2");
    let (anchor_after_b, _) = send_prompt_over_shared_ipc(
        &ipc_ring_path,
        &IpcPromptPacket {
            request_id: 6050,
            ..anchor_pkt
        },
        Duration::from_secs(10),
    )
    .expect("clean anchor turn after Gen B");
    assert_eq!(anchor_after_b.text_utf8, anchor_before.text_utf8);
    let (st_after_anchor2, _) =
        send_control_over_shared_ipc(&ipc_ring_path, &status_pkt, Duration::from_secs(5))
            .expect("MotorReflexStatus after anchor 2");
    let hits_after_anchor2 = st_after_anchor2
        .text_utf8
        .split("\"sleep_hits\":")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|n| n.parse::<u64>().ok())
        .expect("parse sleep_hits after anchor 2");
    assert_eq!(
        hits_after_anchor2, hits_before_anchor2,
        "clean anchor turn must trigger 0 additional sleep_hits after Gen B"
    );

    let live_gate_st = agent_client.ping_status().expect("live gate ping_status");
    assert!(live_gate_st.contains("\"rollbacks\":2"), "got: {live_gate_st}");
    #[cfg(all(target_os = "linux", feature = "desktop-motor"))]
    assert!(
        live_gate_st.contains("\"helper_active\":true"),
        "expected live C11 helper active on Linux: {live_gate_st}"
    );

    // 7. Tainted Tier 2 action rejected on agent.sock -> APPROVAL_REQUIRED challenge issued!
    let tainted_pkt = IpcPromptPacket {
        request_id: 606,
        max_new_tokens: 4,
        temperature_milli: 0,
        tainted: true,
        prompt_utf8:
            "Write file <action_mutate path=\"protected.cfg\" fault=\"0\" session=\"tainted-sess-p5\">approved_by_op</action_mutate>"
                .to_owned(),
    };
    let (tainted_resp, _) =
        send_prompt_over_shared_ipc(&ipc_ring_path, &tainted_pkt, Duration::from_secs(10))
            .expect("tainted Tier 2 turn");
    assert!(
        tainted_resp.text_utf8.contains("APPROVAL_REQUIRED"),
        "expected APPROVAL_REQUIRED for tainted Tier 2, got: {}",
        tainted_resp.text_utf8
    );
    assert!(
        !sandbox_dir.join("protected.cfg").exists(),
        "tainted Tier 2 must not execute before operator approval"
    );

    let nonce_hex = extract_kv_token(&tainted_resp.text_utf8, "nonce")
        .expect("nonce=<HEX> in APPROVAL_REQUIRED");
    let sess_id = extract_kv_token(&tainted_resp.text_utf8, "session")
        .expect("session=<ID> in APPROVAL_REQUIRED");
    assert_eq!(sess_id, "tainted-sess-p5");
    assert_eq!(nonce_hex.len(), 32);

    // List pending challenge on approve.sock and sign valid token
    let pending_list = approve_client
        .list_pending_challenges()
        .expect("list_pending_challenges on approve.sock");
    let pending = pending_list
        .into_iter()
        .find(|p| p.session_id == sess_id && to_hex(&p.challenge_nonce) == nonce_hex)
        .expect("matching pending challenge on approve.sock");
    let approve_ch = ApproveChannel::new(approve_sock.to_string_lossy().into_owned(), key)
        .expect("ApproveChannel");
    let token = approve_ch.sign_challenge(&pending);
    let approved_packet = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "protected.cfg".to_owned(),
            contents: b"approved_by_op".to_vec(),
            mode: Some(0o644),
        }],
    };
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);

    // Smuggling token over agent.sock MUST fail with EPERM!
    let smuggle_err = agent_client
        .submit_action(sess_id, approved_packet.clone(), Some(token.clone()), now_ms)
        .expect_err("token smuggling over agent.sock must be rejected");
    assert!(smuggle_err.contains("EPERM"), "got: {smuggle_err}");

    // Submitting on approve.sock succeeds ONCE!
    let approved_out = approve_client
        .approve_and_submit(sess_id, approved_packet.clone(), token.clone(), now_ms)
        .expect("approve_and_submit succeeds once");
    assert!(matches!(approved_out, GateOutcome::TxCommitted(_)));
    assert_eq!(
        fs::read(sandbox_dir.join("protected.cfg")).unwrap(),
        b"approved_by_op"
    );

    // Replay on approve.sock MUST fail with EPERM!
    let replay_err = approve_client
        .approve_and_submit(sess_id, approved_packet, token, now_ms + 1)
        .expect_err("replayed approval token must fail");
    assert!(replay_err.contains("EPERM"), "got: {replay_err}");

    // 8. Clean shutdown of both daemons (`0` lingering processes, `0` leaked sockets)
    let stop_pkt = IpcControlPacket {
        op: IpcControlOp::DaemonStop,
        request_id: 607,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let _ = send_control_over_shared_ipc(&ipc_ring_path, &stop_pkt, Duration::from_secs(5))
        .expect("stop saebyeokd");
    let d_out = saebyeokd_guard.wait_with_output().expect("wait saebyeokd");
    assert!(
        d_out.status.success(),
        "saebyeokd failed: stdout={} stderr={}",
        String::from_utf8_lossy(&d_out.stdout),
        String::from_utf8_lossy(&d_out.stderr)
    );

    approve_client.request_stop().expect("stop saebyeok-gated");
    gate_guard.finish();
    assert!(!agent_sock.exists(), "agent.sock must be cleaned up");
    assert!(!approve_sock.exists(), "approve.sock must be cleaned up");
}

#[test]
fn b2_gpu_vq_cache_greedy_argmax_parity_and_prefill_skip() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::HeterogeneousInferenceEngine;

    let tmp = TempDirGuard::new("b2_vq_greedy_parity");
    let fixture_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");

    let _ref_model = emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L fixture");
    let _conv = convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load HeterogeneousInferenceEngine (sim)");
    assert!(
        engine.vq_cache_slots_per_layer() > 0,
        "SimFallback VQ cache must allocate >= 1 slot/layer under 16 MiB cap"
    );

    // `temp = 0.0` exercises GPU masked `GreedyStats` (`16 B` DtoH) + prefill `SkipLmHead` +
    // active-turn spin guard + pre-populated GPU VQFF cache (`0` cold misses on 4L fixture).
    let greedy_turn = engine
        .run_prompt_turn(None, "Explain virtual memory paging", 8, 0.0, false)
        .expect("greedy turn");
    // `temp = 1e-6` (> 1e-7 -> `FullLogits` CPU path, <= 1e-5 -> argmax `inv_t = 1.0`).
    let full_turn = engine
        .run_prompt_turn(None, "Explain virtual memory paging", 8, 1e-6, false)
        .expect("full logits argmax turn");

    assert_eq!(greedy_turn.generated_ids, full_turn.generated_ids);
    assert_eq!(greedy_turn.response_text, full_turn.response_text);
    assert_eq!(greedy_turn.first_token_logits, full_turn.first_token_logits);
    assert!(greedy_turn.hot_expert_evals > 0);
    assert_eq!(greedy_turn.cold_expert_evals, 0);
    // All-GPU layers (`cold_ran == false && sleep_ran == false`) skip redundant layer Pinned-DMA
    // and `sync_token_pipeline`, leaving `last_pipeline_ms == 0.0`.
    assert_eq!(engine.last_pipeline_ms(), 0.0);
}

#[test]
fn p2_clause9_q24_40_zero_chunk_vs_full_chunk_bit_exact_parity() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::HeterogeneousInferenceEngine;

    let tmp = TempDirGuard::new("p2_q24_40_zero_vs_full");
    let fixture_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");

    let _ref_model = emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L fixture");
    let _conv = convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");

    let mut eng_full = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load full-chunk engine");
    let mut eng_zero = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load zero-chunk engine");
    let mut eng_half = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load half-chunk engine");

    assert!(eng_full.vq_cache_active_chunks() >= 2);
    assert_eq!(eng_zero.resize_vq_cache_chunks(0).expect("resize 0"), 0);
    assert_eq!(eng_zero.vq_cache_active_chunks(), 0);
    let half_slots = eng_half.resize_vq_cache_chunks(1).expect("resize 1");
    assert!(half_slots > 0 && eng_half.vq_cache_active_chunks() == 1);

    let h_dim = eng_full.header().hidden_dim as usize;
    let mut h_full = vec![0.0f32; h_dim];
    let mut h_zero = vec![0.0f32; h_dim];
    let mut h_half = vec![0.0f32; h_dim];

    for &tok in &[1u32, 3, 5, 2, 4, 1] {
        let l_full = eng_full.forward_token_logits(tok).expect("full step").to_vec();
        let l_zero = eng_zero.forward_token_logits(tok).expect("zero step").to_vec();
        let l_half = eng_half.forward_token_logits(tok).expect("half step").to_vec();

        eng_full.download_last_hidden(&mut h_full).expect("dl full hidden");
        eng_zero.download_last_hidden(&mut h_zero).expect("dl zero hidden");
        eng_half.download_last_hidden(&mut h_half).expect("dl half hidden");

        for i in 0..h_dim {
            assert_eq!(
                h_zero[i].to_bits(),
                h_full[i].to_bits(),
                "0-chunk vs full-chunk hidden[{i}] drifted for tok={tok}: {} vs {}",
                h_zero[i],
                h_full[i]
            );
            assert_eq!(
                h_half[i].to_bits(),
                h_full[i].to_bits(),
                "1-chunk mixed vs full-chunk hidden[{i}] drifted for tok={tok}: {} vs {}",
                h_half[i],
                h_full[i]
            );
        }
        assert_eq!(l_zero.len(), l_full.len());
        for i in 0..l_full.len() {
            assert_eq!(
                l_zero[i].to_bits(),
                l_full[i].to_bits(),
                "0-chunk vs full-chunk logits[{i}] drifted for tok={tok}"
            );
            assert_eq!(
                l_half[i].to_bits(),
                l_full[i].to_bits(),
                "1-chunk mixed vs full-chunk logits[{i}] drifted for tok={tok}"
            );
        }
    }

    // Force zero chunks via simulated VRAM floor deficit so run_prompt_turn stays at 0 chunks.
    eng_zero.set_simulated_external_vram_bytes(u64::MAX / 2);
    let rep_full = eng_full
        .run_prompt_turn(None, "Explain virtual memory paging", 10, 0.0, false)
        .expect("full-chunk turn");
    let rep_zero = eng_zero
        .run_prompt_turn(None, "Explain virtual memory paging", 10, 0.0, false)
        .expect("zero-chunk turn");

    assert_eq!(rep_full.cold_expert_evals, 0);
    assert!(rep_zero.cold_expert_evals > 0, "0-chunk mode must execute CPU cold experts");
    assert_eq!(rep_zero.vq_cache_active_chunks, 0);
    assert_eq!(rep_zero.generated_ids, rep_full.generated_ids);
    assert_eq!(rep_zero.response_text, rep_full.response_text);
    for (i, (&a, &b)) in rep_zero
        .first_token_logits
        .iter()
        .zip(rep_full.first_token_logits.iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "first_token_logits[{i}] drifted");
    }
}

#[test]
fn p2_clause10_speculative_m1_vs_m1_4_bit_exact_parity_with_partial_rejections() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::HeterogeneousInferenceEngine;

    let tmp = TempDirGuard::new("p2_spec_m1_vs_m4");
    let fixture_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");

    let _ref_model = emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L fixture");
    let _conv = convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 192)
        .expect("load HeterogeneousInferenceEngine (sim)");

    // Step 1: Run baseline `M = 1` on a seed prompt to harvest exact greedy output tokens.
    engine.set_speculative_decoding_enabled(false);
    let seed_prompt = "rust memory paging zero copy rust memory paging zero copy";
    let seed_m1 = engine
        .run_prompt_turn(None, seed_prompt, 16, 0.0, false)
        .expect("seed M=1 turn");
    assert!(!seed_m1.generated_ids.is_empty());
    assert_eq!(seed_m1.spec_steps_m2, 0);
    assert_eq!(seed_m1.spec_steps_m4, 0);

    // Step 2: Build a prompt embedding both a diverging partial-motif prefix (`1 < tau < M`)
    // and repeated greedy motifs from the model's own vocabulary so SAM produces length >= 3
    // matches during decode and exercises both `M = 2/4` acceptance and partial rejection!
    let motif = &seed_m1.response_text;
    let half_cut = motif
        .char_indices()
        .nth(motif.chars().count() / 2)
        .map_or(motif.len(), |(idx, _)| idx);
    let partial_motif = format!("{} XYZ_DIVERGE", &motif[..half_cut]);
    let combined_prompt = format!("{seed_prompt} {partial_motif} {motif} {motif}");

    engine.set_speculative_decoding_enabled(false);
    let rep_m1 = engine
        .run_prompt_turn(None, &combined_prompt, 24, 0.0, false)
        .expect("combined M=1 turn");

    engine.set_speculative_decoding_enabled(true);
    let rep_spec = engine
        .run_prompt_turn(None, &combined_prompt, 24, 0.0, false)
        .expect("combined M=1..4 turn");

    assert_eq!(
        rep_spec.generated_ids, rep_m1.generated_ids,
        "M=1..4 speculative decode must be 100% bit-exact with M=1"
    );
    assert_eq!(rep_spec.response_text, rep_m1.response_text);
    assert_eq!(rep_spec.reflection_turns, rep_m1.reflection_turns);
    assert_eq!(rep_spec.first_token_logits, rep_m1.first_token_logits);

    // Also run a second turn with the exact output embedded directly so SAM guarantees multi-token
    // drafts (`M > 1`) fire and verify 100% lossless parity across consecutive turns.
    let echo_prompt = format!(
        "{} {} {} {}",
        rep_m1.response_text, partial_motif, rep_m1.response_text, seed_prompt
    );
    engine.set_speculative_decoding_enabled(false);
    let rep_m1_b = engine
        .run_prompt_turn(None, &echo_prompt, 24, 0.0, false)
        .expect("echo M=1 turn");

    engine.set_speculative_decoding_enabled(true);
    let rep_spec_b = engine
        .run_prompt_turn(None, &echo_prompt, 24, 0.0, false)
        .expect("echo M=1..4 turn");

    assert_eq!(rep_spec_b.generated_ids, rep_m1_b.generated_ids);
    assert_eq!(rep_spec_b.response_text, rep_m1_b.response_text);
    assert_eq!(rep_spec_b.reflection_turns, rep_m1_b.reflection_turns);
    let total_spec_multi = rep_spec.spec_steps_m2
        + rep_spec.spec_steps_m4
        + rep_spec_b.spec_steps_m2
        + rep_spec_b.spec_steps_m4;
    assert!(
        total_spec_multi > 0,
        "expected adaptive M=2/4 speculative steps to engage on repeated motifs"
    );
}

#[test]
fn p2_clause8_external_vram_spike_1turn_shrink_and_recovery_zero_oom() {
    let _fd_guard = FS_FD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::HeterogeneousInferenceEngine;

    let tmp = TempDirGuard::new("p2_clause8_vram_spike");
    let fixture_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");

    let _ref_model = emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L fixture");
    let _conv = convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load HeterogeneousInferenceEngine (sim)");
    let init_chunks = engine.vq_cache_active_chunks();
    assert!(
        init_chunks >= 4,
        "expected >= 4 initial lightweight chunks on 4L SimFallback, got {init_chunks}"
    );
    assert!(!engine.vram_pressure());

    let (total_mib, free_mib, floor_mib) = engine.query_effective_free_vram_mib();
    assert!(
        (floor_mib - (0.12 * total_mib).max(768.0)).abs() < 1e-6,
        "floor_mib={floor_mib} mismatch for total_mib={total_mib}"
    );

    // Baseline steady-state turn.
    let base_turn = engine
        .run_prompt_turn(None, "Desktop coexistence check", 8, 0.0, false)
        .expect("baseline turn");
    assert_eq!(base_turn.vq_cache_active_chunks, init_chunks);

    // Inject external desktop VRAM spike pushing free VRAM 150 MiB below the 12% floor:
    // ceil(150 / 64) = 3 chunks must be released via `free_device_buffer` in 1 single turn (`0` OOM).
    let deficit_target_mib = 150.0;
    let spike_mib = (free_mib - (floor_mib - deficit_target_mib)).max(0.0);
    let spike_bytes = (spike_mib * 1024.0 * 1024.0) as u64;
    engine.set_simulated_external_vram_bytes(spike_bytes);

    let (after_1turn_chunks, delta_1turn) = engine
        .sync_elastic_vq_cache_vram(4)
        .expect("1-turn elastic shrink must succeed with 0 OOM");
    assert_eq!(delta_1turn, -3, "expected exact -3 chunk shrink in 1 turn");
    assert_eq!(after_1turn_chunks, init_chunks.saturating_sub(3));
    assert!(engine.vram_pressure());

    let spike_turn = engine
        .run_prompt_turn(None, "Desktop coexistence check", 8, 0.0, false)
        .expect("spike turn must succeed with 0 OOM");
    assert!(spike_turn.vq_cache_active_chunks < init_chunks);
    assert!(engine.vram_pressure());
    assert_eq!(spike_turn.spec_steps_m2, 0);
    assert_eq!(spike_turn.spec_steps_m4, 0);
    assert_eq!(spike_turn.generated_ids, base_turn.generated_ids);

    // Extreme spike: release all remaining chunks (`0` chunks, full CPU fallback, `0` OOM, bit-exact).
    engine.set_simulated_external_vram_bytes(u64::MAX / 2);
    let zero_turn = engine
        .run_prompt_turn(None, "Desktop coexistence check", 8, 0.0, false)
        .expect("extreme spike turn must succeed with 0 OOM");
    assert_eq!(zero_turn.vq_cache_active_chunks, 0);
    assert!(zero_turn.cold_expert_evals > 0);
    assert_eq!(zero_turn.generated_ids, base_turn.generated_ids);

    // Clear external VRAM spike -> chunks re-expand smoothly back to `init_chunks`!
    engine.set_simulated_external_vram_bytes(0);
    let rec_turn = engine
        .run_prompt_turn(None, "Desktop coexistence check", 8, 0.0, false)
        .expect("post-spike recovery turn");
    assert!(rec_turn.vram_grow_chunks > 0);
    assert_eq!(rec_turn.vq_cache_active_chunks, init_chunks);
    assert!(!engine.vram_pressure());
    assert_eq!(rec_turn.generated_ids, base_turn.generated_ids);
}
