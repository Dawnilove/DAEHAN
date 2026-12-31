// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure `A1 + C2` policy core for SAEBYEOK (`general_90tps`, Clauses 8–10):
//! 1. Clause 8 proportional free-VRAM floor, `64 MiB` elastic sub-arena chunk policy (`VQFF`,
//!    `IQ4_XS=40`, `Q4_K=37`), and spine/L3-guarded [`VramLeaseTable`].
//! 2. Clause 9 global `W-TinyLFU` periodic `>>= 1` decay, 1-bit Doorkeeper, and strictly
//!    associative per-term `±2^19`-clamped `Q24.40` (`i64`) cross-tier reduction.
//! 3. Clause 10 `O(1)` hash-indexed [`CausalSuffixAutomatonDrafter`] (`SAM`), fail-closed
//!    [`CausalOnlineRidgeGate`] (`select_m` + `select_m_v34`), and dual-slot `DeltaNet` planner.
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates.

mod ridge_gate;
mod sam_drafter;
mod vram_lease;
mod wtinylfu_q24;

pub use ridge_gate::{
    deltanet_step_2x2, dual_slot_deltanet_verify_and_commit_2x2, plan_dual_slot_deltanet_commit,
    CausalOnlineRidgeGate, DeltaNetCommitAction, CPU_ONLY_STEP_WCET_MS, STEP_WCET_MS,
};
pub use sam_drafter::{
    CausalSuffixAutomatonDrafter, SAM_BIGRAM_BUCKET_DEPTH, SAM_DEFAULT_MAX_RING,
    SAM_DEFAULT_MAX_STATES,
};
pub use vram_lease::{
    chunks_to_global_vq_slots, chunks_to_global_vq_slots_dynamic,
    compute_effective_vram_floor_mib_with_leases, compute_free_vram_floor_mib,
    compute_free_vram_floor_mib_pct, plan_elastic_chunks, plan_elastic_chunks_capped,
    plan_elastic_chunks_dynamic, plan_elastic_chunks_with_leases, static_hot_experts_dynamic,
    static_hot_experts_per_layer, BackgroundReclaimPolicy, ReclaimDecision, ReclaimSignals,
    VramLeaseEntry, VramLeaseError, VramLeaseTable, CHUNK_BYTES, CHUNK_MIB,
    DELTANET_S_STATE_STEP_COST_MS, GENERAL_90TPS_EXPERTS_PER_LAYER, GENERAL_90TPS_NUM_LAYERS,
    GENERAL_90TPS_TOTAL_ROUTED_EXPERTS, IQ4_XS_SLOTS_PER_CHUNK_GLOBAL, L3_ACTIVE_MAX_LEASE_MIB,
    MAX_ACTIVE_VRAM_LEASES, MAX_SLAB_CHUNKS, MAX_VRAM_HEADROOM_PCT, MAX_VRAM_LEASE_TTL_MS,
    MIN_VRAM_FLOOR_MIB, MIN_VRAM_HEADROOM_PCT, MIN_VRAM_LEASE_TTL_MS, Q4_K_SLOTS_PER_CHUNK_GLOBAL,
    SLOTS_PER_CHUNK_GLOBAL, VQFF_CANONICAL_2048_512_BYTES,
};
pub use wtinylfu_q24::{
    f32_to_q24_40, q24_40_cross_tier_reduce, q24_40_to_f32, round_robin_start_layer,
    vq165_exp_deterministic_f32, vq165_swiglu_elem_f32, wtinylfu_decay_shift_slice,
    wtinylfu_decay_window, wtinylfu_should_admit, GlobalWTinyLfuTracker, Q24_40_FRAC_BITS,
    Q24_40_INV_SCALE_F64, Q24_40_MAX_TERMS, Q24_40_SCALE_F64, Q24_40_TERM_MAX_F32,
    Q24_40_TERM_MAX_I64,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculation::SpeculationDraftSource;

    #[test]
    fn test_clause8_elastic_chunks_and_q4_slot_densities() {
        assert_eq!(IQ4_XS_SLOTS_PER_CHUNK_GLOBAL, 40);
        assert_eq!(Q4_K_SLOTS_PER_CHUNK_GLOBAL, 37);
        assert_eq!(static_hot_experts_per_layer(0.0), 0);
        assert_eq!(static_hot_experts_per_layer(f64::NAN), 0);
        assert_eq!(static_hot_experts_per_layer(8192.0), 8);
        assert_eq!(static_hot_experts_per_layer(12288.0), 16);

        let cap_9600 = (40usize * 240).div_ceil(SLOTS_PER_CHUNK_GLOBAL);
        assert_eq!(cap_9600, 343);
        let (nxt, delta) = plan_elastic_chunks_capped(49152.0, 18000.0, 341, 4, cap_9600);
        assert_eq!((nxt, delta), (343, 2));
        assert_eq!(chunks_to_global_vq_slots(nxt, 16), 9600);

        assert_eq!(plan_elastic_chunks(f64::NAN, 2000.0, 25, 4), (0, -25));
        assert_eq!(plan_elastic_chunks(12288.0, f64::INFINITY, 25, 4), (0, -25));
    }

    #[test]
    fn test_clause9_wtinylfu_and_q24_40() {
        let mut tracker = GlobalWTinyLfuTracker::new(4, 16);
        let (f1, d1) = tracker.record_route(1, 5, 16);
        assert_eq!((f1, d1), (1, false));
        assert!(!tracker.should_admit(1, 5, 1, true));
        let (f2, d2) = tracker.record_route(1, 5, 16);
        assert_eq!((f2, d2), (2, false));
        assert!(tracker.should_admit(1, 5, 1, true));

        assert_eq!(f32_to_q24_40(f32::NAN), (0, true));
        let too_many = [1.0f32; 16];
        assert!(q24_40_cross_tier_reduce(&too_many, &[]).is_err());
    }

    #[test]
    fn test_clause10_o1_sam_drafter_wide_vocab_and_ring_reset() {
        let mut sam = CausalSuffixAutomatonDrafter::with_capacity(64, 160);
        // Wide root out-degree stress (48 distinct tokens from root state 0)
        for tok in 1000..1048u32 {
            sam.insert_token(tok);
            assert!(sam.find_transition(0, tok).is_some());
        }
        for &tok in &[10u32, 20, 30, 40, 50, 10, 20, 30] {
            sam.insert_token(tok);
        }
        let mut out = [0u32; 4];
        let (best_len, count) = sam.query_draft_into(3, 8, &mut out);
        assert_eq!(best_len, 3);
        assert_eq!(count, 3);
        assert_eq!(&out[..count], &[40, 50, 10]);

        for t in 0..240u32 {
            sam.insert_token(t % 11);
        }
        let (best_len2, count2) = sam.query_draft_into(3, 8, &mut out);
        assert!(best_len2 >= 2 && count2 >= 1);
    }

    #[test]
    fn test_clause10_online_ridge_select_m_and_v34() {
        let mut gate = CausalOnlineRidgeGate::default();
        let (m_tight, _, _) = gate.select_m(7, 3, 0.95, 0.999, false, 1.0, false);
        assert_eq!(m_tight, 1);

        let (m_v34_blocked, _, _) = gate.select_m_v34(
            SpeculationDraftSource::SuffixAutomatonSam,
            7,
            3,
            0.90,
            0.85,
            0.7,
            0.20, // below 0.45 peak_prob gate for T > 0
            true,
            false,
            STEP_WCET_MS,
            false,
        );
        assert_eq!(m_v34_blocked, 1);

        let (_, _, z_opt) = gate.select_m(7, 3, 0.9, 0.8, false, STEP_WCET_MS, false);
        let z = z_opt.expect("finite features");
        gate.update(&z, 0.0, false);
        gate.update(&z, 0.0, false);
        assert_eq!(gate.consec_zero_accept, 2);
        assert_eq!(gate.select_m(7, 3, 0.9, 0.8, false, STEP_WCET_MS, false).0, 1);
    }

    #[test]
    fn test_vram_lease_table_spine_deduction_and_l3_active_2048_cap() {
        // 12 GiB host: base_floor (12%) = 1474.56 MiB, non-evictable spine = 7500 MiB,
        // pinned vision = 640 MiB -> protected = 9614.56 MiB -> max leasable = floor(2673.44/64)*64 = 2624 MiB!
        let mut table = VramLeaseTable::with_spine_and_l3_state(7_500, true);
        assert_eq!(table.non_evictable_spine_mib(), 7_500);
        assert!(table.l3_vision_active());

        // 1. L3_ACTIVE rejects > 2048 MiB lease immediately with LeaseConflictL3Active!
        let err_l3 = table.acquire_lease(
            "auraji-over-l3",
            101,
            555,
            2_049,
            1_000,
            12_288.0,
            12.0,
            640.0,
            100,
        );
        assert_eq!(
            err_l3,
            Err(VramLeaseError::LeaseConflictL3Active {
                requested_mib: 2_049,
                l3_cap_mib: L3_ACTIVE_MAX_LEASE_MIB,
            })
        );

        // 2. When L3 is deactivated, spine reservation (7,500 MiB) STILL blocks a 4,096 MiB lease
        //    that would encroach on the non-evictable spine!
        table.set_l3_vision_active(false);
        let err_spine = table.acquire_lease(
            "auraji-encroach-spine",
            101,
            555,
            4_096,
            1_000,
            12_288.0,
            12.0,
            640.0,
            100,
        );
        assert_eq!(
            err_spine,
            Err(VramLeaseError::InsufficientLeasableVram {
                requested_mib: 4_096,
                max_leasable_mib: 2_624,
            })
        );

        // 3. With L3 active again, a <= 2,048 MiB lease fitting inside remaining slack succeeds.
        table.set_l3_vision_active(true);
        let ok_lease = table
            .acquire_lease(
                "auraji-safe-l3",
                101,
                555,
                2_048,
                1_000,
                12_288.0,
                12.0,
                640.0,
                100,
            )
            .expect("2048 MiB lease fits within slack and L3 cap");
        assert_eq!(ok_lease.granted_mib, 2_048);
    }
}
