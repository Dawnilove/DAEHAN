// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `L3`-resident `1.58-bit` Ternary Sensory Sentinel (`<= floor(0.35 * l3_bytes)`) with temporal
//! delta surprise gating (`0` tokens on static screen/silence -> GPU stays `P8` / `DeepSleep`),
//! optional foveal ROI weighting, and volatile RAM `SharedSensoryRing` (`DHSENS01`) with instant
//! atomic `sensory-off` zeroization (`100%` safe Rust, `0` `unsafe`).

use std::path::Path;
use std::sync::atomic::Ordering;

use saebyeok_contract::crc32c;
use saebyeok_core::RgbImage;
use saebyeok_slab::{
    lut_scratch_len, pack_gemv_tiled_into, packed_gemv_tiled_len, AlignedArena, L3SentinelBudget,
    SharedMemoryArena, SimdLutBackend, TernaryLutDispatcher,
};

use crate::hippocampus::AdaptiveLookaheadPolicy;
pub use crate::sensory_slots::{
    derive_multi_sensory_ring_path, parse_sensory_uri, resolve_sensory_slot_name,
    validate_sensory_slot_name, MultiSlotSensoryRing, SensoryFrameSnapshot, SensoryRingError,
    DEFAULT_MULTI_SENSORY_FRAME_CAPACITY, DEFAULT_MULTI_SENSORY_RING_FILENAME,
    DEFAULT_SENSORY_SLOT_NAMES, SENSORY_MAX_SLOT_PAYLOAD_BYTES, SENSORY_MULTI_MAX_SLOTS,
    SENSORY_MULTI_RING_MAGIC, SENSORY_MULTI_RING_VERSION, SENSORY_SLOT_NAME_MAX_BYTES,
};

/// 8-byte magic header inside a volatile [`SharedSensoryRing`] (`DHSENS01`).
pub const SHARED_SENSORY_RING_MAGIC: [u8; 8] = *b"DHSENS01";
/// Default maximum RGB24 sensory frame payload (`512 KiB`, e.g. `<= 416x416x3`).
pub const DEFAULT_SENSORY_FRAME_CAPACITY: usize = 512 * 1024;

const SENSORY_HEADER_BYTES: usize = 64;
const SENS_OFF_VERSION: usize = 8;
const SENS_OFF_KILL_SWITCH: usize = 12;
const SENS_OFF_FRAME_SEQ: usize = 16;
const SENS_OFF_WIDTH: usize = 24;
const SENS_OFF_HEIGHT: usize = 28;
const SENS_OFF_BYTE_LEN: usize = 32;
const SENS_OFF_CRC32C: usize = 36;
const SENS_OFF_PAYLOAD: usize = 64;

/// Optional foveal Region-Of-Interest box inside a frame for focused temporal surprise detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FovealRoi {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// Output decision emitted by [`SensorySentinel::evaluate_frame`].
#[derive(Debug, Clone, PartialEq)]
pub enum SentinelDecision {
    /// Static screen or silence (`delta <= tau_ret`): MUST emit `0` LLM tokens and keep GPU in `P8`/`DeepSleep`.
    SuppressStatic {
        delta: f64,
        tau_ret: f64,
        tokens_emitted: usize,
    },
    /// Salient surprise (`delta > tau_ret`): wake `P0` if needed, prefetch hippocampus lookahead, run multimodal turn.
    WakeSurprise {
        delta: f64,
        tau_ret: f64,
        prefetch_layers: Vec<usize>,
    },
    /// Hardware/CLI `sensory-off` kill-switch active: ingestion blocked (`0` tokens).
    BlockedKillSwitch,
}

/// `L3`-resident `1.58-bit` ternary LUT temporal-delta sensory sentinel (`0` `unsafe`, `0` disk I/O).
pub struct SensorySentinel {
    budget: L3SentinelBudget,
    dispatcher: TernaryLutDispatcher,
    rows: usize,
    cols: usize,
    packed_weights: AlignedArena,
    act_i8: Vec<i8>,
    lut_scratch: Vec<u8>,
    out_i32: Vec<i32>,
    prev_feature: Vec<f32>,
    has_prev: bool,
    kill_switch_engaged: bool,
    static_suppressed_frames: u64,
    surprise_wakeup_frames: u64,
    last_simd_backend: SimdLutBackend,
}

impl SensorySentinel {
    /// Construct an `L3`-clamped `1.58-bit` ternary sentinel (`<= floor(0.35 * l3_bytes)`).
    #[must_use]
    pub fn new(l3_bytes: u64) -> Self {
        let rows = 64usize;
        let cols = 256usize;
        let packed_len = packed_gemv_tiled_len(rows, cols);
        let budget = L3SentinelBudget::clamp_for_l3(
            l3_bytes,
            packed_len.max(64 * 1024) as u64,
            128 * 1024,
        );

        // Build deterministic i.i.d. Johnson-Lindenstrauss ternary projection `{-1, 0, +1}`
        // via SplitMix64 (avoiding periodic cancellation) fitting strictly in L3.
        let mut trits = vec![0i8; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut z = ((r as u64) << 32) ^ (c as u64) ^ 0x9E37_79B9_7F4A_7C15;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                trits[r * cols + c] = match z % 3 {
                    0 => 1,
                    1 => -1,
                    _ => 0,
                };
            }
        }
        let mut packed_weights =
            AlignedArena::new_cacheline_aligned(packed_len).expect("64B aligned sentinel weights");
        pack_gemv_tiled_into(&trits, rows, cols, packed_weights.as_mut_slice());
        let dispatcher = TernaryLutDispatcher::new();
        let last_simd_backend = if dispatcher.avx2_available() {
            SimdLutBackend::Avx2
        } else {
            SimdLutBackend::ScalarFallback
        };

        Self {
            budget,
            dispatcher,
            rows,
            cols,
            packed_weights,
            act_i8: vec![0i8; cols],
            lut_scratch: vec![0u8; lut_scratch_len(cols)],
            out_i32: vec![0i32; rows],
            prev_feature: vec![0.0f32; rows],
            has_prev: false,
            kill_switch_engaged: false,
            static_suppressed_frames: 0,
            surprise_wakeup_frames: 0,
            last_simd_backend,
        }
    }

    #[must_use]
    pub const fn budget(&self) -> L3SentinelBudget {
        self.budget
    }

    #[must_use]
    pub const fn static_suppressed_frames(&self) -> u64 {
        self.static_suppressed_frames
    }

    #[must_use]
    pub const fn surprise_wakeup_frames(&self) -> u64 {
        self.surprise_wakeup_frames
    }

    #[must_use]
    pub const fn is_killed(&self) -> bool {
        self.kill_switch_engaged
    }

    #[must_use]
    pub const fn simd_backend(&self) -> SimdLutBackend {
        self.last_simd_backend
    }

    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.packed_weights.len()
    }

    /// Engage the volatile sensory kill-switch and zero all cached feature state.
    pub fn engage_kill_switch(&mut self) {
        self.kill_switch_engaged = true;
        self.prev_feature.fill(0.0);
        self.act_i8.fill(0);
        self.out_i32.fill(0);
        self.has_prev = false;
    }

    /// Reset temporal baseline without releasing kill-switch.
    pub fn reset_baseline(&mut self) {
        self.prev_feature.fill(0.0);
        self.has_prev = false;
    }

    /// Downsample raw frame bytes (RGB24 or audio PCM) with optional foveal ROI weighting
    /// into `self.act_i8[..cols]`, project via `1.58-bit` `TernaryLutDispatcher`, and gate
    /// `||z_t - z_{t-1}||_2` against Lyapunov `tau_ret`.
    pub fn evaluate_frame(
        &mut self,
        frame_bytes: &[u8],
        frame_width: usize,
        frame_height: usize,
        tau_ret: f64,
        roi: Option<FovealRoi>,
        lookahead: &AdaptiveLookaheadPolicy,
        total_layers: usize,
    ) -> SentinelDecision {
        if self.kill_switch_engaged {
            return SentinelDecision::BlockedKillSwitch;
        }
        let tau = if tau_ret.is_finite() && tau_ret >= 0.0 {
            tau_ret
        } else {
            0.35
        };

        self.act_i8.fill(0);
        if !frame_bytes.is_empty() {
            if let Some(roi_box) = roi {
                if frame_width > 0 && frame_height > 0 && frame_bytes.len() >= frame_width * frame_height * 3 {
                    let rx0 = roi_box.x.min(frame_width.saturating_sub(1));
                    let ry0 = roi_box.y.min(frame_height.saturating_sub(1));
                    let rw = roi_box.width.max(1).min(frame_width - rx0);
                    let rh = roi_box.height.max(1).min(frame_height - ry0);
                    let roi_pixels = (rw * rh).max(1);
                    for i in 0..self.cols {
                        let p = (i * roi_pixels) / self.cols;
                        let py = ry0 + (p / rw);
                        let px = rx0 + (p % rw);
                        let off = (py * frame_width + px) * 3;
                        let lum = (u32::from(frame_bytes[off])
                            + u32::from(frame_bytes[off + 1])
                            + u32::from(frame_bytes[off + 2]))
                            / 3;
                        self.act_i8[i] = (lum as i32 - 128).clamp(-127, 127) as i8;
                    }
                } else {
                    self.downsample_flat_bytes(frame_bytes);
                }
            } else {
                self.downsample_flat_bytes(frame_bytes);
            }
        }

        // Execute 1.58-bit Ternary LUT projection strictly inside L3 budget.
        let used_avx2 = self.dispatcher.gemv_tiled_checked(
            self.packed_weights.as_slice(),
            &self.act_i8,
            self.rows,
            self.cols,
            &mut self.out_i32,
            &mut self.lut_scratch,
            None,
            1.0,
        );
        self.last_simd_backend = if used_avx2 {
            SimdLutBackend::Avx2
        } else {
            SimdLutBackend::ScalarFallback
        };

        // Johnson-Lindenstrauss normalization for balanced {-1, 0, +1} ternary projection
        // (`Var(w_i) = 2/3`), calibrating `delta` directly to Lyapunov `tau_ret in [0.20, 0.85]`.
        let inv_scale = 1.0f32 / (((self.cols as f32) * (2.0 / 3.0)).sqrt() * 96.0);
        let mut curr = [0.0f32; 64];
        for i in 0..self.rows {
            curr[i] = (self.out_i32[i] as f32) * inv_scale;
        }

        if !self.has_prev {
            self.prev_feature.copy_from_slice(&curr);
            self.has_prev = true;
            // Silence/all-zero first frame stays suppressed (`0` tokens).
            let energy: f64 = curr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            if energy <= tau {
                self.static_suppressed_frames += 1;
                return SentinelDecision::SuppressStatic {
                    delta: 0.0,
                    tau_ret: tau,
                    tokens_emitted: 0,
                };
            }
            self.static_suppressed_frames += 1;
            return SentinelDecision::SuppressStatic {
                delta: 0.0,
                tau_ret: tau,
                tokens_emitted: 0,
            };
        }

        let mut sum_sq = 0.0f64;
        for i in 0..self.rows {
            let d = f64::from(curr[i] - self.prev_feature[i]);
            sum_sq += d * d;
        }
        let delta = (sum_sq / (self.rows as f64)).sqrt();
        self.prev_feature.copy_from_slice(&curr);

        if delta <= tau {
            self.static_suppressed_frames += 1;
            SentinelDecision::SuppressStatic {
                delta,
                tau_ret: tau,
                tokens_emitted: 0,
            }
        } else {
            self.surprise_wakeup_frames += 1;
            let (slots, cnt) = lookahead.window(0, total_layers);
            let prefetch_layers = slots[..cnt].iter().flatten().copied().collect();
            SentinelDecision::WakeSurprise {
                delta,
                tau_ret: tau,
                prefetch_layers,
            }
        }
    }

    fn downsample_flat_bytes(&mut self, frame_bytes: &[u8]) {
        let n = frame_bytes.len();
        for i in 0..self.cols {
            let idx = (i * n) / self.cols;
            self.act_i8[i] = (i32::from(frame_bytes[idx]) - 128).clamp(-127, 127) as i8;
        }
    }
}

/// Volatile cross-process RAM sensory frame ring (`DHSENS01`) backed by quarantined
/// `saebyeok_slab::SharedMemoryArena` (`0` `unsafe` in `saebyeokd`/`saebyeokctl`, `0` raw disk persistence).
pub struct SharedSensoryRing {
    arena: SharedMemoryArena,
    payload_capacity: usize,
}

impl SharedSensoryRing {
    #[must_use]
    pub const fn byte_len_for_capacity(payload_capacity: usize) -> usize {
        let aligned = ((payload_capacity + 63) / 64) * 64;
        let cap = if aligned == 0 { 64 } else { aligned };
        SENSORY_HEADER_BYTES + cap
    }

    /// Create or open a volatile RAM-backed sensory ring file (e.g. `/run/saebyeok/sensory.ring`,
    /// verified via `fstatfs(fd)` `TMPFS_MAGIC`/`RAMFS_MAGIC` on Linux; persistent disks rejected).
    pub fn create_or_open(path: &Path, payload_capacity: usize) -> Result<Self, String> {
        let total = Self::byte_len_for_capacity(payload_capacity);
        let arena = SharedMemoryArena::create_or_open_volatile(path, total)
            .map_err(|e| format!("SharedSensoryRing::create_or_open failed: {e}"))?;
        arena.zeroize_atomic();
        arena
            .write_bytes_atomic(0, &SHARED_SENSORY_RING_MAGIC)
            .map_err(|e| e.to_string())?;
        arena
            .atomic_u32(SENS_OFF_VERSION)
            .map_err(|e| e.to_string())?
            .store(1, Ordering::Release);
        Ok(Self {
            arena,
            payload_capacity: total - SENSORY_HEADER_BYTES,
        })
    }

    /// Open an existing volatile RAM-backed sensory ring file (`fstatfs` verified on Linux).
    pub fn open_existing(path: &Path, payload_capacity: usize) -> Result<Self, String> {
        let total = Self::byte_len_for_capacity(payload_capacity);
        let arena = SharedMemoryArena::open_existing_volatile(path, total)
            .map_err(|e| format!("SharedSensoryRing::open_existing failed: {e}"))?;
        let mut magic = [0u8; 8];
        arena
            .read_bytes_atomic(0, &mut magic)
            .map_err(|e| e.to_string())?;
        if magic != SHARED_SENSORY_RING_MAGIC {
            return Err("invalid DHSENS01 magic in shared sensory ring".to_owned());
        }
        Ok(Self {
            arena,
            payload_capacity: total - SENSORY_HEADER_BYTES,
        })
    }

    #[must_use]
    pub fn is_killed(&self) -> bool {
        self.arena
            .atomic_u32(SENS_OFF_KILL_SWITCH)
            .map(|a| a.load(Ordering::Acquire) != 0)
            .unwrap_or(true)
    }

    /// Engage hardware/CLI kill-switch: atomically wipe all bytes to `0` and lock ingestion.
    pub fn engage_kill_switch(&self) {
        self.arena.zeroize_atomic();
        let _ = self.arena.write_bytes_atomic(0, &SHARED_SENSORY_RING_MAGIC);
        if let Ok(v) = self.arena.atomic_u32(SENS_OFF_VERSION) {
            v.store(1, Ordering::Release);
        }
        if let Ok(k) = self.arena.atomic_u32(SENS_OFF_KILL_SWITCH) {
            k.store(1, Ordering::Release);
        }
    }

    /// Publish one volatile RGB24 frame into shared RAM (refuses when kill-switch is engaged).
    pub fn publish_rgb_frame(&self, image: &RgbImage) -> Result<u64, String> {
        if self.is_killed() {
            return Err("sensory ring kill-switch is engaged; ingestion blocked".to_owned());
        }
        if image.data.len() > self.payload_capacity {
            return Err(format!(
                "sensory frame {} B exceeds ring capacity {} B",
                image.data.len(),
                self.payload_capacity
            ));
        }
        self.arena
            .write_bytes_atomic(SENS_OFF_PAYLOAD, &image.data)
            .map_err(|e| e.to_string())?;
        let csum = crc32c(&image.data);
        self.arena
            .atomic_u32(SENS_OFF_WIDTH)
            .map_err(|e| e.to_string())?
            .store(image.width as u32, Ordering::Release);
        self.arena
            .atomic_u32(SENS_OFF_HEIGHT)
            .map_err(|e| e.to_string())?
            .store(image.height as u32, Ordering::Release);
        self.arena
            .atomic_u32(SENS_OFF_BYTE_LEN)
            .map_err(|e| e.to_string())?
            .store(image.data.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(SENS_OFF_CRC32C)
            .map_err(|e| e.to_string())?
            .store(csum, Ordering::Release);
        let seq_atom = self
            .arena
            .atomic_u64(SENS_OFF_FRAME_SEQ)
            .map_err(|e| e.to_string())?;
        let new_seq = seq_atom.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        Ok(new_seq)
    }

    /// Read the latest CRC32C-verified RGB24 frame if `frame_seq > last_seen_seq` and kill-switch is off.
    /// Uses bounded atomic sequence re-check retries to tolerate concurrent writer updates without tearing.
    pub fn read_latest_frame(&self, last_seen_seq: u64) -> Result<Option<(u64, RgbImage)>, String> {
        const MAX_READ_ATTEMPTS: usize = 4;
        for attempt in 0..MAX_READ_ATTEMPTS {
            if self.is_killed() {
                return Ok(None);
            }
            let seq_atom = self
                .arena
                .atomic_u64(SENS_OFF_FRAME_SEQ)
                .map_err(|e| e.to_string())?;
            let seq_before = seq_atom.load(Ordering::Acquire);
            if seq_before == 0 || seq_before <= last_seen_seq {
                return Ok(None);
            }
            let w = self
                .arena
                .atomic_u32(SENS_OFF_WIDTH)
                .map_err(|e| e.to_string())?
                .load(Ordering::Acquire) as usize;
            let h = self
                .arena
                .atomic_u32(SENS_OFF_HEIGHT)
                .map_err(|e| e.to_string())?
                .load(Ordering::Acquire) as usize;
            let len = (self
                .arena
                .atomic_u32(SENS_OFF_BYTE_LEN)
                .map_err(|e| e.to_string())?
                .load(Ordering::Acquire) as usize)
                .min(self.payload_capacity);
            let expected_crc = self
                .arena
                .atomic_u32(SENS_OFF_CRC32C)
                .map_err(|e| e.to_string())?
                .load(Ordering::Acquire);
            let mut buf = vec![0u8; len];
            self.arena
                .read_bytes_atomic(SENS_OFF_PAYLOAD, &mut buf)
                .map_err(|e| e.to_string())?;
            let seq_after = seq_atom.load(Ordering::Acquire);
            if seq_before == seq_after && crc32c(&buf) == expected_crc {
                if let Ok(img) = RgbImage::from_raw_rgb24(w, h, buf) {
                    return Ok(Some((seq_before, img)));
                }
            }
            if attempt + 1 < MAX_READ_ATTEMPTS {
                std::hint::spin_loop();
            }
        }
        Err("volatile sensory frame CRC32C mismatch or concurrent torn write".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l3_ternary_sentinel_static_suppression_vs_surprise_wakeup() {
        let mut sentinel = SensorySentinel::new(16 * 1024 * 1024);
        assert!(sentinel.budget().sentinel_1_58b_bytes <= 5_872_025);
        assert!((sentinel.weight_bytes() as u64) <= sentinel.budget().sentinel_1_58b_bytes);

        let lookahead = AdaptiveLookaheadPolicy::default();
        let static_frame = vec![42u8; 32 * 32 * 3];

        // Baseline + 5 identical static frames MUST emit 0 tokens!
        for _ in 0..6 {
            let dec = sentinel.evaluate_frame(&static_frame, 32, 32, 0.25, None, &lookahead, 40);
            assert!(matches!(
                dec,
                SentinelDecision::SuppressStatic {
                    tokens_emitted: 0,
                    ..
                }
            ));
        }
        assert_eq!(sentinel.surprise_wakeup_frames(), 0);
        assert_eq!(sentinel.static_suppressed_frames(), 6);

        // Salient sudden change -> WakeSurprise with lookahead prefetch even at max Lyapunov tau_ret=0.85!
        let surprise_frame = RgbImage::deterministic_test_pattern(32, 32, 99);
        let dec2 = sentinel.evaluate_frame(
            &surprise_frame.data,
            32,
            32,
            0.85,
            Some(FovealRoi {
                x: 4,
                y: 4,
                width: 16,
                height: 16,
            }),
            &lookahead,
            40,
        );
        match dec2 {
            SentinelDecision::WakeSurprise {
                delta,
                prefetch_layers,
                ..
            } => {
                assert!(delta > 0.85);
                assert!(!prefetch_layers.is_empty());
            }
            other => panic!("expected WakeSurprise, got {other:?}"),
        }
        assert_eq!(sentinel.surprise_wakeup_frames(), 1);

        // Kill switch blocks all future ingestion
        sentinel.engage_kill_switch();
        assert_eq!(
            sentinel.evaluate_frame(&surprise_frame.data, 32, 32, 0.01, None, &lookahead, 40),
            SentinelDecision::BlockedKillSwitch
        );
    }
}
