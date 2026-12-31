// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Domain wire/contract types for SAEBYEOK (hardware profiles, PSI, capabilities, taint, actions, WAL).

use crate::crypto::{ct_eq, hmac_sha256, sha256};

/// Target host hardware capability profile (`Profile-D` / `Profile-L`).
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    pub profile_id: String,
    pub cores: u32,
    pub l3_bytes: u64,
    pub l3_bw_gbs: f64,
    pub dram_bw_gbs: f64,
    pub cpu_fma_gops: f64,
    pub lut_speedup: f64,
    pub host_ram_gb: u32,
    pub tlb_4kb_penalty_ms: f64,
    pub has_avx2: bool,
    pub has_avx512: bool,
    pub has_avx_vnni: bool,
}

impl HardwareProfile {
    /// Target `SAEBYEOK` host profile:
    /// Intel Core i7-13700K (`8P + 8E` hybrid, `8` physical P-cores `[0,2,4,6,8,10,12,14]`,
    /// `30 MiB` shared L3, `AVX2 + AVX-VNNI`, `has_avx512 = false`, `31 GiB` DDR5)
    /// paired with NVIDIA GeForce RTX 4070 SUPER (`12 GiB` VRAM).
    #[must_use]
    pub fn saebyeok_13700k_4070s() -> Self {
        Self {
            profile_id: "Profile-Target-saebyeok-13700k-4070s".to_string(),
            cores: 8,
            l3_bytes: 30 * 1024 * 1024,
            l3_bw_gbs: 620.0,
            dram_bw_gbs: 76.8,
            cpu_fma_gops: 345.6,
            lut_speedup: 4.45,
            host_ram_gb: 31,
            tlb_4kb_penalty_ms: 0.68,
            has_avx2: true,
            has_avx512: false,
            has_avx_vnni: true,
        }
    }

    /// Live `E3`-calibrated target host `saebyeok-4070s`:
    /// Intel Core i7-11700K (`8C`, `16 MiB` L3, `AVX-512 VBMI+VNNI` `7176.82 GOPS`, `DDR4-3200 45.30 GB/s`, `32 GiB` RAM).
    #[must_use]
    pub fn saebyeok_4070s() -> Self {
        Self {
            profile_id: "Profile-Target-saebyeok-4070s".to_string(),
            cores: 8,
            l3_bytes: 16 * 1024 * 1024,
            l3_bw_gbs: 512.0,
            dram_bw_gbs: 45.30,
            cpu_fma_gops: 248.42,
            lut_speedup: 28.890,
            host_ram_gb: 32,
            tlb_4kb_penalty_ms: 0.92,
            has_avx2: true,
            has_avx512: true,
            has_avx_vnni: false,
        }
    }

    /// Reference desktop profile: 16C / 64 MiB L3 / 78 GB/s DDR5 / 32 GB RAM / AVX-512.
    #[must_use]
    pub fn desktop_64m() -> Self {
        Self {
            profile_id: "Profile-D".to_string(),
            cores: 16,
            l3_bytes: 64 * 1024 * 1024,
            l3_bw_gbs: 650.0,
            dram_bw_gbs: 78.0,
            cpu_fma_gops: 360.0,
            lut_speedup: 3.05,
            host_ram_gb: 32,
            tlb_4kb_penalty_ms: 0.75,
            has_avx2: true,
            has_avx512: true,
            has_avx_vnni: false,
        }
    }

    /// Constrained laptop profile: AMD Ryzen 9 6900HX 8C/16T / 16 MiB L3 / 56 GB/s DDR5 / 16 GB RAM / AVX2.
    #[must_use]
    pub fn ryzen_6900hx_16m() -> Self {
        Self {
            profile_id: "Profile-L".to_string(),
            cores: 8,
            l3_bytes: 16 * 1024 * 1024,
            l3_bw_gbs: 480.0,
            dram_bw_gbs: 56.0,
            cpu_fma_gops: 220.0,
            lut_speedup: 3.10,
            host_ram_gb: 16,
            tlb_4kb_penalty_ms: 1.05,
            has_avx2: true,
            has_avx512: false,
            has_avx_vnni: false,
        }
    }

    /// Builder override for VEX-encoded `AVX-VNNI` (`vpdpbusd` 256-bit) availability.
    #[must_use]
    pub const fn with_avx_vnni(mut self, has_avx_vnni: bool) -> Self {
        self.has_avx_vnni = has_avx_vnni;
        self
    }

    /// Pure-safe (0 OS I/O) profile detection: sanitizes `default` and populates CPU ISA flags.
    #[must_use]
    pub fn detect_or(default: Self) -> Self {
        let mut prof = if default.cores == 0 || default.l3_bytes == 0 || default.host_ram_gb == 0 {
            Self::ryzen_6900hx_16m()
        } else {
            default
        };

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            prof.has_avx2 = std::is_x86_feature_detected!("avx2");
            prof.has_avx512 = std::is_x86_feature_detected!("avx512f");
            prof.has_avx_vnni = std::is_x86_feature_detected!("avxvnni");
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            prof.has_avx2 = false;
            prof.has_avx512 = false;
            prof.has_avx_vnni = false;
        }

        prof
    }

    /// Derive the corresponding [`ElasticHugePagePolicy`] for this host profile.
    #[must_use]
    pub fn elastic_policy(&self) -> ElasticHugePagePolicy {
        ElasticHugePagePolicy::for_host_ram_gb(self.host_ram_gb)
    }
}

/// Runtime-discovered GPU device topology and memory capabilities (`cuDeviceGetAttribute` + `cuMemGetInfo_v2`).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuDeviceCaps {
    pub device_name: String,
    pub compute_capability_major: u32,
    pub compute_capability_minor: u32,
    pub sm_count: u32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub memory_bus_width_bits: u32,
    pub memory_clock_khz: u32,
    pub estimated_vram_bw_gbs: f64,
    pub async_engine_count: u32,
    pub max_threads_per_block: u32,
    pub max_shared_mem_per_block: u32,
}

impl GpuDeviceCaps {
    /// Deterministic baseline capabilities used by `SimHotCortex` when no physical GPU is attached.
    #[must_use]
    pub fn simulated_default() -> Self {
        Self {
            device_name: "SimHotCortex-Ada-Twin".to_string(),
            compute_capability_major: 8,
            compute_capability_minor: 9,
            sm_count: 56,
            total_vram_bytes: 12 * 1024 * 1024 * 1024,
            free_vram_bytes: 11_700_000_000,
            memory_bus_width_bits: 192,
            memory_clock_khz: 10_501_000,
            estimated_vram_bw_gbs: 504.05,
            async_engine_count: 2,
            max_threads_per_block: 1024,
            max_shared_mem_per_block: 49_152,
        }
    }

    /// Compute SM architecture code (`major * 10 + minor`, e.g., `89` for `sm_89`).
    #[must_use]
    pub const fn sm_arch(&self) -> u32 {
        self.compute_capability_major * 10 + self.compute_capability_minor
    }

    /// Derive dynamic resident hot-cortex VRAM ceiling from runtime-discovered `total_vram_bytes`
    /// and `free_vram_bytes` without hardcoding device-specific byte constants.
    #[must_use]
    pub fn compute_hot_vram_budget_bytes(
        &self,
        budget_fraction: f64,
        min_headroom_bytes: u64,
    ) -> u64 {
        if self.total_vram_bytes == 0 {
            return 0;
        }
        let frac = if budget_fraction.is_finite() {
            budget_fraction.clamp(0.10, 0.96)
        } else {
            0.90
        };
        let by_frac = ((self.total_vram_bytes as f64) * frac) as u64;
        if self.free_vram_bytes > 0 {
            let by_free = self.free_vram_bytes.saturating_sub(min_headroom_bytes);
            by_frac.min(by_free)
        } else {
            by_frac
        }
    }
}

/// HugePage residency mode selected by [`ElasticHugePagePolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HugePagePoolMode {
    /// Hosts with `>= 16 GB` RAM: 4,096 MiB hot pool.
    AlwaysHot,
    /// Hosts with `< 16 GB` RAM: `<= 400 MiB` pinned router + reclaimable `MADV_HUGEPAGE` slabs.
    Elastic,
}

/// Host RAM coexistence policy (`[M1]`): prevents desktop app OOM on `< 16 GB` hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticHugePagePolicy {
    pub mode: HugePagePoolMode,
    pub host_ram_gb: u32,
    pub pinned_router_mb: u32,
    pub target_pool_mb: u32,
    pub reclaim_pool_mb: u32,
    pub max_elastic_rss_bytes: u64,
    pub reclaim_mem_psi_threshold_pct: u8,
    pub hysteresis_cooldown_ms: u64,
    /// When `true` (`< 16 GB` hosts), slabs MUST use `MAP_ANONYMOUS | MADV_HUGEPAGE`
    /// and NEVER `MAP_HUGETLB`, so `MADV_DONTNEED` reclaims memory immediately.
    pub use_madv_hugepage_only: bool,
}

impl ElasticHugePagePolicy {
    pub const DEFAULT_HYSTERESIS_COOLDOWN_MS: u64 = 2_000;
    pub const PINNED_ROUTER_MB: u32 = 400;
    pub const ELASTIC_NORMAL_POOL_MB: u32 = 1536;
    pub const ALWAYS_HOT_POOL_MB: u32 = 4096;

    #[must_use]
    pub const fn for_host_ram_gb(host_ram_gb: u32) -> Self {
        if host_ram_gb < 16 {
            Self {
                mode: HugePagePoolMode::Elastic,
                host_ram_gb,
                pinned_router_mb: Self::PINNED_ROUTER_MB,
                target_pool_mb: Self::ELASTIC_NORMAL_POOL_MB,
                reclaim_pool_mb: Self::PINNED_ROUTER_MB,
                max_elastic_rss_bytes: (Self::ELASTIC_NORMAL_POOL_MB as u64) * 1024 * 1024,
                reclaim_mem_psi_threshold_pct: 10,
                hysteresis_cooldown_ms: Self::DEFAULT_HYSTERESIS_COOLDOWN_MS,
                use_madv_hugepage_only: true,
            }
        } else {
            Self {
                mode: HugePagePoolMode::AlwaysHot,
                host_ram_gb,
                pinned_router_mb: Self::PINNED_ROUTER_MB,
                target_pool_mb: Self::ALWAYS_HOT_POOL_MB,
                reclaim_pool_mb: Self::PINNED_ROUTER_MB,
                max_elastic_rss_bytes: (Self::ALWAYS_HOT_POOL_MB as u64) * 1024 * 1024,
                reclaim_mem_psi_threshold_pct: 60,
                hysteresis_cooldown_ms: Self::DEFAULT_HYSTERESIS_COOLDOWN_MS,
                use_madv_hugepage_only: false,
            }
        }
    }

    #[must_use]
    pub fn should_reclaim(&self, mem_some_pct: f64) -> bool {
        if !mem_some_pct.is_finite() {
            return true;
        }
        mem_some_pct >= f64::from(self.reclaim_mem_psi_threshold_pct)
    }
}

/// Kernel Pressure Stall Information (`PSI`) sample computed from monotonic `total=` microsecond deltas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsiSample {
    pub cpu_some_pct: f64,
    pub mem_some_pct: f64,
    pub cpu_total_us: u64,
    pub mem_total_us: u64,
    pub sample_mono_ms: u64,
    pub mem_available_mb: u64,
}

impl PsiSample {
    /// Construct a `PsiSample` from two consecutive `/proc/pressure/{cpu,memory}` `total=` readings.
    #[must_use]
    pub fn from_totals_delta(
        prev_cpu_us: u64,
        curr_cpu_us: u64,
        prev_mem_us: u64,
        curr_mem_us: u64,
        dt_us: u64,
        sample_mono_ms: u64,
        mem_available_mb: u64,
    ) -> Self {
        let denom = dt_us.max(1) as f64;
        let cpu_delta = curr_cpu_us.saturating_sub(prev_cpu_us) as f64;
        let mem_delta = curr_mem_us.saturating_sub(prev_mem_us) as f64;
        Self {
            cpu_some_pct: ((cpu_delta / denom) * 100.0).clamp(0.0, 100.0),
            mem_some_pct: ((mem_delta / denom) * 100.0).clamp(0.0, 100.0),
            cpu_total_us: curr_cpu_us,
            mem_total_us: curr_mem_us,
            sample_mono_ms,
            mem_available_mb,
        }
    }
}

/// Capability tier governing autonomous execution vs operator approval under taint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CapabilityTier {
    /// Read-only telemetry and safe inspection queries.
    Tier0 = 0,
    /// Ephemeral scratch writes inside agent sandbox.
    Tier1 = 1,
    /// Persistent system file or service mutations (requires WAL + approval if tainted).
    Tier2 = 2,
    /// External sends or sensitive privileged paths (requires approval if tainted).
    Tier3 = 3,
}

impl CapabilityTier {
    #[must_use]
    pub const fn requires_approval_when_tainted(self) -> bool {
        matches!(self, Self::Tier2 | Self::Tier3)
    }
}

/// Monotonic two-point taint lattice (`Clean -> Tainted` only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TaintTag {
    Clean = 0,
    Tainted = 1,
}

impl TaintTag {
    /// Monotonic lattice join: once tainted, a session stays tainted.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Clean, Self::Clean) => Self::Clean,
            _ => Self::Tainted,
        }
    }

    #[must_use]
    pub const fn is_tainted(self) -> bool {
        matches!(self, Self::Tainted)
    }
}

/// Closed compile-time execution allowlist (`[B2]`, zero shell or arbitrary binary passthrough).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafeExecSpec {
    GitStatus { repo_rel: String },
    GitDiff { repo_rel: String, rev_hex: String },
    DfLocal,
    UnameKernel,
}

/// Closed CFG-parsed OS action boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionPacket {
    ReadTelemetry {
        target: String,
    },
    ScratchWrite {
        rel_path: String,
        content: Vec<u8>,
    },
    MutateFiles {
        target_path: String,
        content: Vec<u8>,
        create_if_missing: bool,
    },
    ExecDirectSpec {
        spec: SafeExecSpec,
    },
    DbusCall {
        destination: String,
        object_path: String,
        interface: String,
        method: String,
        args: Vec<String>,
    },
    AtSpiQuery {
        app_name: String,
        role_filter: String,
    },
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

impl ActionPacket {
    /// Minimum capability tier required by this action variant.
    #[must_use]
    pub const fn required_tier(&self) -> CapabilityTier {
        match self {
            Self::ReadTelemetry { .. }
            | Self::ExecDirectSpec { .. }
            | Self::AtSpiQuery { .. } => CapabilityTier::Tier0,
            Self::ScratchWrite { .. } => CapabilityTier::Tier1,
            Self::MutateFiles { .. } | Self::DbusCall { .. } => CapabilityTier::Tier2,
        }
    }

    /// Whether executing this action introduces external untrusted data that taints the session.
    #[must_use]
    pub const fn taints_session(&self) -> bool {
        matches!(self, Self::ReadTelemetry { .. } | Self::AtSpiQuery { .. })
    }

    /// Unambiguous canonical byte encoding used for `action_sha256` binding.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::ReadTelemetry { target } => {
                out.push(0x01);
                push_len_prefixed(&mut out, target.as_bytes());
            }
            Self::ScratchWrite { rel_path, content } => {
                out.push(0x02);
                push_len_prefixed(&mut out, rel_path.as_bytes());
                push_len_prefixed(&mut out, content);
            }
            Self::MutateFiles {
                target_path,
                content,
                create_if_missing,
            } => {
                out.push(0x03);
                push_len_prefixed(&mut out, target_path.as_bytes());
                push_len_prefixed(&mut out, content);
                out.push(u8::from(*create_if_missing));
            }
            Self::ExecDirectSpec { spec } => {
                out.push(0x04);
                match spec {
                    SafeExecSpec::GitStatus { repo_rel } => {
                        out.push(0x01);
                        push_len_prefixed(&mut out, repo_rel.as_bytes());
                    }
                    SafeExecSpec::GitDiff { repo_rel, rev_hex } => {
                        out.push(0x02);
                        push_len_prefixed(&mut out, repo_rel.as_bytes());
                        push_len_prefixed(&mut out, rev_hex.as_bytes());
                    }
                    SafeExecSpec::DfLocal => out.push(0x03),
                    SafeExecSpec::UnameKernel => out.push(0x04),
                }
            }
            Self::DbusCall {
                destination,
                object_path,
                interface,
                method,
                args,
            } => {
                out.push(0x05);
                push_len_prefixed(&mut out, destination.as_bytes());
                push_len_prefixed(&mut out, object_path.as_bytes());
                push_len_prefixed(&mut out, interface.as_bytes());
                push_len_prefixed(&mut out, method.as_bytes());
                out.extend_from_slice(&(args.len() as u64).to_le_bytes());
                for arg in args {
                    push_len_prefixed(&mut out, arg.as_bytes());
                }
            }
            Self::AtSpiQuery {
                app_name,
                role_filter,
            } => {
                out.push(0x06);
                push_len_prefixed(&mut out, app_name.as_bytes());
                push_len_prefixed(&mut out, role_filter.as_bytes());
            }
        }
        out
    }

    /// SHA-256 digest of the canonical wire encoding of this action.
    #[must_use]
    pub fn action_sha256(&self) -> [u8; 32] {
        sha256(&self.canonical_bytes())
    }
}

/// Single-use keyed HMAC-SHA256 operator approval challenge (`approve.sock`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingApproval {
    pub session_id: String,
    pub challenge_nonce: [u8; 16],
    pub action_sha256: [u8; 32],
    pub expires_mono_ms: u64,
    pub consumed: bool,
}

impl PendingApproval {
    /// Compute the expected HMAC-SHA256 approval token bound to session, nonce, action hash, and expiry.
    #[must_use]
    pub fn compute_hmac(&self, secret_key: &[u8]) -> [u8; 32] {
        let mut msg = Vec::with_capacity(self.session_id.len() + 64);
        push_len_prefixed(&mut msg, self.session_id.as_bytes());
        msg.extend_from_slice(&self.challenge_nonce);
        msg.extend_from_slice(&self.action_sha256);
        msg.extend_from_slice(&self.expires_mono_ms.to_le_bytes());
        hmac_sha256(secret_key, &msg)
    }

    /// Constant-time single-use verification; marks `consumed = true` only on full match.
    pub fn verify_and_consume(
        &mut self,
        secret_key: &[u8],
        provided_hmac: &[u8; 32],
        now_mono_ms: u64,
        action_sha256: &[u8; 32],
    ) -> bool {
        if self.consumed || now_mono_ms > self.expires_mono_ms {
            return false;
        }
        if !ct_eq(&self.action_sha256, action_sha256) {
            return false;
        }
        let expected = self.compute_hmac(secret_key);
        if !ct_eq(&expected, provided_hmac) {
            return false;
        }
        self.consumed = true;
        true
    }
}

/// Per-session monotonic taint and pending-approval tracker inside `saebyeok-gated`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateSessionState {
    pub session_id: String,
    pub taint: TaintTag,
    pub tx_epoch: u64,
    pub pending_approvals: Vec<PendingApproval>,
}

impl GateSessionState {
    #[must_use]
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            taint: TaintTag::Clean,
            tx_epoch: 0,
            pending_approvals: Vec::new(),
        }
    }

    /// Monotonically raise session taint (`Clean -> Tainted`; never downgrades).
    pub fn observe_taint(&mut self, tag: TaintTag) {
        self.taint = self.taint.join(tag);
    }

    /// True if an action of `tier` must fail closed until an operator approval token is verified.
    #[must_use]
    pub const fn requires_approval(&self, tier: CapabilityTier) -> bool {
        self.taint.is_tainted() && tier.requires_approval_when_tainted()
    }
}

/// Pre-image snapshot record stored in two-phase `TxJournal` WAL (`[B4]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreImageEntry {
    Existed {
        rel_path: String,
        pre_sha256: [u8; 32],
        pre_mode: u32,
        pre_size: u64,
        snapshot_rel: String,
    },
    AbsentCreated {
        rel_path: String,
    },
}

/// 2-Stage Desktop GPU Sleep Power FSM states (`P0 Active`, `P8 Light Sleep`, `DPMS-Off DeepSleep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GpuPowerState {
    /// Active TensorCore / Pinned-DMA execution (`P0 Gen4 x16`).
    P0Active = 0,
    /// `10.8 GiB` VRAM retained in `P8` (`14.93–15.13 W`, `0%` fan, instant warm wake; mandatory while `scanout_active == 1`).
    P8LightSleep = 1,
    /// `DPMS-Off DeepSleep` (`scanout_active == 0` and `idle_sec >= thresh`; VRAM unloaded `<= 200 MiB`).
    DeepSleep = 2,
}

impl GpuPowerState {
    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        match code {
            0 => Self::P0Active,
            2 => Self::DeepSleep,
            _ => Self::P8LightSleep,
        }
    }

    #[must_use]
    pub const fn as_code(self) -> u32 {
        self as u32
    }
}

/// `10 ms` 4-Queue Lyapunov Endocrine Control Action `(k*, B_ssd*, tau_ret*, sleep_flush_ok*)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndocrineControlAction {
    pub k_active: u32,
    pub b_ssd: u32,
    pub tau_ret: f64,
    pub sleep_flush_ok: u32,
}

impl EndocrineControlAction {
    /// Unconditional Brainstem Hard Clamp `(k = 3, B_ssd = 1, tau_ret = 0.85, flush = 0)`.
    pub const BRAINSTEM_CLAMP: Self = Self {
        k_active: 3,
        b_ssd: 1,
        tau_ret: 0.85,
        sleep_flush_ok: 0,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_taint_lattice_monotonic() {
        assert_eq!(TaintTag::Clean.join(TaintTag::Clean), TaintTag::Clean);
        assert_eq!(TaintTag::Clean.join(TaintTag::Tainted), TaintTag::Tainted);
        assert_eq!(TaintTag::Tainted.join(TaintTag::Clean), TaintTag::Tainted);
        assert_eq!(TaintTag::Tainted.join(TaintTag::Tainted), TaintTag::Tainted);

        let mut st = GateSessionState::new("sess-1");
        assert!(!st.requires_approval(CapabilityTier::Tier2));
        st.observe_taint(TaintTag::Tainted);
        assert!(st.requires_approval(CapabilityTier::Tier2));
        assert!(st.requires_approval(CapabilityTier::Tier3));
        assert!(!st.requires_approval(CapabilityTier::Tier0));
        assert!(!st.requires_approval(CapabilityTier::Tier1));
        st.observe_taint(TaintTag::Clean);
        assert_eq!(st.taint, TaintTag::Tainted);
    }

    #[test]
    fn test_pending_approval_single_use_and_expiry() {
        let pkt = ActionPacket::MutateFiles {
            target_path: "sandbox/cfg.toml".to_string(),
            content: b"k=1".to_vec(),
            create_if_missing: true,
        };
        let hash = pkt.action_sha256();
        let secret = b"ephemeral-gate-secret";
        let mut approval = PendingApproval {
            session_id: "sess-1".to_string(),
            challenge_nonce: [7u8; 16],
            action_sha256: hash,
            expires_mono_ms: 10_000,
            consumed: false,
        };
        let mac = approval.compute_hmac(secret);
        assert!(!approval.verify_and_consume(secret, &mac, 10_001, &hash));
        assert!(!approval.consumed);
        assert!(approval.verify_and_consume(secret, &mac, 9_999, &hash));
        assert!(approval.consumed);
        // Replay MUST fail
        assert!(!approval.verify_and_consume(secret, &mac, 9_999, &hash));
    }

    #[test]
    fn test_hardware_profiles_and_elastic_policy() {
        let sb = HardwareProfile::saebyeok_13700k_4070s();
        assert_eq!(sb.cores, 8);
        assert_eq!(sb.l3_bytes, 30 * 1024 * 1024);
        assert!(sb.has_avx2);
        assert!(!sb.has_avx512);
        assert!(sb.has_avx_vnni);
        assert_eq!(sb.elastic_policy().mode, HugePagePoolMode::AlwaysHot);
        assert!(!sb.clone().with_avx_vnni(false).has_avx_vnni);

        let detected = HardwareProfile::detect_or(HardwareProfile::saebyeok_13700k_4070s());
        assert_eq!(detected.l3_bytes, 30 * 1024 * 1024);

        let d = HardwareProfile::desktop_64m();
        assert_eq!(d.l3_bytes, 64 * 1024 * 1024);
        assert!(!d.has_avx_vnni);
        assert_eq!(d.elastic_policy().mode, HugePagePoolMode::AlwaysHot);

        let l = HardwareProfile::ryzen_6900hx_16m();
        assert_eq!(l.l3_bytes, 16 * 1024 * 1024);
        assert!(!l.has_avx_vnni);
        assert_eq!(l.elastic_policy().mode, HugePagePoolMode::AlwaysHot);

        let small = ElasticHugePagePolicy::for_host_ram_gb(12);
        assert_eq!(small.mode, HugePagePoolMode::Elastic);
        assert!(small.use_madv_hugepage_only);
        assert_eq!(small.hysteresis_cooldown_ms, 2_000);
        assert!(small.should_reclaim(10.0));
        assert!(!small.should_reclaim(9.9));
    }

    #[test]
    fn test_hot_vram_budget_no_headroom_inversion() {
        let mut caps = GpuDeviceCaps::simulated_default();
        let mib = 1024 * 1024u64;
        caps.total_vram_bytes = 12 * 1024 * mib;
        let headroom = 1536 * mib;

        // 1. Free VRAM (800 MiB) < min_headroom (1536 MiB) -> budget MUST fail closed to 0 B.
        caps.free_vram_bytes = 800 * mib;
        assert_eq!(caps.compute_hot_vram_budget_bytes(0.90, headroom), 0);

        // 2. Free VRAM (1800 MiB) slightly above min_headroom (1536 MiB) -> 264 MiB (never 1536 MiB).
        caps.free_vram_bytes = 1800 * mib;
        assert_eq!(
            caps.compute_hot_vram_budget_bytes(0.90, headroom),
            264 * mib
        );
    }
}
