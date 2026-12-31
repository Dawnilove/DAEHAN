// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-I/O Linux/NVIDIA `HostProfile`, `GpuVendorKind`, `GpuDeviceSummary`, `CpuIsaTier`
//! (including `Avx2Vnni`), `DisplayServerKind`, `MonitorRect`, and fail-closed `HippocampusTier`
//! contracts with deterministic zero-dependency JSON serialization (`#![forbid(unsafe_code)]`).

use core::fmt;
use std::collections::BTreeMap;

use crate::types::HardwareProfile;

/// Current canonical schema version for `host_profile.json`.
pub const HOST_PROFILE_SCHEMA_VERSION: u32 = 1;
/// Maximum number of physical display monitors tracked inside [`HostProfile::monitors`].
pub const MAX_MONITORS: usize = 16;
/// Mandatory `2 MiB` extent alignment for raw NVMe partitions and `FS_NOCOW_FL` arenas.
pub const HIPPOCAMPUS_ARENA_ALIGN_BYTES: u64 = 2_097_152;
/// Linux `statfs` superblock magic for Btrfs (`0x9123683E`).
pub const LINUX_BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
/// Linux `FS_IOC_GETFLAGS` / `FS_IOC_SETFLAGS` `FS_NOCOW_FL` bit (`0x00800000`).
pub const LINUX_FS_NOCOW_FL: u32 = 0x0080_0000;

/// Physical scanout geometry of a single display output in virtual desktop coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorRect {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

impl MonitorRect {
    /// Canonical reference asymmetric L-shaped dual-monitor topology:
    /// - `DP-4` (left, portrait): `1080x1920+0+0` (`is_primary = false`)
    /// - `HDMI-0` (right, primary landscape): `1920x1080+1080+0` (`is_primary = true`)
    #[must_use]
    pub fn reference_dual() -> [Self; 2] {
        [
            Self {
                name: "DP-4".to_owned(),
                x: 0,
                y: 0,
                width: 1080,
                height: 1920,
                is_primary: false,
            },
            Self {
                name: "HDMI-0".to_owned(),
                x: 1080,
                y: 0,
                width: 1920,
                height: 1080,
                is_primary: true,
            },
        ]
    }

    /// Alias preserving backward compatibility with `desktop-motor` Solace topology helpers.
    #[must_use]
    pub fn saebyeok_4070s_dual() -> [Self; 2] {
        Self::reference_dual()
    }

    /// True iff `(px, py)` lies strictly inside this monitor's `[x, x+width) x [y, y+height)` scanout.
    #[must_use]
    pub const fn contains_px(&self, px: i32, py: i32) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let x0 = self.x as i64;
        let y0 = self.y as i64;
        let x1 = x0 + (self.width as i64);
        let y1 = y0 + (self.height as i64);
        let pxi = px as i64;
        let pyi = py as i64;
        pxi >= x0 && pxi < x1 && pyi >= y0 && pyi < y1
    }

    /// Project `(px, py)` onto the closed interior `[x, x+width-1] x [y, y+height-1]` of this monitor.
    #[must_use]
    pub fn clamp_px(&self, px: i32, py: i32) -> (i32, i32) {
        if self.width == 0 || self.height == 0 {
            return (self.x, self.y);
        }
        let x0 = self.x as i64;
        let y0 = self.y as i64;
        let x_max = (x0 + (self.width as i64) - 1)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let y_max = (y0 + (self.height as i64) - 1)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        (px.clamp(self.x, x_max), py.clamp(self.y, y_max))
    }
}

/// Discovered Linux GPU compute runtime family (focused on NVIDIA CUDA + generic PCI fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuVendorKind {
    NvidiaCuda {
        cc_major: u8,
        cc_minor: u8,
        driver_cuda_version: u32,
    },
    OtherPci {
        vendor_id: u16,
        device_id: u16,
    },
    None,
}

impl GpuVendorKind {
    /// Compute NVIDIA SM architecture code (`major * 10 + minor`, e.g. `89` for Ada `sm_89`).
    #[must_use]
    pub const fn nvidia_sm_arch(&self) -> Option<u32> {
        match self {
            Self::NvidiaCuda {
                cc_major, cc_minor, ..
            } => Some((*cc_major as u32) * 10 + (*cc_minor as u32)),
            _ => None,
        }
    }

    /// True if this vendor represents an NVIDIA CUDA-capable GPU with `cc_major >= 7` (Volta+).
    #[must_use]
    pub const fn supports_native_ptx70(&self) -> bool {
        matches!(self, Self::NvidiaCuda { cc_major, .. } if *cc_major >= 7)
    }

    /// True if this device is a non-NVIDIA discrete PCI device (`OtherPci`).
    #[must_use]
    pub const fn is_non_nvidia_accelerator(&self) -> bool {
        matches!(self, Self::OtherPci { .. })
    }
}

/// Per-GPU inventory summary recorded inside [`HostProfile::gpus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDeviceSummary {
    pub device_index: u32,
    pub name: String,
    pub vendor: GpuVendorKind,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub sm_or_cu_count: u32,
    pub is_integrated: bool,
}

/// Host CPU SIMD instruction-set tier (`AVX-512 VBMI+VNNI` -> `AVX-512F` -> `AVX2+VNNI` -> `AVX2+FMA` -> `NEON` -> `Scalar`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuIsaTier {
    Avx512VbmiVnni,
    Avx512F,
    Avx2Vnni,
    Avx2Fma,
    ArmNeon,
    Scalar,
}

impl CpuIsaTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512VbmiVnni => "Avx512VbmiVnni",
            Self::Avx512F => "Avx512F",
            Self::Avx2Vnni => "Avx2Vnni",
            Self::Avx2Fma => "Avx2Fma",
            Self::ArmNeon => "ArmNeon",
            Self::Scalar => "Scalar",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "Avx512VbmiVnni" | "avx512_vbmi_vnni" => Some(Self::Avx512VbmiVnni),
            "Avx512F" | "avx512f" => Some(Self::Avx512F),
            "Avx2Vnni" | "avx2_vnni" | "avxvnni" => Some(Self::Avx2Vnni),
            "Avx2Fma" | "avx2_fma" | "avx2" => Some(Self::Avx2Fma),
            "ArmNeon" | "arm_neon" | "neon" => Some(Self::ArmNeon),
            "Scalar" | "scalar" => Some(Self::Scalar),
            _ => None,
        }
    }

    #[must_use]
    pub const fn has_avx2(self) -> bool {
        matches!(
            self,
            Self::Avx512VbmiVnni | Self::Avx512F | Self::Avx2Vnni | Self::Avx2Fma
        )
    }

    #[must_use]
    pub const fn has_avx512(self) -> bool {
        matches!(self, Self::Avx512VbmiVnni | Self::Avx512F)
    }

    #[must_use]
    pub const fn has_avx_vnni(self) -> bool {
        matches!(self, Self::Avx512VbmiVnni | Self::Avx2Vnni)
    }

    /// Pure zero-I/O CPU feature probe for the current target architecture.
    #[must_use]
    pub fn detect_pure() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vbmi")
                && std::is_x86_feature_detected!("avx512vnni")
            {
                return Self::Avx512VbmiVnni;
            }
            if std::is_x86_feature_detected!("avx512f") {
                return Self::Avx512F;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni") {
                return Self::Avx2Vnni;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return Self::Avx2Fma;
            }
            Self::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::ArmNeon
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Scalar
        }
    }
}

/// Active Linux display server topology (`Wayland` -> `X11` -> `Headless`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayServerKind {
    Wayland { compositor: String },
    X11 { display: String },
    Headless,
}

impl DisplayServerKind {
    #[must_use]
    pub const fn is_headless(&self) -> bool {
        matches!(self, Self::Headless)
    }
}

/// Three-tier fail-closed episodic hippocampus storage contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HippocampusTier {
    RawNvmePartition {
        partlabel: String,
        partuuid: String,
        dev_path: String,
        capacity_bytes: u64,
    },
    NocowFileArena {
        arena_path: String,
        fs_type: String,
        nocow_verified: bool,
        capacity_bytes: u64,
    },
    VolatileRamOnly,
}

impl HippocampusTier {
    /// Validate tier invariants fail-closed (`nocow_verified == true` and `2 MiB`-aligned non-zero capacity).
    pub fn validate(&self) -> Result<(), HostProfileError> {
        match self {
            Self::RawNvmePartition {
                dev_path,
                capacity_bytes,
                ..
            } => {
                if dev_path.trim().is_empty() {
                    return Err(HostProfileError::InvalidField(
                        "RawNvmePartition dev_path must be non-empty",
                    ));
                }
                if *capacity_bytes < HIPPOCAMPUS_ARENA_ALIGN_BYTES
                    || *capacity_bytes % HIPPOCAMPUS_ARENA_ALIGN_BYTES != 0
                {
                    return Err(HostProfileError::InvalidField(
                        "RawNvmePartition capacity_bytes must be >= 2 MiB and 2 MiB-aligned",
                    ));
                }
                Ok(())
            }
            Self::NocowFileArena {
                arena_path,
                nocow_verified,
                capacity_bytes,
                ..
            } => {
                if !*nocow_verified {
                    return Err(HostProfileError::UnverifiedNocowArena);
                }
                if arena_path.trim().is_empty() {
                    return Err(HostProfileError::InvalidField(
                        "NocowFileArena arena_path must be non-empty",
                    ));
                }
                if *capacity_bytes < HIPPOCAMPUS_ARENA_ALIGN_BYTES
                    || *capacity_bytes % HIPPOCAMPUS_ARENA_ALIGN_BYTES != 0
                {
                    return Err(HostProfileError::InvalidField(
                        "NocowFileArena capacity_bytes must be >= 2 MiB and 2 MiB-aligned",
                    ));
                }
                Ok(())
            }
            Self::VolatileRamOnly => Ok(()),
        }
    }

    /// Fail-closed tier resolution: downgrades any unverified or misaligned arena to [`Self::VolatileRamOnly`].
    #[must_use]
    pub fn enforce_fail_closed(&self) -> Self {
        if self.validate().is_ok() {
            self.clone()
        } else {
            Self::VolatileRamOnly
        }
    }

    #[must_use]
    pub const fn allows_persistent_disk_writes(&self) -> bool {
        match self {
            Self::RawNvmePartition { capacity_bytes, .. } => {
                *capacity_bytes >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
                    && (*capacity_bytes % HIPPOCAMPUS_ARENA_ALIGN_BYTES == 0)
            }
            Self::NocowFileArena {
                nocow_verified,
                capacity_bytes,
                ..
            } => {
                *nocow_verified
                    && *capacity_bytes >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
                    && (*capacity_bytes % HIPPOCAMPUS_ARENA_ALIGN_BYTES == 0)
            }
            Self::VolatileRamOnly => false,
        }
    }
}

/// Complete Linux host hardware, display, and hippocampus profile (`$XDG_CONFIG_HOME/saebyeok/host_profile.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostProfile {
    pub schema_version: u32,
    pub os_family: String,
    pub cpu_isa: CpuIsaTier,
    pub physical_cores: u32,
    pub logical_threads: u32,
    pub l3_cache_bytes: u64,
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub gpus: Vec<GpuDeviceSummary>,
    pub display_server: DisplayServerKind,
    pub monitors: Vec<MonitorRect>,
    pub hippocampus_tier: HippocampusTier,
}

/// Fail-closed validation and JSON deserialization error for [`HostProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostProfileError {
    UnsupportedSchemaVersion(u32),
    UnverifiedNocowArena,
    HeadlessMonitorsForbidden,
    InvalidField(&'static str),
    JsonParse { pos: usize, message: String },
}

impl fmt::Display for HostProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion(v) => {
                write!(
                    f,
                    "unsupported HostProfile schema_version {v} (expected {HOST_PROFILE_SCHEMA_VERSION})"
                )
            }
            Self::UnverifiedNocowArena => write!(
                f,
                "NocowFileArena requires nocow_verified == true (fail-closed fallback to VolatileRamOnly)"
            ),
            Self::HeadlessMonitorsForbidden => write!(
                f,
                "DisplayServerKind::Headless must have empty monitors=[] (live phantom monitors forbidden)"
            ),
            Self::InvalidField(msg) => write!(f, "invalid HostProfile field: {msg}"),
            Self::JsonParse { pos, message } => {
                write!(f, "HostProfile JSON error at byte {pos}: {message}")
            }
        }
    }
}

impl std::error::Error for HostProfileError {}

impl HostProfile {
    /// Fail-closed structural validation of [`HostProfile`].
    pub fn validate(&self) -> Result<(), HostProfileError> {
        if self.schema_version != HOST_PROFILE_SCHEMA_VERSION {
            return Err(HostProfileError::UnsupportedSchemaVersion(
                self.schema_version,
            ));
        }
        if self.os_family.trim().is_empty() {
            return Err(HostProfileError::InvalidField("os_family must be non-empty"));
        }
        if self.physical_cores == 0 || self.logical_threads == 0 {
            return Err(HostProfileError::InvalidField(
                "physical_cores and logical_threads must be >= 1",
            ));
        }
        if self.ram_total_mib == 0 {
            return Err(HostProfileError::InvalidField("ram_total_mib must be >= 1"));
        }
        if self.monitors.len() > MAX_MONITORS {
            return Err(HostProfileError::InvalidField(
                "monitors exceeds MAX_MONITORS",
            ));
        }
        if self.display_server.is_headless() && !self.monitors.is_empty() {
            return Err(HostProfileError::HeadlessMonitorsForbidden);
        }
        for mon in &self.monitors {
            if mon.name.trim().is_empty() || mon.width == 0 || mon.height == 0 {
                return Err(HostProfileError::InvalidField(
                    "MonitorRect name must be non-empty and width/height >= 1",
                ));
            }
        }
        self.hippocampus_tier.validate()?;
        Ok(())
    }

    #[must_use]
    pub fn into_fail_closed(mut self) -> Self {
        if self.display_server.is_headless() {
            self.monitors.clear();
        }
        self.hippocampus_tier = self.hippocampus_tier.enforce_fail_closed();
        self
    }

    #[must_use]
    pub fn to_hardware_profile(&self) -> HardwareProfile {
        HardwareProfile::from_host_profile(self)
    }

    #[must_use]
    pub fn to_json_compact(&self) -> String {
        self.to_contract_json().to_compact_string()
    }

    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        self.to_contract_json().to_pretty_string()
    }

    pub fn from_json(raw: &str) -> Result<Self, HostProfileError> {
        let val = parse_contract_json(raw)?;
        let profile = Self::from_contract_json(&val)?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn from_json_fail_closed(raw: &str) -> Result<Self, HostProfileError> {
        let val = parse_contract_json(raw)?;
        let profile = Self::from_contract_json(&val)?.into_fail_closed();
        profile.validate()?;
        Ok(profile)
    }

    fn to_contract_json(&self) -> ContractJsonValue {
        let mut root = BTreeMap::new();
        root.insert(
            "schema_version".to_owned(),
            ContractJsonValue::UInt(u64::from(self.schema_version)),
        );
        root.insert(
            "os_family".to_owned(),
            ContractJsonValue::Str(self.os_family.clone()),
        );
        root.insert(
            "cpu_isa".to_owned(),
            ContractJsonValue::Str(self.cpu_isa.as_str().to_owned()),
        );
        root.insert(
            "physical_cores".to_owned(),
            ContractJsonValue::UInt(u64::from(self.physical_cores)),
        );
        root.insert(
            "logical_threads".to_owned(),
            ContractJsonValue::UInt(u64::from(self.logical_threads)),
        );
        root.insert(
            "l3_cache_bytes".to_owned(),
            ContractJsonValue::UInt(self.l3_cache_bytes),
        );
        root.insert(
            "ram_total_mib".to_owned(),
            ContractJsonValue::UInt(self.ram_total_mib),
        );
        root.insert(
            "ram_available_mib".to_owned(),
            ContractJsonValue::UInt(self.ram_available_mib),
        );

        let gpus = self
            .gpus
            .iter()
            .map(|g| {
                let mut gm = BTreeMap::new();
                gm.insert(
                    "device_index".to_owned(),
                    ContractJsonValue::UInt(u64::from(g.device_index)),
                );
                gm.insert("name".to_owned(), ContractJsonValue::Str(g.name.clone()));
                gm.insert("vendor".to_owned(), encode_gpu_vendor(&g.vendor));
                gm.insert(
                    "vram_total_mib".to_owned(),
                    ContractJsonValue::UInt(g.vram_total_mib),
                );
                gm.insert(
                    "vram_free_mib".to_owned(),
                    ContractJsonValue::UInt(g.vram_free_mib),
                );
                gm.insert(
                    "sm_or_cu_count".to_owned(),
                    ContractJsonValue::UInt(u64::from(g.sm_or_cu_count)),
                );
                gm.insert(
                    "is_integrated".to_owned(),
                    ContractJsonValue::Bool(g.is_integrated),
                );
                ContractJsonValue::Object(gm)
            })
            .collect();
        root.insert("gpus".to_owned(), ContractJsonValue::Array(gpus));

        root.insert(
            "display_server".to_owned(),
            encode_display_server(&self.display_server),
        );

        let mons = self
            .monitors
            .iter()
            .map(|m| {
                let mut mm = BTreeMap::new();
                mm.insert("name".to_owned(), ContractJsonValue::Str(m.name.clone()));
                mm.insert("x".to_owned(), ContractJsonValue::Int(i64::from(m.x)));
                mm.insert("y".to_owned(), ContractJsonValue::Int(i64::from(m.y)));
                mm.insert(
                    "width".to_owned(),
                    ContractJsonValue::UInt(u64::from(m.width)),
                );
                mm.insert(
                    "height".to_owned(),
                    ContractJsonValue::UInt(u64::from(m.height)),
                );
                mm.insert(
                    "is_primary".to_owned(),
                    ContractJsonValue::Bool(m.is_primary),
                );
                ContractJsonValue::Object(mm)
            })
            .collect();
        root.insert("monitors".to_owned(), ContractJsonValue::Array(mons));

        root.insert(
            "hippocampus_tier".to_owned(),
            encode_hippocampus_tier(&self.hippocampus_tier),
        );
        ContractJsonValue::Object(root)
    }

    fn from_contract_json(val: &ContractJsonValue) -> Result<Self, HostProfileError> {
        let obj = val
            .as_object()
            .ok_or(HostProfileError::InvalidField("root must be a JSON object"))?;
        let schema_version = req_u32(obj, "schema_version")?;
        let os_family = req_str(obj, "os_family")?.to_owned();
        let cpu_isa_raw = req_str(obj, "cpu_isa")?;
        let cpu_isa = CpuIsaTier::parse_str(cpu_isa_raw)
            .ok_or(HostProfileError::InvalidField("unknown cpu_isa variant"))?;
        let physical_cores = req_u32(obj, "physical_cores")?;
        let logical_threads = req_u32(obj, "logical_threads")?;
        let l3_cache_bytes = req_u64(obj, "l3_cache_bytes")?;
        let ram_total_mib = req_u64(obj, "ram_total_mib")?;
        let ram_available_mib = req_u64(obj, "ram_available_mib")?;

        let gpus_arr = obj
            .get("gpus")
            .and_then(ContractJsonValue::as_array)
            .ok_or(HostProfileError::InvalidField("missing 'gpus' array"))?;
        let mut gpus = Vec::with_capacity(gpus_arr.len());
        for item in gpus_arr {
            let gm = item
                .as_object()
                .ok_or(HostProfileError::InvalidField("gpu entry must be object"))?;
            let vendor_val = gm
                .get("vendor")
                .ok_or(HostProfileError::InvalidField("gpu missing 'vendor'"))?;
            gpus.push(GpuDeviceSummary {
                device_index: req_u32(gm, "device_index")?,
                name: req_str(gm, "name")?.to_owned(),
                vendor: decode_gpu_vendor(vendor_val)?,
                vram_total_mib: req_u64(gm, "vram_total_mib")?,
                vram_free_mib: req_u64(gm, "vram_free_mib")?,
                sm_or_cu_count: req_u32(gm, "sm_or_cu_count")?,
                is_integrated: req_bool(gm, "is_integrated")?,
            });
        }

        let ds_val = obj
            .get("display_server")
            .ok_or(HostProfileError::InvalidField("missing 'display_server'"))?;
        let display_server = decode_display_server(ds_val)?;

        let mons_arr = obj
            .get("monitors")
            .and_then(ContractJsonValue::as_array)
            .ok_or(HostProfileError::InvalidField("missing 'monitors' array"))?;
        let mut monitors = Vec::with_capacity(mons_arr.len());
        for item in mons_arr {
            let mm = item
                .as_object()
                .ok_or(HostProfileError::InvalidField("monitor entry must be object"))?;
            monitors.push(MonitorRect {
                name: req_str(mm, "name")?.to_owned(),
                x: req_i32(mm, "x")?,
                y: req_i32(mm, "y")?,
                width: req_u32(mm, "width")?,
                height: req_u32(mm, "height")?,
                is_primary: req_bool(mm, "is_primary")?,
            });
        }

        let hip_val = obj
            .get("hippocampus_tier")
            .ok_or(HostProfileError::InvalidField("missing 'hippocampus_tier'"))?;
        let hippocampus_tier = decode_hippocampus_tier(hip_val)?;

        Ok(Self {
            schema_version,
            os_family,
            cpu_isa,
            physical_cores,
            logical_threads,
            l3_cache_bytes,
            ram_total_mib,
            ram_available_mib,
            gpus,
            display_server,
            monitors,
            hippocampus_tier,
        })
    }
}

impl HardwareProfile {
    /// Construct a [`HardwareProfile`] from a runtime-discovered [`HostProfile`].
    #[must_use]
    pub fn from_host_profile(host: &HostProfile) -> Self {
        let cores = host.physical_cores.max(1);
        let l3_bytes = if host.l3_cache_bytes > 0 {
            host.l3_cache_bytes
        } else {
            16 * 1024 * 1024
        };
        let host_ram_gb = ((host.ram_total_mib.max(1024) + 512) / 1024) as u32;
        let has_avx512 = host.cpu_isa.has_avx512();
        let has_avx2 = host.cpu_isa.has_avx2();
        let has_avx_vnni = host.cpu_isa == CpuIsaTier::Avx2Vnni;
        let (dram_bw_gbs, cpu_fma_gops, lut_speedup, tlb_4kb_penalty_ms) = match host.cpu_isa {
            CpuIsaTier::Avx512VbmiVnni => (45.30, 31.0 * f64::from(cores), 28.89, 0.92),
            CpuIsaTier::Avx512F => (45.0, 28.0 * f64::from(cores), 12.0, 0.92),
            CpuIsaTier::Avx2Vnni => (76.8, 43.2 * f64::from(cores), 4.45, 0.68),
            CpuIsaTier::Avx2Fma => (38.0, 22.0 * f64::from(cores), 3.10, 0.92),
            CpuIsaTier::ArmNeon => (34.0, 18.0 * f64::from(cores), 2.80, 0.95),
            CpuIsaTier::Scalar => (20.0, 6.0 * f64::from(cores), 1.0, 1.05),
        };
        Self {
            profile_id: format!("HostProfile-{}-{cores}C-{host_ram_gb}G", host.os_family),
            cores,
            l3_bytes,
            l3_bw_gbs: if host.cpu_isa == CpuIsaTier::Avx2Vnni {
                620.0
            } else {
                512.0
            },
            dram_bw_gbs,
            cpu_fma_gops,
            lut_speedup,
            host_ram_gb: host_ram_gb.max(1),
            tlb_4kb_penalty_ms,
            has_avx2,
            has_avx512,
            has_avx_vnni,
        }
    }
}

fn encode_gpu_vendor(v: &GpuVendorKind) -> ContractJsonValue {
    let mut m = BTreeMap::new();
    match v {
        GpuVendorKind::NvidiaCuda {
            cc_major,
            cc_minor,
            driver_cuda_version,
        } => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("NvidiaCuda".to_owned()),
            );
            m.insert(
                "cc_major".to_owned(),
                ContractJsonValue::UInt(u64::from(*cc_major)),
            );
            m.insert(
                "cc_minor".to_owned(),
                ContractJsonValue::UInt(u64::from(*cc_minor)),
            );
            m.insert(
                "driver_cuda_version".to_owned(),
                ContractJsonValue::UInt(u64::from(*driver_cuda_version)),
            );
        }
        GpuVendorKind::OtherPci {
            vendor_id,
            device_id,
        } => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("OtherPci".to_owned()),
            );
            m.insert(
                "vendor_id".to_owned(),
                ContractJsonValue::UInt(u64::from(*vendor_id)),
            );
            m.insert(
                "device_id".to_owned(),
                ContractJsonValue::UInt(u64::from(*device_id)),
            );
        }
        GpuVendorKind::None => {
            m.insert("kind".to_owned(), ContractJsonValue::Str("None".to_owned()));
        }
    }
    ContractJsonValue::Object(m)
}

fn decode_gpu_vendor(val: &ContractJsonValue) -> Result<GpuVendorKind, HostProfileError> {
    let m = val
        .as_object()
        .ok_or(HostProfileError::InvalidField("gpu vendor must be object"))?;
    match req_str(m, "kind")? {
        "NvidiaCuda" => {
            let cc_major = u8::try_from(req_u32(m, "cc_major")?)
                .map_err(|_| HostProfileError::InvalidField("cc_major overflows u8"))?;
            let cc_minor = u8::try_from(req_u32(m, "cc_minor")?)
                .map_err(|_| HostProfileError::InvalidField("cc_minor overflows u8"))?;
            let driver_cuda_version = req_u32(m, "driver_cuda_version")?;
            Ok(GpuVendorKind::NvidiaCuda {
                cc_major,
                cc_minor,
                driver_cuda_version,
            })
        }
        "OtherPci" => {
            let vendor_id = u16::try_from(req_u32(m, "vendor_id")?)
                .map_err(|_| HostProfileError::InvalidField("vendor_id overflows u16"))?;
            let device_id = u16::try_from(req_u32(m, "device_id")?)
                .map_err(|_| HostProfileError::InvalidField("device_id overflows u16"))?;
            Ok(GpuVendorKind::OtherPci {
                vendor_id,
                device_id,
            })
        }
        "None" => Ok(GpuVendorKind::None),
        _ => Err(HostProfileError::InvalidField("unknown GpuVendorKind")),
    }
}

fn encode_display_server(ds: &DisplayServerKind) -> ContractJsonValue {
    let mut m = BTreeMap::new();
    match ds {
        DisplayServerKind::Wayland { compositor } => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("Wayland".to_owned()),
            );
            m.insert(
                "compositor".to_owned(),
                ContractJsonValue::Str(compositor.clone()),
            );
        }
        DisplayServerKind::X11 { display } => {
            m.insert("kind".to_owned(), ContractJsonValue::Str("X11".to_owned()));
            m.insert(
                "display".to_owned(),
                ContractJsonValue::Str(display.clone()),
            );
        }
        DisplayServerKind::Headless => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("Headless".to_owned()),
            );
        }
    }
    ContractJsonValue::Object(m)
}

fn decode_display_server(val: &ContractJsonValue) -> Result<DisplayServerKind, HostProfileError> {
    let m = val.as_object().ok_or(HostProfileError::InvalidField(
        "display_server must be object",
    ))?;
    match req_str(m, "kind")? {
        "Wayland" => Ok(DisplayServerKind::Wayland {
            compositor: req_str(m, "compositor")?.to_owned(),
        }),
        "X11" => Ok(DisplayServerKind::X11 {
            display: req_str(m, "display")?.to_owned(),
        }),
        "Headless" => Ok(DisplayServerKind::Headless),
        _ => Err(HostProfileError::InvalidField("unknown DisplayServerKind")),
    }
}

fn encode_hippocampus_tier(tier: &HippocampusTier) -> ContractJsonValue {
    let mut m = BTreeMap::new();
    match tier {
        HippocampusTier::RawNvmePartition {
            partlabel,
            partuuid,
            dev_path,
            capacity_bytes,
        } => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("RawNvmePartition".to_owned()),
            );
            m.insert(
                "partlabel".to_owned(),
                ContractJsonValue::Str(partlabel.clone()),
            );
            m.insert(
                "partuuid".to_owned(),
                ContractJsonValue::Str(partuuid.clone()),
            );
            m.insert(
                "dev_path".to_owned(),
                ContractJsonValue::Str(dev_path.clone()),
            );
            m.insert(
                "capacity_bytes".to_owned(),
                ContractJsonValue::UInt(*capacity_bytes),
            );
        }
        HippocampusTier::NocowFileArena {
            arena_path,
            fs_type,
            nocow_verified,
            capacity_bytes,
        } => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("NocowFileArena".to_owned()),
            );
            m.insert(
                "arena_path".to_owned(),
                ContractJsonValue::Str(arena_path.clone()),
            );
            m.insert(
                "fs_type".to_owned(),
                ContractJsonValue::Str(fs_type.clone()),
            );
            m.insert(
                "nocow_verified".to_owned(),
                ContractJsonValue::Bool(*nocow_verified),
            );
            m.insert(
                "capacity_bytes".to_owned(),
                ContractJsonValue::UInt(*capacity_bytes),
            );
        }
        HippocampusTier::VolatileRamOnly => {
            m.insert(
                "kind".to_owned(),
                ContractJsonValue::Str("VolatileRamOnly".to_owned()),
            );
        }
    }
    ContractJsonValue::Object(m)
}

fn decode_hippocampus_tier(val: &ContractJsonValue) -> Result<HippocampusTier, HostProfileError> {
    let m = val.as_object().ok_or(HostProfileError::InvalidField(
        "hippocampus_tier must be object",
    ))?;
    match req_str(m, "kind")? {
        "RawNvmePartition" => Ok(HippocampusTier::RawNvmePartition {
            partlabel: req_str(m, "partlabel")?.to_owned(),
            partuuid: req_str(m, "partuuid")?.to_owned(),
            dev_path: req_str(m, "dev_path")?.to_owned(),
            capacity_bytes: req_u64(m, "capacity_bytes")?,
        }),
        "NocowFileArena" => Ok(HippocampusTier::NocowFileArena {
            arena_path: req_str(m, "arena_path")?.to_owned(),
            fs_type: req_str(m, "fs_type")?.to_owned(),
            nocow_verified: req_bool(m, "nocow_verified")?,
            capacity_bytes: req_u64(m, "capacity_bytes")?,
        }),
        "VolatileRamOnly" => Ok(HippocampusTier::VolatileRamOnly),
        _ => Err(HostProfileError::InvalidField("unknown HippocampusTier")),
    }
}

pub(crate) fn req_str<'a>(
    obj: &'a BTreeMap<String, ContractJsonValue>,
    key: &'static str,
) -> Result<&'a str, HostProfileError> {
    obj.get(key)
        .and_then(ContractJsonValue::as_str)
        .ok_or(HostProfileError::InvalidField(key))
}

pub(crate) fn req_bool(
    obj: &BTreeMap<String, ContractJsonValue>,
    key: &'static str,
) -> Result<bool, HostProfileError> {
    obj.get(key)
        .and_then(ContractJsonValue::as_bool)
        .ok_or(HostProfileError::InvalidField(key))
}

pub(crate) fn req_u64(
    obj: &BTreeMap<String, ContractJsonValue>,
    key: &'static str,
) -> Result<u64, HostProfileError> {
    obj.get(key)
        .and_then(ContractJsonValue::as_u64)
        .ok_or(HostProfileError::InvalidField(key))
}

pub(crate) fn req_u32(
    obj: &BTreeMap<String, ContractJsonValue>,
    key: &'static str,
) -> Result<u32, HostProfileError> {
    let v = req_u64(obj, key)?;
    u32::try_from(v).map_err(|_| HostProfileError::InvalidField(key))
}

pub(crate) fn req_i32(
    obj: &BTreeMap<String, ContractJsonValue>,
    key: &'static str,
) -> Result<i32, HostProfileError> {
    let v = obj
        .get(key)
        .and_then(ContractJsonValue::as_i64)
        .ok_or(HostProfileError::InvalidField(key))?;
    i32::try_from(v).map_err(|_| HostProfileError::InvalidField(key))
}

// ============================================================================
// Self-contained deterministic zero-crate JSON codec for `saebyeok-contract`
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ContractJsonValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Str(String),
    Array(Vec<ContractJsonValue>),
    Object(BTreeMap<String, ContractJsonValue>),
}

impl ContractJsonValue {
    pub(crate) fn as_object(&self) -> Option<&BTreeMap<String, ContractJsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[ContractJsonValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(u) => Some(*u),
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }

    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::UInt(u) => i64::try_from(*u).ok(),
            _ => None,
        }
    }

    pub(crate) fn to_compact_string(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out, None);
        out
    }

    pub(crate) fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out, Some(0));
        out.push('\n');
        out
    }

    fn write_into(&self, out: &mut String, indent: Option<usize>) {
        use core::fmt::Write as _;
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::UInt(u) => {
                let _ = write!(out, "{u}");
            }
            Self::Str(s) => write_escaped_json_str(out, s),
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (idx, item) in arr.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(depth) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * 2) {
                            out.push(' ');
                        }
                        item.write_into(out, Some(depth + 1));
                    } else {
                        item.write_into(out, None);
                    }
                }
                if let Some(depth) = indent {
                    out.push('\n');
                    for _ in 0..(depth * 2) {
                        out.push(' ');
                    }
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(depth) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * 2) {
                            out.push(' ');
                        }
                        write_escaped_json_str(out, k);
                        out.push_str(": ");
                        v.write_into(out, Some(depth + 1));
                    } else {
                        write_escaped_json_str(out, k);
                        out.push(':');
                        v.write_into(out, None);
                    }
                }
                if let Some(depth) = indent {
                    out.push('\n');
                    for _ in 0..(depth * 2) {
                        out.push(' ');
                    }
                }
                out.push('}');
            }
        }
    }
}

pub(crate) fn write_escaped_json_str(out: &mut String, s: &str) {
    use core::fmt::Write as _;
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

const MAX_CONTRACT_JSON_DEPTH: usize = 32;

pub(crate) fn parse_contract_json(raw: &str) -> Result<ContractJsonValue, HostProfileError> {
    let mut parser = ContractJsonParser {
        bytes: raw.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(HostProfileError::JsonParse {
            pos: parser.pos,
            message: "unexpected trailing bytes".to_owned(),
        });
    }
    Ok(val)
}

struct ContractJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ContractJsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn err(&self, msg: &str) -> HostProfileError {
        HostProfileError::JsonParse {
            pos: self.pos,
            message: msg.to_owned(),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<ContractJsonValue, HostProfileError> {
        if depth > MAX_CONTRACT_JSON_DEPTH {
            return Err(self.err("JSON nesting exceeds maximum depth"));
        }
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(self.err("unexpected EOF"));
        }
        match self.bytes[self.pos] {
            b'n' => self.parse_literal(b"null", ContractJsonValue::Null),
            b't' => self.parse_literal(b"true", ContractJsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", ContractJsonValue::Bool(false)),
            b'"' => self.parse_string().map(ContractJsonValue::Str),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("unexpected token")),
        }
    }

    fn parse_literal(
        &mut self,
        expected: &[u8],
        val: ContractJsonValue,
    ) -> Result<ContractJsonValue, HostProfileError> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_string(&mut self) -> Result<String, HostProfileError> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.err("expected '\"'"));
        }
        self.pos += 1;
        let mut raw_out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(raw_out)
                        .map_err(|_| self.err("invalid UTF-8 in JSON string"));
                }
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(self.err("unterminated escape sequence"));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => raw_out.push(b'"'),
                        b'\\' => raw_out.push(b'\\'),
                        b'/' => raw_out.push(b'/'),
                        b'b' => raw_out.push(0x08),
                        b'f' => raw_out.push(0x0c),
                        b'n' => raw_out.push(b'\n'),
                        b'r' => raw_out.push(b'\r'),
                        b't' => raw_out.push(b'\t'),
                        b'u' => {
                            let cp = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&cp) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(self.err("unpaired UTF-16 high surrogate"));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self.err("invalid UTF-16 low surrogate"));
                                }
                                let combined = 0x1_0000
                                    + (((u32::from(cp) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(combined)
                                    .ok_or_else(|| self.err("invalid surrogate scalar"))?
                            } else {
                                char::from_u32(u32::from(cp))
                                    .ok_or_else(|| self.err("invalid unicode scalar"))?
                            };
                            let mut buf = [0u8; 4];
                            raw_out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(self.err("unknown escape sequence")),
                    }
                }
                c if c < 0x20 => return Err(self.err("unescaped control byte in JSON string")),
                c => raw_out.push(c),
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, HostProfileError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.err("truncated \\uXXXX escape"))?;
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(self.err("invalid hex digit in \\uXXXX")),
            };
            val = (val << 4) | u16::from(d);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<ContractJsonValue, HostProfileError> {
        let start = self.pos;
        let neg = if self.bytes[self.pos] == b'-' {
            self.pos += 1;
            true
        } else {
            false
        };
        if self.pos >= self.bytes.len() || !self.bytes[self.pos].is_ascii_digit() {
            return Err(self.err("invalid integer"));
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'.' | b'e' | b'E') {
            return Err(self.err("floating-point number not permitted in integer contract field"));
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in number"))?;
        if neg {
            let i = s
                .parse::<i64>()
                .map_err(|_| self.err("signed integer overflow"))?;
            Ok(ContractJsonValue::Int(i))
        } else {
            let u = s
                .parse::<u64>()
                .map_err(|_| self.err("unsigned integer overflow"))?;
            Ok(ContractJsonValue::UInt(u))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<ContractJsonValue, HostProfileError> {
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(ContractJsonValue::Array(out));
        }
        loop {
            out.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(ContractJsonValue::Array(out));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<ContractJsonValue, HostProfileError> {
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(ContractJsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(self.err("duplicate JSON object key forbidden"));
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(ContractJsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_saebyeok_host() -> HostProfile {
        HostProfile {
            schema_version: HOST_PROFILE_SCHEMA_VERSION,
            os_family: "linux".to_owned(),
            cpu_isa: CpuIsaTier::Avx2Vnni,
            physical_cores: 8,
            logical_threads: 24,
            l3_cache_bytes: 30 * 1024 * 1024,
            ram_total_mib: 31_744,
            ram_available_mib: 26_000,
            gpus: vec![GpuDeviceSummary {
                device_index: 0,
                name: "NVIDIA GeForce RTX 4070 SUPER".to_owned(),
                vendor: GpuVendorKind::NvidiaCuda {
                    cc_major: 8,
                    cc_minor: 9,
                    driver_cuda_version: 12_060,
                },
                vram_total_mib: 12_282,
                vram_free_mib: 11_600,
                sm_or_cu_count: 56,
                is_integrated: false,
            }],
            display_server: DisplayServerKind::Wayland {
                compositor: "gnome-shell".to_owned(),
            },
            monitors: vec![MonitorRect {
                name: "DP-1".to_owned(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                is_primary: true,
            }],
            hippocampus_tier: HippocampusTier::RawNvmePartition {
                partlabel: "saebyeok-hippocampus".to_owned(),
                partuuid: "11111111-2222-3333-4444-555555555555".to_owned(),
                dev_path: "/dev/disk/by-partlabel/saebyeok-hippocampus".to_owned(),
                capacity_bytes: 256 * 1024 * 1024,
            },
        }
    }

    #[test]
    fn test_host_profile_avx2_vnni_and_deterministic_json_roundtrip() {
        let host = sample_saebyeok_host();
        host.validate().expect("valid saebyeok host");
        assert!(host.cpu_isa.has_avx2());
        assert!(host.cpu_isa.has_avx_vnni());
        assert!(!host.cpu_isa.has_avx512());

        let pretty_a = host.to_json_pretty();
        let pretty_b = host.to_json_pretty();
        assert_eq!(pretty_a, pretty_b);

        let parsed = HostProfile::from_json(&pretty_a).expect("roundtrip parse");
        assert_eq!(parsed, host);

        let hw = host.to_hardware_profile();
        assert_eq!(hw.cores, 8);
        assert!(hw.has_avx2);
        assert!(hw.has_avx_vnni);
        assert!(!hw.has_avx512);
    }

    #[test]
    fn test_nocow_unverified_and_headless_monitors_fail_closed() {
        let mut bad_nocow = sample_saebyeok_host();
        bad_nocow.hippocampus_tier = HippocampusTier::NocowFileArena {
            arena_path: "/var/lib/saebyeok/hippocampus.arena".to_owned(),
            fs_type: "btrfs".to_owned(),
            nocow_verified: false,
            capacity_bytes: 256 * 1024 * 1024,
        };
        assert_eq!(
            bad_nocow.validate(),
            Err(HostProfileError::UnverifiedNocowArena)
        );
        let raw_json = bad_nocow.to_json_compact();
        assert_eq!(
            HostProfile::from_json(&raw_json),
            Err(HostProfileError::UnverifiedNocowArena)
        );
        let downgraded = HostProfile::from_json_fail_closed(&raw_json).expect("fail-closed parse");
        assert_eq!(downgraded.hippocampus_tier, HippocampusTier::VolatileRamOnly);
        assert!(!downgraded.hippocampus_tier.allows_persistent_disk_writes());

        let mut bad_headless = sample_saebyeok_host();
        bad_headless.display_server = DisplayServerKind::Headless;
        assert_eq!(
            bad_headless.validate(),
            Err(HostProfileError::HeadlessMonitorsForbidden)
        );
        let sanitized = bad_headless.into_fail_closed();
        assert!(sanitized.monitors.is_empty());
        sanitized.validate().expect("sanitized headless valid");
    }
}
