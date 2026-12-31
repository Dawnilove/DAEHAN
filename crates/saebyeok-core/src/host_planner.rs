// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O Linux/NVIDIA + `CpuIsaTier` (`Avx512VbmiVnni`, `Avx2Vnni`, `Avx2Fma`, ...)
//! host execution planner (`plan_host_execution`) and anti-self-loop companion `/health`
//! identity verifier (`18080` + `FORBIDDEN_BIND_PORTS` excluded; `#![forbid(unsafe_code)]`).

use saebyeok_contract::{
    is_bind_port_allowed, CpuIsaTier, GpuDeviceSummary, GpuVendorKind, HippocampusTier,
    HostProfile, ModelArchSpec, WeightQuantKind, DEFAULT_OPENAI_GATEWAY_PORT,
};

use crate::general_90tps::compute_free_vram_floor_mib;
use crate::json_mini::{parse_json, JsonValue};

/// Reserved live `saebyeok` OpenAI gateway loopback port (`127.0.0.1:18080`).
pub const SAEBYEOK_RESERVED_OPENAI_PORT: u16 = DEFAULT_OPENAI_GATEWAY_PORT;
/// Reserved `saebyeokctl` bridge loopback port (`127.0.0.1:18088`).
pub const SAEBYEOK_RESERVED_BRIDGE_PORT: u16 = 18_088;
/// Standard loopback `Ollama` companion port (`127.0.0.1:11434`).
pub const DEFAULT_OLLAMA_COMPANION_PORT: u16 = 11_434;
/// Standard non-colliding `llama-server` companion port (`127.0.0.1:8081`).
pub const DEFAULT_LLAMA_SERVER_COMPANION_PORT: u16 = 8081;
/// Minimum discrete NVIDIA VRAM capacity eligible for `NativeCudaHeterogeneous` (`2,048 MiB`).
pub const MIN_CUDA_HETEROGENEOUS_VRAM_MIB: u64 = 2048;
/// Maximum fraction of `ram_available_mib` budgeted for CPU-SIMD workers (`70%`).
pub const MAX_CPU_SIMD_RAM_AVAIL_PCT: u64 = 70;

const SIXTY_FOUR_MIB: u64 = 64;

/// Verified local non-SAEBYEOK companion runtime flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerifiedCompanionKind {
    Ollama,
    LlamaServer,
    GenericOpenAiCompanion,
}

impl VerifiedCompanionKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::LlamaServer => "llama-server",
            Self::GenericOpenAiCompanion => "openai-companion",
        }
    }
}

/// Fail-closed verdict from anti-self-loop companion port + `/health` identity verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompanionVerifyVerdict {
    VerifiedCompanion {
        kind: VerifiedCompanionKind,
        base_url: String,
        server_version: String,
    },
    RejectedSelfLoopOrReservedPort {
        reason: &'static str,
    },
    RejectedNonLoopbackHost,
    RejectedSaebyeokSelfIdentity,
    RejectedUnhealthyHttpStatus(u16),
    RejectedUnrecognizedIdentity,
}

impl CompanionVerifyVerdict {
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::VerifiedCompanion { .. })
    }
}

/// Selected compute execution backend plan produced by [`plan_host_execution`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeBackendPlan {
    NativeCudaHeterogeneous {
        gpu_index: u32,
        sm_arch: u32,
        vram_total_mib: u64,
        vram_free_floor_mib: u64,
        vram_usable_budget_mib: u64,
        trunk_quant: WeightQuantKind,
        expert_quant: WeightQuantKind,
        estimated_trunk_mib: u64,
        expert_cache_chunks_64mib: usize,
        slots_per_chunk: usize,
        resident_expert_slots: usize,
        stream_ffn_from_mmap: bool,
        cpu_cold_worker_threads: u32,
        cpu_simd_isa: CpuIsaTier,
    },
    NativeCpuSimd {
        isa: CpuIsaTier,
        worker_threads: u32,
        ram_budget_mib: u64,
        weight_quant: WeightQuantKind,
    },
    AutoExternalCompanion {
        companion_kind: VerifiedCompanionKind,
        companion_base_url: String,
        gpu_vendor: GpuVendorKind,
        fallback_cpu_isa: CpuIsaTier,
        fallback_ram_budget_mib: u64,
    },
}

/// Complete deterministic host execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostExecutionPlan {
    pub compute_plan: ComputeBackendPlan,
    pub hippocampus_tier: HippocampusTier,
    pub headless_pointer_actuation_blocked: bool,
    pub candidate_companion_probe_urls: Vec<String>,
    pub cpu_ram_ceiling_mib: u64,
}

/// Parse `(host_lower, port)` from an `http://host:port[/...]` or `host:port` endpoint string.
#[must_use]
pub fn parse_endpoint_host_port(raw: &str) -> Option<(String, u16)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = if let Some(rest) = trimmed.strip_prefix("http://") {
        rest
    } else if trimmed.contains("://") {
        return None;
    } else {
        trimmed
    };
    let authority = without_scheme.split('/').next()?;
    if authority.is_empty() {
        return None;
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let (ipv6, after) = bracketed.split_once(']')?;
        let port_str = after.strip_prefix(':')?;
        let port = port_str.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        return Some((format!("[{}]", ipv6.to_ascii_lowercase()), port));
    }
    let (host, port_str) = authority.rsplit_once(':')?;
    if host.is_empty() || host.contains(':') {
        return None;
    }
    let port = port_str.parse::<u16>().ok()?;
    if port == 0 {
        return None;
    }
    Some((host.to_ascii_lowercase(), port))
}

#[must_use]
fn is_loopback_host(host_lower: &str) -> bool {
    matches!(
        host_lower,
        "127.0.0.1" | "[::1]" | "localhost" | "127.0.0.2"
    )
}

#[inline]
const fn is_reserved_or_forbidden_companion_port(port: u16) -> bool {
    port == SAEBYEOK_RESERVED_OPENAI_PORT
        || port == SAEBYEOK_RESERVED_BRIDGE_PORT
        || port == 8088
        || !is_bind_port_allowed(port)
}

/// True if `candidate_url` targets a reserved SAEBYEOK or forbidden station port (`18080`, `18088`,
/// `8080`, `8443`, `7447`, `18765`, `8088`), matches `self_bind_addr`, fails parsing, or targets
/// a non-loopback host.
#[must_use]
pub fn is_excluded_saebyeok_companion_endpoint(
    candidate_url: &str,
    self_bind_addr: Option<&str>,
) -> bool {
    let Some((host, port)) = parse_endpoint_host_port(candidate_url) else {
        return true;
    };
    if !is_loopback_host(&host) || is_reserved_or_forbidden_companion_port(port) {
        return true;
    }
    if let Some(bind_raw) = self_bind_addr {
        if let Some((_, self_port)) = parse_endpoint_host_port(bind_raw) {
            if port == self_port {
                return true;
            }
        } else if let Ok(only_port) = bind_raw.trim().parse::<u16>() {
            if port == only_port {
                return true;
            }
        }
    }
    false
}

/// Pure zero-I/O validator for a companion `/health` or `/api/version` HTTP response.
#[must_use]
pub fn verify_non_saebyeok_companion_identity(
    candidate_url: &str,
    self_bind_addr: Option<&str>,
    http_status: u16,
    headers: &[(&str, &str)],
    body: &str,
) -> CompanionVerifyVerdict {
    let Some((host, port)) = parse_endpoint_host_port(candidate_url) else {
        return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
            reason: "unparseable or non-http companion URL",
        };
    };
    if !is_loopback_host(&host) {
        return CompanionVerifyVerdict::RejectedNonLoopbackHost;
    }
    if is_reserved_or_forbidden_companion_port(port) {
        return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
            reason: "reserved SAEBYEOK or forbidden station loopback port excluded",
        };
    }
    if let Some(bind_raw) = self_bind_addr {
        if let Some((_, self_port)) = parse_endpoint_host_port(bind_raw) {
            if port == self_port {
                return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
                    reason: "candidate port collides with saebyeokctl --bind port",
                };
            }
        }
    }

    for &(h_name, h_val) in headers {
        let hn = h_name.to_ascii_lowercase();
        let hv = h_val.to_ascii_lowercase();
        if hn.starts_with("x-saebyeok-")
            || hn.starts_with("x-daehan-")
            || hv.contains("saebyeok")
            || hv.contains("daehan")
        {
            return CompanionVerifyVerdict::RejectedSaebyeokSelfIdentity;
        }
    }

    let body_lower = body.to_ascii_lowercase();
    for marker in [
        "saebyeokctl",
        "\"saebyeok\"",
        "saebyeokd",
        "saebyeok-gated",
        "daehanctl",
        "\"daehan\"",
        "daehand",
        "daehan-gated",
    ] {
        if body_lower.contains(marker) {
            return CompanionVerifyVerdict::RejectedSaebyeokSelfIdentity;
        }
    }

    if http_status != 200 {
        return CompanionVerifyVerdict::RejectedUnhealthyHttpStatus(http_status);
    }

    let Ok(JsonValue::Object(map)) = parse_json(body) else {
        return CompanionVerifyVerdict::RejectedUnrecognizedIdentity;
    };

    for field in ["server", "owned_by"] {
        if let Some(s) = map.get(field).and_then(JsonValue::as_str) {
            let low = s.to_ascii_lowercase();
            if low.contains("saebyeok") || low.contains("daehan") {
                return CompanionVerifyVerdict::RejectedSaebyeokSelfIdentity;
            }
        }
    }

    let base_url = format!("http://{host}:{port}");
    if let Some(ver) = map.get("version").and_then(JsonValue::as_str) {
        if !ver.trim().is_empty() {
            return CompanionVerifyVerdict::VerifiedCompanion {
                kind: VerifiedCompanionKind::Ollama,
                base_url,
                server_version: ver.to_owned(),
            };
        }
    }
    if let Some(status) = map.get("status").and_then(JsonValue::as_str) {
        if status.eq_ignore_ascii_case("ok") {
            let ver = map
                .get("server")
                .and_then(JsonValue::as_str)
                .unwrap_or("llama-server")
                .to_owned();
            let kind = if map.contains_key("slots_idle")
                || ver.to_ascii_lowercase().contains("llama")
                || port == DEFAULT_LLAMA_SERVER_COMPANION_PORT
            {
                VerifiedCompanionKind::LlamaServer
            } else {
                VerifiedCompanionKind::GenericOpenAiCompanion
            };
            return CompanionVerifyVerdict::VerifiedCompanion {
                kind,
                base_url,
                server_version: ver,
            };
        }
    }

    CompanionVerifyVerdict::RejectedUnrecognizedIdentity
}

/// Build non-colliding loopback companion probe candidate URLs excluding reserved/forbidden ports.
#[must_use]
pub fn default_companion_probe_urls(
    explicit_companion_url: Option<&str>,
    self_bind_addr: Option<&str>,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(custom) = explicit_companion_url {
        if !is_excluded_saebyeok_companion_endpoint(custom, self_bind_addr) {
            if let Some((h, p)) = parse_endpoint_host_port(custom) {
                out.push(format!("http://{h}:{p}"));
            }
        }
    }
    for default_url in [
        format!("http://127.0.0.1:{DEFAULT_OLLAMA_COMPANION_PORT}"),
        format!("http://127.0.0.1:{DEFAULT_LLAMA_SERVER_COMPANION_PORT}"),
    ] {
        if !is_excluded_saebyeok_companion_endpoint(&default_url, self_bind_addr)
            && !out.contains(&default_url)
        {
            out.push(default_url);
        }
    }
    out
}

fn compute_cpu_ram_budget_mib(host: &HostProfile) -> u64 {
    let avail = if host.ram_available_mib > 0 {
        host.ram_available_mib
            .min(host.ram_total_mib.max(host.ram_available_mib))
    } else {
        host.ram_total_mib
    };
    ((avail.saturating_mul(MAX_CPU_SIMD_RAM_AVAIL_PCT)) / 100).max(256)
}

fn select_best_nvidia_cuda_gpu(gpus: &[GpuDeviceSummary]) -> Option<&GpuDeviceSummary> {
    gpus.iter()
        .filter(|g| {
            g.vendor.supports_native_ptx70() && g.vram_total_mib >= MIN_CUDA_HETEROGENEOUS_VRAM_MIB
        })
        .max_by_key(|g| {
            (
                u8::from(!g.is_integrated),
                g.vram_total_mib,
                g.sm_or_cu_count,
            )
        })
}

fn select_non_nvidia_accelerator(gpus: &[GpuDeviceSummary]) -> Option<&GpuDeviceSummary> {
    gpus.iter()
        .filter(|g| {
            g.vendor.is_non_nvidia_accelerator() && (!g.is_integrated || g.vram_total_mib >= 2048)
        })
        .max_by_key(|g| {
            (
                u8::from(!g.is_integrated),
                g.vram_total_mib,
                g.sm_or_cu_count,
            )
        })
}

#[must_use]
pub fn plan_host_execution(
    host: &HostProfile,
    arch: Option<&ModelArchSpec>,
) -> HostExecutionPlan {
    plan_host_execution_with_companion(host, arch, None, None, None)
}

#[must_use]
pub fn plan_host_execution_with_companion(
    host: &HostProfile,
    arch: Option<&ModelArchSpec>,
    self_bind_addr: Option<&str>,
    explicit_companion_url: Option<&str>,
    verified_companion: Option<&CompanionVerifyVerdict>,
) -> HostExecutionPlan {
    let hippocampus_tier = host.hippocampus_tier.enforce_fail_closed();
    let headless_pointer_actuation_blocked =
        host.display_server.is_headless() || host.monitors.is_empty();
    let cpu_ram_ceiling_mib = compute_cpu_ram_budget_mib(host);
    let worker_threads = host.physical_cores.max(1);
    let default_arch = ModelArchSpec::qwen4_35b_a3b();
    let spec = arch.unwrap_or(&default_arch);

    if let Some(gpu) = select_best_nvidia_cuda_gpu(&host.gpus) {
        let floor_mib = compute_free_vram_floor_mib(gpu.vram_total_mib as f64).ceil() as u64;
        let capacity_budget = gpu.vram_total_mib.saturating_sub(floor_mib);
        let usable_budget = if gpu.vram_free_mib > 0 && gpu.vram_free_mib < gpu.vram_total_mib {
            gpu.vram_free_mib
                .saturating_sub(floor_mib)
                .min(capacity_budget)
        } else {
            capacity_budget
        };

        let trunk_quant = spec.default_w4_trunk_quant();
        let expert_quant = spec.default_expert_quant();
        let estimated_trunk_mib = spec.estimate_w4_resident_trunk_vram_mib(trunk_quant);
        let slots_per_chunk = spec.expert_slots_per_64mib_chunk(expert_quant);
        let total_routed = spec.total_routed_experts();

        let (stream_ffn_from_mmap, expert_cache_chunks_64mib, resident_expert_slots) =
            if usable_budget < estimated_trunk_mib {
                (true, 0usize, 0usize)
            } else if total_routed == 0 || slots_per_chunk == 0 {
                (false, 0usize, 0usize)
            } else {
                let remaining_for_cache_mib = usable_budget - estimated_trunk_mib;
                let max_needed_chunks = total_routed.div_ceil(slots_per_chunk);
                let affordable_chunks = (remaining_for_cache_mib / SIXTY_FOUR_MIB) as usize;
                let chunks = affordable_chunks.min(max_needed_chunks);
                let slots = chunks.saturating_mul(slots_per_chunk).min(total_routed);
                (false, chunks, slots)
            };

        return HostExecutionPlan {
            compute_plan: ComputeBackendPlan::NativeCudaHeterogeneous {
                gpu_index: gpu.device_index,
                sm_arch: gpu.vendor.nvidia_sm_arch().unwrap_or(70),
                vram_total_mib: gpu.vram_total_mib,
                vram_free_floor_mib: floor_mib,
                vram_usable_budget_mib: usable_budget,
                trunk_quant,
                expert_quant,
                estimated_trunk_mib,
                expert_cache_chunks_64mib,
                slots_per_chunk,
                resident_expert_slots,
                stream_ffn_from_mmap,
                cpu_cold_worker_threads: worker_threads,
                cpu_simd_isa: host.cpu_isa,
            },
            hippocampus_tier,
            headless_pointer_actuation_blocked,
            candidate_companion_probe_urls: Vec::new(),
            cpu_ram_ceiling_mib,
        };
    }

    if let Some(non_nv_gpu) = select_non_nvidia_accelerator(&host.gpus) {
        let candidate_urls = default_companion_probe_urls(explicit_companion_url, self_bind_addr);
        if let Some(CompanionVerifyVerdict::VerifiedCompanion {
            kind, base_url, ..
        }) = verified_companion
        {
            if !is_excluded_saebyeok_companion_endpoint(base_url, self_bind_addr) {
                return HostExecutionPlan {
                    compute_plan: ComputeBackendPlan::AutoExternalCompanion {
                        companion_kind: *kind,
                        companion_base_url: base_url.clone(),
                        gpu_vendor: non_nv_gpu.vendor.clone(),
                        fallback_cpu_isa: host.cpu_isa,
                        fallback_ram_budget_mib: cpu_ram_ceiling_mib,
                    },
                    hippocampus_tier,
                    headless_pointer_actuation_blocked,
                    candidate_companion_probe_urls: candidate_urls,
                    cpu_ram_ceiling_mib,
                };
            }
        }
        return HostExecutionPlan {
            compute_plan: ComputeBackendPlan::NativeCpuSimd {
                isa: host.cpu_isa,
                worker_threads,
                ram_budget_mib: cpu_ram_ceiling_mib,
                weight_quant: WeightQuantKind::Iq4Xs,
            },
            hippocampus_tier,
            headless_pointer_actuation_blocked,
            candidate_companion_probe_urls: candidate_urls,
            cpu_ram_ceiling_mib,
        };
    }

    HostExecutionPlan {
        compute_plan: ComputeBackendPlan::NativeCpuSimd {
            isa: host.cpu_isa,
            worker_threads,
            ram_budget_mib: cpu_ram_ceiling_mib,
            weight_quant: WeightQuantKind::Iq4Xs,
        },
        hippocampus_tier,
        headless_pointer_actuation_blocked,
        candidate_companion_probe_urls: Vec::new(),
        cpu_ram_ceiling_mib,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_contract::{DisplayServerKind, MonitorRect, HOST_PROFILE_SCHEMA_VERSION};

    fn make_host(
        gpus: Vec<GpuDeviceSummary>,
        cpu_isa: CpuIsaTier,
        display: DisplayServerKind,
        monitors: Vec<MonitorRect>,
        hippo: HippocampusTier,
    ) -> HostProfile {
        HostProfile {
            schema_version: HOST_PROFILE_SCHEMA_VERSION,
            os_family: "linux".to_owned(),
            cpu_isa,
            physical_cores: 8,
            logical_threads: 16,
            l3_cache_bytes: 16 * 1024 * 1024,
            ram_total_mib: 32_768,
            ram_available_mib: 24_000,
            gpus,
            display_server: display,
            monitors,
            hippocampus_tier: hippo,
        }
    }

    #[test]
    fn test_nvidia_12gib_avx2_vnni_and_18080_companion_anti_self_loop() {
        let qwen4 = ModelArchSpec::qwen4_35b_a3b();
        let host_12 = make_host(
            vec![GpuDeviceSummary {
                device_index: 0,
                name: "RTX 4070 SUPER".to_owned(),
                vendor: GpuVendorKind::NvidiaCuda {
                    cc_major: 8,
                    cc_minor: 9,
                    driver_cuda_version: 12_060,
                },
                vram_total_mib: 12_282,
                vram_free_mib: 12_282,
                sm_or_cu_count: 56,
                is_integrated: false,
            }],
            CpuIsaTier::Avx2Vnni,
            DisplayServerKind::Wayland {
                compositor: "mutter".to_owned(),
            },
            MonitorRect::reference_dual().to_vec(),
            HippocampusTier::VolatileRamOnly,
        );
        let plan_12 = plan_host_execution(&host_12, Some(&qwen4));
        match plan_12.compute_plan {
            ComputeBackendPlan::NativeCudaHeterogeneous {
                vram_free_floor_mib,
                slots_per_chunk,
                cpu_simd_isa,
                ..
            } => {
                assert_eq!(vram_free_floor_mib, 1474);
                assert_eq!(slots_per_chunk, 40);
                assert_eq!(cpu_simd_isa, CpuIsaTier::Avx2Vnni);
            }
            other => panic!("expected NativeCudaHeterogeneous, got {other:?}"),
        }

        // Canonical 18080, 18088, and FORBIDDEN_BIND_PORTS [8080, 8443, 7447, 18765] all excluded!
        for bad_port in [18080u16, 18088, 8080, 8443, 7447, 18765] {
            let url = format!("http://127.0.0.1:{bad_port}/health");
            assert!(is_excluded_saebyeok_companion_endpoint(&url, None));
            assert!(matches!(
                verify_non_saebyeok_companion_identity(&url, None, 200, &[], r#"{"status":"ok"}"#),
                CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort { .. }
            ));
        }

        assert_eq!(
            verify_non_saebyeok_companion_identity(
                "http://127.0.0.1:8081/health",
                Some("127.0.0.1:18080"),
                200,
                &[("X-Saebyeok-Server", "saebyeokctl/0.3")],
                r#"{"status":"ok"}"#
            ),
            CompanionVerifyVerdict::RejectedSaebyeokSelfIdentity
        );

        let verdict = verify_non_saebyeok_companion_identity(
            "http://127.0.0.1:11434/api/version",
            Some("127.0.0.1:18080"),
            200,
            &[("Content-Type", "application/json")],
            r#"{"version":"0.5.4"}"#,
        );
        assert!(verdict.is_verified());

        let pci_host = make_host(
            vec![GpuDeviceSummary {
                device_index: 0,
                name: "Generic PCIe dGPU".to_owned(),
                vendor: GpuVendorKind::OtherPci {
                    vendor_id: 0x1002,
                    device_id: 0x747E,
                },
                vram_total_mib: 16_384,
                vram_free_mib: 15_000,
                sm_or_cu_count: 60,
                is_integrated: false,
            }],
            CpuIsaTier::Avx2Vnni,
            DisplayServerKind::Headless,
            Vec::new(),
            HippocampusTier::VolatileRamOnly,
        );
        let verified_plan = plan_host_execution_with_companion(
            &pci_host,
            None,
            Some("127.0.0.1:18080"),
            None,
            Some(&verdict),
        );
        assert!(matches!(
            verified_plan.compute_plan,
            ComputeBackendPlan::AutoExternalCompanion {
                companion_kind: VerifiedCompanionKind::Ollama,
                ..
            }
        ));
    }
}
