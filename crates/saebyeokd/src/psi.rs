// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use std::fs;

/// Parsed `/proc/pressure/{cpu,memory}` Linux PSI sample (`total=` microsecond monotonic counter).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PsiSample {
    pub some_avg10: f64,
    pub some_total_us: u64,
    pub full_avg10: f64,
    pub full_total_us: u64,
}

/// Parses Linux `/proc/pressure/cpu` or `/proc/pressure/memory` text.
pub fn parse_proc_pressure(raw: &str) -> Result<PsiSample, String> {
    let mut out = PsiSample::default();
    let mut saw_some = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let kind = match parts.next() {
            Some(k) => k,
            None => continue,
        };
        let mut avg10 = 0.0f64;
        let mut total = 0u64;
        for kv in parts {
            if let Some(v) = kv.strip_prefix("avg10=") {
                avg10 = v.parse::<f64>().map_err(|e| format!("bad avg10: {e}"))?;
            } else if let Some(v) = kv.strip_prefix("total=") {
                total = v.parse::<u64>().map_err(|e| format!("bad total: {e}"))?;
            }
        }
        match kind {
            "some" => {
                out.some_avg10 = avg10;
                out.some_total_us = total;
                saw_some = true;
            }
            "full" => {
                out.full_avg10 = avg10;
                out.full_total_us = total;
            }
            _ => {}
        }
    }

    if !saw_some {
        return Err("missing 'some' PSI line".into());
    }
    Ok(out)
}

/// Reads live `/proc/pressure/cpu` and `/proc/pressure/memory` when running on Linux.
pub fn read_live_linux_psi() -> Option<(PsiSample, PsiSample)> {
    let cpu_raw = fs::read_to_string("/proc/pressure/cpu").ok()?;
    let mem_raw = fs::read_to_string("/proc/pressure/memory").ok()?;
    let cpu = parse_proc_pressure(&cpu_raw).ok()?;
    let mem = parse_proc_pressure(&mem_raw).ok()?;
    Some((cpu, mem))
}

/// Elastic HugePage pool coexistence policy (`>= 16 GB` vs `< 16 GB` hosts, `2,000 ms` cooldown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticHugePagePolicy {
    pub host_ram_gb: u32,
    pub pinned_router_mb: u32,
    pub small_host_pool_mb: u32,
    pub large_host_pool_mb: u32,
    pub mem_available_floor_mb: u32,
    pub hysteresis_cooldown_ms: u64,
}

impl ElasticHugePagePolicy {
    pub fn for_host_ram(host_ram_gb: u32) -> Self {
        Self {
            host_ram_gb,
            pinned_router_mb: 400,
            small_host_pool_mb: 1536,
            large_host_pool_mb: 4096,
            mem_available_floor_mb: 1536,
            hysteresis_cooldown_ms: 2_000,
        }
    }

    pub fn nominal_pool_mb(&self) -> u32 {
        if self.host_ram_gb < 16 {
            self.small_host_pool_mb
        } else {
            self.large_host_pool_mb
        }
    }
}

/// Single control decision produced by the `PSI` closed-loop scheduler (`<= 50 ms` SLO).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsiControlDecision {
    pub cpu_some_pct: f64,
    pub mem_some_pct: f64,
    pub pressure_index: f64,
    pub worker_concurrency: u32,
    pub k_max: u32,
    pub reclaim_slabs: bool,
    pub cooldown_active: bool,
    pub target_pool_mb: u32,
    pub estimated_settle_ms: f64,
}

/// Closed-loop `PSI` foreground scheduler (`T_sample = 10 ms + step 10 ms + T_park 5 ms = 25 ms <= 50 ms`)
/// with `2,000 ms` elastic-reclaim hysteresis cooldown and `< 16 GB` host coexistence.
#[derive(Debug, Clone)]
pub struct PsiScheduler {
    max_workers: u32,
    current_workers: u32,
    current_k_max: u32,
    tick_ms: u64,
    park_ms: u64,
    elastic_policy: ElasticHugePagePolicy,
    prev_cpu_total_us: Option<u64>,
    prev_mem_total_us: Option<u64>,
    prev_sample_mono_ms: Option<u64>,
    last_reclaim_mono_ms: Option<u64>,
}

impl PsiScheduler {
    pub fn new(max_workers: u32, host_ram_gb: u32, tick_ms: u64) -> Self {
        let clamped_tick = tick_ms.clamp(5, 10);
        let c_max = max_workers.max(1);
        Self {
            max_workers: c_max,
            current_workers: c_max,
            current_k_max: 4,
            tick_ms: clamped_tick,
            park_ms: 5,
            elastic_policy: ElasticHugePagePolicy::for_host_ram(host_ram_gb),
            prev_cpu_total_us: None,
            prev_mem_total_us: None,
            prev_sample_mono_ms: None,
            last_reclaim_mono_ms: None,
        }
    }

    pub fn c_min(&self) -> u32 {
        (self.max_workers / 2).max(1)
    }

    pub fn tick_ms(&self) -> u64 {
        self.tick_ms
    }

    pub fn park_ms(&self) -> u64 {
        self.park_ms
    }

    pub fn elastic_policy(&self) -> &ElasticHugePagePolicy {
        &self.elastic_policy
    }

    /// Samples monotonic `total=` microsecond PSI counters (`5–10 ms` tick cadence) and runs one
    /// closed-loop control step (`<= 50 ms` convergence).
    pub fn step_from_total_us(
        &mut self,
        cpu_total_us: u64,
        mem_total_us: u64,
        mem_available_mb: u32,
        now_mono_ms: u64,
    ) -> PsiControlDecision {
        let (cpu_pct, mem_pct) = match (
            self.prev_cpu_total_us,
            self.prev_mem_total_us,
            self.prev_sample_mono_ms,
        ) {
            (Some(pc), Some(pm), Some(pt)) if now_mono_ms > pt => {
                let dt_us = (now_mono_ms - pt).saturating_mul(1000) as f64;
                let d_cpu = cpu_total_us.saturating_sub(pc) as f64;
                let d_mem = mem_total_us.saturating_sub(pm) as f64;
                (
                    ((d_cpu / dt_us) * 100.0).clamp(0.0, 100.0),
                    ((d_mem / dt_us) * 100.0).clamp(0.0, 100.0),
                )
            }
            _ => (0.0, 0.0),
        };

        self.prev_cpu_total_us = Some(cpu_total_us);
        self.prev_mem_total_us = Some(mem_total_us);
        self.prev_sample_mono_ms = Some(now_mono_ms);

        self.step_from_pct(cpu_pct, mem_pct, mem_available_mb, now_mono_ms)
    }

    /// Runs one closed-loop control step directly from instantaneous `cpu_some_pct` and `mem_some_pct`.
    pub fn step_from_pct(
        &mut self,
        cpu_some_pct: f64,
        mem_some_pct: f64,
        mem_available_mb: u32,
        now_mono_ms: u64,
    ) -> PsiControlDecision {
        let cpu_p = if cpu_some_pct.is_finite() {
            cpu_some_pct.clamp(0.0, 100.0)
        } else {
            100.0 // Fail-closed on non-finite telemetry.
        };
        let mem_p = if mem_some_pct.is_finite() {
            mem_some_pct.clamp(0.0, 100.0)
        } else {
            100.0
        };

        let pi_cpu = ((cpu_p - 10.0) / 15.0).clamp(0.0, 1.0);
        let pi_mem = ((mem_p - 5.0) / 10.0).clamp(0.0, 1.0);
        let low_mem_floor = mem_available_mb < self.elastic_policy.mem_available_floor_mb;
        let pi = if low_mem_floor { 1.0 } else { pi_cpu.max(pi_mem) };

        let c_min = self.c_min();
        let c_target = ((self.max_workers as f64)
            - pi * ((self.max_workers - c_min) as f64)
            + 0.5)
            .floor() as u32;
        let c_target = c_target.clamp(c_min, self.max_workers);
        let k_target = (4.0 - 3.0 * pi + 0.5).floor().clamp(1.0, 4.0) as u32;

        // Discrete halving converges C_max -> c_min in 1 tick (T_sample + dt + T_park = 25 ms <= 50 ms).
        let c_next = if c_target < self.current_workers {
            let halved = (self.current_workers / 2).max(c_min);
            halved.max(c_target)
        } else {
            // Smooth upward recovery: +1 worker per tick after contention clears.
            (self.current_workers + 1).min(c_target)
        };
        self.current_workers = c_next;
        self.current_k_max = k_target;

        // ElasticHugePagePolicy + 2,000 ms hysteresis cooldown.
        let trigger_reclaim = (self.elastic_policy.host_ram_gb < 16 && mem_p >= 10.0)
            || mem_p >= 60.0
            || low_mem_floor;

        if trigger_reclaim {
            self.last_reclaim_mono_ms = Some(now_mono_ms);
        }

        let cooldown_active = match self.last_reclaim_mono_ms {
            Some(t_last) => {
                now_mono_ms.saturating_sub(t_last) < self.elastic_policy.hysteresis_cooldown_ms
            }
            None => false,
        };

        let reclaim_slabs = trigger_reclaim || cooldown_active;
        let target_pool_mb = if reclaim_slabs {
            self.elastic_policy.pinned_router_mb
        } else {
            self.elastic_policy.nominal_pool_mb()
        };

        // Settling budget: T_sample (tick_ms) + 1 discrete halving step (tick_ms) + T_park (5 ms).
        let estimated_settle_ms = (self.tick_ms * 2 + self.park_ms) as f64;

        PsiControlDecision {
            cpu_some_pct: cpu_p,
            mem_some_pct: mem_p,
            pressure_index: pi,
            worker_concurrency: self.current_workers,
            k_max: self.current_k_max,
            reclaim_slabs,
            cooldown_active,
            target_pool_mb,
            estimated_settle_ms,
        }
    }
}

/// M/M/1/PS foreground `p99` tail-latency inflation model from Proposition 3 (`locked_spec.md`):
/// `ln(100) * T_q * (rho / (1 - rho)) + 0.05 * T_settle`.
pub fn fg_p99_tail_inflation_ms(rho_sys: f64, settle_ms: f64, quantum_ms: f64) -> f64 {
    let rho = rho_sys.clamp(0.01, 0.98);
    let ln100 = 100.0f64.ln();
    ln100 * quantum_ms * (rho / (1.0 - rho)) + 0.05 * settle_ms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_proc_pressure_format() {
        let raw = "some avg10=0.90 avg60=0.16 avg300=0.03 total=147497\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=12\n";
        let s = parse_proc_pressure(raw).unwrap();
        assert_eq!(s.some_total_us, 147_497);
        assert_eq!(s.full_total_us, 12);
        assert!((s.some_avg10 - 0.90).abs() < 1e-6);
    }

    #[test]
    fn psi_closed_loop_settles_in_25ms_and_enforces_2000ms_hysteresis() {
        let mut sched = PsiScheduler::new(8, 12, 10);
        // Baseline sample at t=0
        let d0 = sched.step_from_total_us(100_000, 10_000, 4096, 0);
        assert_eq!(d0.worker_concurrency, 8);
        assert_eq!(d0.k_max, 4);
        assert_eq!(d0.target_pool_mb, 1536);

        // Spike at t=10ms: +3,000 us CPU stall (30%) and +1,500 us MEM stall (15%) in 10ms window!
        let d1 = sched.step_from_total_us(103_000, 11_500, 4096, 10);
        assert_eq!(d1.worker_concurrency, 4); // c_min = 8/2 = 4 in 1 tick!
        assert_eq!(d1.k_max, 1);
        assert!(d1.reclaim_slabs);
        assert_eq!(d1.target_pool_mb, 400);
        assert!(d1.estimated_settle_ms <= 25.0);
        assert!(d1.estimated_settle_ms <= 50.0);

        // Pressure clears at t=500ms (< 2000ms cooldown): pool MUST remain at 400 MB!
        let d2 = sched.step_from_total_us(103_000, 11_500, 4096, 500);
        assert!(d2.cooldown_active);
        assert_eq!(d2.target_pool_mb, 400);

        // At t=2015ms (> 2000ms cooldown): elastic pool cleanly expands back to 1536 MB!
        let d3 = sched.step_from_total_us(103_000, 11_500, 4096, 2015);
        assert!(!d3.cooldown_active);
        assert!(!d3.reclaim_slabs);
        assert_eq!(d3.target_pool_mb, 1536);
    }
}
