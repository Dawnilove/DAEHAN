#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
/// Declarative `systemd` 24/7 operational contract (`[SRE-M1]`, `[SRE-M3]`, `[SRE-M2]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemdServiceContract {
    pub unit_name: &'static str,
    pub service_type: &'static str,
    pub timeout_start_sec: u32,
    pub watchdog_sec: u32,
    pub start_limit_burst: u32,
    pub start_limit_interval_sec: u32,
    pub limit_nofile: u32,
    pub limit_memlock: &'static str,
    pub oom_score_adjust: i32,
    pub runtime_directory: &'static str,
    pub runtime_directory_mode: &'static str,
    pub cpu_affinity: Option<&'static str>,
}

/// Physical P-core primary threads on `i7-13700K` (`0, 2, 4, 6, 8, 10, 12, 14`; SMT siblings excluded).
pub const SAEBYEOKD_PCORE_AFFINITY: &str = "0 2 4 6 8 10 12 14";

/// Dedicated E-core cluster on `i7-13700K` (`16..=23`) for control-plane & remote gateway isolation.
pub const SAEBYEOK_ECORE_AFFINITY: &str = "16-23";

/// Parses a `systemd` `CPUAffinity=` specification (whitespace-separated integers or `A-B` ranges)
/// into a sorted, deduplicated list of logical CPU indices.
pub fn parse_cpu_affinity_spec(spec: &str) -> Result<Vec<u32>, String> {
    let mut cores = Vec::new();
    for token in spec.split_whitespace() {
        if let Some((start_s, end_s)) = token.split_once('-') {
            let start = start_s
                .parse::<u32>()
                .map_err(|_| format!("invalid CPUAffinity range start '{start_s}' in '{spec}'"))?;
            let end = end_s
                .parse::<u32>()
                .map_err(|_| format!("invalid CPUAffinity range end '{end_s}' in '{spec}'"))?;
            if start > end || end > 255 {
                return Err(format!(
                    "out-of-bounds CPUAffinity range '{token}' in '{spec}'"
                ));
            }
            for c in start..=end {
                cores.push(c);
            }
        } else {
            let cpu = token
                .parse::<u32>()
                .map_err(|_| format!("invalid CPUAffinity CPU index '{token}' in '{spec}'"))?;
            if cpu > 255 {
                return Err(format!("CPU index {cpu} exceeds supported upper bound 255"));
            }
            cores.push(cpu);
        }
    }
    if cores.is_empty() {
        return Err("CPUAffinity specification must not be empty".into());
    }
    cores.sort_unstable();
    cores.dedup();
    Ok(cores)
}

impl SystemdServiceContract {
    pub const fn saebyeokd_contract() -> Self {
        Self {
            unit_name: "saebyeokd.service",
            service_type: "notify",
            timeout_start_sec: 300,
            watchdog_sec: 15,
            start_limit_burst: 5,
            start_limit_interval_sec: 60,
            limit_nofile: 65536,
            limit_memlock: "infinity",
            oom_score_adjust: 300,
            runtime_directory: "saebyeok",
            runtime_directory_mode: "0750",
            cpu_affinity: Some(SAEBYEOKD_PCORE_AFFINITY),
        }
    }

    pub const fn saebyeok_gated_contract() -> Self {
        Self {
            unit_name: "saebyeok-gated.service",
            service_type: "notify",
            timeout_start_sec: 30,
            watchdog_sec: 15,
            start_limit_burst: 5,
            start_limit_interval_sec: 60,
            limit_nofile: 65536,
            limit_memlock: "infinity",
            oom_score_adjust: -200,
            runtime_directory: "saebyeok-gate",
            runtime_directory_mode: "0700",
            cpu_affinity: Some(SAEBYEOK_ECORE_AFFINITY),
        }
    }

    pub const fn saebyeok_gateway_contract() -> Self {
        Self {
            unit_name: "saebyeok-gateway.service",
            service_type: "notify",
            timeout_start_sec: 30,
            watchdog_sec: 15,
            start_limit_burst: 5,
            start_limit_interval_sec: 60,
            limit_nofile: 65536,
            limit_memlock: "infinity",
            oom_score_adjust: 100,
            runtime_directory: "saebyeok-gateway",
            runtime_directory_mode: "0700",
            cpu_affinity: Some(SAEBYEOK_ECORE_AFFINITY),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.service_type != "notify" {
            return Err("Type must be notify".into());
        }
        if self.timeout_start_sec < 30 {
            return Err("TimeoutStartSec must be >= 30".into());
        }
        if self.watchdog_sec == 0 || self.watchdog_sec > 30 {
            return Err("WatchdogSec out of bounds".into());
        }
        if self.limit_nofile < 65536 {
            return Err("LimitNOFILE must be >= 65536".into());
        }
        if self.runtime_directory.contains("shm") || self.runtime_directory.contains("tmp") {
            return Err("RuntimeDirectory must not reside in /dev/shm or /tmp".into());
        }
        if !(-1000..=1000).contains(&self.oom_score_adjust) {
            return Err("OOMScoreAdjust out of Linux kernel bounds (-1000..=1000)".into());
        }
        match self.cpu_affinity {
            Some(spec) => {
                let cores = parse_cpu_affinity_spec(spec)?;
                if (self.unit_name == "saebyeok-gateway.service"
                    || self.unit_name == "saebyeok-gated.service")
                    && !cores.iter().all(|&c| (16..=23).contains(&c))
                {
                    return Err(format!(
                        "{} CPUAffinity '{spec}' must stay within E-cores 16..=23",
                        self.unit_name
                    ));
                }
                if self.unit_name == "saebyeokd.service"
                    && !cores.iter().all(|&c| c <= 15 && c % 2 == 0)
                {
                    return Err(format!(
                        "saebyeokd.service CPUAffinity '{spec}' must pin only physical P-core primary threads (even 0..=14)"
                    ));
                }
            }
            None => {
                if self.unit_name == "saebyeok-gateway.service"
                    || self.unit_name == "saebyeok-gated.service"
                {
                    return Err(format!(
                        "{} requires explicit E-core CPUAffinity (16-23)",
                        self.unit_name
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn render_unit_file(&self) -> String {
        let affinity_line = match self.cpu_affinity {
            Some(aff) => format!("CPUAffinity={aff}\n"),
            None => String::new(),
        };
        format!(
            "[Unit]\nDescription=SAEBYEOK {name}\nStartLimitBurst={burst}\nStartLimitIntervalSec={interval}\n\n\
             [Service]\nType={stype}\n{affinity}TimeoutStartSec={tstart}s\nWatchdogSec={wd}s\nLimitNOFILE={nofile}\nLimitMEMLOCK={memlock}\n\
             OOMScoreAdjust={oom}\nRuntimeDirectory={rdir}\nRuntimeDirectoryMode={rmode}\n\
             IPAddressDeny=any\nIPAddressAllow=127.0.0.1/32\nRestart=on-failure\n",
            name = self.unit_name,
            burst = self.start_limit_burst,
            interval = self.start_limit_interval_sec,
            stype = self.service_type,
            affinity = affinity_line,
            tstart = self.timeout_start_sec,
            wd = self.watchdog_sec,
            nofile = self.limit_nofile,
            memlock = self.limit_memlock,
            oom = self.oom_score_adjust,
            rdir = self.runtime_directory,
            rmode = self.runtime_directory_mode,
        )
    }
}

/// Validates that `saebyeokd` will always be OOM-killed BEFORE isolated rollback gate `saebyeok-gated`.
pub fn validate_dual_daemon_oom_priority() -> Result<(), String> {
    let engine = SystemdServiceContract::saebyeokd_contract();
    let gate = SystemdServiceContract::saebyeok_gated_contract();
    engine.validate()?;
    gate.validate()?;
    if engine.oom_score_adjust <= gate.oom_score_adjust {
        return Err(format!(
            "saebyeokd OOMScoreAdjust ({}) must be strictly higher than saebyeok-gated ({})",
            engine.oom_score_adjust, gate.oom_score_adjust
        ));
    }
    Ok(())
}

/// Validates strict 3-daemon OOM kill hierarchy and P-core / E-core CPU isolation for arbitrary contracts.
pub fn validate_tri_daemon_contracts(
    gate: &SystemdServiceContract,
    gateway: &SystemdServiceContract,
    engine: &SystemdServiceContract,
) -> Result<(), String> {
    gate.validate()?;
    gateway.validate()?;
    engine.validate()?;

    if gate.oom_score_adjust >= gateway.oom_score_adjust {
        return Err(format!(
            "saebyeok-gated OOMScoreAdjust ({}) must be strictly lower than saebyeok-gateway ({})",
            gate.oom_score_adjust, gateway.oom_score_adjust
        ));
    }
    if gateway.oom_score_adjust >= engine.oom_score_adjust {
        return Err(format!(
            "saebyeok-gateway OOMScoreAdjust ({}) must be strictly lower than saebyeokd ({})",
            gateway.oom_score_adjust, engine.oom_score_adjust
        ));
    }

    let gw_spec = gateway
        .cpu_affinity
        .ok_or_else(|| "saebyeok-gateway.service missing CPUAffinity".to_string())?;
    let eng_spec = engine
        .cpu_affinity
        .ok_or_else(|| "saebyeokd.service missing CPUAffinity".to_string())?;
    let gw_cores = parse_cpu_affinity_spec(gw_spec)?;
    let eng_cores = parse_cpu_affinity_spec(eng_spec)?;
    if gw_cores.iter().any(|c| eng_cores.contains(c)) {
        return Err(format!(
            "CPU affinity overlap between saebyeokd ('{eng_spec}') and saebyeok-gateway ('{gw_spec}')"
        ));
    }
    if let Some(gate_spec) = gate.cpu_affinity {
        let gate_cores = parse_cpu_affinity_spec(gate_spec)?;
        if gate_cores.iter().any(|c| eng_cores.contains(c)) {
            return Err(format!(
                "CPU affinity overlap between saebyeokd ('{eng_spec}') and saebyeok-gated ('{gate_spec}')"
            ));
        }
    }
    Ok(())
}

/// Validates canonical 3-daemon OOM hierarchy:
/// `OOMScoreAdjust(saebyeok-gated = -200) < OOMScoreAdjust(saebyeok-gateway = 100) < OOMScoreAdjust(saebyeokd = 300)`.
pub fn validate_tri_daemon_oom_priority() -> Result<(), String> {
    let gate = SystemdServiceContract::saebyeok_gated_contract();
    let gateway = SystemdServiceContract::saebyeok_gateway_contract();
    let engine = SystemdServiceContract::saebyeokd_contract();
    validate_tri_daemon_contracts(&gate, &gateway, &engine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_daemon_backward_compatibility_holds() {
        let engine = SystemdServiceContract::saebyeokd_contract();
        let gate = SystemdServiceContract::saebyeok_gated_contract();
        assert_eq!(engine.unit_name, "saebyeokd.service");
        assert_eq!(engine.oom_score_adjust, 300);
        assert_eq!(gate.unit_name, "saebyeok-gated.service");
        assert_eq!(gate.oom_score_adjust, -200);
        validate_dual_daemon_oom_priority().expect("dual daemon priority must hold");
    }

    #[test]
    fn saebyeok_gateway_contract_enforces_ecore_16_23_and_oom_100() {
        let gw = SystemdServiceContract::saebyeok_gateway_contract();
        assert_eq!(gw.unit_name, "saebyeok-gateway.service");
        assert_eq!(gw.oom_score_adjust, 100);
        assert_eq!(gw.cpu_affinity, Some("16-23"));
        gw.validate().expect("gateway contract must validate");

        let cores = parse_cpu_affinity_spec(gw.cpu_affinity.unwrap()).expect("parse 16-23");
        assert_eq!(cores, vec![16, 17, 18, 19, 20, 21, 22, 23]);

        let rendered = gw.render_unit_file();
        assert!(rendered.contains("OOMScoreAdjust=100"));
        assert!(rendered.contains("CPUAffinity=16-23"));
        assert!(rendered.contains("IPAddressDeny=any"));
        assert!(rendered.contains("IPAddressAllow=127.0.0.1/32"));
    }

    #[test]
    fn tri_daemon_oom_strict_inequality_and_violation_checks() {
        validate_tri_daemon_oom_priority().expect("canonical -200 < 100 < 300 must pass");

        let gate = SystemdServiceContract::saebyeok_gated_contract();
        let gw = SystemdServiceContract::saebyeok_gateway_contract();
        let engine = SystemdServiceContract::saebyeokd_contract();
        assert!(gate.oom_score_adjust < gw.oom_score_adjust);
        assert!(gw.oom_score_adjust < engine.oom_score_adjust);

        let mut bad_gw_low = gw.clone();
        bad_gw_low.oom_score_adjust = gate.oom_score_adjust;
        assert!(validate_tri_daemon_contracts(&gate, &bad_gw_low, &engine).is_err());

        bad_gw_low.oom_score_adjust = gate.oom_score_adjust - 10;
        assert!(validate_tri_daemon_contracts(&gate, &bad_gw_low, &engine).is_err());

        let mut bad_gw_high = gw.clone();
        bad_gw_high.oom_score_adjust = engine.oom_score_adjust;
        assert!(validate_tri_daemon_contracts(&gate, &bad_gw_high, &engine).is_err());

        bad_gw_high.oom_score_adjust = engine.oom_score_adjust + 10;
        assert!(validate_tri_daemon_contracts(&gate, &bad_gw_high, &engine).is_err());
    }

    #[test]
    fn cpu_affinity_isolation_rejects_pcore_on_gateway_or_overlap() {
        assert_eq!(
            parse_cpu_affinity_spec("0 2 4 6 8 10 12 14").unwrap(),
            vec![0, 2, 4, 6, 8, 10, 12, 14]
        );
        assert!(parse_cpu_affinity_spec("").is_err());
        assert!(parse_cpu_affinity_spec("23-16").is_err());
        assert!(parse_cpu_affinity_spec("16-abc").is_err());

        let mut bad_gw = SystemdServiceContract::saebyeok_gateway_contract();
        bad_gw.cpu_affinity = Some("0 16-23");
        assert!(bad_gw.validate().is_err());

        bad_gw.cpu_affinity = None;
        assert!(bad_gw.validate().is_err());

        let mut bad_engine = SystemdServiceContract::saebyeokd_contract();
        bad_engine.cpu_affinity = Some("0 1 2");
        assert!(bad_engine.validate().is_err());
    }
}
