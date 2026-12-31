// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical SAEBYEOK network port, reserved coexisting service port, and ROS 2 domain ID
//! contracts (`0` unsafe, `0` OS I/O, `0` external crates).

/// Default loopback bind port for the `saebyeok-gateway` OpenAI-compatible HTTP server (`18080`).
pub const DEFAULT_OPENAI_GATEWAY_PORT: u16 = 18080;

/// Default port for the `saebyeok-edge` `L3` real-time edge vision bridge (`8444`).
pub const DEFAULT_NOVA_L3_EDGE_PORT: u16 = 8444;

/// Reserved coexisting workstation ports that MUST NEVER be bound or probed by SAEBYEOK:
/// - `8080`: reserved local HTTP web / digital-twin service
/// - `8443`: reserved local HTTPS robot gateway service
/// - `7447`: reserved DDS / router transport port
/// - `18765`: reserved auxiliary robotics telemetry port
pub const FORBIDDEN_BIND_PORTS: [u16; 4] = [8080, 8443, 7447, 18765];

/// Standard default ROS 2 `ROS_DOMAIN_ID` (`0`; override per deployment via `ROS_DOMAIN_ID` env).
pub const ROS2_STATION_DOMAIN_ID: u16 = 0;

/// Returns `true` iff `port` is non-zero and not reserved in [`FORBIDDEN_BIND_PORTS`].
#[must_use]
pub const fn is_bind_port_allowed(port: u16) -> bool {
    if port == 0 {
        return false;
    }
    let mut i = 0usize;
    while i < FORBIDDEN_BIND_PORTS.len() {
        if port == FORBIDDEN_BIND_PORTS[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_ports_and_forbidden_guard() {
        assert_eq!(DEFAULT_OPENAI_GATEWAY_PORT, 18080);
        assert_eq!(DEFAULT_NOVA_L3_EDGE_PORT, 8444);
        assert_eq!(ROS2_STATION_DOMAIN_ID, 0);
        assert!(is_bind_port_allowed(DEFAULT_OPENAI_GATEWAY_PORT));
        assert!(is_bind_port_allowed(DEFAULT_NOVA_L3_EDGE_PORT));
        assert!(!is_bind_port_allowed(0));
        for &forbidden in &FORBIDDEN_BIND_PORTS {
            assert!(!is_bind_port_allowed(forbidden));
        }
    }
}
