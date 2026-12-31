// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Read-only `O_NOFOLLOW` state reader for `GET /v1/ros2/state` (`ROLE_READ`) and MCP
//! `saebyeok_ros2_state` (`#![forbid(unsafe_code)]`, `0` external crates, `<= 2 MiB` cap).
//!
//! Reads `%t/saebyeok-ros2/ros2_state.json` (fallback `%t/saebyeok/ros2_state.json`) strictly
//! read-only with `O_NOFOLLOW`, regular-file `fstat`, `<= 2 MiB` ceiling, and JSON syntax check.

use std::env;
use std::io::Read;
use std::path::{Path, PathBuf};

use saebyeok_core::{json_escape_str, validate_json_syntax};

use crate::http_gateway_util::{current_process_euid, open_regular_file_nofollow};

/// Hard Fail-Closed size ceiling for `ros2_state.json` (`2 MiB`).
pub const MAX_ROS2_STATE_BYTES: usize = 2 * 1024 * 1024;

/// Enumerate candidate read-only `ros2_state.json` paths (`%t/saebyeok-ros2/ros2_state.json`
/// first, then `%t/saebyeok/ros2_state.json`). When `override_path` is provided, strictly
/// restricts lookup to that single path.
#[must_use]
pub fn candidate_ros2_state_paths(override_path: Option<&Path>) -> Vec<PathBuf> {
    if let Some(p) = override_path {
        return vec![p.to_path_buf()];
    }
    let mut out = Vec::with_capacity(6);
    if let Some(xdg) = env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from) {
        if !xdg.as_os_str().is_empty() {
            out.push(xdg.join("saebyeok-ros2").join("ros2_state.json"));
            out.push(xdg.join("saebyeok").join("ros2_state.json"));
        }
    }
    if let Some(euid) = current_process_euid() {
        let run_user = PathBuf::from(format!("/run/user/{euid}"));
        let p1 = run_user.join("saebyeok-ros2").join("ros2_state.json");
        let p2 = run_user.join("saebyeok").join("ros2_state.json");
        if !out.contains(&p1) {
            out.push(p1);
        }
        if !out.contains(&p2) {
            out.push(p2);
        }
    }
    out.push(PathBuf::from("/run/saebyeok-ros2/ros2_state.json"));
    out.push(PathBuf::from("/run/saebyeok/ros2_state.json"));
    out
}

/// Read and validate `ros2_state.json` into an HTTP `(status_code, status_text, json_body)` tuple.
#[must_use]
pub fn read_ros2_state_http_response(
    override_path: Option<&Path>,
) -> (u16, &'static str, String) {
    let candidates = candidate_ros2_state_paths(override_path);
    let mut saw_security_violation: Option<String> = None;

    for candidate in &candidates {
        match std::fs::symlink_metadata(candidate) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                saw_security_violation =
                    Some("failed to inspect ROS 2 state file metadata".to_owned());
                break;
            }
            Ok(sym_meta) => {
                if sym_meta.file_type().is_symlink() {
                    return (
                        403,
                        "Forbidden",
                        "{\"error\":{\"code\":\"ros2_state_symlink_forbidden\",\"message\":\"symlink forbidden on ros2_state.json\"}}"
                            .to_owned(),
                    );
                }
            }
        }

        let (file, meta) = match open_regular_file_nofollow(candidate) {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("[saebyeokctl ros2_state rejected] {err}");
                return (
                    403,
                    "Forbidden",
                    "{\"error\":{\"code\":\"ros2_state_confinement_rejected\",\"message\":\"ros2_state.json failed O_NOFOLLOW regular-file verification\"}}"
                        .to_owned(),
                );
            }
        };

        if meta.len() > MAX_ROS2_STATE_BYTES as u64 {
            return (
                503,
                "Service Unavailable",
                format!(
                    "{{\"error\":{{\"code\":\"ros2_state_oversized\",\"message\":\"ros2_state.json exceeds {MAX_ROS2_STATE_BYTES} B limit\"}}}}"
                ),
            );
        }

        let mut buf = Vec::with_capacity((meta.len() as usize).min(65_536));
        if file
            .take((MAX_ROS2_STATE_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .is_err()
        {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_reader_unavailable\",\"message\":\"failed to read ros2_state.json\"}}"
                    .to_owned(),
            );
        }
        if buf.len() > MAX_ROS2_STATE_BYTES {
            return (
                503,
                "Service Unavailable",
                format!(
                    "{{\"error\":{{\"code\":\"ros2_state_oversized\",\"message\":\"ros2_state.json exceeds {MAX_ROS2_STATE_BYTES} B limit\"}}}}"
                ),
            );
        }
        let Ok(text) = String::from_utf8(buf) else {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_state_corrupt\",\"message\":\"ros2_state.json is not valid UTF-8\"}}"
                    .to_owned(),
            );
        };
        let trimmed = text.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') || validate_json_syntax(trimmed).is_err()
        {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_state_corrupt\",\"message\":\"ros2_state.json is not a valid JSON object\"}}"
                    .to_owned(),
            );
        }
        return (200, "OK", trimmed.to_owned());
    }

    if let Some(reason) = saw_security_violation {
        return (
            503,
            "Service Unavailable",
            format!(
                "{{\"error\":{{\"code\":\"ros2_reader_unavailable\",\"message\":{}}}}}",
                json_escape_str(&reason)
            ),
        );
    }

    (
        503,
        "Service Unavailable",
        "{\"error\":{\"code\":\"ros2_reader_unavailable\",\"message\":\"ROS 2 read-only state snapshot is not available (saebyeok-ros2-reader not running)\"}}"
            .to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn ros2_state_reader_enforces_nofollow_2mib_cap_and_503_when_missing() {
        let dir = env::temp_dir().join(format!("saebyeok_ros2_state_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let missing = dir.join("missing.json");
        let (c_miss, _, b_miss) = read_ros2_state_http_response(Some(&missing));
        assert_eq!(c_miss, 503);
        assert!(b_miss.contains("ros2_reader_unavailable"));

        let valid = dir.join("ros2_state.json");
        fs::write(
            &valid,
            r#"{"domain_id":42,"joint_states":{"j1":0.12},"cmd_vel_publishers":0}"#,
        )
        .unwrap();
        let (c_ok, _, b_ok) = read_ros2_state_http_response(Some(&valid));
        assert_eq!(c_ok, 200);
        assert!(b_ok.contains("\"domain_id\":42"));

        #[cfg(unix)]
        {
            let sym = dir.join("sym_ros2.json");
            std::os::unix::fs::symlink(&valid, &sym).unwrap();
            let (c_sym, _, b_sym) = read_ros2_state_http_response(Some(&sym));
            assert_eq!(c_sym, 403);
            assert!(b_sym.contains("symlink"));
        }

        let huge = dir.join("huge.json");
        fs::write(&huge, format!("{{\"pad\":\"{}\"}}", "a".repeat(MAX_ROS2_STATE_BYTES + 16)))
            .unwrap();
        let (c_huge, _, b_huge) = read_ros2_state_http_response(Some(&huge));
        assert_eq!(c_huge, 503);
        assert!(b_huge.contains("ros2_state_oversized"));

        let _ = fs::remove_dir_all(&dir);
    }
}
