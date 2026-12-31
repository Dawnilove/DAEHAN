// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Deterministic CFG `ActionPacket` validator (`[B2]`, `[N3]`, Proposition 4) with normalized
//! segment-level `/proc/*/fd` & `/dev/fd` blocking, versioned interpreter stem matching, and
//! C0/C1/zero-width/Bidi Unicode control guards (`0` unsafe, `0` OS I/O).

use core::fmt;

use saebyeok_contract::{ActionPacket, SafeExecSpec};

/// Maximum scratch write payload size (`16 MiB`).
pub const MAX_SCRATCH_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Maximum file mutation payload size (`16 MiB`).
pub const MAX_MUTATE_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

const BANNED_SHELL_SUBSTRS: &[&str] = &[
    "`", "$(", ";", "|", "&", ">", "<", "${", "$IFS", "\0", "\r", "\n",
];

const BANNED_SHELL_BINARIES: &[&str] = &[
    "sh",
    "bash",
    "dash",
    "zsh",
    "fish",
    "csh",
    "tcsh",
    "ksh",
    "ash",
    "busybox",
    "cmd",
    "powershell",
    "pwsh",
    "python",
    "python2",
    "python3",
    "perl",
    "ruby",
    "node",
    "nodejs",
    "deno",
    "bun",
    "php",
    "lua",
    "awk",
    "gawk",
    "mawk",
    "nawk",
    "sed",
    "systemctl",
    "env",
    "find",
    "tar",
    "xargs",
    "sudo",
    "su",
    "pkexec",
    "doas",
];

/// Fail-closed validation errors emitted by [`validate_action_packet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfgValidationError {
    EmptyField { field: &'static str },
    LeadingDash { field: &'static str },
    AbsolutePathForbidden { field: &'static str },
    PathTraversal { field: &'static str },
    ProcSelfFdForbidden { field: &'static str },
    ControlCharForbidden { field: &'static str },
    UnicodeBidiOverride { field: &'static str, codepoint: u32 },
    ShellMetacharacter { field: &'static str, token: &'static str },
    ShellBinaryForbidden { field: &'static str, binary: &'static str },
    InvalidRevHex { rev: String },
    InvalidDbusIdentifier { field: &'static str },
    PayloadTooLarge { field: &'static str, size: usize, max: usize },
}

impl fmt::Display for CfgValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField { field } => write!(f, "field '{field}' must not be empty"),
            Self::LeadingDash { field } => write!(f, "field '{field}' must not start with '-'"),
            Self::AbsolutePathForbidden { field } => {
                write!(f, "field '{field}' must be a relative path")
            }
            Self::PathTraversal { field } => {
                write!(f, "field '{field}' contains forbidden '..' path segment")
            }
            Self::ProcSelfFdForbidden { field } => {
                write!(f, "field '{field}' references forbidden /proc/*/fd or /dev/fd path")
            }
            Self::ControlCharForbidden { field } => {
                write!(f, "field '{field}' contains forbidden control character")
            }
            Self::UnicodeBidiOverride { field, codepoint } => {
                write!(
                    f,
                    "field '{field}' contains forbidden Unicode Bidi override U+{codepoint:04X}"
                )
            }
            Self::ShellMetacharacter { field, token } => {
                write!(f, "field '{field}' contains forbidden shell metacharacter '{token}'")
            }
            Self::ShellBinaryForbidden { field, binary } => {
                write!(
                    f,
                    "field '{field}' references forbidden shell/interpreter binary '{binary}'"
                )
            }
            Self::InvalidRevHex { rev } => {
                write!(
                    f,
                    "invalid git revision hex '{rev}' (must be 4..=64 ASCII hex chars)"
                )
            }
            Self::InvalidDbusIdentifier { field } => {
                write!(f, "invalid D-Bus identifier in field '{field}'")
            }
            Self::PayloadTooLarge { field, size, max } => {
                write!(f, "field '{field}' payload size {size} exceeds limit {max}")
            }
        }
    }
}

impl std::error::Error for CfgValidationError {}

fn is_bidi_override(ch: char) -> bool {
    let cp = ch as u32;
    (0x202A..=0x202E).contains(&cp) || (0x2066..=0x2069).contains(&cp)
}

fn is_forbidden_control_or_invisible(ch: char) -> bool {
    let cp = ch as u32;
    cp < 0x20
        || cp == 0x7F
        || (0x0080..=0x009F).contains(&cp)
        || (0x200B..=0x200F).contains(&cp)
        || cp == 0xFEFF
}

fn has_forbidden_fd_path_segments(token: &str) -> bool {
    let mut segs: [&str; 8] = [""; 8];
    let mut n = 0usize;
    for raw_seg in token.split(['/', '\\']) {
        if raw_seg.is_empty() || raw_seg == "." {
            continue;
        }
        if n < segs.len() {
            segs[n] = raw_seg;
            n += 1;
        }
    }
    for i in 0..n {
        if segs[i].eq_ignore_ascii_case("proc")
            && i + 2 < n
            && (segs[i + 2].eq_ignore_ascii_case("fd")
                || segs[i + 2].eq_ignore_ascii_case("fdinfo"))
        {
            return true;
        }
        if segs[i].eq_ignore_ascii_case("dev")
            && i + 1 < n
            && (segs[i + 1].eq_ignore_ascii_case("fd")
                || segs[i + 1].eq_ignore_ascii_case("stdin")
                || segs[i + 1].eq_ignore_ascii_case("stdout")
                || segs[i + 1].eq_ignore_ascii_case("stderr"))
        {
            return true;
        }
    }
    false
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

fn is_version_tail(tail: &str) -> bool {
    !tail.is_empty()
        && tail
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-' || b == b'_')
}

fn match_banned_binary_name(candidate: &str) -> Option<&'static str> {
    let stem = if candidate.len() > 4
        && candidate.as_bytes()[candidate.len() - 4..].eq_ignore_ascii_case(b".exe")
    {
        &candidate[..candidate.len() - 4]
    } else {
        candidate
    };
    for &banned in BANNED_SHELL_BINARIES {
        if stem.eq_ignore_ascii_case(banned) {
            return Some(banned);
        }
    }
    // Versioned interpreter aliases: python3.12, python2.7, perl5.38, ruby3.2, php8.3, lua5.4
    for &(prefix, canonical) in &[
        ("python", "python"),
        ("perl", "perl"),
        ("ruby", "ruby"),
        ("php", "php"),
        ("lua", "lua"),
    ] {
        if starts_with_ignore_ascii_case(stem, prefix) && is_version_tail(&stem[prefix.len()..]) {
            return Some(canonical);
        }
    }
    if stem.len() > 3 && stem.as_bytes()[stem.len() - 3..].eq_ignore_ascii_case(b"awk") {
        return Some("awk");
    }
    None
}

fn check_common_text(field: &'static str, value: &str) -> Result<(), CfgValidationError> {
    for ch in value.chars() {
        if is_bidi_override(ch) {
            return Err(CfgValidationError::UnicodeBidiOverride {
                field,
                codepoint: ch as u32,
            });
        }
        if is_forbidden_control_or_invisible(ch) {
            return Err(CfgValidationError::ControlCharForbidden { field });
        }
    }
    for &tok in BANNED_SHELL_SUBSTRS {
        if value.contains(tok) {
            return Err(CfgValidationError::ShellMetacharacter { field, token: tok });
        }
    }
    for seg in value.split(['/', '\\']) {
        if seg == ".." {
            return Err(CfgValidationError::PathTraversal { field });
        }
    }
    if has_forbidden_fd_path_segments(value)
        || value.split_whitespace().any(has_forbidden_fd_path_segments)
    {
        return Err(CfgValidationError::ProcSelfFdForbidden { field });
    }
    check_banned_binary(field, value)?;
    Ok(())
}

fn check_banned_binary(field: &'static str, value: &str) -> Result<(), CfgValidationError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let first_tok = trimmed.split_whitespace().next().unwrap_or(trimmed);
    let basename = first_tok.rsplit(['/', '\\']).next().unwrap_or(first_tok);
    if let Some(banned) = match_banned_binary_name(basename) {
        return Err(CfgValidationError::ShellBinaryForbidden {
            field,
            binary: banned,
        });
    }
    let full_basename = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    if let Some(banned) = match_banned_binary_name(full_basename) {
        return Err(CfgValidationError::ShellBinaryForbidden {
            field,
            binary: banned,
        });
    }
    Ok(())
}

fn is_absolute_or_drive_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return true;
    }
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn validate_relative_path(field: &'static str, path: &str) -> Result<(), CfgValidationError> {
    if path.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    if path.starts_with('-') {
        return Err(CfgValidationError::LeadingDash { field });
    }
    if is_absolute_or_drive_path(path) {
        return Err(CfgValidationError::AbsolutePathForbidden { field });
    }
    check_common_text(field, path)
}

fn validate_path_any(field: &'static str, path: &str) -> Result<(), CfgValidationError> {
    if path.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    if path.starts_with('-') {
        return Err(CfgValidationError::LeadingDash { field });
    }
    check_common_text(field, path)
}

fn validate_dbus_bus_name(field: &'static str, name: &str) -> Result<(), CfgValidationError> {
    if name.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    if name.starts_with('-') {
        return Err(CfgValidationError::LeadingDash { field });
    }
    check_common_text(field, name)?;
    if !name.contains('.')
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
    {
        return Err(CfgValidationError::InvalidDbusIdentifier { field });
    }
    Ok(())
}

fn validate_dbus_object_path(field: &'static str, path: &str) -> Result<(), CfgValidationError> {
    if path.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    check_common_text(field, path)?;
    if !path.starts_with('/')
        || path.contains("//")
        || !path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'/' || b == b'_')
    {
        return Err(CfgValidationError::InvalidDbusIdentifier { field });
    }
    Ok(())
}

fn validate_dbus_method(field: &'static str, method: &str) -> Result<(), CfgValidationError> {
    if method.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    check_common_text(field, method)?;
    let bytes = method.as_bytes();
    if bytes[0].is_ascii_digit()
        || !bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(CfgValidationError::InvalidDbusIdentifier { field });
    }
    Ok(())
}

/// Deterministic fail-closed CFG validator for [`ActionPacket`].
pub fn validate_action_packet(packet: &ActionPacket) -> Result<(), CfgValidationError> {
    match packet {
        ActionPacket::ReadTelemetry { target } => validate_path_any("target", target),
        ActionPacket::ScratchWrite { rel_path, content } => {
            validate_relative_path("rel_path", rel_path)?;
            if content.len() > MAX_SCRATCH_PAYLOAD_BYTES {
                return Err(CfgValidationError::PayloadTooLarge {
                    field: "content",
                    size: content.len(),
                    max: MAX_SCRATCH_PAYLOAD_BYTES,
                });
            }
            Ok(())
        }
        ActionPacket::MutateFiles {
            target_path,
            content,
            ..
        } => {
            validate_path_any("target_path", target_path)?;
            if content.len() > MAX_MUTATE_PAYLOAD_BYTES {
                return Err(CfgValidationError::PayloadTooLarge {
                    field: "content",
                    size: content.len(),
                    max: MAX_MUTATE_PAYLOAD_BYTES,
                });
            }
            Ok(())
        }
        ActionPacket::ExecDirectSpec { spec } => match spec {
            SafeExecSpec::GitStatus { repo_rel } => validate_relative_path("repo_rel", repo_rel),
            SafeExecSpec::GitDiff { repo_rel, rev_hex } => {
                validate_relative_path("repo_rel", repo_rel)?;
                if rev_hex.len() < 4
                    || rev_hex.len() > 64
                    || !rev_hex.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(CfgValidationError::InvalidRevHex {
                        rev: rev_hex.clone(),
                    });
                }
                Ok(())
            }
            SafeExecSpec::DfLocal | SafeExecSpec::UnameKernel => Ok(()),
        },
        ActionPacket::DbusCall {
            destination,
            object_path,
            interface,
            method,
            args,
        } => {
            validate_dbus_bus_name("destination", destination)?;
            validate_dbus_object_path("object_path", object_path)?;
            validate_dbus_bus_name("interface", interface)?;
            validate_dbus_method("method", method)?;
            for arg in args {
                check_common_text("args", arg)?;
            }
            Ok(())
        }
        ActionPacket::AtSpiQuery {
            app_name,
            role_filter,
        } => {
            if app_name.is_empty() {
                return Err(CfgValidationError::EmptyField { field: "app_name" });
            }
            if app_name.starts_with('-') {
                return Err(CfgValidationError::LeadingDash { field: "app_name" });
            }
            check_common_text("app_name", app_name)?;
            if !role_filter.is_empty() {
                check_common_text("role_filter", role_filter)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_packets_accepted() {
        assert!(validate_action_packet(&ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::GitStatus {
                repo_rel: "crates/saebyeok-core".to_string(),
            },
        })
        .is_ok());

        assert!(validate_action_packet(&ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::GitDiff {
                repo_rel: "crates/saebyeok-slab".to_string(),
                rev_hex: "deadbeef0123".to_string(),
            },
        })
        .is_ok());

        assert!(validate_action_packet(&ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::DfLocal,
        })
        .is_ok());

        assert!(validate_action_packet(&ActionPacket::DbusCall {
            destination: "org.freedesktop.systemd1".to_string(),
            object_path: "/org/freedesktop/systemd1".to_string(),
            interface: "org.freedesktop.systemd1.Manager".to_string(),
            method: "GetUnit".to_string(),
            args: vec!["saebyeokd.service".to_string()],
        })
        .is_ok());
    }

    #[test]
    fn test_adversarial_packets_rejected() {
        assert!(matches!(
            validate_action_packet(&ActionPacket::ExecDirectSpec {
                spec: SafeExecSpec::GitStatus {
                    repo_rel: "-c core.sshCommand=sh".to_string(),
                },
            }),
            Err(CfgValidationError::LeadingDash { .. })
        ));

        assert!(matches!(
            validate_action_packet(&ActionPacket::MutateFiles {
                target_path: "../../etc/passwd".to_string(),
                content: vec![],
                create_if_missing: false,
            }),
            Err(CfgValidationError::PathTraversal { .. })
        ));

        // Segment-normalized /proc/*/fd and /dev/fd escapes (double slashes, PID, relative)
        for fd_escape in [
            "/proc/self/fd/3",
            "/proc//self//fd/3",
            "/proc/12345/fd/0",
            "proc/self/fd/1",
            "/dev/fd/2",
            "dev/stdin",
        ] {
            assert!(
                matches!(
                    validate_action_packet(&ActionPacket::ReadTelemetry {
                        target: fd_escape.to_string(),
                    }),
                    Err(CfgValidationError::ProcSelfFdForbidden { .. })
                ),
                "expected fd escape rejection for {fd_escape}"
            );
        }

        // Unicode Bidi override + C1 control + zero-width/BOM
        assert!(matches!(
            validate_action_packet(&ActionPacket::MutateFiles {
                target_path: "sandbox/\u{202e}evil.txt".to_string(),
                content: vec![],
                create_if_missing: true,
            }),
            Err(CfgValidationError::UnicodeBidiOverride {
                codepoint: 0x202E,
                ..
            })
        ));
        assert!(matches!(
            validate_action_packet(&ActionPacket::ScratchWrite {
                rel_path: "notes/\u{2066}spoof.txt".to_string(),
                content: vec![],
            }),
            Err(CfgValidationError::UnicodeBidiOverride {
                codepoint: 0x2066,
                ..
            })
        ));
        for invis in ["notes/\u{0085}nel.txt", "notes/\u{200B}zwsp.txt", "\u{FEFF}bom.txt"] {
            assert!(
                matches!(
                    validate_action_packet(&ActionPacket::ScratchWrite {
                        rel_path: invis.to_string(),
                        content: vec![],
                    }),
                    Err(CfgValidationError::ControlCharForbidden { .. })
                ),
                "expected invisible/C1 rejection for {invis:?}"
            );
        }

        for payload in [
            "a;id",
            "a|cat",
            "a&bg",
            "$(whoami)",
            "`id`",
            "${IFS}x",
            "$IFS",
            "a>out",
            "a<in",
            "bad\0null",
            "bad\nline",
            "bad\rcr",
        ] {
            assert!(
                validate_action_packet(&ActionPacket::ReadTelemetry {
                    target: payload.to_string(),
                })
                .is_err(),
                "payload should have been rejected: {payload:?}"
            );
        }

        // Banned shell + versioned interpreter binaries
        for bin in [
            "/usr/bin/bash",
            "bash -i",
            "python3",
            "/usr/bin/python3.12",
            "perl5.38",
            "gawk",
            "busybox",
            "deno",
            "bun",
            "lua5.4",
            "nodejs",
            "/bin/sh",
            "systemctl",
        ] {
            assert!(
                validate_action_packet(&ActionPacket::ReadTelemetry {
                    target: bin.to_string(),
                })
                .is_err(),
                "binary should have been rejected: {bin:?}"
            );
        }
    }
}
