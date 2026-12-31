// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical Linux/Unix sandbox confinement (`SandboxRoot`), `.git` RCE block (`GATE-01`),
//! symlink/hardlink/special-file rejection (`[B3]`), and C11 kernel Landlock ABI v4+ helper
//! verification (`#![forbid(unsafe_code)]`, `0` shell calls).

use std::fs::{self, Metadata};
use std::io::Read;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::cfg::validate_safe_text;
use crate::error::GateError;

/// Protected credential and configuration tokens unconditionally denied by `saebyeok_landlock_exec`.
pub const LANDLOCK_DENIED_TOKENS: &[&str] = &[
    "/.ssh",
    "/.config/saebyeok",
    "tokens.json",
    "tokens.toml",
    "models.toml",
    "health_hmac.key",
    "gate_hmac.key",
    "/.aws",
    "/.gnupg",
    "/.env",
];

/// Verified ABI report returned by `saebyeok_landlock_exec --check-abi`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandlockAbiStatus {
    pub helper_path: PathBuf,
    pub abi_version: u32,
    pub net_tcp_airgap: bool,
}

/// Returns `true` if `seg` is `.git` (case-insensitive, including trailing dots/spaces).
#[inline]
#[must_use]
pub fn is_forbidden_dot_git_segment(seg: &str) -> bool {
    let trimmed = seg.trim_end_matches(['.', ' ']);
    trimmed.eq_ignore_ascii_case(".git")
}

/// Returns `true` if `raw_path` references any Landlock-denied credential/config token or `..`.
#[must_use]
pub fn is_path_denied_by_landlock_policy(raw_path: &str) -> bool {
    if raw_path.is_empty() {
        return true;
    }
    let norm = raw_path.replace('\\', "/").to_ascii_lowercase();
    if norm.contains("..") {
        return true;
    }
    for tok in LANDLOCK_DENIED_TOKENS {
        if norm.contains(tok) {
            return true;
        }
        let bare = tok.trim_start_matches('/');
        if norm == bare || norm.starts_with(&format!("{bare}/")) {
            return true;
        }
    }
    false
}

/// Canonical sandbox root enforcing strict path confinement (`[B3]`):
/// rejects `..`, `.git` (directory or gitfile), `/proc/self/fd`, symlinks, special files,
/// and hardlinks (`nlink > 1`).
#[derive(Debug, Clone)]
pub struct SandboxRoot {
    canonical_root: PathBuf,
}

/// Security metadata extracted from `symlink_metadata` (`lstat`) for confinement checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSecurityInfo {
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
    pub is_special: bool,
    pub nlink: u64,
    pub mode: u32,
}

impl FileSecurityInfo {
    #[must_use]
    pub fn from_metadata(meta: &Metadata) -> Self {
        let ft = meta.file_type();
        let special =
            ft.is_fifo() || ft.is_char_device() || ft.is_block_device() || ft.is_socket();
        Self {
            is_file: ft.is_file(),
            is_dir: ft.is_dir(),
            is_symlink: ft.is_symlink(),
            is_special: special,
            nlink: meta.nlink(),
            mode: meta.mode(),
        }
    }
}

/// Validates extracted security metadata against `[B3]` invariants (rejecting symlinks,
/// special devices/FIFOs/sockets, and hardlinked regular files `nlink > 1`).
pub fn verify_file_security_info(info: FileSecurityInfo, path_hint: &str) -> Result<(), GateError> {
    if info.is_symlink {
        return Err(GateError::ConfinementViolation(format!(
            "symlink forbidden at '{path_hint}'"
        )));
    }
    if info.is_special {
        return Err(GateError::ConfinementViolation(format!(
            "non-regular special file (FIFO/device/socket) forbidden at '{path_hint}'"
        )));
    }
    if info.is_file && info.nlink > 1 {
        return Err(GateError::ConfinementViolation(format!(
            "hardlinked file (nlink={} > 1) forbidden at '{path_hint}'",
            info.nlink
        )));
    }
    Ok(())
}

/// Strips SUID (`0o4000`) and SGID (`0o2000`) bits (`0o6000`) before restoring or creating files.
#[inline]
#[must_use]
pub const fn strip_suid_sgid(mode: u32) -> u32 {
    mode & !0o6000
}

impl SandboxRoot {
    /// Creates and canonicalizes a sandbox root directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, GateError> {
        let p = root.as_ref();
        fs::create_dir_all(p)?;
        let canonical_root = fs::canonicalize(p)?;
        if !canonical_root.is_dir() {
            return Err(GateError::ConfinementViolation(
                "sandbox root is not a directory".into(),
            ));
        }
        Ok(Self { canonical_root })
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.canonical_root
    }

    /// Resolves a relative path strictly beneath `self.canonical_root`.
    /// Rejects `..`, `.git` (case-insensitive), `/proc/self/fd`, symlinks at any component,
    /// special files, and hardlinked regular files (`nlink > 1`).
    pub fn confine_relative(
        &self,
        rel_path: &str,
        allow_missing_leaf: bool,
    ) -> Result<PathBuf, GateError> {
        self.confine_relative_with_nlink_check(rel_path, allow_missing_leaf, None)
    }

    /// Same as `confine_relative`, allowing tests to supply an observed link count in addition
    /// to live `st_nlink` enforcement.
    pub fn confine_relative_with_nlink_check(
        &self,
        rel_path: &str,
        allow_missing_leaf: bool,
        observed_nlink: Option<u64>,
    ) -> Result<PathBuf, GateError> {
        validate_safe_text(rel_path)?;
        if rel_path.is_empty() {
            return Err(GateError::ConfinementViolation(
                "empty relative path".into(),
            ));
        }

        let lower = rel_path.to_ascii_lowercase();
        if lower.contains("/proc/self/fd")
            || lower.contains("/proc/")
            || lower.contains("/dev/fd")
            || rel_path.contains('\\')
            || rel_path.contains(':')
            || rel_path.starts_with('/')
        {
            return Err(GateError::ConfinementViolation(format!(
                "forbidden path syntax or proc/fd escape: '{rel_path}'"
            )));
        }

        let p = Path::new(rel_path);
        let mut cur = self.canonical_root.clone();
        let mut components_seen = 0usize;

        for comp in p.components() {
            match comp {
                Component::Normal(seg) => {
                    let seg_str = seg.to_str().ok_or_else(|| {
                        GateError::ConfinementViolation("non-UTF8 path segment".into())
                    })?;
                    if seg_str.is_empty() || seg_str == "." || seg_str == ".." {
                        return Err(GateError::ConfinementViolation(format!(
                            "illegal segment '{seg_str}'"
                        )));
                    }
                    // GATE-01: Reject `.git` (directory or file-form gitfile, case-insensitive).
                    if is_forbidden_dot_git_segment(seg_str) {
                        return Err(GateError::ConfinementViolation(format!(
                            "forbidden '.git' path component in '{rel_path}'"
                        )));
                    }

                    cur.push(seg);
                    components_seen += 1;

                    match fs::symlink_metadata(&cur) {
                        Ok(meta) => {
                            let mut info = FileSecurityInfo::from_metadata(&meta);
                            if let Some(obs) = observed_nlink {
                                info.nlink = info.nlink.max(obs);
                            }
                            verify_file_security_info(info, rel_path)?;
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if !allow_missing_leaf {
                                return Err(GateError::ConfinementViolation(format!(
                                    "path does not exist inside sandbox: '{rel_path}'"
                                )));
                            }
                        }
                        Err(err) => return Err(GateError::Io(err)),
                    }
                }
                Component::ParentDir => {
                    return Err(GateError::ConfinementViolation(format!(
                        "parent traversal '..' forbidden: '{rel_path}'"
                    )));
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(GateError::ConfinementViolation(format!(
                        "absolute/prefixed path forbidden: '{rel_path}'"
                    )));
                }
                Component::CurDir => {
                    return Err(GateError::ConfinementViolation(format!(
                        "unnormalized '.' segment forbidden: '{rel_path}'"
                    )));
                }
            }
        }

        if components_seen == 0 {
            return Err(GateError::ConfinementViolation(
                "relative path resolved to sandbox root itself".into(),
            ));
        }

        if !cur.starts_with(&self.canonical_root) {
            return Err(GateError::ConfinementViolation(
                "resolved path outside canonical sandbox root".into(),
            ));
        }

        Ok(cur)
    }
}

/// `fsync`s a directory on Unix (`File::open(dir)?.sync_all()`).
pub fn sync_dir(dir: &Path) -> Result<(), GateError> {
    let f = fs::File::open(dir)?;
    f.sync_all()?;
    Ok(())
}

/// Verifies a compiled `saebyeok_landlock_exec` C11 helper binary and queries kernel Landlock ABI.
pub fn probe_landlock_helper_abi(helper_bin: &Path) -> Result<LandlockAbiStatus, GateError> {
    let meta = fs::symlink_metadata(helper_bin).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "Landlock helper '{}' unavailable: {e}",
            helper_bin.display()
        ))
    })?;
    let info = FileSecurityInfo::from_metadata(&meta);
    if info.is_special || (!info.is_file && !info.is_symlink) {
        return Err(GateError::ConfinementViolation(format!(
            "Landlock helper '{}' is not a regular executable",
            helper_bin.display()
        )));
    }
    let helper_canon = fs::canonicalize(helper_bin).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "failed to canonicalize Landlock helper '{}': {e}",
            helper_bin.display()
        ))
    })?;
    if let Some(parent) = helper_canon.parent() {
        if let Ok(pmeta) = fs::metadata(parent) {
            if (pmeta.permissions().mode() & 0o002) != 0 && (pmeta.permissions().mode() & 0o1000) == 0
            {
                return Err(GateError::ConfinementViolation(format!(
                    "refusing Landlock helper in unsticky world-writable directory '{}'",
                    parent.display()
                )));
            }
        }
    }

    let mut child = Command::new(&helper_canon)
        .arg("--check-abi")
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            GateError::ConfinementViolation(format!(
                "failed to spawn Landlock helper '{}' --check-abi: {e}",
                helper_canon.display()
            ))
        })?;

    let out_pipe = child.stdout.take();
    let err_pipe = child.stderr.take();
    let out_h = thread::spawn(move || read_bounded_bytes(out_pipe, 4096));
    let err_h = thread::spawn(move || read_bounded_bytes(err_pipe, 4096));

    let status = wait_child_bounded(&mut child, Duration::from_secs(3))?;
    let out_txt = String::from_utf8_lossy(&out_h.join().unwrap_or_default()).into_owned();
    let err_txt = String::from_utf8_lossy(&err_h.join().unwrap_or_default()).into_owned();

    if !status.success() {
        return Err(GateError::ConfinementViolation(format!(
            "Landlock helper --check-abi failed (code={:?}): {}",
            status.code(),
            err_txt.trim()
        )));
    }

    let mut abi_version: Option<u32> = None;
    let mut net_tcp_airgap = false;
    for tok in out_txt.split_whitespace() {
        if let Some(v) = tok.strip_prefix("SAEBYEOK_LANDLOCK_ABI=") {
            abi_version = v.parse::<u32>().ok();
        } else if let Some(v) = tok.strip_prefix("NET_TCP_AIRGAP=") {
            net_tcp_airgap = v == "1";
        }
    }
    let abi = abi_version.filter(|&a| a >= 1).ok_or_else(|| {
        GateError::ConfinementViolation(format!(
            "unexpected Landlock helper --check-abi output: '{}'",
            out_txt.trim()
        ))
    })?;

    Ok(LandlockAbiStatus {
        helper_path: helper_canon,
        abi_version: abi,
        net_tcp_airgap,
    })
}

fn read_bounded_bytes<R: Read>(pipe: Option<R>, cap: usize) -> Vec<u8> {
    let Some(r) = pipe else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let _ = r.take(cap as u64).read_to_end(&mut buf);
    buf
}

fn wait_child_bounded(
    child: &mut Child,
    timeout: Duration,
) -> Result<std::process::ExitStatus, GateError> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return Ok(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(GateError::ConfinementViolation(
                        "Landlock helper --check-abi timed out".into(),
                    ));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ConfinementViolation(format!(
                    "Landlock helper wait failed: {e}"
                )));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_dot_git_proc_fd_and_hardlinks() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("saebyeok_confine_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let root = SandboxRoot::new(&base).expect("create sandbox");

        assert!(root.confine_relative("../escape.txt", true).is_err());
        assert!(root.confine_relative("a/../../escape.txt", true).is_err());
        assert!(root.confine_relative("/proc/self/fd/3", true).is_err());
        assert!(root.confine_relative(".git/config", true).is_err());
        assert!(root.confine_relative("scratch/x/.GIT/config", true).is_err());
        assert!(root.confine_relative("repo/.git", true).is_err());
        assert!(root.confine_relative("sub/ok.txt", true).is_ok());

        let file_path = root.root().join("regular.txt");
        fs::write(&file_path, b"hello").unwrap();
        assert!(root.confine_relative("regular.txt", false).is_ok());
        assert!(matches!(
            root.confine_relative_with_nlink_check("regular.txt", false, Some(2)),
            Err(GateError::ConfinementViolation(_))
        ));

        assert_eq!(strip_suid_sgid(0o6755), 0o0755);
        assert_eq!(strip_suid_sgid(0o4755), 0o0755);
        assert_eq!(strip_suid_sgid(0o2644), 0o0644);

        for denied in [
            "/tmp/.config/saebyeok/tokens.toml",
            "tokens.json",
            "models.toml",
            "health_hmac.key",
            "~/.ssh/id_ed25519",
        ] {
            assert!(is_path_denied_by_landlock_policy(denied), "must deny {denied}");
        }

        let _ = fs::remove_dir_all(&base);
    }
}
