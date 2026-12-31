// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Bounded snapshot storage drivers (`AtomicCowDirDriver`), dual `ENOSPC`/inode guard,
//! RAII `StagingCleanupGuard`, CSPRNG `O_EXCL | O_NOFOLLOW` `0600` atomic file replacement
//! preserving existing file permissions on `mode: None`, and reverse-order snapshot restoration.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::confinement::{
    strip_suid_sgid, sync_dir, verify_file_security_info, FileSecurityInfo, SandboxRoot,
};
use crate::crypto::{fill_os_random, sha256, to_hex};
use crate::error::GateError;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const O_NOFOLLOW_FLAG: i32 = 0o400_000;
#[cfg(not(target_os = "linux"))]
const O_NOFOLLOW_FLAG: i32 = 0x0100;

/// Default bounded snapshot ring capacity (`[M3]`, `[SRE-B3]`).
pub const DEFAULT_MAX_SNAPSHOTS: usize = 32;
/// Maximum operator-pinned snapshots permitted within the ring.
pub const DEFAULT_MAX_PINNED_SNAPSHOTS: usize = 8;
/// Default cumulative snapshot byte cap (`256 MiB`).
pub const DEFAULT_MAX_SNAPSHOT_BYTES: u64 = 256 * 1024 * 1024;
/// Minimum required post-snapshot free byte and free inode percentage (`10%`).
pub const MIN_FREE_PCT: f64 = 10.0;

/// Validates that a recorded snapshot `backup_file_name` is a single safe basename.
#[must_use]
pub fn is_safe_backup_basename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && !name.contains("..")
}

/// Snapshot of filesystem free bytes and free inodes (from `statvfs` or injected telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskQuotaSnapshot {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub total_inodes: u64,
    pub free_inodes: u64,
}

impl DiskQuotaSnapshot {
    #[must_use]
    pub fn healthy_default() -> Self {
        Self {
            total_bytes: 100 * 1024 * 1024 * 1024,
            free_bytes: 60 * 1024 * 1024 * 1024,
            total_inodes: 4_000_000,
            free_inodes: 3_500_000,
        }
    }
}

/// Bounded ring & dual `ENOSPC`/inode quota configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuotaPolicy {
    pub max_snapshots: usize,
    pub max_pinned_snapshots: usize,
    pub max_cumulative_snapshot_bytes: u64,
    pub min_free_bytes_pct: f64,
    pub min_free_inodes_pct: f64,
}

impl Default for QuotaPolicy {
    fn default() -> Self {
        Self {
            max_snapshots: DEFAULT_MAX_SNAPSHOTS,
            max_pinned_snapshots: DEFAULT_MAX_PINNED_SNAPSHOTS,
            max_cumulative_snapshot_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
            min_free_bytes_pct: MIN_FREE_PCT,
            min_free_inodes_pct: MIN_FREE_PCT,
        }
    }
}

/// Dual `ENOSPC`/inode + cumulative snapshot byte guard (`[SRE-B3]`, `[SRE-M4]`).
pub fn check_enospc_and_inode_guard(
    quota: &DiskQuotaSnapshot,
    current_snapshot_bytes: u64,
    projected_delta_bytes: u64,
    projected_delta_inodes: u64,
    policy: &QuotaPolicy,
) -> Result<(), GateError> {
    let new_cum = current_snapshot_bytes.saturating_add(projected_delta_bytes);
    if new_cum > policy.max_cumulative_snapshot_bytes {
        return Err(GateError::NoSpace(format!(
            "cumulative snapshot bytes {new_cum} exceeds cap {}",
            policy.max_cumulative_snapshot_bytes
        )));
    }

    if quota.total_bytes == 0 || quota.total_inodes == 0 {
        return Err(GateError::NoSpace(
            "invalid zero total_bytes/total_inodes statvfs telemetry".into(),
        ));
    }

    let proj_free_bytes = quota.free_bytes.saturating_sub(projected_delta_bytes);
    let free_bytes_pct = (proj_free_bytes as f64 / quota.total_bytes as f64) * 100.0;
    if free_bytes_pct < policy.min_free_bytes_pct {
        return Err(GateError::NoSpace(format!(
            "projected free disk bytes {free_bytes_pct:.2}% < {:.2}% threshold",
            policy.min_free_bytes_pct
        )));
    }

    let proj_free_inodes = quota.free_inodes.saturating_sub(projected_delta_inodes);
    let free_inodes_pct = (proj_free_inodes as f64 / quota.total_inodes as f64) * 100.0;
    if free_inodes_pct < policy.min_free_inodes_pct {
        return Err(GateError::NoSpace(format!(
            "projected free disk inodes {free_inodes_pct:.2}% < {:.2}% threshold",
            policy.min_free_inodes_pct
        )));
    }

    Ok(())
}

/// RAII staging cleanup guard (`[SRE-M4]`): automatically removes unfinished staging directories
/// or temporary files if an error aborts before `.commit_keep()`.
pub struct StagingCleanupGuard {
    path: Option<PathBuf>,
}

impl StagingCleanupGuard {
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    pub fn commit_keep(&mut self) {
        self.path = None;
    }

    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.path.is_some()
    }
}

impl Drop for StagingCleanupGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if meta.file_type().is_dir() {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

/// Storage fallback ladder (`L0` portability contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageDriverKind {
    Btrfs,
    Zfs,
    OverlayFs,
    AtomicCowDir,
}

/// Host filesystem capabilities used to select the storage driver cleanly without failing boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostStorageCaps {
    pub btrfs_root_with_subvol_caps: bool,
    pub btrfs_qgroups_disabled: bool,
    pub zfs_dataset_available: bool,
    pub overlayfs_local_ext4_or_btrfs: bool,
    pub apparmor_allows_userns_overlay: bool,
}

impl HostStorageCaps {
    #[must_use]
    pub fn select_driver(&self) -> StorageDriverKind {
        if self.btrfs_root_with_subvol_caps && self.btrfs_qgroups_disabled {
            StorageDriverKind::Btrfs
        } else if self.zfs_dataset_available {
            StorageDriverKind::Zfs
        } else if self.overlayfs_local_ext4_or_btrfs && self.apparmor_allows_userns_overlay {
            StorageDriverKind::OverlayFs
        } else {
            StorageDriverKind::AtomicCowDir
        }
    }
}

/// Structured, shell-less `Btrfs` subvolume command specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BtrfsCommandSpec {
    pub btrfs_abs_bin: PathBuf,
    pub source_subvol: PathBuf,
    pub snapshot_subvol: PathBuf,
    pub qgroups_disabled: bool,
    pub requires_cap_sys_admin_or_user_subvol_rm: bool,
}

impl BtrfsCommandSpec {
    pub fn readonly_snapshot(
        source_subvol: PathBuf,
        snapshot_subvol: PathBuf,
    ) -> Result<Self, GateError> {
        Ok(Self {
            btrfs_abs_bin: PathBuf::from("/usr/bin/btrfs"),
            source_subvol,
            snapshot_subvol,
            qgroups_disabled: true,
            requires_cap_sys_admin_or_user_subvol_rm: true,
        })
    }

    #[must_use]
    pub fn create_argv(&self) -> Vec<String> {
        vec![
            "subvolume".into(),
            "snapshot".into(),
            "-r".into(),
            self.source_subvol.to_string_lossy().into_owned(),
            self.snapshot_subvol.to_string_lossy().into_owned(),
        ]
    }

    #[must_use]
    pub fn delete_argv(&self) -> Vec<String> {
        vec![
            "subvolume".into(),
            "delete".into(),
            self.snapshot_subvol.to_string_lossy().into_owned(),
        ]
    }
}

/// Structured `OverlayFS` specification enforcing local `ext4`/`btrfs` `upperdir`/`workdir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayFsSpec {
    pub lowerdir: PathBuf,
    pub upperdir: PathBuf,
    pub workdir: PathBuf,
    pub mergeddir: PathBuf,
    pub upper_fs_type: String,
    pub apparmor_fallback_to_cowdir: bool,
}

impl OverlayFsSpec {
    pub fn new(
        lowerdir: PathBuf,
        upperdir: PathBuf,
        workdir: PathBuf,
        mergeddir: PathBuf,
        upper_fs_type: &str,
    ) -> Result<Self, GateError> {
        if upper_fs_type != "ext4" && upper_fs_type != "btrfs" {
            return Err(GateError::ConfinementViolation(format!(
                "OverlayFS upperdir requires local ext4 or btrfs (got '{upper_fs_type}')"
            )));
        }
        Ok(Self {
            lowerdir,
            upperdir,
            workdir,
            mergeddir,
            upper_fs_type: upper_fs_type.to_string(),
            apparmor_fallback_to_cowdir: true,
        })
    }

    #[must_use]
    pub fn mount_options(&self) -> String {
        format!(
            "lowerdir={},upperdir={},workdir={}",
            self.lowerdir.display(),
            self.upperdir.display(),
            self.workdir.display()
        )
    }
}

/// Snapshot metadata entry captured for a single confined target path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotEntryKind {
    Existed {
        pre_sha256: [u8; 32],
        pre_mode: u32,
        backup_file_name: String,
        byte_len: u64,
    },
    AbsentCreated,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotEntry {
    pub rel_path: String,
    pub kind: SnapshotEntryKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotHandle {
    pub snapshot_id: String,
    pub tx_id: String,
    pub driver: StorageDriverKind,
    pub storage_dir: PathBuf,
    pub entries: Vec<SnapshotEntry>,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreReport {
    pub restored_existed: usize,
    pub unlinked_created: usize,
}

/// Common storage driver interface.
pub trait RollbackStorage {
    fn driver_kind(&self) -> StorageDriverKind;

    fn capture_snapshot(
        &mut self,
        tx_id: &str,
        snapshot_id: &str,
        rel_targets: &[String],
        strict_fsync: bool,
    ) -> Result<SnapshotHandle, GateError>;

    fn restore_snapshot(
        &mut self,
        handle: &SnapshotHandle,
        strict_fsync: bool,
    ) -> Result<RestoreReport, GateError>;

    fn delete_snapshot(&mut self, handle: &SnapshotHandle) -> Result<(), GateError>;
}

/// Executable `std::fs` Copy-on-Write directory transaction driver operating strictly inside
/// `SandboxRoot` (`AtomicCowDirDriver`).
pub struct AtomicCowDirDriver {
    sandbox: SandboxRoot,
    snapshots_root: PathBuf,
}

impl AtomicCowDirDriver {
    pub fn new(sandbox: SandboxRoot, snapshots_root: impl AsRef<Path>) -> Result<Self, GateError> {
        let sr = snapshots_root.as_ref().to_path_buf();
        fs::create_dir_all(&sr)?;
        Ok(Self {
            sandbox,
            snapshots_root: sr,
        })
    }

    #[must_use]
    pub fn sandbox(&self) -> &SandboxRoot {
        &self.sandbox
    }

    #[must_use]
    pub fn snapshots_root(&self) -> &Path {
        &self.snapshots_root
    }

    /// Atomically replaces `dest` using a CSPRNG-named temporary file opened with
    /// `create_new(true)` (`O_EXCL`) + `O_NOFOLLOW` + initial `0600` permissions:
    /// - When `mode` is `None` and `dest` already exists as a regular file, preserves the
    ///   existing permissions (with SUID/SGID stripped); for brand-new files, defaults to `0644`.
    /// - Applies `chmod` BEFORE `fsync` -> `rename` -> parent `sync_dir`.
    pub fn atomic_write_file(
        dest: &Path,
        bytes: &[u8],
        mode: Option<u32>,
        strict_fsync: bool,
    ) -> Result<(), GateError> {
        let parent = dest.parent().ok_or_else(|| {
            GateError::JournalError(format!("path has no parent: {}", dest.display()))
        })?;
        fs::create_dir_all(parent)?;

        let effective_mode = match mode {
            Some(m) => strip_suid_sgid(m) & 0o777,
            None => match fs::symlink_metadata(dest) {
                Ok(meta) => {
                    let info = FileSecurityInfo::from_metadata(&meta);
                    verify_file_security_info(info, &dest.to_string_lossy())?;
                    strip_suid_sgid(info.mode) & 0o777
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0o644,
                Err(e) => return Err(GateError::Io(e)),
            },
        };

        let file_name = dest
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("target");

        let mut created_pair = None;
        for _ in 0..16 {
            let mut rand_bytes = [0u8; 8];
            fill_os_random(&mut rand_bytes)
                .map_err(|msg| GateError::Io(std::io::Error::other(msg)))?;
            let rand_hex = to_hex(&rand_bytes);
            let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{file_name}.saebyeok_tmp_{rand_hex}_{seq}"));

            let mut opts = OpenOptions::new();
            opts.write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(O_NOFOLLOW_FLAG);

            match opts.open(&candidate) {
                Ok(f) => {
                    created_pair = Some((candidate, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(GateError::Io(e)),
            }
        }

        let (tmp_path, mut f) = created_pair.ok_or_else(|| {
            GateError::JournalError(format!(
                "failed to allocate unique atomic temp file in '{}'",
                parent.display()
            ))
        })?;
        let mut tmp_guard = StagingCleanupGuard::new(tmp_path.clone());

        f.write_all(bytes)?;
        if effective_mode != 0o600 {
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(effective_mode))?;
        }
        if strict_fsync {
            f.sync_all()?;
        }
        drop(f);

        fs::rename(&tmp_path, dest)?;
        tmp_guard.commit_keep();
        if strict_fsync {
            sync_dir(parent)?;
        }
        Ok(())
    }
}

impl RollbackStorage for AtomicCowDirDriver {
    fn driver_kind(&self) -> StorageDriverKind {
        StorageDriverKind::AtomicCowDir
    }

    fn capture_snapshot(
        &mut self,
        tx_id: &str,
        snapshot_id: &str,
        rel_targets: &[String],
        strict_fsync: bool,
    ) -> Result<SnapshotHandle, GateError> {
        let snap_dir = self.snapshots_root.join(snapshot_id);
        let mut guard = StagingCleanupGuard::new(snap_dir.clone());
        fs::create_dir_all(&snap_dir)?;

        let mut entries = Vec::with_capacity(rel_targets.len());
        let mut total_bytes = 0u64;

        for (idx, rel) in rel_targets.iter().enumerate() {
            let confined = self.sandbox.confine_relative(rel, true)?;
            match fs::symlink_metadata(&confined) {
                Ok(meta) => {
                    let sec = FileSecurityInfo::from_metadata(&meta);
                    verify_file_security_info(sec, rel)?;
                    let data = fs::read(&confined)?;
                    let pre_sha256 = sha256(&data);
                    let pre_mode = strip_suid_sgid(sec.mode) & 0o777;
                    let bak_name = format!("entry_{idx:04}.bak");
                    let bak_path = snap_dir.join(&bak_name);
                    {
                        let mut f = OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .mode(0o600)
                            .custom_flags(O_NOFOLLOW_FLAG)
                            .open(&bak_path)?;
                        f.write_all(&data)?;
                        if strict_fsync {
                            f.sync_all()?;
                        }
                    }
                    let byte_len = data.len() as u64;
                    total_bytes = total_bytes.saturating_add(byte_len);
                    entries.push(SnapshotEntry {
                        rel_path: rel.clone(),
                        kind: SnapshotEntryKind::Existed {
                            pre_sha256,
                            pre_mode,
                            backup_file_name: bak_name,
                            byte_len,
                        },
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    entries.push(SnapshotEntry {
                        rel_path: rel.clone(),
                        kind: SnapshotEntryKind::AbsentCreated,
                    });
                }
                Err(e) => return Err(GateError::Io(e)),
            }
        }

        if strict_fsync {
            sync_dir(&snap_dir)?;
            sync_dir(&self.snapshots_root)?;
        }

        guard.commit_keep();
        Ok(SnapshotHandle {
            snapshot_id: snapshot_id.to_string(),
            tx_id: tx_id.to_string(),
            driver: StorageDriverKind::AtomicCowDir,
            storage_dir: snap_dir,
            entries,
            total_bytes,
        })
    }

    fn restore_snapshot(
        &mut self,
        handle: &SnapshotHandle,
        strict_fsync: bool,
    ) -> Result<RestoreReport, GateError> {
        let mut unlinked_created = 0usize;
        let mut restored_existed = 0usize;
        let mut first_err: Option<GateError> = None;

        // Phase A: unlink newly created paths (AbsentCreated tombstones) in REVERSE order!
        for entry in handle.entries.iter().rev() {
            if matches!(entry.kind, SnapshotEntryKind::AbsentCreated) {
                let res: Result<(), GateError> = (|| {
                    let confined = self.sandbox.confine_relative(&entry.rel_path, true)?;
                    match fs::symlink_metadata(&confined) {
                        Ok(meta) => {
                            if meta.file_type().is_dir() {
                                fs::remove_dir_all(&confined)?;
                            } else {
                                fs::remove_file(&confined)?;
                            }
                            if strict_fsync {
                                if let Some(p) = confined.parent() {
                                    sync_dir(p)?;
                                }
                            }
                            prune_empty_sandbox_ancestors(&confined, self.sandbox.root());
                            unlinked_created += 1;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(GateError::Io(e)),
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        // Phase B: restore Existed pre-images in REVERSE order, verifying basename + SHA-256 parity.
        for entry in handle.entries.iter().rev() {
            if let SnapshotEntryKind::Existed {
                pre_sha256,
                pre_mode,
                backup_file_name,
                ..
            } = &entry.kind
            {
                let res: Result<(), GateError> = (|| {
                    if !is_safe_backup_basename(backup_file_name) {
                        return Err(GateError::ConfinementViolation(format!(
                            "unsafe backup_file_name '{backup_file_name}' in snapshot"
                        )));
                    }
                    let confined = self.sandbox.confine_relative(&entry.rel_path, true)?;
                    let bak_path = handle.storage_dir.join(backup_file_name);
                    let data = fs::read(&bak_path)?;
                    let actual = sha256(&data);
                    if actual != *pre_sha256 {
                        return Err(GateError::JournalError(format!(
                            "snapshot backup hash mismatch for '{}': expected {}, got {}",
                            entry.rel_path,
                            to_hex(pre_sha256),
                            to_hex(&actual)
                        )));
                    }
                    Self::atomic_write_file(
                        &confined,
                        &data,
                        Some(strip_suid_sgid(*pre_mode)),
                        strict_fsync,
                    )?;
                    restored_existed += 1;
                    Ok(())
                })();
                if let Err(e) = res {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(RestoreReport {
            restored_existed,
            unlinked_created,
        })
    }

    fn delete_snapshot(&mut self, handle: &SnapshotHandle) -> Result<(), GateError> {
        if handle.storage_dir.exists() {
            fs::remove_dir_all(&handle.storage_dir)?;
        }
        Ok(())
    }
}

fn prune_empty_sandbox_ancestors(leaf: &Path, sandbox_root: &Path) {
    let mut cur = leaf.parent();
    while let Some(dir) = cur {
        if dir == sandbox_root || !dir.starts_with(sandbox_root) {
            break;
        }
        if fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enospc_and_inode_guard_enforces_10_pct_floor() {
        let policy = QuotaPolicy::default();
        let healthy = DiskQuotaSnapshot::healthy_default();
        assert!(check_enospc_and_inode_guard(&healthy, 0, 4096, 2, &policy).is_ok());

        let low_bytes = DiskQuotaSnapshot {
            total_bytes: 1_000_000,
            free_bytes: 95_000,
            total_inodes: 100_000,
            free_inodes: 80_000,
        };
        assert!(matches!(
            check_enospc_and_inode_guard(&low_bytes, 0, 1024, 1, &policy),
            Err(GateError::NoSpace(_))
        ));

        let low_inodes = DiskQuotaSnapshot {
            total_bytes: 1_000_000_000,
            free_bytes: 500_000_000,
            total_inodes: 10_000,
            free_inodes: 900,
        };
        assert!(matches!(
            check_enospc_and_inode_guard(&low_inodes, 0, 1024, 10, &policy),
            Err(GateError::NoSpace(_))
        ));
    }

    #[test]
    fn atomic_write_preserves_existing_mode_when_none_and_storage_ladder_selects() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("sbg_atomic_mode_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let target = dir.join("secret.cfg");
        AtomicCowDirDriver::atomic_write_file(&target, b"v1", Some(0o600), false).unwrap();
        assert_eq!(fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o600);

        // `mode: None` on an existing 0600 file MUST preserve 0600 (never widen to 0644!).
        AtomicCowDirDriver::atomic_write_file(&target, b"v2", None, false).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"v2");
        assert_eq!(fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o600);

        let wsl2_caps = HostStorageCaps {
            btrfs_root_with_subvol_caps: false,
            btrfs_qgroups_disabled: true,
            zfs_dataset_available: false,
            overlayfs_local_ext4_or_btrfs: true,
            apparmor_allows_userns_overlay: false,
        };
        assert_eq!(wsl2_caps.select_driver(), StorageDriverKind::AtomicCowDir);

        let btrfs_caps = HostStorageCaps {
            btrfs_root_with_subvol_caps: true,
            btrfs_qgroups_disabled: true,
            zfs_dataset_available: false,
            overlayfs_local_ext4_or_btrfs: true,
            apparmor_allows_userns_overlay: true,
        };
        assert_eq!(btrfs_caps.select_driver(), StorageDriverKind::Btrfs);

        assert!(OverlayFsSpec::new(
            PathBuf::from("/lower"),
            PathBuf::from("/upper"),
            PathBuf::from("/work"),
            PathBuf::from("/merged"),
            "nfs"
        )
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
