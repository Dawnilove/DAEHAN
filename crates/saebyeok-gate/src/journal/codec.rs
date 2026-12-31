// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! CRC32C-verified WAL serialization, strict `backup_file_name` basename validation,
//! numeric transaction ordering, `.corrupt` quarantine, and `reverted.json` persistence.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use crate::crypto::{crc32c, from_hex_32, to_hex};
use crate::error::GateError;
use crate::storage::{is_safe_backup_basename, SnapshotEntry, SnapshotEntryKind};

use super::{PostImageRecord, TxPhase, TxRecord};

pub(super) const MAX_REVERTED_HISTORY: usize = 1024;

pub(super) fn write_wal_file(path: &Path, text: &str, strict_fsync: bool) -> Result<(), GateError> {
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    f.write_all(text.as_bytes())?;
    if strict_fsync {
        f.sync_all()?;
    }
    Ok(())
}

pub(super) fn serialize_tx_record(rec: &TxRecord, owner_session: Option<&str>) -> String {
    let mut body = String::new();
    body.push_str(&format!("TX_ID={}\n", rec.tx_id));
    body.push_str(&format!("SNAPSHOT_ID={}\n", rec.snapshot_id));
    if let Some(owner) = owner_session {
        if !owner.contains('\n') && !owner.contains('\r') {
            body.push_str(&format!("OWNER_SESSION={owner}\n"));
        }
    }
    body.push_str(&format!("PINNED={}\n", if rec.pinned { 1 } else { 0 }));
    body.push_str(&format!("SNAPSHOT_BYTES={}\n", rec.snapshot_bytes));
    body.push_str(&format!("CREATED_MS={}\n", rec.created_mono_ms));
    for e in &rec.entries {
        match &e.kind {
            SnapshotEntryKind::Existed {
                pre_sha256,
                pre_mode,
                backup_file_name,
                byte_len,
            } => {
                body.push_str(&format!(
                    "ENTRY=EXISTED|{}|{}|{:o}|{}|{}\n",
                    e.rel_path,
                    to_hex(pre_sha256),
                    pre_mode,
                    backup_file_name,
                    byte_len
                ));
            }
            SnapshotEntryKind::AbsentCreated => {
                body.push_str(&format!("ENTRY=ABSENT|{}\n", e.rel_path));
            }
        }
    }
    let csum = crc32c(body.as_bytes());
    body.push_str(&format!("CRC32C={csum:08x}\n"));
    body
}

pub(super) fn deserialize_tx_record(
    raw: &str,
    phase: TxPhase,
) -> Result<(TxRecord, Option<String>), GateError> {
    let mut body = String::new();
    let mut expected_crc: Option<u32> = None;

    let mut tx_id = String::new();
    let mut snapshot_id = String::new();
    let mut owner_session: Option<String> = None;
    let mut pinned = false;
    let mut snapshot_bytes = 0u64;
    let mut created_mono_ms = 0u64;
    let mut entries = Vec::new();

    for line in raw.lines() {
        if let Some(hex) = line.strip_prefix("CRC32C=") {
            expected_crc = u32::from_str_radix(hex.trim(), 16).ok();
            continue;
        }
        body.push_str(line);
        body.push('\n');

        if let Some(v) = line.strip_prefix("TX_ID=") {
            tx_id = v.to_string();
        } else if let Some(v) = line.strip_prefix("SNAPSHOT_ID=") {
            snapshot_id = v.to_string();
        } else if let Some(v) = line.strip_prefix("OWNER_SESSION=") {
            if !v.is_empty() {
                owner_session = Some(v.to_string());
            }
        } else if let Some(v) = line.strip_prefix("PINNED=") {
            pinned = v.trim() == "1";
        } else if let Some(v) = line.strip_prefix("SNAPSHOT_BYTES=") {
            snapshot_bytes = v
                .trim()
                .parse()
                .map_err(|_| GateError::JournalError("invalid SNAPSHOT_BYTES".into()))?;
        } else if let Some(v) = line.strip_prefix("CREATED_MS=") {
            created_mono_ms = v
                .trim()
                .parse()
                .map_err(|_| GateError::JournalError("invalid CREATED_MS".into()))?;
        } else if let Some(v) = line.strip_prefix("ENTRY=EXISTED|") {
            let parts: Vec<&str> = v.split('|').collect();
            if parts.len() != 5 {
                return Err(GateError::JournalError("corrupt EXISTED WAL entry".into()));
            }
            let pre_sha256 = from_hex_32(parts[1])
                .ok_or_else(|| GateError::JournalError("invalid pre_sha256 hex".into()))?;
            let pre_mode = u32::from_str_radix(parts[2], 8)
                .map_err(|_| GateError::JournalError("invalid pre_mode octal".into()))?;
            if !is_safe_backup_basename(parts[3]) {
                return Err(GateError::JournalError(format!(
                    "unsafe backup_file_name '{}' in WAL",
                    parts[3]
                )));
            }
            let byte_len: u64 = parts[4]
                .parse()
                .map_err(|_| GateError::JournalError("invalid byte_len".into()))?;
            entries.push(SnapshotEntry {
                rel_path: parts[0].to_string(),
                kind: SnapshotEntryKind::Existed {
                    pre_sha256,
                    pre_mode,
                    backup_file_name: parts[3].to_string(),
                    byte_len,
                },
            });
        } else if let Some(v) = line.strip_prefix("ENTRY=ABSENT|") {
            entries.push(SnapshotEntry {
                rel_path: v.to_string(),
                kind: SnapshotEntryKind::AbsentCreated,
            });
        }
    }

    let got_crc = crc32c(body.as_bytes());
    if expected_crc != Some(got_crc) {
        return Err(GateError::JournalError(format!(
            "WAL CRC32C mismatch (expected {expected_crc:?}, got {got_crc:08x})"
        )));
    }
    if tx_id.is_empty() || snapshot_id.is_empty() || !is_safe_backup_basename(&snapshot_id) {
        return Err(GateError::JournalError(
            "WAL missing or unsafe TX_ID / SNAPSHOT_ID".into(),
        ));
    }

    Ok((
        TxRecord {
            tx_id,
            snapshot_id,
            phase,
            pinned,
            snapshot_bytes,
            created_mono_ms,
            entries,
            post_images: Vec::new(),
        },
        owner_session,
    ))
}

pub(super) fn serialize_post_images(posts: &[PostImageRecord]) -> String {
    let mut body = String::new();
    for p in posts {
        if p.existed_after {
            let hex = p.post_sha256.map(|h| to_hex(&h)).unwrap_or_default();
            let mode = p.post_mode.unwrap_or(0o644);
            body.push_str(&format!("POST=EXISTED|{}|{}|{:o}\n", p.rel_path, hex, mode));
        } else {
            body.push_str(&format!("POST=DELETED|{}\n", p.rel_path));
        }
    }
    let csum = crc32c(body.as_bytes());
    body.push_str(&format!("CRC32C={csum:08x}\n"));
    body
}

pub(super) fn deserialize_post_images(raw: &str) -> Result<Vec<PostImageRecord>, GateError> {
    let mut body = String::new();
    let mut expected_crc: Option<u32> = None;
    let mut out = Vec::new();

    for line in raw.lines() {
        if let Some(hex) = line.strip_prefix("CRC32C=") {
            expected_crc = u32::from_str_radix(hex.trim(), 16).ok();
            continue;
        }
        body.push_str(line);
        body.push('\n');

        if let Some(v) = line.strip_prefix("POST=EXISTED|") {
            let parts: Vec<&str> = v.split('|').collect();
            if parts.len() != 3 {
                return Err(GateError::JournalError("corrupt POST=EXISTED line".into()));
            }
            let post_sha256 = from_hex_32(parts[1])
                .ok_or_else(|| GateError::JournalError("invalid post_sha256 hex".into()))?;
            let post_mode = u32::from_str_radix(parts[2], 8)
                .map_err(|_| GateError::JournalError("invalid post_mode octal".into()))?;
            out.push(PostImageRecord {
                rel_path: parts[0].to_string(),
                existed_after: true,
                post_sha256: Some(post_sha256),
                post_mode: Some(post_mode),
            });
        } else if let Some(v) = line.strip_prefix("POST=DELETED|") {
            out.push(PostImageRecord {
                rel_path: v.to_string(),
                existed_after: false,
                post_sha256: None,
                post_mode: None,
            });
        }
    }

    let got_crc = crc32c(body.as_bytes());
    if expected_crc != Some(got_crc) {
        return Err(GateError::JournalError("post-image CRC32C mismatch".into()));
    }
    Ok(out)
}

pub(super) fn parse_tx_id_order(tx_id: &str) -> Option<(u64, u64)> {
    let rest = tx_id.strip_prefix("tx_")?;
    let (ms_s, ctr_s) = rest.rsplit_once('_')?;
    let ms = ms_s.parse::<u64>().ok()?;
    let ctr = ctr_s.parse::<u64>().ok()?;
    Some((ms, ctr))
}

pub(super) fn parse_tx_filename_order(file_name: &str) -> Option<(u64, u64)> {
    let stem = file_name.split('.').next()?;
    parse_tx_id_order(stem)
}

pub(super) fn parse_path_order(path: &Path) -> (u64, u64) {
    path.file_name()
        .and_then(|s| s.to_str())
        .and_then(parse_tx_filename_order)
        .unwrap_or((0, 0))
}

pub(super) fn quarantine_corrupt_wal(path: &Path) {
    let mut os = path.as_os_str().to_os_string();
    os.push(".corrupt");
    let target = PathBuf::from(os);
    let _ = fs::rename(path, &target);
}

pub(super) fn load_reverted_history(path: &Path) -> Vec<String> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Some(start) = raw.find('[') else {
        return Vec::new();
    };
    let Some(end) = raw[start..].find(']') else {
        return Vec::new();
    };
    let slice = &raw[start + 1..start + end];
    let mut ids = Vec::new();
    for item in slice.split(',') {
        let trimmed = item.trim().trim_matches('"');
        if !trimmed.is_empty() {
            ids.push(trimmed.to_owned());
        }
    }
    ids
}
