// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `models.toml` allowlist, `O_NOFOLLOW` streaming SHA-256 pin verification for
//! `POST /v1/models/load`, duplicate ID/key rejection, zero-hash-leak HTTP error formatting,
//! and `saebyeokctl models pin` TOML entry generator (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use saebyeok_core::json_escape_str;
use saebyeok_gate::crypto::{ct_eq_32, from_hex_32, to_hex, Sha256};
use saebyeok_slab::{
    resolve_model_file, DEFAULT_HOT_FILENAME, DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME,
    DEFAULT_PLE_FILENAME, DEFAULT_SLAB_FILENAME, DEFAULT_SLEEP_BANK_FILENAME, DEFAULT_VIS_FILENAME,
    LEGACY_HOT_FILENAME, LEGACY_MTP_HOT_FILENAME, LEGACY_MTP_SLAB_FILENAME, LEGACY_PLE_FILENAME,
    LEGACY_SLAB_FILENAME, LEGACY_SLEEP_BANK_FILENAME, LEGACY_VIS_FILENAME,
};

use crate::http_gateway_util::{current_process_euid, open_regular_file_nofollow};

/// `1 MiB` streaming read buffer for large model slab / hot artifact SHA-256 verification.
const HASH_CHUNK_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedModel {
    pub id: String,
    pub path: PathBuf,
    pub manifest_file: Option<String>,
    pub sha256: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPinError {
    NotAllowlisted(String),
    Io(String),
    HashMismatch {
        id: String,
        expected: String,
        actual: String,
    },
}

impl ModelPinError {
    /// Sanitized external HTTP error message that NEVER leaks expected/actual server digests.
    #[must_use]
    pub fn public_http_message(&self) -> String {
        match self {
            Self::NotAllowlisted(target) => {
                format!("model '{target}' is not allowlisted in models.toml")
            }
            Self::Io(_) => "pinned model file verification failed".to_owned(),
            Self::HashMismatch { id, .. } => {
                format!("SHA-256 pin verification failed for model '{id}'")
            }
        }
    }
}

impl std::fmt::Display for ModelPinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAllowlisted(target) => {
                write!(f, "model '{target}' is not allowlisted in models.toml")
            }
            Self::Io(msg) => write!(f, "model pin I/O error: {msg}"),
            Self::HashMismatch {
                id,
                expected,
                actual,
            } => write!(
                f,
                "SHA-256 pin mismatch for model '{id}' (expected {expected}, got {actual})"
            ),
        }
    }
}

/// Registry parsed from `models.toml`.
#[derive(Debug, Clone)]
pub struct ModelPinRegistry {
    models: Vec<PinnedModel>,
}

impl ModelPinRegistry {
    /// Loads `models.toml` strictly via `O_NOFOLLOW` + `fstat`, rejecting symlinks,
    /// group/world-writable permissions, and foreign UID ownership.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let (file, meta) = open_regular_file_nofollow(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let mode = meta.permissions().mode() & 0o777;
            if mode & 0o022 != 0 {
                return Err(format!(
                    "insecure permissions {:04o} on models.toml '{}' (must not be group/world-writable)",
                    mode,
                    path.display()
                ));
            }
            if let Some(euid) = current_process_euid() {
                if meta.uid() != euid && meta.uid() != 0 {
                    return Err(format!(
                        "models.toml '{}' owner UID {} is neither process EUID {} nor root",
                        path.display(),
                        meta.uid(),
                        euid
                    ));
                }
            }
        }
        if meta.len() > 1024 * 1024 {
            return Err(format!("models.toml '{}' exceeds 1 MiB ceiling", path.display()));
        }
        let mut raw = String::with_capacity((meta.len() as usize).min(16_384));
        file.take(1024 * 1024 + 1)
            .read_to_string(&mut raw)
            .map_err(|e| format!("failed to read models.toml '{}': {e}", path.display()))?;
        Self::parse_toml(&raw)
    }

    pub fn parse_toml(raw: &str) -> Result<Self, String> {
        let mut models = Vec::new();
        let mut seen_ids = BTreeSet::new();
        let mut seen_keys = BTreeSet::new();
        let mut cur_id: Option<String> = None;
        let mut cur_path: Option<String> = None;
        let mut cur_manifest: Option<String> = None;
        let mut cur_sha: Option<String> = None;
        let mut in_model_block = false;

        let flush = |models: &mut Vec<PinnedModel>,
                     seen_ids: &mut BTreeSet<String>,
                     seen_keys: &mut BTreeSet<String>,
                     cur_id: &mut Option<String>,
                     cur_path: &mut Option<String>,
                     cur_manifest: &mut Option<String>,
                     cur_sha: &mut Option<String>|
         -> Result<(), String> {
            seen_keys.clear();
            let id = cur_id.take().ok_or("[[models]] entry missing 'id'")?;
            if id.trim().is_empty() {
                return Err("[[models]] entry 'id' must not be empty".to_owned());
            }
            if !seen_ids.insert(id.clone()) {
                return Err(format!("duplicate model id '{id}' in models.toml"));
            }
            let path = cur_path.take().ok_or("[[models]] entry missing 'path'")?;
            let sha_hex = cur_sha.take().ok_or("[[models]] entry missing 'sha256'")?;
            let sha256 = from_hex_32(&sha_hex)
                .ok_or_else(|| format!("invalid 64-hex sha256 for model '{id}'"))?;
            models.push(PinnedModel {
                id,
                path: PathBuf::from(path),
                manifest_file: cur_manifest.take(),
                sha256,
            });
            Ok(())
        };

        for (line_no, raw_line) in raw.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line == "[[models]]" {
                if in_model_block {
                    flush(
                        &mut models,
                        &mut seen_ids,
                        &mut seen_keys,
                        &mut cur_id,
                        &mut cur_path,
                        &mut cur_manifest,
                        &mut cur_sha,
                    )?;
                }
                in_model_block = true;
                continue;
            }
            if line.starts_with('[') {
                if in_model_block {
                    flush(
                        &mut models,
                        &mut seen_ids,
                        &mut seen_keys,
                        &mut cur_id,
                        &mut cur_path,
                        &mut cur_manifest,
                        &mut cur_sha,
                    )?;
                    in_model_block = false;
                }
                continue;
            }
            if !in_model_block {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!(
                    "models.toml line {}: expected key = value",
                    line_no + 1
                ));
            };
            let key = k.trim();
            if !seen_keys.insert(key.to_owned()) {
                return Err(format!(
                    "models.toml line {}: duplicate key '{key}' inside [[models]] entry",
                    line_no + 1
                ));
            }
            let val = parse_toml_string(v.trim())
                .map_err(|e| format!("models.toml line {}: {e}", line_no + 1))?;
            match key {
                "id" => cur_id = Some(val),
                "path" => cur_path = Some(val),
                "manifest_file" => cur_manifest = Some(val),
                "sha256" => cur_sha = Some(val),
                other => {
                    return Err(format!(
                        "models.toml line {}: unknown key '{other}' in [[models]]",
                        line_no + 1
                    ));
                }
            }
        }

        if in_model_block {
            flush(
                &mut models,
                &mut seen_ids,
                &mut seen_keys,
                &mut cur_id,
                &mut cur_path,
                &mut cur_manifest,
                &mut cur_sha,
            )?;
        }

        Ok(Self { models })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    #[must_use]
    pub fn entries(&self) -> &[PinnedModel] {
        &self.models
    }

    /// Verifies that `requested` (model id or directory path) is in the allowlist and that its
    /// pinned file matches the expected SHA-256 digest in constant time via `O_NOFOLLOW`.
    pub fn verify_model_load(&self, requested: &str) -> Result<PinnedModel, ModelPinError> {
        let req_trimmed = requested.trim();

        let matched = self
            .models
            .iter()
            .find(|m| m.id == req_trimmed || m.path.as_os_str() == req_trimmed);

        let entry = matched
            .ok_or_else(|| ModelPinError::NotAllowlisted(req_trimmed.to_owned()))?
            .clone();

        let base_meta = fs::symlink_metadata(&entry.path).map_err(|e| {
            ModelPinError::Io(format!("model '{}' base path stat failed: {e}", entry.id))
        })?;
        if base_meta.file_type().is_symlink() {
            return Err(ModelPinError::Io(format!(
                "symlink forbidden for model '{}' base path",
                entry.id
            )));
        }

        let target_file = match entry.manifest_file {
            Some(ref rel) => {
                let effective_rel = resolve_manifest_rel_name(&entry.path, rel);
                let rel_path = Path::new(effective_rel);
                if rel_path.is_absolute()
                    || !rel_path
                        .components()
                        .all(|c| matches!(c, std::path::Component::Normal(_)))
                {
                    return Err(ModelPinError::Io(format!(
                        "unsafe manifest_file for model '{}'",
                        entry.id
                    )));
                }
                let mut cur = entry.path.clone();
                for comp in rel_path.components() {
                    cur.push(comp);
                    let m = fs::symlink_metadata(&cur).map_err(|e| {
                        ModelPinError::Io(format!(
                            "model '{}' manifest stat failed: {e}",
                            entry.id
                        ))
                    })?;
                    if m.file_type().is_symlink() {
                        return Err(ModelPinError::Io(format!(
                            "symlink forbidden inside model '{}' manifest path",
                            entry.id
                        )));
                    }
                }
                cur
            }
            None if base_meta.is_dir() => resolve_default_dir_artifact(&entry.path, &entry.id)?,
            None => entry.path.clone(),
        };

        let actual = sha256_file_streaming(&target_file)
            .map_err(|e| ModelPinError::Io(format!("model '{}' hash error: {e}", entry.id)))?;

        if !ct_eq_32(&actual, &entry.sha256) {
            return Err(ModelPinError::HashMismatch {
                id: entry.id,
                expected: to_hex(&entry.sha256),
                actual: to_hex(&actual),
            });
        }
        Ok(entry)
    }
}

/// Computes a full-file streaming SHA-256 `[[models]]` TOML entry for `saebyeokctl models pin`.
pub fn generate_model_pin_toml_entry(
    model_id: &str,
    model_path: &Path,
    manifest_file: Option<&str>,
) -> Result<(PinnedModel, String), String> {
    let trimmed_id = model_id.trim();
    if trimmed_id.is_empty()
        || trimmed_id
            .bytes()
            .any(|b| b.is_ascii_control() || b == b'"' || b == b'\\')
    {
        return Err("model_id must be a non-empty printable identifier".to_owned());
    }
    let base_meta = fs::symlink_metadata(model_path)
        .map_err(|e| format!("cannot stat '{}': {e}", model_path.display()))?;
    if base_meta.file_type().is_symlink() {
        return Err(format!(
            "symlink forbidden for model path '{}'",
            model_path.display()
        ));
    }

    let (target_file, effective_manifest): (PathBuf, Option<String>) = if let Some(mf) = manifest_file
    {
        let rel = Path::new(mf);
        if rel.is_absolute()
            || !rel
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err(format!("manifest_file '{mf}' must be a safe relative filename"));
        }
        (model_path.join(rel), Some(mf.to_owned()))
    } else if base_meta.is_dir() {
        let resolved =
            resolve_default_dir_artifact(model_path, trimmed_id).map_err(|e| e.to_string())?;
        let fname = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned);
        (resolved, fname)
    } else {
        (model_path.to_path_buf(), None)
    };

    let sha256 = sha256_file_streaming(&target_file)?;
    let sha_hex = to_hex(&sha256);
    let mut toml = format!(
        "[[models]]\nid = {}\npath = {}\n",
        json_escape_str(trimmed_id),
        json_escape_str(&model_path.to_string_lossy()),
    );
    if let Some(ref mf) = effective_manifest {
        toml.push_str(&format!("manifest_file = {}\n", json_escape_str(mf)));
    }
    toml.push_str(&format!("sha256 = \"{sha_hex}\"\n"));

    Ok((
        PinnedModel {
            id: trimmed_id.to_owned(),
            path: model_path.to_path_buf(),
            manifest_file: effective_manifest,
            sha256,
        },
        toml,
    ))
}

fn alternate_artifact_filename(name: &str) -> Option<&'static str> {
    const PAIRS: [(&str, &str); 7] = [
        (DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
        (DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME),
        (DEFAULT_PLE_FILENAME, LEGACY_PLE_FILENAME),
        (DEFAULT_VIS_FILENAME, LEGACY_VIS_FILENAME),
        (DEFAULT_MTP_HOT_FILENAME, LEGACY_MTP_HOT_FILENAME),
        (DEFAULT_MTP_SLAB_FILENAME, LEGACY_MTP_SLAB_FILENAME),
        (DEFAULT_SLEEP_BANK_FILENAME, LEGACY_SLEEP_BANK_FILENAME),
    ];
    for (primary, legacy) in PAIRS {
        if name == primary {
            return Some(legacy);
        }
        if name == legacy {
            return Some(primary);
        }
    }
    None
}

fn resolve_manifest_rel_name<'a>(base_dir: &Path, requested_rel: &'a str) -> &'a str {
    if !base_dir.join(requested_rel).exists() {
        if let Some(alt) = alternate_artifact_filename(requested_rel) {
            if base_dir.join(alt).exists() {
                return alt;
            }
        }
    }
    requested_rel
}

fn resolve_default_dir_artifact(base_dir: &Path, model_id: &str) -> Result<PathBuf, ModelPinError> {
    let hot = resolve_model_file(base_dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME);
    let candidate = if hot.exists() {
        hot
    } else {
        resolve_model_file(base_dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME)
    };
    let meta = fs::symlink_metadata(&candidate)
        .map_err(|e| ModelPinError::Io(format!("model '{model_id}' artifact stat failed: {e}")))?;
    if meta.file_type().is_symlink() {
        return Err(ModelPinError::Io(format!(
            "symlink forbidden inside model '{model_id}' artifact path"
        )));
    }
    Ok(candidate)
}

/// Computes SHA-256 over a file using `O_NOFOLLOW` + `fstat` and bounded `1 MiB` heap buffer reads.
pub fn sha256_file_streaming(path: &Path) -> Result<[u8; 32], String> {
    let (mut f, _meta) = open_regular_file_nofollow(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK_BYTES];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read error on '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_string(raw: &str) -> Result<String, String> {
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return Err(format!("expected double-quoted string, got '{raw}'"));
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => return Err(format!("unsupported escape '\\{other}'")),
                None => return Err("dangling escape".to_owned()),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_gate::crypto::sha256;

    #[test]
    fn parse_and_verify_pinned_model_rejects_duplicates_and_hides_hashes_in_public_msg() {
        let dir = std::env::temp_dir().join(format!(
            "saebyeok_model_pin_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join(DEFAULT_SLAB_FILENAME);
        let payload = b"DHSLAB02-pinned-test-payload";
        fs::write(&manifest, payload).unwrap();
        let digest_hex = to_hex(&sha256(payload));

        let (generated, toml) =
            generate_model_pin_toml_entry("qwen-test", &dir, Some(DEFAULT_SLAB_FILENAME))
                .expect("generate pin entry");
        assert_eq!(to_hex(&generated.sha256), digest_hex);

        let reg = ModelPinRegistry::parse_toml(&toml).expect("parse models.toml");
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.verify_model_load("qwen-test").unwrap().id, "qwen-test");

        // Duplicate model id rejected!
        let dup_id_toml = format!("{toml}\n{toml}");
        assert!(ModelPinRegistry::parse_toml(&dup_id_toml).is_err());

        // Duplicate key inside [[models]] rejected!
        let dup_key_toml = format!(
            "[[models]]\nid = \"a\"\nid = \"b\"\npath = \"/tmp\"\nsha256 = \"{digest_hex}\"\n"
        );
        assert!(ModelPinRegistry::parse_toml(&dup_key_toml).is_err());

        // Legacy artifact filename fallback
        fs::remove_file(&manifest).unwrap();
        let legacy_manifest = dir.join(LEGACY_SLAB_FILENAME);
        fs::write(&legacy_manifest, payload).unwrap();
        assert_eq!(reg.verify_model_load("qwen-test").unwrap().id, "qwen-test");

        // Tamper file -> HashMismatch; public_http_message MUST NOT leak expected/actual hash!
        fs::write(&legacy_manifest, b"DHSLAB02-TAMPERED").unwrap();
        let mismatch = reg.verify_model_load("qwen-test").unwrap_err();
        let pub_msg = mismatch.public_http_message();
        assert!(!pub_msg.contains(&digest_hex), "leaked hash in: {pub_msg}");

        let _ = fs::remove_dir_all(&dir);
    }
}
