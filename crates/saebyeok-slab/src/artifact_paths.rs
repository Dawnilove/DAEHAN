// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical `model.saebyeok-*` artifact filename constants, legacy `model.daehan-*` migration
//! fallbacks, and `[S-5]` generation-consistent bundle resolution (`0` cross-generation mixing).

use std::path::{Path, PathBuf};

/// Filename of the universal `ModelArchSpec` sidecar emitted alongside `DHHOT002` v3 models.
pub const MODEL_ARCH_SIDECAR_FILENAME: &str = "model_arch.json";
/// Canonical filename of the GPU-resident + host-tail `DHHOT002` hot-cortex weights image.
pub const DEFAULT_HOT_FILENAME: &str = "model.saebyeok-hot";
/// Legacy filename fallback for pre-existing `DHHOT002` hot-cortex weights images.
pub const LEGACY_HOT_FILENAME: &str = "model.daehan-hot";
/// Canonical filename of the `DHSLAB02` `2 MiB` SuperSlab cold-expert weights image.
pub const DEFAULT_SLAB_FILENAME: &str = "model.saebyeok-slab";
/// Legacy filename fallback for pre-existing `DHSLAB02` SuperSlab weights images.
pub const LEGACY_SLAB_FILENAME: &str = "model.daehan-slab";
/// Filename of the orthogonal `DHPLE001` `O_DIRECT` PLE table emitted for `qwen4_moe`.
pub const DEFAULT_PLE_FILENAME: &str = "model.saebyeok-ple";
/// Legacy filename fallback for pre-existing `DHPLE001` PLE tables.
pub const LEGACY_PLE_FILENAME: &str = "model.daehan-ple";
/// Canonical filename of the `DHVIS001` companion vision weights image.
pub const DEFAULT_VIS_FILENAME: &str = "model.saebyeok-vis";
/// Legacy filename fallback for pre-existing `DHVIS001` companion vision weights images.
pub const LEGACY_VIS_FILENAME: &str = "model.daehan-vis";
/// Filename of the optional `1L MTP` dense spine (`DHHOT002` v3) emitted for `qwen4_moe`.
pub const DEFAULT_MTP_HOT_FILENAME: &str = "model.saebyeok-mtp-hot";
/// Legacy filename fallback for pre-existing `1L MTP` dense spine images.
pub const LEGACY_MTP_HOT_FILENAME: &str = "model.daehan-mtp-hot";
/// Filename of the optional `1L MTP` cold expert slab (`DHSLAB02`) emitted for `qwen4_moe`.
pub const DEFAULT_MTP_SLAB_FILENAME: &str = "model.saebyeok-mtp-slab";
/// Legacy filename fallback for pre-existing `1L MTP` cold expert slabs.
pub const LEGACY_MTP_SLAB_FILENAME: &str = "model.daehan-mtp-slab";
/// Canonical companion filename for the orthogonal `DHSLEEP1` `Gen A/B` sleep bank.
pub const DEFAULT_SLEEP_BANK_FILENAME: &str = "model.saebyeok-sleep";
/// Legacy companion filename fallback for pre-existing `DHSLEEP1` sleep banks.
pub const LEGACY_SLEEP_BANK_FILENAME: &str = "model.daehan-sleep";

const CANONICAL_CORE_ARTIFACTS: [&str; 7] = [
    DEFAULT_HOT_FILENAME,
    DEFAULT_SLAB_FILENAME,
    DEFAULT_PLE_FILENAME,
    DEFAULT_VIS_FILENAME,
    DEFAULT_MTP_HOT_FILENAME,
    DEFAULT_MTP_SLAB_FILENAME,
    DEFAULT_SLEEP_BANK_FILENAME,
];

const LEGACY_CORE_ARTIFACTS: [(&str, &str); 7] = [
    (DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
    (DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME),
    (DEFAULT_PLE_FILENAME, LEGACY_PLE_FILENAME),
    (DEFAULT_VIS_FILENAME, LEGACY_VIS_FILENAME),
    (DEFAULT_MTP_HOT_FILENAME, LEGACY_MTP_HOT_FILENAME),
    (DEFAULT_MTP_SLAB_FILENAME, LEGACY_MTP_SLAB_FILENAME),
    (DEFAULT_SLEEP_BANK_FILENAME, LEGACY_SLEEP_BANK_FILENAME),
];

/// Detected artifact naming generation inside a model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactBundleGeneration {
    /// No `model.saebyeok-*` or `model.daehan-*` core weight files exist yet.
    Empty,
    /// Pure or complete canonical `model.saebyeok-*` bundle.
    CanonicalSaebyeok,
    /// Pure legacy `model.daehan-*` bundle (`0` `model.saebyeok-*` core weight files present).
    LegacyDaehan,
}

/// Returns `true` when `model_dir` contains at least one canonical `model.saebyeok-*` core weight
/// artifact (`hot`, `slab`, `ple`, `vis`, `mtp-hot`, or `mtp-slab`).
#[must_use]
pub fn has_any_canonical_saebyeok_artifact(model_dir: &Path) -> bool {
    CANONICAL_CORE_ARTIFACTS
        .iter()
        .any(|name| model_dir.join(name).exists())
}

/// Fail-closed `[S-5]` bundle generation consistency check: rejects directories where a canonical
/// `model.saebyeok-*` bundle is missing a sibling artifact that only exists under a stale
/// `model.daehan-*` filename (preventing silent cross-generation `hot`/`slab`/`ple` mixing).
pub fn validate_model_bundle_generation_consistency(
    model_dir: &Path,
) -> Result<ArtifactBundleGeneration, String> {
    let has_canonical = has_any_canonical_saebyeok_artifact(model_dir);
    let mut has_any_legacy = false;
    for &(primary, legacy) in &LEGACY_CORE_ARTIFACTS {
        let p_exists = model_dir.join(primary).exists();
        let l_exists = model_dir.join(legacy).exists();
        if l_exists {
            has_any_legacy = true;
        }
        if has_canonical && !p_exists && l_exists {
            return Err(format!(
                "mixed artifact bundle generation in '{}': canonical 'model.saebyeok-*' artifacts exist alongside orphan legacy '{legacy}' without '{primary}'",
                model_dir.display()
            ));
        }
    }
    if has_canonical {
        Ok(ArtifactBundleGeneration::CanonicalSaebyeok)
    } else if has_any_legacy {
        Ok(ArtifactBundleGeneration::LegacyDaehan)
    } else {
        Ok(ArtifactBundleGeneration::Empty)
    }
}

/// Resolve a model artifact path inside `model_dir`:
/// 1. Prefers `primary` (`model.saebyeok-*`) whenever it exists.
/// 2. Falls back to `legacy` (`model.daehan-*`) **only** when `model_dir` is a pure legacy bundle
///    (`!has_any_canonical_saebyeok_artifact(model_dir)`), preventing `[S-5]` silent cross-generation
///    mixing of a new `model.saebyeok-hot` with a stale `model.daehan-slab`/`ple`/`sleep`!
/// 3. Returns `model_dir.join(primary)` otherwise.
#[must_use]
pub fn resolve_model_file(model_dir: &Path, primary: &str, legacy: &str) -> PathBuf {
    let primary_path = model_dir.join(primary);
    if primary_path.exists() {
        return primary_path;
    }
    if !has_any_canonical_saebyeok_artifact(model_dir) {
        let legacy_path = model_dir.join(legacy);
        if legacy_path.exists() {
            return legacy_path;
        }
    }
    primary_path
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_resolve_model_file_enforces_bundle_generation_consistency() {
        let dir = std::env::current_dir()
            .unwrap()
            .join(".tmp")
            .join(format!("artifact_paths_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Empty directory -> returns primary path
        assert_eq!(
            validate_model_bundle_generation_consistency(&dir).unwrap(),
            ArtifactBundleGeneration::Empty
        );
        assert_eq!(
            resolve_model_file(&dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
            dir.join(DEFAULT_HOT_FILENAME)
        );

        // 2. Pure legacy bundle -> falls back to legacy
        let leg_hot = dir.join(LEGACY_HOT_FILENAME);
        let leg_slab = dir.join(LEGACY_SLAB_FILENAME);
        fs::write(&leg_hot, b"leg_hot").unwrap();
        fs::write(&leg_slab, b"leg_slab").unwrap();
        assert_eq!(
            validate_model_bundle_generation_consistency(&dir).unwrap(),
            ArtifactBundleGeneration::LegacyDaehan
        );
        assert_eq!(
            resolve_model_file(&dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME),
            leg_slab
        );

        // 3. Canonical `model.saebyeok-hot` arrives while stale `model.daehan-slab` remains
        //    without `model.saebyeok-slab` -> MUST refuse cross-generation fallback!
        let can_hot = dir.join(DEFAULT_HOT_FILENAME);
        fs::write(&can_hot, b"can_hot").unwrap();
        assert!(validate_model_bundle_generation_consistency(&dir).is_err());
        assert_eq!(
            resolve_model_file(&dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME),
            can_hot
        );
        assert_eq!(
            resolve_model_file(&dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME),
            dir.join(DEFAULT_SLAB_FILENAME),
            "must NOT bind stale model.daehan-slab when model.saebyeok-hot exists!"
        );

        // 4. Once matching `model.saebyeok-slab` is written, bundle is consistent.
        let can_slab = dir.join(DEFAULT_SLAB_FILENAME);
        fs::write(&can_slab, b"can_slab").unwrap();
        assert_eq!(
            validate_model_bundle_generation_consistency(&dir).unwrap(),
            ArtifactBundleGeneration::CanonicalSaebyeok
        );
        assert_eq!(
            resolve_model_file(&dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME),
            can_slab
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
