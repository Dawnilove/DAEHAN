// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Named multi-slot `DHSENS02` sensory ring interface (`sensory://<slot>`) for `saebyeokd`
//! (`#![forbid(unsafe_code)]`, `0` external crates).
//!
//! Wraps [`saebyeok_slab::MultiSlotSensoryRing`] with [`saebyeok_core::RgbImage`] publish/read
//! helpers, canonical `<ipc_dir>/sensory_multi.ring` path derivation, `sensory://<slot>` URI
//! normalization, CRC32C + seqlock verification, and atomic `engage_kill_switch()` zeroization.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use saebyeok_core::RgbImage;
pub use saebyeok_slab::{
    parse_sensory_uri, validate_sensory_slot_name, SensoryFrameSnapshot, SensoryRingError,
    DEFAULT_SENSORY_SLOT_NAMES, SENSORY_MAX_SLOT_PAYLOAD_BYTES, SENSORY_MULTI_MAX_SLOTS,
    SENSORY_MULTI_RING_MAGIC, SENSORY_MULTI_RING_VERSION, SENSORY_SLOT_NAME_MAX_BYTES,
};

/// Default filename for the co-located multi-slot sensory ring alongside `ipc.ring`.
pub const DEFAULT_MULTI_SENSORY_RING_FILENAME: &str = "sensory_multi.ring";

/// Default per-slot RGB24 payload capacity (`512 KiB`, e.g. `<= 416x416x3`).
pub const DEFAULT_MULTI_SENSORY_FRAME_CAPACITY: usize = 512 * 1024;

/// Derive the co-located `<DIR>/sensory_multi.ring` path from an `--ipc-ring <DIR>/ipc.ring` path.
#[must_use]
pub fn derive_multi_sensory_ring_path(ipc_ring_path: &Path) -> PathBuf {
    let dir = ipc_ring_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    dir.join(DEFAULT_MULTI_SENSORY_RING_FILENAME)
}

/// Normalize either a `sensory://<slot>` URI or a bare `<slot>` identifier into a validated slot name.
pub fn resolve_sensory_slot_name(slot_ref: &str) -> Result<&str, SensoryRingError> {
    let trimmed = slot_ref.trim();
    if let Some(rest) = trimmed.strip_prefix("sensory://") {
        validate_sensory_slot_name(rest)?;
        Ok(rest)
    } else {
        validate_sensory_slot_name(trimmed)?;
        Ok(trimmed)
    }
}

fn probe_existing_dhsens02_geometry(path: &Path) -> Option<(usize, usize)> {
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; 24];
    f.read_exact(&mut hdr).ok()?;
    if hdr[0..8] != SENSORY_MULTI_RING_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let slot_count = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let slot_payload_cap = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
    if ver != SENSORY_MULTI_RING_VERSION
        || slot_count == 0
        || slot_count > SENSORY_MULTI_MAX_SLOTS
        || slot_payload_cap == 0
        || slot_payload_cap > SENSORY_MAX_SLOT_PAYLOAD_BYTES
    {
        return None;
    }
    Some((slot_count, slot_payload_cap))
}

/// Safe `saebyeokd` multi-slot `DHSENS02` sensory ring supporting named camera/screen/IPC slots
/// (`ext`, `wrist`, `screen`, `ipc_0..ipc_7`) with CRC32C, seqlock framing, and atomic zeroization.
#[derive(Debug)]
pub struct MultiSlotSensoryRing {
    inner: saebyeok_slab::MultiSlotSensoryRing,
}

impl MultiSlotSensoryRing {
    /// Create or open a `DHSENS02` multi-slot ring with explicit slot names and frame capacity.
    pub fn create_or_open(
        path: &Path,
        slot_names: &[&str],
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        let inner =
            saebyeok_slab::MultiSlotSensoryRing::create_or_open(path, slot_names, max_frame_bytes)?;
        Ok(Self { inner })
    }

    /// Create or open a volatile RAM-backed (`tmpfs`/`ramfs` verified on Linux) `DHSENS02` ring.
    pub fn create_or_open_volatile(
        path: &Path,
        slot_names: &[&str],
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        let inner = saebyeok_slab::MultiSlotSensoryRing::create_or_open_volatile(
            path,
            slot_names,
            max_frame_bytes,
        )?;
        Ok(Self { inner })
    }

    /// Create or open a canonical `DHSENS02` ring with [`DEFAULT_SENSORY_SLOT_NAMES`] and
    /// [`DEFAULT_MULTI_SENSORY_FRAME_CAPACITY`]. If an initialized `DHSENS02` ring already exists
    /// at `path`, attaches using its verified header geometry.
    pub fn create_or_open_default(path: &Path) -> Result<Self, SensoryRingError> {
        if let Some((slot_count, slot_payload_cap)) = probe_existing_dhsens02_geometry(path) {
            return Self::open_existing(path, slot_count, slot_payload_cap);
        }
        Self::create_or_open(
            path,
            &DEFAULT_SENSORY_SLOT_NAMES,
            DEFAULT_MULTI_SENSORY_FRAME_CAPACITY,
        )
    }

    /// Open an existing `DHSENS02` ring with explicit `(slot_count, max_frame_bytes)` validation.
    pub fn open_existing(
        path: &Path,
        slot_count: usize,
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        let inner =
            saebyeok_slab::MultiSlotSensoryRing::open_existing(path, slot_count, max_frame_bytes)?;
        Ok(Self { inner })
    }

    /// Open an existing volatile RAM-backed `DHSENS02` ring.
    pub fn open_existing_volatile(
        path: &Path,
        slot_count: usize,
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        let inner = saebyeok_slab::MultiSlotSensoryRing::open_existing_volatile(
            path,
            slot_count,
            max_frame_bytes,
        )?;
        Ok(Self { inner })
    }

    /// Open an existing `DHSENS02` ring by validating its header geometry automatically.
    pub fn open_existing_auto(path: &Path) -> Result<Self, SensoryRingError> {
        let (slot_count, slot_payload_cap) = probe_existing_dhsens02_geometry(path)
            .ok_or(SensoryRingError::InvalidHeader("uninitialized or corrupt DHSENS02 header"))?;
        Self::open_existing(path, slot_count, slot_payload_cap)
    }

    #[must_use]
    pub fn slot_names(&self) -> &[String] {
        self.inner.slot_names()
    }

    #[must_use]
    pub fn slot_index(&self, slot_ref: &str) -> Option<usize> {
        let name = resolve_sensory_slot_name(slot_ref).ok()?;
        self.inner.slot_index(name)
    }

    #[must_use]
    pub const fn slot_payload_cap(&self) -> usize {
        self.inner.slot_payload_cap()
    }

    #[must_use]
    pub fn is_kill_switch_engaged(&self) -> bool {
        self.inner.is_kill_switch_engaged()
    }

    /// Atomically engage the kill switch and zeroize all slot metadata and RGB24 pixel payloads.
    pub fn engage_kill_switch(&self) {
        self.inner.engage_kill_switch();
    }

    /// Publish raw RGB24 bytes into a named slot (`"ext"` or `"sensory://ext"`).
    pub fn publish_rgb24(
        &self,
        slot_ref: &str,
        width: u32,
        height: u32,
        rgb24: &[u8],
        timestamp_ns: u64,
    ) -> Result<u64, SensoryRingError> {
        let slot_name = resolve_sensory_slot_name(slot_ref)?;
        self.inner
            .publish_rgb24(slot_name, width, height, rgb24, timestamp_ns)
    }

    /// Publish an [`RgbImage`] into a named slot (`"ext"` or `"sensory://ext"`).
    pub fn publish_rgb_image(
        &self,
        slot_ref: &str,
        image: &RgbImage,
        timestamp_ns: u64,
    ) -> Result<u64, SensoryRingError> {
        let width = u32::try_from(image.width).map_err(|_| SensoryRingError::DimensionMismatch {
            width: u32::MAX,
            height: 0,
            byte_len: image.data.len(),
        })?;
        let height =
            u32::try_from(image.height).map_err(|_| SensoryRingError::DimensionMismatch {
                width,
                height: u32::MAX,
                byte_len: image.data.len(),
            })?;
        self.publish_rgb24(slot_ref, width, height, &image.data, timestamp_ns)
    }

    /// Read the latest CRC32C-verified raw [`SensoryFrameSnapshot`] from a named slot.
    pub fn read_rgb24(&self, slot_ref: &str) -> Result<SensoryFrameSnapshot, SensoryRingError> {
        let slot_name = resolve_sensory_slot_name(slot_ref)?;
        self.inner.read_rgb24(slot_name)
    }

    /// Read the latest CRC32C-verified [`RgbImage`] and sequence number from a named slot.
    pub fn read_rgb_image(&self, slot_ref: &str) -> Result<(u64, RgbImage), SensoryRingError> {
        let snap = self.read_rgb24(slot_ref)?;
        let img = RgbImage::from_raw_rgb24(snap.width as usize, snap.height as usize, snap.rgb24)
            .map_err(|_| SensoryRingError::DimensionMismatch {
                width: snap.width,
                height: snap.height,
                byte_len: 0,
            })?;
        Ok((snap.seq, img))
    }

    /// Read and verify every slot in `slot_refs` in order (fail-closed on kill-switch, unknown
    /// slot, empty slot, or CRC32C mismatch).
    pub fn read_rgb_images_for_slots(
        &self,
        slot_refs: &[String],
    ) -> Result<Vec<RgbImage>, SensoryRingError> {
        if self.is_kill_switch_engaged() {
            return Err(SensoryRingError::KillSwitchEngaged);
        }
        let mut images = Vec::with_capacity(slot_refs.len());
        for slot_ref in slot_refs {
            let (_seq, img) = self.read_rgb_image(slot_ref)?;
            images.push(img);
        }
        Ok(images)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_slot_sensory_ring_round_trip_and_kill_switch() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("dhsens02_slots_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let ipc_path = dir.join("ipc.ring");
        let sens_path = derive_multi_sensory_ring_path(&ipc_path);
        assert_eq!(
            sens_path.file_name().and_then(|s| s.to_str()),
            Some(DEFAULT_MULTI_SENSORY_RING_FILENAME)
        );

        let writer =
            MultiSlotSensoryRing::create_or_open(&sens_path, &["ext", "wrist"], 1024).unwrap();
        let img = RgbImage::from_raw_rgb24(2, 2, vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3])
            .unwrap();
        let seq = writer
            .publish_rgb_image("sensory://ext", &img, 123_456)
            .unwrap();
        assert_eq!(seq, 2);

        let reader = MultiSlotSensoryRing::open_existing_auto(&sens_path).unwrap();
        let (rseq, rimg) = reader.read_rgb_image("ext").unwrap();
        assert_eq!(rseq, seq);
        assert_eq!(rimg.width, 2);
        assert_eq!(rimg.height, 2);
        assert_eq!(rimg.data, img.data);

        writer.engage_kill_switch();
        assert!(reader.is_kill_switch_engaged());
        assert!(matches!(
            reader.read_rgb_images_for_slots(&["ext".to_owned()]),
            Err(SensoryRingError::KillSwitchEngaged)
        ));

        drop(reader);
        drop(writer);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
