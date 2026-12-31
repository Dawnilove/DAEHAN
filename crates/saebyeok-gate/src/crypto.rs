// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified cryptographic primitives delegating to `saebyeok_contract::crypto`,
//! `/dev/urandom` OS CSPRNG nonce/key generation, and `O_NOFOLLOW` + `0600` strict
//! operator HMAC key file loading (`#![forbid(unsafe_code)]`, `0` external crates).

use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub use saebyeok_contract::crypto::{crc32c, ct_eq, hmac_sha256, sha256, Sha256};

use crate::error::GateError;

/// Constant-time equality over fixed 32-byte digests/MACs (delegates to `saebyeok_contract::crypto::ct_eq`
/// with `core::hint::black_box` anti-elision barrier).
#[inline(never)]
#[must_use]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    ct_eq(a, b)
}

/// Lowercase hexadecimal encoding helper.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    saebyeok_contract::crypto::to_hex_lower(bytes)
}

/// Parses exactly 64 hex characters into a 32-byte array.
#[must_use]
pub fn from_hex_32(s: &str) -> Option<[u8; 32]> {
    let raw = s.as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = decode_hex_nibble(raw[i * 2])?;
        let lo = decode_hex_nibble(raw[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

const fn decode_hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Fills `dst` with cryptographically strong OS entropy from `/dev/urandom` (`0` unsafe, `0` external crates).
pub fn fill_os_random(dst: &mut [u8]) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    let mut f = fs::File::open("/dev/urandom")
        .map_err(|e| format!("failed to open OS CSPRNG /dev/urandom: {e}"))?;
    f.read_exact(dst)
        .map_err(|e| format!("failed reading OS CSPRNG /dev/urandom: {e}"))?;
    Ok(())
}

/// Generates a fresh 32-byte ephemeral HMAC master key from `/dev/urandom` OS CSPRNG.
pub fn generate_ephemeral_key_32() -> Result<[u8; 32], String> {
    let mut key = [0u8; 32];
    fill_os_random(&mut key)?;
    Ok(key)
}

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generates a cryptographically unpredictable 16-byte challenge nonce backed by `/dev/urandom`
/// OS CSPRNG mixed with a monotonic sequence counter for domain-separated uniqueness.
pub fn generate_nonce_16_checked(domain_salt: &[u8]) -> Result<[u8; 16], GateError> {
    let mut os_rand = [0u8; 32];
    fill_os_random(&mut os_rand)
        .map_err(|msg| GateError::Io(std::io::Error::other(msg)))?;
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);

    let mut h = Sha256::new();
    h.update(b"saebyeok-gate-csprng-nonce-v2|");
    h.update(&os_rand);
    h.update(&(domain_salt.len() as u64).to_le_bytes());
    h.update(domain_salt);
    h.update(&seq.to_le_bytes());
    let digest = h.finalize();

    let mut nonce = [0u8; 16];
    nonce.copy_from_slice(&digest[..16]);
    Ok(nonce)
}

/// Convenience CSPRNG 16-byte nonce generator.
#[must_use]
pub fn generate_nonce_16(domain_salt: &[u8]) -> [u8; 16] {
    generate_nonce_16_checked(domain_salt).expect("OS CSPRNG /dev/urandom must be readable")
}

/// Strictly validates and loads a 32-byte operator HMAC key file:
/// - Opens with `O_NOFOLLOW` so symlinks are rejected atomically at open time (`0` TOCTOU).
/// - Inspects `file.metadata()` (`fstat`) on the opened descriptor: regular file, `<= 256` bytes,
///   `mode & 0o077 == 0` (`0600`/`0400` owner-only permissions), and owner UID == process EUID.
/// - Accepts either 64 hex characters (optional surrounding whitespace) or 32 raw bytes.
pub fn load_hmac_key_file_strict(path: &Path) -> Result<[u8; 32], String> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    const O_NOFOLLOW: i32 = 0o100_000;
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "aarch64", target_arch = "arm"))
    ))]
    const O_NOFOLLOW: i32 = 0o400_000;
    #[cfg(not(target_os = "linux"))]
    const O_NOFOLLOW: i32 = 0x0100;

    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(|e| {
            format!(
                "failed to open HMAC key file '{}' (O_NOFOLLOW): {e}",
                path.display()
            )
        })?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to fstat HMAC key file '{}': {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "HMAC key file '{}' must be a regular file",
            path.display()
        ));
    }
    if meta.len() > 256 {
        return Err(format!(
            "HMAC key file '{}' exceeds 256-byte limit (got {} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(format!(
            "HMAC key file '{}' must have 0600 permissions (no group/other access; got {:04o})",
            path.display(),
            mode
        ));
    }
    if let Some(current_euid) = current_process_euid() {
        if meta.uid() != current_euid {
            return Err(format!(
                "HMAC key file '{}' owner UID {} does not match process EUID {}",
                path.display(),
                meta.uid(),
                current_euid
            ));
        }
    }

    let mut raw = Vec::with_capacity(meta.len().min(256) as usize);
    file.take(257)
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read HMAC key file '{}': {e}", path.display()))?;
    if raw.len() > 256 {
        return Err(format!(
            "HMAC key file '{}' exceeds 256-byte limit",
            path.display()
        ));
    }

    if let Ok(text) = std::str::from_utf8(&raw) {
        if let Some(key) = from_hex_32(text.trim()) {
            return Ok(key);
        }
    }
    if raw.len() == 32 {
        let mut key = [0u8; 32];
        key.copy_from_slice(&raw);
        return Ok(key);
    }
    Err(format!(
        "HMAC key file '{}' must contain 64 hex characters or 32 raw bytes",
        path.display()
    ))
}

fn current_process_euid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:") {
                let mut cols = rest.split_whitespace();
                let _real = cols.next();
                if let Some(eff) = cols.next().and_then(|v| v.parse::<u32>().ok()) {
                    return Some(eff);
                }
            }
        }
    }
    fs::metadata("/proc/self").ok().map(|m| m.uid())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hmac_sha256_rfc4231_vectors() {
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            to_hex(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        let mac1 = hmac_sha256(&[0x0b; 20], b"Hi There");
        assert_eq!(
            to_hex(&mac1),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
    }

    #[test]
    fn crc32c_standard_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    }

    #[test]
    fn csprng_nonces_and_strict_key_loader_enforce_0600_nofollow_and_size_cap() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let n1 = generate_nonce_16(b"sess-1");
        let n2 = generate_nonce_16(b"sess-1");
        assert_ne!(n1, n2);

        let k1 = generate_ephemeral_key_32().expect("ephemeral key 1");
        let k2 = generate_ephemeral_key_32().expect("ephemeral key 2");
        assert_ne!(k1, k2);

        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("sbg_hmac_strict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let key_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let valid_path = dir.join("valid.key");
        fs::write(&valid_path, format!("{key_hex}\n")).unwrap();
        fs::set_permissions(&valid_path, fs::Permissions::from_mode(0o600)).unwrap();
        let loaded = load_hmac_key_file_strict(&valid_path).expect("valid 0600 key");
        assert_eq!(to_hex(&loaded), key_hex);

        let loose_path = dir.join("loose.key");
        fs::write(&loose_path, key_hex).unwrap();
        fs::set_permissions(&loose_path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(load_hmac_key_file_strict(&loose_path).is_err());

        let sym_path = dir.join("sym.key");
        symlink(&valid_path, &sym_path).unwrap();
        assert!(load_hmac_key_file_strict(&sym_path).is_err());

        let big_path = dir.join("big.key");
        fs::write(&big_path, vec![b'a'; 300]).unwrap();
        fs::set_permissions(&big_path, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(load_hmac_key_file_strict(&big_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
