// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Device-scoped Bearer / `x-api-key` token store (`sbt_`), 4-bit RBAC, constant-time SHA-256
//! verification, Self-DoS-resistant 429 auth failure throttling, cross-process `.lock` file
//! serialization, `O_NOFOLLOW` + `(dev, ino, size, mtime, ctime)` live reload, `token purge`,
//! and `/healthz` HMAC-SHA256 proof helper (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use saebyeok_core::{json_escape_str, parse_json, JsonValue};
use saebyeok_gate::crypto::{ct_eq_32, from_hex_32, hmac_sha256, sha256, to_hex};
use saebyeok_gate::sync_dir;

use crate::http_gateway_util::{current_process_euid, open_regular_file_nofollow};

/// Maximum tokens retained in one token store snapshot (bounds constant-time scan).
pub const MAX_TOKENS: usize = 64;

/// Canonical token prefix (`sbt_<8hex_id>_<64hex_secret>`, total 77 ASCII bytes).
pub const TOKEN_PREFIX: &str = "sbt_";
pub const TOKEN_WIRE_LEN: usize = 4 + 8 + 1 + 64;
pub const MAX_AUTH_HEADER_BYTES: usize = 256;

/// 4-bit RBAC permission bitmask.
pub const ROLE_INFER: u8 = 0b0001;
pub const ROLE_READ: u8 = 0b0010;
pub const ROLE_ADMIN: u8 = 0b0100;
pub const ROLE_ACTUATE: u8 = 0b1000;
pub const ROLE_MASK_ALL: u8 = 0b1111;

/// Default auth failure throttling parameters (60s window, 10 failures -> 429 Retry-After).
pub const DEFAULT_AUTH_WINDOW_SECS: u64 = 60;
pub const DEFAULT_AUTH_MAX_FAILURES: usize = 10;
pub const DEFAULT_AUTH_LOCKOUT_SECS: u64 = 60;

const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(3);
const LOCK_STALE_AGE_SECS: u64 = 30;

/// 4-bit RBAC role mask (`INFER | READ | ADMIN | ACTUATE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleMask(pub u8);

impl RoleMask {
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits & ROLE_MASK_ALL)
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn has_all(self, required: u8) -> bool {
        let req = required & ROLE_MASK_ALL;
        (self.0 & req) == req
    }

    #[must_use]
    pub const fn has_any(self, mask: u8) -> bool {
        (self.0 & (mask & ROLE_MASK_ALL)) != 0
    }

    /// Parses comma-separated or preset role spec (`infer`, `read`, `admin`, `actuate`, `all`).
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("role mask must not be empty".to_owned());
        }
        let mut bits = 0u8;
        for part in trimmed.split(',') {
            match part.trim().to_ascii_lowercase().as_str() {
                "infer" => bits |= ROLE_INFER | ROLE_READ,
                "infer-only" => bits |= ROLE_INFER,
                "read" => bits |= ROLE_READ,
                "admin" => bits |= ROLE_ADMIN | ROLE_READ,
                "admin-only" => bits |= ROLE_ADMIN,
                "actuate" => bits |= ROLE_ACTUATE,
                "all" => bits |= ROLE_MASK_ALL,
                other => {
                    return Err(format!(
                        "unknown role '{other}' (expected infer, infer-only, read, admin, admin-only, actuate, all)"
                    ));
                }
            }
        }
        if bits == 0 {
            return Err("role mask resolved to 0".to_owned());
        }
        Ok(Self::new(bits))
    }

    #[must_use]
    pub fn format_names(self) -> String {
        let mut names = Vec::with_capacity(4);
        if self.0 & ROLE_INFER != 0 {
            names.push("infer");
        }
        if self.0 & ROLE_READ != 0 {
            names.push("read");
        }
        if self.0 & ROLE_ADMIN != 0 {
            names.push("admin");
        }
        if self.0 & ROLE_ACTUATE != 0 {
            names.push("actuate");
        }
        if names.is_empty() {
            "none".to_owned()
        } else {
            names.join(",")
        }
    }
}

/// Stored token metadata (never contains plaintext token; only SHA-256 digest).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRecord {
    pub token_id: String,
    pub device_label: String,
    pub role_mask: RoleMask,
    pub token_sha256: [u8; 32],
    pub created_unix_s: u64,
    pub expires_unix_s: Option<u64>,
    pub revoked_unix_s: Option<u64>,
}

impl TokenRecord {
    #[must_use]
    pub fn status_label(&self, now_unix_s: u64) -> &'static str {
        if self.revoked_unix_s.is_some() {
            "revoked"
        } else if self.expires_unix_s.is_some_and(|exp| now_unix_s >= exp) {
            "expired"
        } else {
            "active"
        }
    }
}

/// Serializable snapshot of the token store.
#[derive(Debug, Clone)]
pub struct TokenStoreSnapshot {
    pub schema_version: u32,
    pub auth_epoch: u64,
    pub tokens: Vec<TokenRecord>,
}

impl Default for TokenStoreSnapshot {
    fn default() -> Self {
        Self {
            schema_version: 1,
            auth_epoch: 1,
            tokens: Vec::new(),
        }
    }
}

/// Authenticated caller identity returned after constant-time SHA-256 match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedPrincipal {
    pub token_id: String,
    pub device_label: String,
    pub role_mask: RoleMask,
    pub issued_epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthFailure {
    MissingToken,
    MalformedToken,
    InvalidToken,
    TokenRevoked,
    TokenExpired,
    RateLimited { retry_after_s: u64 },
}

impl AuthFailure {
    #[must_use]
    pub const fn http_status(&self) -> (u16, &'static str) {
        match self {
            Self::RateLimited { .. } => (429, "Too Many Requests"),
            _ => (401, "Unauthorized"),
        }
    }

    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::MissingToken => "auth_missing",
            Self::MalformedToken => "auth_malformed",
            Self::InvalidToken => "auth_invalid",
            Self::TokenRevoked => "token_revoked",
            Self::TokenExpired => "token_expired",
            Self::RateLimited { .. } => "auth_rate_limited",
        }
    }
}

/// Self-DoS-resistant sliding-window failure limiter.
pub struct AuthFailureLimiter {
    window_secs: u64,
    max_failures: usize,
    lockout_secs: u64,
    state: Mutex<FailureState>,
}

struct FailureState {
    timestamps: VecDeque<u64>,
    lockout_until: u64,
}

impl AuthFailureLimiter {
    #[must_use]
    pub fn new(window_secs: u64, max_failures: usize, lockout_secs: u64) -> Self {
        Self {
            window_secs: window_secs.max(1),
            max_failures: max_failures.max(1),
            lockout_secs: lockout_secs.max(1),
            state: Mutex::new(FailureState {
                timestamps: VecDeque::with_capacity(max_failures + 1),
                lockout_until: 0,
            }),
        }
    }

    #[must_use]
    pub fn default_config() -> Self {
        Self::new(
            DEFAULT_AUTH_WINDOW_SECS,
            DEFAULT_AUTH_MAX_FAILURES,
            DEFAULT_AUTH_LOCKOUT_SECS,
        )
    }

    /// Records a failed auth attempt and returns `Some(retry_after_s)` when throttled (429).
    pub fn record_failure(&self, now_unix_s: u64) -> Option<u64> {
        let Ok(mut st) = self.state.lock() else {
            return Some(self.lockout_secs);
        };
        if now_unix_s < st.lockout_until {
            return Some((st.lockout_until - now_unix_s).max(1));
        }
        let cutoff = now_unix_s.saturating_sub(self.window_secs);
        while st.timestamps.front().is_some_and(|&ts| ts <= cutoff) {
            st.timestamps.pop_front();
        }
        st.timestamps.push_back(now_unix_s);
        if st.timestamps.len() >= self.max_failures {
            st.lockout_until = now_unix_s.saturating_add(self.lockout_secs);
            return Some(self.lockout_secs);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DiskFileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

struct CrossProcessLockGuard {
    lock_path: PathBuf,
}

impl Drop for CrossProcessLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

fn try_reap_stale_lock(lock_path: &Path, now_s: u64) {
    let Ok(raw) = fs::read_to_string(lock_path) else {
        return;
    };
    let mut parts = raw.split_whitespace();
    let pid = parts.next().and_then(|s| s.parse::<u32>().ok());
    let ts = parts.next().and_then(|s| s.parse::<u64>().ok());
    let dead_pid = pid.is_some_and(|p| p != std::process::id() && !is_pid_alive(p));
    let expired = ts.is_some_and(|t| now_s.saturating_sub(t) >= LOCK_STALE_AGE_SECS);
    if dead_pid || expired {
        let _ = fs::remove_file(lock_path);
    }
}

fn acquire_cross_process_lock(store_path: &Path) -> Result<CrossProcessLockGuard, String> {
    if let Some(parent) = store_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }
    }
    let fname = store_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("tokens.json");
    let lock_path = store_path.with_file_name(format!(".{fname}.lock"));
    let deadline = Instant::now() + LOCK_ACQUIRE_TIMEOUT;

    loop {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&lock_path) {
            Ok(mut f) => {
                let payload = format!("{} {}\n", std::process::id(), now_unix_secs());
                let _ = f.write_all(payload.as_bytes());
                let _ = f.sync_all();
                return Ok(CrossProcessLockGuard { lock_path });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                try_reap_stale_lock(&lock_path, now_unix_secs());
                if Instant::now() >= deadline {
                    return Err(format!(
                        "timed out acquiring token store lock '{}'",
                        lock_path.display()
                    ));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                return Err(format!(
                    "failed to create token store lock '{}': {e}",
                    lock_path.display()
                ));
            }
        }
    }
}

/// Thread-safe & multi-process-safe token store backed by a `0600` JSON file.
pub struct TokenStore {
    path: Option<PathBuf>,
    io_lock: Mutex<()>,
    last_disk_stamp: Mutex<Option<DiskFileStamp>>,
    snapshot: RwLock<TokenStoreSnapshot>,
}

impl TokenStore {
    #[must_use]
    pub fn in_memory(snapshot: TokenStoreSnapshot) -> Self {
        Self {
            path: None,
            io_lock: Mutex::new(()),
            last_disk_stamp: Mutex::new(None),
            snapshot: RwLock::new(snapshot),
        }
    }

    /// Loads an existing token store from disk (`O_NOFOLLOW` + `fstat` `0600` + UID check)
    /// or initializes an empty one if `create_if_missing` is true.
    pub fn load_from_file(path: &Path, create_if_missing: bool) -> Result<Self, String> {
        if !path.exists() {
            if create_if_missing {
                let store = Self {
                    path: Some(path.to_path_buf()),
                    io_lock: Mutex::new(()),
                    last_disk_stamp: Mutex::new(None),
                    snapshot: RwLock::new(TokenStoreSnapshot::default()),
                };
                store.persist_initial_if_missing()?;
                return Ok(store);
            }
            return Err(format!("token store not found: {}", path.display()));
        }
        let (raw, stamp) = read_secure_file_with_stamp(path)?;
        let snap = parse_snapshot_json(&raw)?;
        Ok(Self {
            path: Some(path.to_path_buf()),
            io_lock: Mutex::new(()),
            last_disk_stamp: Mutex::new(Some(stamp)),
            snapshot: RwLock::new(snap),
        })
    }

    fn persist_initial_if_missing(&self) -> Result<(), String> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        let _io = self
            .io_lock
            .lock()
            .map_err(|_| "token store io lock poisoned".to_owned())?;
        let _xlock = acquire_cross_process_lock(path)?;
        if path.exists() {
            let (raw, stamp) = read_secure_file_with_stamp(path)?;
            let disk_snap = parse_snapshot_json(&raw)?;
            let mut snap = self
                .snapshot
                .write()
                .map_err(|_| "token store lock poisoned".to_owned())?;
            *snap = disk_snap;
            if let Ok(mut g) = self.last_disk_stamp.lock() {
                *g = Some(stamp);
            }
            return Ok(());
        }
        let serialized = {
            let snap = self
                .snapshot
                .read()
                .map_err(|_| "token store lock poisoned".to_owned())?;
            serialize_snapshot_json(&snap)
        };
        write_file_atomic_0600(path, serialized.as_bytes())?;
        let (_, stamp) = read_secure_file_with_stamp(path)?;
        if let Ok(mut g) = self.last_disk_stamp.lock() {
            *g = Some(stamp);
        }
        Ok(())
    }

    /// Reloads snapshot from disk when `(dev, ino, len, mtime, ctime)` changed.
    fn refresh_from_disk_if_changed(&self) -> Result<(), String> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        let stamp = inspect_secure_file_stamp(path)?;
        {
            let guard = self
                .last_disk_stamp
                .lock()
                .map_err(|_| "token store stamp lock poisoned".to_owned())?;
            if *guard == Some(stamp) {
                return Ok(());
            }
        }
        let _io = self
            .io_lock
            .lock()
            .map_err(|_| "token store io lock poisoned".to_owned())?;
        let (raw, stamp2) = read_secure_file_with_stamp(path)?;
        let new_snap = parse_snapshot_json(&raw)?;
        {
            let mut snap = self
                .snapshot
                .write()
                .map_err(|_| "token store lock poisoned".to_owned())?;
            *snap = new_snap;
        }
        if let Ok(mut guard) = self.last_disk_stamp.lock() {
            *guard = Some(stamp2);
        }
        Ok(())
    }

    fn mutate_atomically<T, F>(&self, mutator: F) -> Result<T, String>
    where
        F: FnOnce(&mut TokenStoreSnapshot) -> Result<(bool, T), String>,
    {
        let _io = self
            .io_lock
            .lock()
            .map_err(|_| "token store io lock poisoned".to_owned())?;
        let _xlock = match self.path {
            Some(ref p) => Some(acquire_cross_process_lock(p)?),
            None => None,
        };

        let mut working = if let Some(ref path) = self.path {
            if path.exists() {
                let (raw, _) = read_secure_file_with_stamp(path)?;
                parse_snapshot_json(&raw)?
            } else {
                self.snapshot
                    .read()
                    .map_err(|_| "token store lock poisoned".to_owned())?
                    .clone()
            }
        } else {
            self.snapshot
                .read()
                .map_err(|_| "token store lock poisoned".to_owned())?
                .clone()
        };

        let (changed, out) = mutator(&mut working)?;
        if changed {
            if let Some(ref path) = self.path {
                let serialized = serialize_snapshot_json(&working);
                // Persist and fsync to disk BEFORE mutating in-memory snapshot!
                write_file_atomic_0600(path, serialized.as_bytes())?;
                let (_, new_stamp) = read_secure_file_with_stamp(path)?;
                if let Ok(mut g) = self.last_disk_stamp.lock() {
                    *g = Some(new_stamp);
                }
            }
        }
        {
            let mut snap = self
                .snapshot
                .write()
                .map_err(|_| "token store lock poisoned".to_owned())?;
            *snap = working;
        }
        Ok(out)
    }

    /// Issues a new `sbt_<8hex>_<64hex>` token using `/dev/urandom` CSPRNG (fail-closed).
    pub fn issue_token(
        &self,
        device_label: &str,
        role_mask: RoleMask,
        ttl_days: Option<u64>,
        now_unix_s: u64,
    ) -> Result<(String, TokenRecord), String> {
        validate_device_label(device_label)?;
        if role_mask.bits() == 0 {
            return Err("role_mask must have at least one permission bit set".to_owned());
        }

        let mut entropy = [0u8; 36];
        read_urandom_exact(&mut entropy)?;
        let token_id = to_hex(&entropy[..4]);
        let secret_hex = to_hex(&entropy[4..]);
        let plaintext = format!("{TOKEN_PREFIX}{token_id}_{secret_hex}");
        debug_assert_eq!(plaintext.len(), TOKEN_WIRE_LEN);

        let digest = sha256(plaintext.as_bytes());
        for b in &mut entropy {
            *b = 0;
        }
        std::hint::black_box(&entropy);

        let expires_unix_s =
            ttl_days.map(|days| now_unix_s.saturating_add(days.saturating_mul(86_400)));
        let record = TokenRecord {
            token_id,
            device_label: device_label.to_owned(),
            role_mask,
            token_sha256: digest,
            created_unix_s: now_unix_s,
            expires_unix_s,
            revoked_unix_s: None,
        };

        let saved = self.mutate_atomically(|snap| {
            if snap.tokens.len() >= MAX_TOKENS {
                return Err(format!(
                    "token store limit reached (MAX_TOKENS={MAX_TOKENS}); run 'saebyeokctl token purge'"
                ));
            }
            snap.auth_epoch = snap.auth_epoch.saturating_add(1);
            snap.tokens.push(record.clone());
            Ok((true, record))
        })?;
        Ok((plaintext, saved))
    }

    /// Revokes a token by its public 8-hex `token_id`, bumping `auth_epoch`.
    pub fn revoke_token(&self, token_id: &str, now_unix_s: u64) -> Result<bool, String> {
        self.mutate_atomically(|snap| {
            let mut changed = false;
            for rec in &mut snap.tokens {
                if rec.token_id == token_id {
                    if rec.revoked_unix_s.is_none() {
                        rec.revoked_unix_s = Some(now_unix_s);
                        snap.auth_epoch = snap.auth_epoch.saturating_add(1);
                        changed = true;
                    }
                    break;
                }
            }
            Ok((changed, changed))
        })
    }

    /// Purges all revoked or expired token records from the store, freeing capacity under `MAX_TOKENS`.
    pub fn purge_inactive_tokens(&self, now_unix_s: u64) -> Result<usize, String> {
        self.mutate_atomically(|snap| {
            let before = snap.tokens.len();
            snap.tokens.retain(|r| {
                r.revoked_unix_s.is_none() && !r.expires_unix_s.is_some_and(|exp| now_unix_s >= exp)
            });
            let removed = before.saturating_sub(snap.tokens.len());
            if removed > 0 {
                snap.auth_epoch = snap.auth_epoch.saturating_add(1);
            }
            Ok((removed > 0, removed))
        })
    }

    /// Lists token metadata (hashes are NEVER returned in public listings).
    pub fn list_records(&self) -> Result<(u64, Vec<TokenRecord>), String> {
        let _ = self.refresh_from_disk_if_changed();
        let snap = self
            .snapshot
            .read()
            .map_err(|_| "token store lock poisoned".to_owned())?;
        Ok((snap.auth_epoch, snap.tokens.clone()))
    }

    /// Constant-time full-scan verification without early exit.
    pub fn verify_raw_token(
        &self,
        raw_token: &str,
        now_unix_s: u64,
    ) -> Result<AuthenticatedPrincipal, AuthFailure> {
        if self.refresh_from_disk_if_changed().is_err() {
            return Err(AuthFailure::InvalidToken);
        }
        if raw_token.len() != TOKEN_WIRE_LEN || !raw_token.starts_with(TOKEN_PREFIX) {
            let _ = sha256(raw_token.as_bytes());
            return Err(AuthFailure::MalformedToken);
        }
        let candidate = sha256(raw_token.as_bytes());
        let Ok(snap) = self.snapshot.read() else {
            return Err(AuthFailure::InvalidToken);
        };

        let mut matched_idx: Option<usize> = None;
        for (idx, rec) in snap.tokens.iter().enumerate() {
            if ct_eq_32(&candidate, &rec.token_sha256) {
                matched_idx = Some(idx);
            }
        }

        let rec = matched_idx
            .map(|i| &snap.tokens[i])
            .ok_or(AuthFailure::InvalidToken)?;

        if rec.revoked_unix_s.is_some() {
            return Err(AuthFailure::TokenRevoked);
        }
        if rec.expires_unix_s.is_some_and(|exp| now_unix_s >= exp) {
            return Err(AuthFailure::TokenExpired);
        }

        Ok(AuthenticatedPrincipal {
            token_id: rec.token_id.clone(),
            device_label: rec.device_label.clone(),
            role_mask: rec.role_mask,
            issued_epoch: snap.auth_epoch,
        })
    }

    /// Authenticates `Authorization: Bearer`, Anthropic `x-api-key`, or `x-goog-api-key`
    /// with Self-DoS-resistant 429 throttling.
    pub fn authenticate_headers_with_x_api_key(
        &self,
        limiter: &AuthFailureLimiter,
        authorization: Option<&str>,
        x_api_key: Option<&str>,
        x_goog_api_key: Option<&str>,
        now_unix_s: u64,
    ) -> Result<AuthenticatedPrincipal, AuthFailure> {
        let extracted = extract_bearer_or_api_key_v2(authorization, x_api_key, x_goog_api_key);
        match extracted {
            Ok(raw_token) => match self.verify_raw_token(raw_token, now_unix_s) {
                Ok(principal) => Ok(principal),
                Err(err) => {
                    if let Some(retry_after_s) = limiter.record_failure(now_unix_s) {
                        Err(AuthFailure::RateLimited { retry_after_s })
                    } else {
                        Err(err)
                    }
                }
            },
            Err(err) => {
                if let Some(retry_after_s) = limiter.record_failure(now_unix_s) {
                    Err(AuthFailure::RateLimited { retry_after_s })
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Backward-compatible 2-header wrapper (`Authorization` + `x-goog-api-key`).
    pub fn authenticate_headers(
        &self,
        limiter: &AuthFailureLimiter,
        authorization: Option<&str>,
        x_goog_api_key: Option<&str>,
        now_unix_s: u64,
    ) -> Result<AuthenticatedPrincipal, AuthFailure> {
        self.authenticate_headers_with_x_api_key(
            limiter,
            authorization,
            None,
            x_goog_api_key,
            now_unix_s,
        )
    }
}

/// Extracts token from `Authorization: Bearer <token>`, `x-api-key`, or `x-goog-api-key`.
pub fn extract_bearer_or_api_key_v2<'a>(
    authorization: Option<&'a str>,
    x_api_key: Option<&'a str>,
    x_goog_api_key: Option<&'a str>,
) -> Result<&'a str, AuthFailure> {
    if let Some(auth) = authorization {
        if auth.len() > MAX_AUTH_HEADER_BYTES {
            return Err(AuthFailure::MalformedToken);
        }
        let mut parts = auth.splitn(2, ' ');
        let scheme = parts.next().unwrap_or("");
        let token = parts.next().unwrap_or("");
        if !scheme.eq_ignore_ascii_case("bearer")
            || token.is_empty()
            || token
                .bytes()
                .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(AuthFailure::MalformedToken);
        }
        return Ok(token);
    }
    for key_hdr in [x_api_key, x_goog_api_key].into_iter().flatten() {
        if key_hdr.len() > MAX_AUTH_HEADER_BYTES || key_hdr.is_empty() {
            return Err(AuthFailure::MalformedToken);
        }
        if key_hdr
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(AuthFailure::MalformedToken);
        }
        return Ok(key_hdr);
    }
    Err(AuthFailure::MissingToken)
}

/// Backward-compatible 2-header extractor.
pub fn extract_bearer_or_api_key<'a>(
    authorization: Option<&'a str>,
    x_goog_api_key: Option<&'a str>,
) -> Result<&'a str, AuthFailure> {
    extract_bearer_or_api_key_v2(authorization, None, x_goog_api_key)
}

/// Validates device label: `2..=32` chars, `[a-z0-9][a-z0-9_-]*` (rejects emails/control chars).
pub fn validate_device_label(label: &str) -> Result<(), String> {
    let bytes = label.as_bytes();
    if bytes.len() < 2 || bytes.len() > 32 {
        return Err("device label must be 2..=32 ASCII characters".to_owned());
    }
    if !matches!(bytes[0], b'a'..=b'z' | b'0'..=b'9') {
        return Err("device label must start with lowercase ASCII letter or digit".to_owned());
    }
    for &b in &bytes[1..] {
        if !matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_') {
            return Err(format!(
                "device label contains invalid character '{}' (only a-z, 0-9, '-', '_' allowed)",
                b as char
            ));
        }
    }
    Ok(())
}

/// Reads exact cryptographically secure random bytes from `/dev/urandom` (fail-closed).
pub fn read_urandom_exact(buf: &mut [u8]) -> Result<(), String> {
    let mut f = File::open("/dev/urandom")
        .map_err(|e| format!("CSPRNG fail-closed: cannot open /dev/urandom: {e}"))?;
    f.read_exact(buf)
        .map_err(|e| format!("CSPRNG fail-closed: short read from /dev/urandom: {e}"))
}

/// Loads a 32-byte `/healthz` HMAC key (64 hex chars or 32 raw bytes) or creates one (`0600`).
pub fn load_or_create_health_hmac_key(path: &Path) -> Result<[u8; 32], String> {
    if path.exists() {
        let (file, meta) = open_regular_file_nofollow(path)?;
        verify_secure_fd_metadata(&meta, path)?;
        let mut data = Vec::with_capacity((meta.len() as usize).min(256));
        file.take(4096)
            .read_to_end(&mut data)
            .map_err(|e| format!("failed to read health HMAC key '{}': {e}", path.display()))?;
        if data.len() == 32 {
            let mut key = [0u8; 32];
            key.copy_from_slice(&data);
            return Ok(key);
        }
        let s = String::from_utf8(data).map_err(|_| {
            "health HMAC key file is neither 32 raw bytes nor valid UTF-8 hex".to_owned()
        })?;
        return from_hex_32(s.trim())
            .ok_or_else(|| "health HMAC key file must be 64 hex chars or 32 raw bytes".to_owned());
    }

    let mut key = [0u8; 32];
    read_urandom_exact(&mut key)?;
    let hex = format!("{}\n", to_hex(&key));
    write_file_atomic_0600(path, hex.as_bytes())?;
    Ok(key)
}

/// Strictly loads a Bearer token (`sbt_...`) from a `0600` regular file (`O_NOFOLLOW` + UID check).
pub fn load_bearer_token_file_strict(path: &Path) -> Result<String, String> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    verify_secure_fd_metadata(&meta, path)?;
    if meta.len() > 1024 {
        return Err(format!(
            "token file '{}' exceeds 1024-byte limit",
            path.display()
        ));
    }
    let mut raw = String::new();
    file.take(1025)
        .read_to_string(&mut raw)
        .map_err(|e| format!("failed to read token file '{}': {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return Err(format!(
            "token file '{}' must contain a single valid token line",
            path.display()
        ));
    }
    Ok(trimmed.to_owned())
}

/// Computes domain-separated `/healthz?n=<nonce>` HMAC-SHA256 proof.
pub fn compute_healthz_hmac(
    key: &[u8; 32],
    raw_nonce: &str,
) -> Result<(String, String), &'static str> {
    let bytes = raw_nonce.as_bytes();
    if bytes.len() < 32 || bytes.len() > 64 || !bytes.iter().all(u8::is_ascii_hexdigit) {
        return Err("invalid_nonce");
    }
    let nonce_lower = raw_nonce.to_ascii_lowercase();
    let mut preimage = Vec::with_capacity(20 + nonce_lower.len());
    preimage.extend_from_slice(b"saebyeok-healthz-v1:");
    preimage.extend_from_slice(nonce_lower.as_bytes());
    let mac = hmac_sha256(key, &preimage);
    Ok((nonce_lower, to_hex(&mac)))
}

/// Current UNIX timestamp in seconds.
#[must_use]
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn verify_secure_fd_metadata(meta: &fs::Metadata, path: &Path) -> Result<DiskFileStamp, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let mode = meta.permissions().mode();
        if mode & 0o077 != 0 {
            return Err(format!(
                "insecure permissions {:o} on security file '{}' (must be 0600 or stricter)",
                mode & 0o777,
                path.display()
            ));
        }
        if let Some(euid) = current_process_euid() {
            if meta.uid() != euid {
                return Err(format!(
                    "security file '{}' owner UID {} does not match process EUID {}",
                    path.display(),
                    meta.uid(),
                    euid
                ));
            }
        }
        Ok(DiskFileStamp {
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .unwrap_or_default();
        Ok(DiskFileStamp {
            dev: 0,
            ino: 0,
            len: meta.len(),
            mtime_sec: mtime.as_secs() as i64,
            mtime_nsec: i64::from(mtime.subsec_nanos()),
            ctime_sec: 0,
            ctime_nsec: 0,
        })
    }
}

fn inspect_secure_file_stamp(path: &Path) -> Result<DiskFileStamp, String> {
    let (_file, meta) = open_regular_file_nofollow(path)?;
    verify_secure_fd_metadata(&meta, path)
}

fn read_secure_file_with_stamp(path: &Path) -> Result<(String, DiskFileStamp), String> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    let stamp = verify_secure_fd_metadata(&meta, path)?;
    if meta.len() > 2 * 1024 * 1024 {
        return Err(format!(
            "security file '{}' exceeds 2 MiB ceiling",
            path.display()
        ));
    }
    let mut raw = String::with_capacity((meta.len() as usize).min(65_536));
    file.take(2 * 1024 * 1024 + 1)
        .read_to_string(&mut raw)
        .map_err(|e| format!("failed to read token store '{}': {e}", path.display()))?;
    Ok((raw, stamp))
}

pub(crate) fn write_file_atomic_0600(path: &Path, content: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("store");
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create temp file '{}': {e}", tmp_path.display()))?
    };
    #[cfg(not(unix))]
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|e| format!("failed to create temp file '{}': {e}", tmp_path.display()))?;

    if let Err(e) = file.write_all(content).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to write/fsync temp file '{}': {e}",
            tmp_path.display()
        ));
    }
    drop(file);

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "atomic rename '{}' -> '{}' failed: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = sync_dir(parent);
    }
    Ok(())
}

fn serialize_snapshot_json(snap: &TokenStoreSnapshot) -> String {
    let entries: Vec<String> = snap
        .tokens
        .iter()
        .map(|r| {
            let exp = r
                .expires_unix_s
                .map_or_else(|| "null".to_owned(), |v| v.to_string());
            let rev = r
                .revoked_unix_s
                .map_or_else(|| "null".to_owned(), |v| v.to_string());
            format!(
                "    {{\"token_id\":{},\"device_label\":{},\"role_mask\":{},\"roles\":{},\"token_sha256\":{},\"created_unix_s\":{},\"expires_unix_s\":{exp},\"revoked_unix_s\":{rev}}}",
                json_escape_str(&r.token_id),
                json_escape_str(&r.device_label),
                r.role_mask.bits(),
                json_escape_str(&r.role_mask.format_names()),
                json_escape_str(&to_hex(&r.token_sha256)),
                r.created_unix_s,
            )
        })
        .collect();
    format!(
        "{{\n  \"schema_version\": {},\n  \"auth_epoch\": {},\n  \"tokens\": [\n{}\n  ]\n}}\n",
        snap.schema_version,
        snap.auth_epoch,
        entries.join(",\n")
    )
}

fn parse_snapshot_json(raw: &str) -> Result<TokenStoreSnapshot, String> {
    let root = parse_json(raw).map_err(|e| format!("invalid token store JSON: {e}"))?;
    let schema_version = root
        .get("schema_version")
        .and_then(JsonValue::as_u64)
        .unwrap_or(1) as u32;
    let auth_epoch = root
        .get("auth_epoch")
        .and_then(JsonValue::as_u64)
        .unwrap_or(1);
    let arr = root
        .get("tokens")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "token store JSON missing 'tokens' array".to_owned())?;
    if arr.len() > MAX_TOKENS {
        return Err(format!("token store exceeds MAX_TOKENS={MAX_TOKENS}"));
    }
    let mut tokens = Vec::with_capacity(arr.len());
    for item in arr {
        let token_id = item
            .get("token_id")
            .and_then(JsonValue::as_str)
            .ok_or("token record missing token_id")?
            .to_owned();
        let device_label = item
            .get("device_label")
            .and_then(JsonValue::as_str)
            .ok_or("token record missing device_label")?
            .to_owned();
        let role_u64 = item
            .get("role_mask")
            .and_then(JsonValue::as_u64)
            .ok_or("token record missing role_mask")?;
        let role_bits =
            u8::try_from(role_u64).map_err(|_| "token record role_mask out of u8 range")?;
        if role_bits == 0 || (role_bits & !ROLE_MASK_ALL) != 0 {
            return Err(format!(
                "token record has invalid 4-bit role_mask 0x{role_bits:02x}"
            ));
        }
        let sha_hex = item
            .get("token_sha256")
            .and_then(JsonValue::as_str)
            .ok_or("token record missing token_sha256")?;
        let token_sha256 =
            from_hex_32(sha_hex).ok_or("token record has invalid 64-hex token_sha256")?;
        let created_unix_s = item
            .get("created_unix_s")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let expires_unix_s = item.get("expires_unix_s").and_then(JsonValue::as_u64);
        let revoked_unix_s = item.get("revoked_unix_s").and_then(JsonValue::as_u64);
        tokens.push(TokenRecord {
            token_id,
            device_label,
            role_mask: RoleMask::new(role_bits),
            token_sha256,
            created_unix_s,
            expires_unix_s,
            revoked_unix_s,
        });
    }
    Ok(TokenStoreSnapshot {
        schema_version,
        auth_epoch,
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue_verify_revoke_x_api_key_purge_and_rbac_4bit() {
        let store = TokenStore::in_memory(TokenStoreSnapshot::default());
        let now = 1_798_590_000u64;
        let (infer_tok, infer_rec) = store
            .issue_token(
                "win-laptop-orca",
                RoleMask::parse("infer").unwrap(),
                Some(30),
                now,
            )
            .expect("issue infer");
        let (admin_tok, _admin_rec) = store
            .issue_token("desktop-admin", RoleMask::parse("admin").unwrap(), None, now)
            .expect("issue admin");

        assert!(infer_tok.starts_with(TOKEN_PREFIX));
        assert_eq!(infer_tok.len(), TOKEN_WIRE_LEN);
        assert!(infer_rec.role_mask.has_all(ROLE_INFER | ROLE_READ));
        assert!(!infer_rec.role_mask.has_all(ROLE_ADMIN));
        assert!(!infer_rec.role_mask.has_all(ROLE_ACTUATE));

        // Anthropic x-api-key header authenticates identically to Authorization: Bearer!
        let limiter = AuthFailureLimiter::default_config();
        let p_x = store
            .authenticate_headers_with_x_api_key(&limiter, None, Some(&infer_tok), None, now + 5)
            .expect("x-api-key auth");
        assert_eq!(p_x.device_label, "win-laptop-orca");

        let p_adm = store
            .verify_raw_token(&admin_tok, now + 10)
            .expect("valid admin");
        assert!(p_adm.role_mask.has_all(ROLE_ADMIN | ROLE_READ));

        assert_eq!(
            store.verify_raw_token(&infer_tok, now + 31 * 86_400),
            Err(AuthFailure::TokenExpired)
        );
        assert!(store.revoke_token(&infer_rec.token_id, now + 20).unwrap());
        assert_eq!(
            store.verify_raw_token(&infer_tok, now + 21),
            Err(AuthFailure::TokenRevoked)
        );

        // Purge removes revoked/expired records while preserving active admin_tok
        let purged = store.purge_inactive_tokens(now + 22).expect("purge");
        assert_eq!(purged, 1);
        assert_eq!(store.list_records().unwrap().1.len(), 1);
        assert!(store.verify_raw_token(&admin_tok, now + 22).is_ok());
    }

    #[test]
    fn self_dos_resistant_429_allows_valid_token_during_invalid_flood() {
        let store = TokenStore::in_memory(TokenStoreSnapshot::default());
        let now = 1_800_000_000u64;
        let (valid_tok, _) = store
            .issue_token("legit-laptop", RoleMask::parse("infer").unwrap(), None, now)
            .unwrap();
        let limiter = AuthFailureLimiter::new(60, 3, 120);

        let bad_hdr = format!("Bearer {TOKEN_PREFIX}deadbeef_{}", "0".repeat(64));
        assert_eq!(
            store.authenticate_headers(&limiter, Some(&bad_hdr), None, now),
            Err(AuthFailure::InvalidToken)
        );
        assert_eq!(
            store.authenticate_headers(&limiter, Some(&bad_hdr), None, now + 1),
            Err(AuthFailure::InvalidToken)
        );
        assert!(matches!(
            store.authenticate_headers(&limiter, Some(&bad_hdr), None, now + 2),
            Err(AuthFailure::RateLimited { retry_after_s: 120 })
        ));

        let valid_hdr = format!("Bearer {valid_tok}");
        let ok = store
            .authenticate_headers(&limiter, Some(&valid_hdr), None, now + 3)
            .expect("valid token must bypass failure throttle (no Self-DoS)");
        assert_eq!(ok.device_label, "legit-laptop");
    }

    #[test]
    fn healthz_hmac_proof_domain_separated_and_rejects_bad_nonce() {
        let key = [0x42u8; 32];
        assert!(compute_healthz_hmac(&key, "short").is_err());
        assert!(compute_healthz_hmac(&key, &"z".repeat(32)).is_err());

        let nonce = "0123456789ABCDEF0123456789abcdef";
        let (norm, proof) = compute_healthz_hmac(&key, nonce).expect("valid nonce");
        assert_eq!(norm, "0123456789abcdef0123456789abcdef");
        let expected = to_hex(&hmac_sha256(
            &key,
            b"saebyeok-healthz-v1:0123456789abcdef0123456789abcdef",
        ));
        assert_eq!(proof, expected);
    }

    #[test]
    fn device_label_rejects_emails_and_bad_chars() {
        assert!(validate_device_label("win-laptop-01").is_ok());
        assert!(validate_device_label("user@example.com").is_err());
        assert!(validate_device_label("A").is_err());
        assert!(validate_device_label("bad space").is_err());
    }

    #[test]
    fn external_cli_revoke_and_concurrent_mutations_serialize_via_lock_without_resurrection() {
        let dir = std::env::temp_dir().join(format!(
            "saebyeok_tok_reload_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let store_path = dir.join("tokens.json");

        let now = 1_800_000_000u64;
        let server_store = TokenStore::load_from_file(&store_path, true).unwrap();
        let (tok_a, rec_a) = server_store
            .issue_token("laptop-a", RoleMask::parse("infer").unwrap(), None, now)
            .unwrap();
        let (tok_b, rec_b) = server_store
            .issue_token("laptop-b", RoleMask::parse("infer").unwrap(), None, now)
            .unwrap();

        let cli_store = TokenStore::load_from_file(&store_path, false).unwrap();
        assert!(cli_store.revoke_token(&rec_a.token_id, now + 5).unwrap());

        // Same-second rename -> new inode detected immediately via 5-tuple DiskFileStamp!
        assert_eq!(
            server_store.verify_raw_token(&tok_a, now + 6),
            Err(AuthFailure::TokenRevoked)
        );
        assert!(server_store.verify_raw_token(&tok_b, now + 6).is_ok());

        assert!(server_store.revoke_token(&rec_b.token_id, now + 7).unwrap());
        let reloaded = TokenStore::load_from_file(&store_path, false).unwrap();
        assert_eq!(
            reloaded.verify_raw_token(&tok_a, now + 8),
            Err(AuthFailure::TokenRevoked)
        );
        assert_eq!(
            reloaded.verify_raw_token(&tok_b, now + 8),
            Err(AuthFailure::TokenRevoked)
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
