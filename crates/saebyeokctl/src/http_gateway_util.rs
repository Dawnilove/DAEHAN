// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Stateless HTTP/1.1 security & lifecycle helpers shared across `openai_server`,
//! `agent_compat`, `agent_compat_responses`, `ros2_state`, `token_store`, and `model_pin`
//! (`#![forbid(unsafe_code)]`, `0` external crates, `0` cloud/egress dependencies):
//! - `O_NOFOLLOW` + `fstat` regular-file opener (`0` TOCTOU)
//! - `< 50 ms` (`20 ms` tick) `TcpStream::peek` `ClientDisconnectWatcher` with instant Condvar stop
//! - `ToolCallSseHoldback` & canonical HTTP JSON response writers.

use std::fs::{self, File};
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use saebyeok_core::{BackendError, BackendInferRequest};

/// Peer-disconnect `peek` polling cadence (`20 ms`) guaranteeing `< 50 ms` cancellation propagation.
pub const DISCONNECT_PEEK_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Open a regular file using `O_NOFOLLOW` and inspect `file.metadata()` (`fstat`) on the opened FD,
/// rejecting symlinks, directories, FIFOs/devices/sockets, and hardlinked files (`nlink > 1`).
pub fn open_regular_file_nofollow(path: &Path) -> Result<(File, fs::Metadata), String> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        const O_NOFOLLOW: i32 = 0o100_000;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "aarch64", target_arch = "arm"))
        ))]
        const O_NOFOLLOW: i32 = 0o400_000;
        #[cfg(not(target_os = "linux"))]
        const O_NOFOLLOW: i32 = 0x0100;

        fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(path)
            .map_err(|e| format!("failed to open '{}' (O_NOFOLLOW): {e}", path.display()))?
    };
    #[cfg(not(unix))]
    let file = {
        let sym = fs::symlink_metadata(path)
            .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
        if sym.file_type().is_symlink() {
            return Err(format!("symlink forbidden at '{}'", path.display()));
        }
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?
    };

    let meta = file
        .metadata()
        .map_err(|e| format!("failed to fstat '{}': {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("'{}' must be a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(format!(
                "hardlinked file (nlink={}) forbidden at '{}'",
                meta.nlink(),
                path.display()
            ));
        }
    }
    Ok((file, meta))
}

/// Resolve current effective UID on Unix via `/proc/self/status` or `/proc/self` metadata.
#[must_use]
pub fn current_process_euid() -> Option<u32> {
    #[cfg(unix)]
    {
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
    #[cfg(not(unix))]
    {
        None
    }
}

/// RAII background watcher polling a cloned non-blocking `TcpStream` every `20 ms` via `peek`:
/// - Sets `cancel_flag = true` immediately on `Ok(0)` (client EOF / half-close) or socket reset.
/// - Wakes via `Condvar` on `Drop` so normal turn completion incurs `0 ms` sleep delay.
pub struct ClientDisconnectWatcher {
    stop_pair: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl ClientDisconnectWatcher {
    #[must_use]
    pub fn spawn(stream: &TcpStream, cancel_flag: Arc<AtomicBool>) -> Option<Self> {
        let dup = stream.try_clone().ok()?;
        let stop_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_bg = Arc::clone(&stop_pair);
        let handle = thread::Builder::new()
            .name("saebyeok-peer-watch".to_owned())
            .spawn(move || {
                let _ = dup.set_nonblocking(true);
                let mut buf = [0u8; 1];
                loop {
                    if cancel_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let disconnected = match dup.peek(&mut buf) {
                        Ok(0) => true,
                        Ok(_) => false,
                        Err(e) => !matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                        ),
                    };
                    if disconnected {
                        cancel_flag.store(true, Ordering::Release);
                        break;
                    }
                    let (lock, cv) = &*stop_bg;
                    let Ok(guard) = lock.lock() else {
                        break;
                    };
                    if *guard {
                        break;
                    }
                    let Ok((next, _)) = cv.wait_timeout(guard, DISCONNECT_PEEK_POLL_INTERVAL)
                    else {
                        break;
                    };
                    if *next {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            stop_pair,
            handle: Some(handle),
        })
    }
}

impl Drop for ClientDisconnectWatcher {
    fn drop(&mut self) {
        let (lock, cv) = &*self.stop_pair;
        if let Ok(mut g) = lock.lock() {
            *g = true;
            cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Fail-closed gateway validation enforcing `temperature <= 2.0` alongside core invariants.
pub(crate) fn validate_gateway_infer_request(req: &BackendInferRequest) -> Result<(), BackendError> {
    req.validate()?;
    if !req.temperature.is_finite() || req.temperature > 2.0 {
        return Err(BackendError::InvalidRequest(
            "temperature must be finite and in [0.0, 2.0]".to_owned(),
        ));
    }
    Ok(())
}

/// Classify backend error messages so `exceeds max_seq_len` returns HTTP `400`
/// (`context_length_exceeded`) instead of HTTP `500`.
pub(crate) fn classify_ipc_backend_error(raw: &str) -> BackendError {
    let cleaned = raw
        .strip_prefix("ERROR:")
        .map(str::trim)
        .unwrap_or_else(|| raw.trim())
        .to_owned();
    let lower = cleaned.to_ascii_lowercase();
    if lower.contains("exceeds max_seq_len")
        || lower.contains("context_length_exceeded")
        || lower.contains("context length")
    {
        BackendError::InvalidRequest(cleaned)
    } else {
        BackendError::InferenceFailed(cleaned)
    }
}

#[must_use]
pub(crate) fn unix_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn write_http_json(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    json_body: &str,
) -> std::io::Result<()> {
    write_http_json_with_headers(stream, status_code, status_text, &[], json_body)
}

pub(crate) fn write_http_json_with_headers(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    extra_headers: &[(&str, String)],
    json_body: &str,
) -> std::io::Result<()> {
    let bytes = json_body.as_bytes();
    let mut header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         X-Saebyeok-Server: saebyeokctl\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n",
        bytes.len()
    );
    for (k, v) in extra_headers {
        header.push_str(k);
        header.push_str(": ");
        header.push_str(v);
        header.push_str("\r\n");
    }
    header.push_str("Connection: close\r\n\r\n");
    stream.write_all(header.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::time::Instant;

    #[test]
    fn disconnect_watcher_fires_cancel_flag_within_50ms_on_peer_close() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server_stream, _) = listener.accept().unwrap();

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let _watcher =
            ClientDisconnectWatcher::spawn(&server_stream, Arc::clone(&cancel_flag)).unwrap();
        assert!(!cancel_flag.load(Ordering::Acquire));

        let t0 = Instant::now();
        drop(client);
        let deadline = Instant::now() + Duration::from_millis(50);
        while !cancel_flag.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            cancel_flag.load(Ordering::Acquire),
            "cancel_flag did not fire within 50 ms after client TCP close ({elapsed_ms:.2} ms)"
        );
        assert!(elapsed_ms < 50.0, "expected < 50 ms, got {elapsed_ms:.2} ms");
    }
}
