// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure Linux/Unix `AF_UNIX` transport (`0700` socket dir, `0600` socket file, stale-socket
//! check, RAII unlink, and transient `accept` error backoff without daemon termination).

use std::fs::{self, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub(super) enum AcceptPoll {
    Accepted(EndpointStream),
    Empty,
    TransientBackoff(Duration),
}

pub(super) struct BoundEndpoint {
    listener: UnixListener,
    path: PathBuf,
}

impl BoundEndpoint {
    pub(super) fn bind(path: &Path) -> Result<Self, String> {
        let parent = path
            .parent()
            .ok_or_else(|| format!("socket path '{}' has no parent dir", path.display()))?;
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create socket dir '{}': {e}", parent.display()))?;
        fs::set_permissions(parent, Permissions::from_mode(0o700)).map_err(|e| {
            format!(
                "failed to set 0700 permissions on socket dir '{}': {e}",
                parent.display()
            )
        })?;

        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if !meta.file_type().is_socket() {
                    return Err(format!(
                        "refusing to remove non-socket path '{}'",
                        path.display()
                    ));
                }
                if UnixStream::connect(path).is_ok() {
                    return Err(format!(
                        "socket '{}' is already bound by an active daemon",
                        path.display()
                    ));
                }
                fs::remove_file(path).map_err(|e| {
                    format!("failed to unlink stale socket '{}': {e}", path.display())
                })?;
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "failed to stat socket path '{}': {e}",
                    path.display()
                ));
            }
        }

        let listener = UnixListener::bind(path)
            .map_err(|e| format!("UnixListener::bind('{}') failed: {e}", path.display()))?;
        fs::set_permissions(path, Permissions::from_mode(0o600)).map_err(|e| {
            let _ = fs::remove_file(path);
            format!(
                "failed to set 0600 permissions on socket '{}': {e}",
                path.display()
            )
        })?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking failed on '{}': {e}", path.display()))?;
        Ok(Self {
            listener,
            path: path.to_path_buf(),
        })
    }

    /// Non-blocking accept that classifies transient OS errors (`WouldBlock`, `Interrupted`,
    /// `ConnectionAborted`, `EMFILE`/`ENFILE`) into safe backoff delays instead of crashing `saebyeok-gated`.
    pub(super) fn poll_accept(&self) -> AcceptPoll {
        match self.listener.accept() {
            Ok((stream, _addr)) => {
                if stream.set_nonblocking(false).is_err() {
                    return AcceptPoll::TransientBackoff(Duration::from_millis(1));
                }
                AcceptPoll::Accepted(EndpointStream { inner: stream })
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => AcceptPoll::Empty,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::Interrupted
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::ConnectionReset
                        | ErrorKind::TimedOut
                ) =>
            {
                AcceptPoll::TransientBackoff(Duration::from_millis(1))
            }
            Err(_) => {
                // EMFILE / ENFILE / ENOBUFS / ENOMEM: yield briefly for active workers to close FDs.
                AcceptPoll::TransientBackoff(Duration::from_millis(20))
            }
        }
    }
}

impl Drop for BoundEndpoint {
    fn drop(&mut self) {
        if let Ok(meta) = fs::symlink_metadata(&self.path) {
            if meta.file_type().is_socket() {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

pub(super) struct EndpointStream {
    inner: UnixStream,
}

impl EndpointStream {
    pub(super) fn connect(path: &Path, timeout: Duration) -> Result<Self, String> {
        let stream = UnixStream::connect(path)
            .map_err(|e| format!("UnixStream::connect('{}') failed: {e}", path.display()))?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| format!("client set_read_timeout failed: {e}"))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| format!("client set_write_timeout failed: {e}"))?;
        Ok(Self { inner: stream })
    }

    pub(super) fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.inner.set_read_timeout(dur)
    }

    pub(super) fn set_write_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.inner.set_write_timeout(dur)
    }
}

impl Read for EndpointStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for EndpointStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

pub(super) fn verify_endpoint_ready(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("gate socket '{}' not ready: {e}", path.display()))?;
    if !meta.file_type().is_socket() {
        return Err(format!("'{}' is not a Unix domain socket", path.display()));
    }
    Ok(())
}
