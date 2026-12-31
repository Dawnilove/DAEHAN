// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `DHG1` CRC32C wire framing (`[b"DHG1", len_le(u32 <= 65536), payload, crc32c_le]`)
//! and interruptible `<= 500 ms` total wall-clock frame reader/writer helpers.

use std::io::{ErrorKind, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::crypto::crc32c;

use super::codec::encode_rpc_response;
use super::transport::EndpointStream;
use super::{GateRpcResponse, GATE_IPC_MAGIC, GATE_IPC_MAX_PAYLOAD_BYTES};

const READ_SLICE_TIMEOUT: Duration = Duration::from_millis(20);

pub(super) enum FrameReadError {
    TimeoutOrEof,
    Aborted,
    Protocol(String),
}

/// Writes one CRC32C-framed `DHG1` packet onto `stream`.
pub fn write_ipc_frame<W: Write>(stream: &mut W, payload: &[u8]) -> Result<(), String> {
    if payload.is_empty() || payload.len() > GATE_IPC_MAX_PAYLOAD_BYTES {
        return Err(format!(
            "DHG1 frame payload length {} out of bounds (1..={})",
            payload.len(),
            GATE_IPC_MAX_PAYLOAD_BYTES
        ));
    }
    let len_le = (payload.len() as u32).to_le_bytes();
    let mut framed = Vec::with_capacity(8 + payload.len() + 4);
    framed.extend_from_slice(&GATE_IPC_MAGIC);
    framed.extend_from_slice(&len_le);
    framed.extend_from_slice(payload);
    let checksum = crc32c(&framed);
    framed.extend_from_slice(&checksum.to_le_bytes());

    stream
        .write_all(&framed)
        .map_err(|e| format!("DHG1 write failed: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("DHG1 flush failed: {e}"))?;
    Ok(())
}

/// Reads and CRC32C-verifies one `DHG1` packet from `stream`.
pub fn read_ipc_frame<R: Read>(stream: &mut R) -> Result<Vec<u8>, String> {
    let mut hdr = [0u8; 8];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("DHG1 header read failed: {e}"))?;
    let payload_len = parse_and_validate_header(&hdr)?;

    let mut body_and_crc = vec![0u8; payload_len + 4];
    stream
        .read_exact(&mut body_and_crc)
        .map_err(|e| format!("DHG1 payload read failed: {e}"))?;

    verify_frame_crc(&hdr, &body_and_crc, payload_len)
}

pub(super) fn read_ipc_frame_with_deadline(
    stream: &mut EndpointStream,
    deadline: Instant,
    stop_flag: &AtomicBool,
) -> Result<Vec<u8>, FrameReadError> {
    let mut hdr = [0u8; 8];
    read_exact_with_deadline(stream, &mut hdr, deadline, stop_flag)?;
    let payload_len = parse_and_validate_header(&hdr).map_err(FrameReadError::Protocol)?;

    let mut body_and_crc = vec![0u8; payload_len + 4];
    read_exact_with_deadline(stream, &mut body_and_crc, deadline, stop_flag)?;

    verify_frame_crc(&hdr, &body_and_crc, payload_len).map_err(FrameReadError::Protocol)
}

/// Encodes and writes `response` within `write_timeout`; never silently drops oversized (`> 64 KiB`)
/// responses — returns an explicit `GateRpcResponse::Error` frame instead (`I5`).
pub(super) fn write_response_frame_bounded(
    stream: &mut EndpointStream,
    response: &GateRpcResponse,
    write_timeout: Duration,
) {
    let _ = stream.set_write_timeout(Some(write_timeout.max(Duration::from_millis(50))));
    match encode_rpc_response(response) {
        Ok(encoded) if encoded.len() <= GATE_IPC_MAX_PAYLOAD_BYTES => {
            let _ = write_ipc_frame(stream, &encoded);
        }
        Ok(encoded) => {
            let fallback = GateRpcResponse::Error(format!(
                "DHG1 response size {} exceeds {} B limit",
                encoded.len(),
                GATE_IPC_MAX_PAYLOAD_BYTES
            ));
            if let Ok(err_enc) = encode_rpc_response(&fallback) {
                let _ = write_ipc_frame(stream, &err_enc);
            }
        }
        Err(err) => {
            let fallback = GateRpcResponse::Error(format!("DHG1 response encode error: {err}"));
            if let Ok(err_enc) = encode_rpc_response(&fallback) {
                let _ = write_ipc_frame(stream, &err_enc);
            }
        }
    }
}

fn parse_and_validate_header(hdr: &[u8; 8]) -> Result<usize, String> {
    if hdr[0..4] != GATE_IPC_MAGIC {
        return Err("DHG1 magic mismatch".into());
    }
    let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if payload_len == 0 || payload_len > GATE_IPC_MAX_PAYLOAD_BYTES {
        return Err(format!(
            "DHG1 payload length {payload_len} exceeds limit {GATE_IPC_MAX_PAYLOAD_BYTES}"
        ));
    }
    Ok(payload_len)
}

fn verify_frame_crc(
    hdr: &[u8; 8],
    body_and_crc: &[u8],
    payload_len: usize,
) -> Result<Vec<u8>, String> {
    let payload = &body_and_crc[..payload_len];
    let expected_crc = u32::from_le_bytes([
        body_and_crc[payload_len],
        body_and_crc[payload_len + 1],
        body_and_crc[payload_len + 2],
        body_and_crc[payload_len + 3],
    ]);

    let mut crc_input = Vec::with_capacity(8 + payload_len);
    crc_input.extend_from_slice(hdr);
    crc_input.extend_from_slice(payload);
    let actual_crc = crc32c(&crc_input);
    if actual_crc != expected_crc {
        return Err(format!(
            "DHG1 CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
        ));
    }
    Ok(payload.to_vec())
}

fn read_exact_with_deadline(
    stream: &mut EndpointStream,
    buf: &mut [u8],
    deadline: Instant,
    stop_flag: &AtomicBool,
) -> Result<(), FrameReadError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        if stop_flag.load(Ordering::Acquire) {
            return Err(FrameReadError::Aborted);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(FrameReadError::TimeoutOrEof);
        }
        let slice_timeout = deadline
            .saturating_duration_since(now)
            .min(READ_SLICE_TIMEOUT)
            .max(Duration::from_millis(1));
        let _ = stream.set_read_timeout(Some(slice_timeout));
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return Err(FrameReadError::TimeoutOrEof),
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(FrameReadError::TimeoutOrEof);
                }
            }
            Err(_) => return Err(FrameReadError::TimeoutOrEof),
        }
    }
    Ok(())
}
