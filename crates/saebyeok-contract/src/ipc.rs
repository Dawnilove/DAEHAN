// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cacheline-aligned (`64 B`) epoch-guarded IPC ring slot header (`[B5]`, `[M2]`),
//! zero-allocation multi-frame `DHFR` reassembler, and `v3.6` high-capacity wire envelopes.

use core::fmt;

mod framing;
mod large_envelope;
mod packets;
mod slot_header;

pub use framing::{
    encode_message_frames, IpcFrameAssembler, IpcFrameHeader, IpcFrameKind, IpcFramePacket,
};
pub use large_envelope::{IpcLargePromptPayload, IpcLargeResponsePayload};
pub use packets::{
    IpcControlOp, IpcControlPacket, IpcPromptPacket, IpcResponsePacket, IpcStreamDeltaPacket,
};
pub use slot_header::IpcSlotHeader;

/// Maximum wire size in bytes for [`IpcPromptPacket`] and [`IpcResponsePacket`] (`4 KiB` slot limit).
pub const IPC_PACKET_MAX_BYTES: usize = 4096;
/// Maximum assembled multi-frame IPC payload size (`4 MiB = 4,194,304 B`).
pub const IPC_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
/// 4-byte wire magic for [`IpcPromptPacket`].
pub const IPC_PROMPT_MAGIC: [u8; 4] = *b"DHPR";
/// 4-byte wire magic for [`IpcResponsePacket`].
pub const IPC_RESPONSE_MAGIC: [u8; 4] = *b"DHRS";
/// 4-byte wire magic for [`IpcControlPacket`] (daemon ping, sensory-off, stop, multimodal infer).
pub const IPC_CONTROL_MAGIC: [u8; 4] = *b"DHCT";
/// 4-byte wire magic for multi-frame segmented messages (`IpcFramePacket`).
pub const IPC_FRAME_MAGIC: [u8; 4] = *b"DHFR";
/// 4-byte wire magic for per-token streaming delta packets (`IpcStreamDeltaPacket`).
pub const IPC_STREAM_CHUNK_MAGIC: [u8; 4] = *b"DHST";
/// Wire ABI version for IPC wire packets.
pub const IPC_PACKET_VERSION: u8 = 1;

/// Fixed wire byte size of [`IpcFrameHeader`] (`28 B`, `DHFR` only).
pub const IPC_FRAME_HEADER_BYTES: usize = 28;
/// Maximum payload bytes carried in a single [`IpcFramePacket`] (`4096 - 28 = 4068 B`).
pub const IPC_FRAME_MAX_PAYLOAD_BYTES: usize = IPC_PACKET_MAX_BYTES - IPC_FRAME_HEADER_BYTES;
/// Maximum frame count per assembled `4 MiB` message (`ceil(4,194,304 / 4068) = 1032`).
pub const IPC_MAX_FRAMES_PER_MESSAGE: u16 = 1032;

/// Fixed wire header size of standalone [`IpcStreamDeltaPacket`] (`36 B`, `DHST` only).
pub const IPC_STREAM_DELTA_HEADER_BYTES: usize = 36;
/// Maximum UTF-8 `text_delta` bytes in one [`IpcStreamDeltaPacket`] (`4096 - 36 - 4 = 4056 B`).
pub const IPC_STREAM_DELTA_MAX_BYTES: usize =
    IPC_PACKET_MAX_BYTES - IPC_STREAM_DELTA_HEADER_BYTES - 4;
/// Stream delta bitflag: final chunk of a streaming generation.
pub const IPC_STREAM_FLAG_IS_FINAL: u8 = 1 << 0;
/// Stream delta bitflag: `token_id` field carries `Some(token_id)`.
pub const IPC_STREAM_FLAG_HAS_TOKEN_ID: u8 = 1 << 1;
/// Stream delta bitflag: explicit out-of-band backend error.
pub const IPC_STREAM_FLAG_ERROR: u8 = 1 << 2;
/// Valid bitmask for [`IpcStreamDeltaPacket`] flags (`flags: u8`).
pub const IPC_STREAM_VALID_FLAGS_MASK: u8 = 0x07;

/// Explicit out-of-band `finish_reason_code` indicating a backend error on
/// [`IpcLargeResponsePayload`] or final [`IpcStreamDeltaPacket`].
pub const IPC_FINISH_REASON_ERROR: u8 = 0x80;

/// Large response bitflag: tainted response payload (`DHLR` only).
pub const LARGE_RESPONSE_FLAG_TAINTED: u8 = 1 << 0;
/// Large response bitflag: explicit out-of-band backend error (`DHLR` only).
pub const LARGE_RESPONSE_FLAG_ERROR: u8 = 1 << 1;
/// Large response bitflag: trailing `v3.5` [`crate::v35_telemetry::TurnTimingsReport`] + `kv_free_pct` (`DHLR` only).
pub const LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS: u8 = 1 << 2;
/// Valid bitmask for [`IpcLargeResponsePayload`] flags (`flags: u8`).
pub const LARGE_RESPONSE_VALID_FLAGS_MASK: u8 = 0x07;

/// Frame bitflag: tainted payload (`DHFR` only).
pub const IPC_FRAME_FLAG_TAINTED: u16 = 1 << 0;
/// Frame bitflag: streaming delta payload (`DHFR` only).
pub const IPC_FRAME_FLAG_STREAM_DELTA: u16 = 1 << 1;
/// Frame bitflag: final streaming frame (`DHFR` only).
pub const IPC_FRAME_FLAG_STREAM_FINAL: u16 = 1 << 2;
/// Frame bitflag: payload includes structured tool calls (`DHFR` only).
pub const IPC_FRAME_FLAG_HAS_TOOL_CALL: u16 = 1 << 3;
/// Frame bitflag: request uses volatile sensory ring (`DHFR` only).
pub const IPC_FRAME_FLAG_USE_SENSORY_RING: u16 = 1 << 4;
/// Frame bitflag: generation cancelled (`DHFR` only).
pub const IPC_FRAME_FLAG_CANCELLED: u16 = 1 << 5;
/// Frame bitflag: explicit backend error payload (`DHFR` only).
pub const IPC_FRAME_FLAG_ERROR: u16 = 1 << 6;
/// Valid bitmask for [`IpcFrameHeader::flags`] (`DHFR` only).
pub const IPC_FRAME_VALID_FLAGS_MASK: u16 = 0x007F;

/// Maximum stop sequences permitted inside [`IpcLargePromptPayload`] (bounded fail-closed decoder).
pub const IPC_MAX_STOP_SEQUENCES: usize = 32;
/// Maximum named volatile sensory slots permitted inside [`IpcLargePromptPayload::sensory_slots`].
pub const IPC_MAX_SENSORY_SLOTS: usize = 16;
/// Maximum ASCII byte length of a single sensory slot name in [`IpcLargePromptPayload::sensory_slots`].
pub const IPC_MAX_SENSORY_SLOT_NAME_BYTES: usize = 64;

/// Large prompt bitflag: trailing named `sensory_slots` list (`DHLP` only, `v3.6` backward-compatible).
pub const LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS: u8 = 1 << 4;
/// Large prompt bitflag: trailing `system_utf8` + `tool_choice_utf8` (`DHLP` only, `v3.6` backward-compatible).
pub const LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE: u8 = 1 << 5;
/// Valid bitmask for [`IpcLargePromptPayload`] flags (`flags: u8`).
pub const LARGE_PROMPT_VALID_FLAGS_MASK: u8 = 0x3F;

/// Control packet bitflag (`flags` bit 1): request ingests from the volatile sensory ring.
pub const PROMPT_FLAG_USE_SENSORY_RING: u8 = 1 << 1;
/// Response packet bitflag (`flags` bit 1): packet carries a structured tool call string.
pub const RESPONSE_FLAG_HAS_TOOL_CALL: u8 = 1 << 1;

pub(crate) const IPC_LARGE_PROMPT_MAGIC: [u8; 4] = *b"DHLP";
pub(crate) const IPC_LARGE_RESPONSE_MAGIC: [u8; 4] = *b"DHLR";
pub(crate) const LARGE_PROMPT_FLAG_TAINTED: u8 = 1 << 0;
pub(crate) const LARGE_PROMPT_FLAG_STREAM: u8 = 1 << 1;
pub(crate) const LARGE_PROMPT_FLAG_THINKING: u8 = 1 << 2;
pub(crate) const LARGE_PROMPT_FLAG_HAS_SEED: u8 = 1 << 3;
pub(crate) const V35_TIMINGS_TRAILER_BYTES: usize = 60;

pub(crate) const PROMPT_HEADER_BYTES: usize = 20;
pub(crate) const RESPONSE_HEADER_BYTES: usize = 24;
pub(crate) const CONTROL_HEADER_BYTES: usize = 24;
pub(crate) const PACKET_CRC_BYTES: usize = 4;
pub(crate) const FLAG_TAINTED: u8 = 1 << 0;

/// Slot is free and eligible for claim.
pub const IPC_SLOT_FREE: u8 = 0;
/// Client is currently writing payload bytes.
pub const IPC_SLOT_WRITING: u8 = 1;
/// Payload + CRC32C committed and ready for daemon ingestion.
pub const IPC_SLOT_READY: u8 = 2;
/// Daemon is copying payload into private memory.
pub const IPC_SLOT_READING: u8 = 3;
/// Timed-out or crashed client slot held in quarantine grace epoch before reuse.
pub const IPC_SLOT_QUARANTINED: u8 = 4;

/// Maximum per-slot payload length clamped on atomic single-read (`[M2]` double-fetch defense).
pub const MAX_SLOT_PAYLOAD: u32 = 65_536;
/// Fixed cacheline size of [`IpcSlotHeader`].
pub const IPC_SLOT_HEADER_SIZE: usize = 64;
/// Reserved 8-byte aligned byte offset (`32..40`) inside each `64 B` shared IPC slot header
/// carrying the asynchronous `AtomicU64` cancellation epoch (`req_epoch` match aborts prefill/decode).
pub const SLOT_OFF_CANCEL_EPOCH: usize = 32;

/// Inspect the 4-byte wire magic of a raw ring slot payload (`DHPR`, `DHRS`, `DHCT`, `DHFR`, `DHST`).
pub fn peek_ipc_magic(src: &[u8]) -> Result<[u8; 4], IpcPacketError> {
    if src.len() < 4 {
        return Err(IpcPacketError::Truncated {
            expected: 4,
            actual: src.len(),
        });
    }
    Ok([src[0], src[1], src[2], src[3]])
}

/// Fail-closed encoding/decoding errors for IPC wire packets and multi-frame envelopes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcPacketError {
    BufferTooSmall { needed: usize, available: usize },
    PayloadTooLarge { total_bytes: usize, max_bytes: usize },
    Truncated { expected: usize, actual: usize },
    TrailingBytes { expected: usize, actual: usize },
    InvalidMagic,
    UnsupportedVersion { got: u8, expected: u8 },
    InvalidFlags(u8),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidUtf8,
    InvalidFrameFlags(u16),
    InvalidFrameSequence { frame_idx: u16, total_frames: u16 },
    DuplicateFrame { frame_idx: u16 },
    FrameMismatch { reason: &'static str },
    IncompleteFrameSet { received: u16, expected: u16 },
}

impl fmt::Display for IpcPacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall { needed, available } => {
                write!(f, "IPC destination buffer too small ({available} B < {needed} B)")
            }
            Self::PayloadTooLarge {
                total_bytes,
                max_bytes,
            } => {
                write!(
                    f,
                    "IPC packet size {total_bytes} B exceeds slot limit {max_bytes} B"
                )
            }
            Self::Truncated { expected, actual } => {
                write!(f, "truncated IPC packet ({actual} B < {expected} B)")
            }
            Self::TrailingBytes { expected, actual } => {
                write!(f, "unexpected trailing bytes in IPC packet ({actual} B != {expected} B)")
            }
            Self::InvalidMagic => write!(f, "invalid IPC packet magic"),
            Self::UnsupportedVersion { got, expected } => {
                write!(f, "unsupported IPC packet version {got} (expected {expected})")
            }
            Self::InvalidFlags(flags) => write!(f, "invalid IPC packet flags 0x{flags:02x}"),
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "IPC packet CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
                )
            }
            Self::InvalidUtf8 => write!(f, "IPC packet contains invalid UTF-8"),
            Self::InvalidFrameFlags(flags) => {
                write!(f, "invalid IPC frame flags 0x{flags:04x}")
            }
            Self::InvalidFrameSequence {
                frame_idx,
                total_frames,
            } => {
                write!(
                    f,
                    "invalid IPC frame sequence (frame_idx={frame_idx}, total_frames={total_frames})"
                )
            }
            Self::DuplicateFrame { frame_idx } => {
                write!(f, "duplicate IPC frame index {frame_idx}")
            }
            Self::FrameMismatch { reason } => {
                write!(f, "IPC frame mismatch: {reason}")
            }
            Self::IncompleteFrameSet { received, expected } => {
                write!(
                    f,
                    "incomplete IPC frame set (received {received} of {expected} frames)"
                )
            }
        }
    }
}

impl std::error::Error for IpcPacketError {}

#[cfg(test)]
mod tests;
