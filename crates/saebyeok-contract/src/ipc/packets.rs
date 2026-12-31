// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single-slot (`<= 4096 B`) CRC32C-guarded prompt, response, control, and streaming delta packets.

use crate::crypto::crc32c;

use super::{
    IpcPacketError, CONTROL_HEADER_BYTES, FLAG_TAINTED, IPC_CONTROL_MAGIC, IPC_FINISH_REASON_ERROR,
    IPC_PACKET_MAX_BYTES, IPC_PACKET_VERSION, IPC_PROMPT_MAGIC, IPC_RESPONSE_MAGIC,
    IPC_STREAM_CHUNK_MAGIC, IPC_STREAM_DELTA_HEADER_BYTES, IPC_STREAM_DELTA_MAX_BYTES,
    IPC_STREAM_FLAG_ERROR, IPC_STREAM_FLAG_HAS_TOKEN_ID, IPC_STREAM_FLAG_IS_FINAL,
    IPC_STREAM_VALID_FLAGS_MASK, PACKET_CRC_BYTES, PROMPT_FLAG_USE_SENSORY_RING,
    PROMPT_HEADER_BYTES, RESPONSE_FLAG_HAS_TOOL_CALL, RESPONSE_HEADER_BYTES,
};

/// Pure-safe client-to-daemon inference prompt wire packet (`<= 4096 B`, CRC32C-guarded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcPromptPacket {
    pub request_id: u64,
    pub max_new_tokens: u16,
    pub temperature_milli: u16,
    pub tainted: bool,
    pub prompt_utf8: String,
}

impl IpcPromptPacket {
    /// Encode into `dst` (returning total bytes written). Enforces the `<= 4096 B` slot ceiling.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let prompt_bytes = self.prompt_utf8.as_bytes();
        let total_bytes = PROMPT_HEADER_BYTES
            .checked_add(prompt_bytes.len())
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            })?;
        if total_bytes > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }
        let prompt_len_u16 = u16::try_from(prompt_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;

        let flags = if self.tainted { FLAG_TAINTED } else { 0 };
        dst[0..4].copy_from_slice(&IPC_PROMPT_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = flags;
        dst[6..8].copy_from_slice(&self.max_new_tokens.to_le_bytes());
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.temperature_milli.to_le_bytes());
        dst[18..20].copy_from_slice(&prompt_len_u16.to_le_bytes());
        let body_end = PROMPT_HEADER_BYTES + prompt_bytes.len();
        dst[PROMPT_HEADER_BYTES..body_end].copy_from_slice(prompt_bytes);
        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify an [`IpcPromptPacket`] from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = PROMPT_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_PROMPT_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !FLAG_TAINTED) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let max_new_tokens = u16::from_le_bytes([src[6], src[7]]);
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let temperature_milli = u16::from_le_bytes([src[16], src[17]]);
        let prompt_len = u16::from_le_bytes([src[18], src[19]]) as usize;

        let body_end = PROMPT_HEADER_BYTES + prompt_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if expected_total > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: expected_total,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let prompt_utf8 = core::str::from_utf8(&src[PROMPT_HEADER_BYTES..body_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();

        Ok(Self {
            request_id,
            max_new_tokens,
            temperature_milli,
            tainted: (flags & FLAG_TAINTED) != 0,
            prompt_utf8,
        })
    }
}

/// Pure-safe daemon-to-client inference response wire packet (`<= 4096 B`, CRC32C-guarded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcResponsePacket {
    pub request_id: u64,
    pub tokens_generated: u16,
    pub reflection_turns: u8,
    pub tainted: bool,
    pub text_utf8: String,
    pub tool_call_cmd: Option<String>,
}

impl IpcResponsePacket {
    /// Encode into `dst` (returning total bytes written). Enforces the `<= 4096 B` slot ceiling.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let text_bytes = self.text_utf8.as_bytes();
        let tool_bytes = self
            .tool_call_cmd
            .as_deref()
            .map(str::as_bytes)
            .unwrap_or(&[]);
        let total_bytes = RESPONSE_HEADER_BYTES
            .checked_add(text_bytes.len())
            .and_then(|n| n.checked_add(tool_bytes.len()))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            })?;
        if total_bytes > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }
        let text_len_u16 = u16::try_from(text_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;
        let tool_len_u16 = u16::try_from(tool_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;

        let mut flags = 0u8;
        if self.tainted {
            flags |= FLAG_TAINTED;
        }
        if self.tool_call_cmd.is_some() {
            flags |= RESPONSE_FLAG_HAS_TOOL_CALL;
        }

        dst[0..4].copy_from_slice(&IPC_RESPONSE_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = flags;
        dst[6] = self.reflection_turns;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.tokens_generated.to_le_bytes());
        dst[18..20].copy_from_slice(&text_len_u16.to_le_bytes());
        dst[20..22].copy_from_slice(&tool_len_u16.to_le_bytes());
        dst[22..24].copy_from_slice(&0u16.to_le_bytes());

        let text_end = RESPONSE_HEADER_BYTES + text_bytes.len();
        dst[RESPONSE_HEADER_BYTES..text_end].copy_from_slice(text_bytes);
        let body_end = text_end + tool_bytes.len();
        dst[text_end..body_end].copy_from_slice(tool_bytes);
        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify an [`IpcResponsePacket`] from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = RESPONSE_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_RESPONSE_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !(FLAG_TAINTED | RESPONSE_FLAG_HAS_TOOL_CALL)) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        if src[7] != 0 || src[22..24] != [0, 0] {
            return Err(IpcPacketError::InvalidFlags(src[7]));
        }
        let reflection_turns = src[6];
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let tokens_generated = u16::from_le_bytes([src[16], src[17]]);
        let text_len = u16::from_le_bytes([src[18], src[19]]) as usize;
        let tool_len = u16::from_le_bytes([src[20], src[21]]) as usize;
        let has_tool_call = (flags & RESPONSE_FLAG_HAS_TOOL_CALL) != 0;
        if !has_tool_call && tool_len != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let text_end = RESPONSE_HEADER_BYTES + text_len;
        let body_end = text_end + tool_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if expected_total > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: expected_total,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let text_utf8 = core::str::from_utf8(&src[RESPONSE_HEADER_BYTES..text_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();
        let tool_call_cmd = if has_tool_call {
            Some(
                core::str::from_utf8(&src[text_end..body_end])
                    .map_err(|_| IpcPacketError::InvalidUtf8)?
                    .to_owned(),
            )
        } else {
            None
        };

        Ok(Self {
            request_id,
            tokens_generated,
            reflection_turns,
            tainted: (flags & FLAG_TAINTED) != 0,
            text_utf8,
            tool_call_cmd,
        })
    }
}

/// Control opcode carried inside [`IpcControlPacket`] (`DHCT`) over `MAP_SHARED` `saebyeok-ipc`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcControlOp {
    /// Query live daemon telemetry (uptime, VRAM/RSS, hot/cold evals, sentinel stats, power state).
    Ping = 1,
    /// Immediately zeroize volatile sensory ring and lock ingestion (`sensory-off`).
    SensoryOff = 2,
    /// Request clean graceful resident daemon shutdown (`daemon-stop`).
    DaemonStop = 3,
    /// Execute multimodal prompt inference with optional `--image <PATH>` or volatile sensory ring frame.
    MultimodalInfer = 4,
    /// Trigger idle `DHSLEEP1` `Layer 39` (`Post-Attn(40) MoE(40)`) zero-drift sleep distillation / query status.
    SleepDistill = 5,
    /// Query spinal motor reflex, Wayland seat isolation, rollback, and `DHSLEEP1` bank status.
    MotorReflexStatus = 6,
    /// Atomically hot-swap resident model directory (`prompt_utf8 = model_dir`) without daemon restart.
    HotSwapModel = 7,
    /// Release active GPU VRAM buffers, `0` VQ chunks, and host slab/PLE mappings while keeping IPC alive.
    UnloadModel = 8,
    /// Immediately execute background VRAM/slab/PLE reclamation (`cuMemFree` + `MADV_DONTNEED` + PLE shrink).
    ReclaimMemoryNow = 9,
    /// Cancel in-flight streaming generation matching `request_id` on client disconnect.
    StreamCancel = 10,
    /// Query consolidated runtime & VRAM lease telemetry (`GET /v1/runtime/status`).
    RuntimeStatus = 11,
    /// Acquire or renew an external `64 MiB`-chunk VRAM lease (`POST /v1/runtime/lease`).
    RuntimeVramLease = 12,
    /// Release an active external VRAM lease (`POST /v1/runtime/release`).
    RuntimeVramRelease = 13,
}

impl IpcControlOp {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Ping),
            2 => Some(Self::SensoryOff),
            3 => Some(Self::DaemonStop),
            4 => Some(Self::MultimodalInfer),
            5 => Some(Self::SleepDistill),
            6 => Some(Self::MotorReflexStatus),
            7 => Some(Self::HotSwapModel),
            8 => Some(Self::UnloadModel),
            9 => Some(Self::ReclaimMemoryNow),
            10 => Some(Self::StreamCancel),
            11 => Some(Self::RuntimeStatus),
            12 => Some(Self::RuntimeVramLease),
            13 => Some(Self::RuntimeVramRelease),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Pure-safe client-to-daemon control & multimodal inference wire packet (`<= 4096 B`, CRC32C-guarded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcControlPacket {
    pub op: IpcControlOp,
    pub request_id: u64,
    pub max_new_tokens: u16,
    pub temperature_milli: u16,
    pub tainted: bool,
    pub use_sensory_ring: bool,
    pub prompt_utf8: String,
    pub image_path_utf8: String,
}

impl IpcControlPacket {
    /// Encode into `dst` (returning total bytes written). Enforces `<= 4096 B` slot ceiling.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let prompt_bytes = self.prompt_utf8.as_bytes();
        let img_bytes = self.image_path_utf8.as_bytes();
        let total_bytes = CONTROL_HEADER_BYTES
            .checked_add(prompt_bytes.len())
            .and_then(|n| n.checked_add(img_bytes.len()))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            })?;
        if total_bytes > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }
        let prompt_len_u16 = u16::try_from(prompt_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;
        let img_len_u16 = u16::try_from(img_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;

        let mut flags = 0u8;
        if self.tainted {
            flags |= FLAG_TAINTED;
        }
        if self.use_sensory_ring {
            flags |= PROMPT_FLAG_USE_SENSORY_RING;
        }

        dst[0..4].copy_from_slice(&IPC_CONTROL_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = self.op.as_u8();
        dst[6] = flags;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.max_new_tokens.to_le_bytes());
        dst[18..20].copy_from_slice(&self.temperature_milli.to_le_bytes());
        dst[20..22].copy_from_slice(&prompt_len_u16.to_le_bytes());
        dst[22..24].copy_from_slice(&img_len_u16.to_le_bytes());

        let prompt_end = CONTROL_HEADER_BYTES + prompt_bytes.len();
        dst[CONTROL_HEADER_BYTES..prompt_end].copy_from_slice(prompt_bytes);
        let body_end = prompt_end + img_bytes.len();
        dst[prompt_end..body_end].copy_from_slice(img_bytes);
        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify an [`IpcControlPacket`] from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = CONTROL_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_CONTROL_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let op = IpcControlOp::from_u8(src[5]).ok_or(IpcPacketError::InvalidFlags(src[5]))?;
        let flags = src[6];
        if (flags & !(FLAG_TAINTED | PROMPT_FLAG_USE_SENSORY_RING)) != 0 || src[7] != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let max_new_tokens = u16::from_le_bytes([src[16], src[17]]);
        let temperature_milli = u16::from_le_bytes([src[18], src[19]]);
        let prompt_len = u16::from_le_bytes([src[20], src[21]]) as usize;
        let img_len = u16::from_le_bytes([src[22], src[23]]) as usize;

        let prompt_end = CONTROL_HEADER_BYTES + prompt_len;
        let body_end = prompt_end + img_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if expected_total > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: expected_total,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let prompt_utf8 = core::str::from_utf8(&src[CONTROL_HEADER_BYTES..prompt_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();
        let image_path_utf8 = core::str::from_utf8(&src[prompt_end..body_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();

        Ok(Self {
            op,
            request_id,
            max_new_tokens,
            temperature_milli,
            tainted: (flags & FLAG_TAINTED) != 0,
            use_sensory_ring: (flags & PROMPT_FLAG_USE_SENSORY_RING) != 0,
            prompt_utf8,
            image_path_utf8,
        })
    }
}

/// Standalone single-slot (`<= 4096 B`) per-token streaming delta packet owning
/// `IPC_STREAM_CHUNK_MAGIC` (`*b"DHST"`) exclusively (never wrapped inside `IpcFrameHeader`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcStreamDeltaPacket {
    pub request_id: u64,
    pub chunk_seq: u32,
    pub token_id: Option<u32>,
    pub is_final: bool,
    pub finish_reason_code: u8,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub text_delta: String,
}

impl IpcStreamDeltaPacket {
    /// Returns `true` when this final streaming packet signals an explicit out-of-band backend error.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.is_final && self.finish_reason_code == IPC_FINISH_REASON_ERROR
    }

    /// Construct an explicit out-of-band final error delta (`IPC_STREAM_FLAG_ERROR` + `IPC_FINISH_REASON_ERROR`).
    #[must_use]
    pub fn new_error(request_id: u64, chunk_seq: u32, message: impl Into<String>) -> Self {
        Self {
            request_id,
            chunk_seq,
            token_id: None,
            is_final: true,
            finish_reason_code: IPC_FINISH_REASON_ERROR,
            prompt_tokens: 0,
            completion_tokens: 0,
            text_delta: message.into(),
        }
    }

    /// Encode into `dst` (`36 B` header + UTF-8 `text_delta` + `4 B` CRC32C).
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let valid_finish = if self.is_final {
            (1..=4).contains(&self.finish_reason_code)
                || self.finish_reason_code == IPC_FINISH_REASON_ERROR
        } else {
            self.finish_reason_code == 0
        };
        if !valid_finish {
            return Err(IpcPacketError::InvalidFlags(self.finish_reason_code));
        }
        let delta_bytes = self.text_delta.as_bytes();
        if delta_bytes.len() > IPC_STREAM_DELTA_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_STREAM_DELTA_HEADER_BYTES
                    .saturating_add(delta_bytes.len())
                    .saturating_add(PACKET_CRC_BYTES),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let body_end = IPC_STREAM_DELTA_HEADER_BYTES + delta_bytes.len();
        let total_bytes = body_end + PACKET_CRC_BYTES;
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }

        let mut flags = 0u8;
        if self.is_final {
            flags |= IPC_STREAM_FLAG_IS_FINAL;
        }
        if self.token_id.is_some() {
            flags |= IPC_STREAM_FLAG_HAS_TOKEN_ID;
        }
        if self.is_error() {
            flags |= IPC_STREAM_FLAG_ERROR;
        }

        dst[0..4].copy_from_slice(&IPC_STREAM_CHUNK_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = flags;
        dst[6] = self.finish_reason_code;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..20].copy_from_slice(&self.chunk_seq.to_le_bytes());
        dst[20..24].copy_from_slice(&self.token_id.unwrap_or(0).to_le_bytes());
        dst[24..28].copy_from_slice(&self.prompt_tokens.to_le_bytes());
        dst[28..32].copy_from_slice(&self.completion_tokens.to_le_bytes());
        dst[32..34].copy_from_slice(&(delta_bytes.len() as u16).to_le_bytes());
        dst[34..36].copy_from_slice(&0u16.to_le_bytes());
        dst[IPC_STREAM_DELTA_HEADER_BYTES..body_end].copy_from_slice(delta_bytes);

        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify a standalone `DHST` streaming delta packet from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = IPC_STREAM_DELTA_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_STREAM_CHUNK_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !IPC_STREAM_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let is_final = (flags & IPC_STREAM_FLAG_IS_FINAL) != 0;
        let has_err_flag = (flags & IPC_STREAM_FLAG_ERROR) != 0;
        if has_err_flag && !is_final {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let finish_reason_code = if has_err_flag {
            IPC_FINISH_REASON_ERROR
        } else {
            src[6]
        };
        let valid_finish = if is_final {
            (1..=4).contains(&finish_reason_code) || finish_reason_code == IPC_FINISH_REASON_ERROR
        } else {
            finish_reason_code == 0
        };
        if !valid_finish {
            return Err(IpcPacketError::InvalidFlags(finish_reason_code));
        }
        if src[7] != 0 {
            return Err(IpcPacketError::InvalidFlags(src[7]));
        }
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let chunk_seq = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let token_id_raw = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);
        let has_token_id = (flags & IPC_STREAM_FLAG_HAS_TOKEN_ID) != 0;
        if !has_token_id && token_id_raw != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let prompt_tokens = u32::from_le_bytes([src[24], src[25], src[26], src[27]]);
        let completion_tokens = u32::from_le_bytes([src[28], src[29], src[30], src[31]]);
        let delta_len = u16::from_le_bytes([src[32], src[33]]) as usize;
        let reserved1 = u16::from_le_bytes([src[34], src[35]]);
        if reserved1 != 0 {
            return Err(IpcPacketError::InvalidFlags(0xFF));
        }
        if delta_len > IPC_STREAM_DELTA_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_STREAM_DELTA_HEADER_BYTES + delta_len + PACKET_CRC_BYTES,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let body_end = IPC_STREAM_DELTA_HEADER_BYTES + delta_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let text_delta = core::str::from_utf8(&src[IPC_STREAM_DELTA_HEADER_BYTES..body_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();

        Ok(Self {
            request_id,
            chunk_seq,
            token_id: if has_token_id {
                Some(token_id_raw)
            } else {
                None
            },
            is_final,
            finish_reason_code,
            prompt_tokens,
            completion_tokens,
            text_delta,
        })
    }
}
