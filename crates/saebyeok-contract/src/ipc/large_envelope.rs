// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled `DHLP`/`DHLR`
//! prompt and response envelopes with full `v3.4`/`v3.6` backward wire compatibility.

use crate::crypto::crc32c;

use super::{
    IpcPacketError, IPC_FINISH_REASON_ERROR, IPC_LARGE_PROMPT_MAGIC, IPC_LARGE_RESPONSE_MAGIC,
    IPC_MAX_MESSAGE_BYTES, IPC_MAX_SENSORY_SLOTS, IPC_MAX_SENSORY_SLOT_NAME_BYTES,
    IPC_MAX_STOP_SEQUENCES, IPC_PACKET_VERSION, LARGE_PROMPT_FLAG_HAS_SEED,
    LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS, LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE,
    LARGE_PROMPT_FLAG_STREAM, LARGE_PROMPT_FLAG_TAINTED, LARGE_PROMPT_FLAG_THINKING,
    LARGE_PROMPT_VALID_FLAGS_MASK, LARGE_RESPONSE_FLAG_ERROR, LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS,
    LARGE_RESPONSE_FLAG_TAINTED, LARGE_RESPONSE_VALID_FLAGS_MASK, PACKET_CRC_BYTES,
    V35_TIMINGS_TRAILER_BYTES,
};

fn read_u32_le(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<u32, IpcPacketError> {
    let limit = max_end.min(src.len());
    let end = cursor.checked_add(4).ok_or(IpcPacketError::Truncated {
        expected: usize::MAX,
        actual: src.len(),
    })?;
    if end > limit {
        return Err(IpcPacketError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual: src.len(),
        });
    }
    let val = u32::from_le_bytes([
        src[*cursor],
        src[*cursor + 1],
        src[*cursor + 2],
        src[*cursor + 3],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_utf8_field(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<String, IpcPacketError> {
    let len_u32 = read_u32_le(src, cursor, max_end)?;
    let len = usize::try_from(len_u32).map_err(|_| IpcPacketError::PayloadTooLarge {
        total_bytes: usize::MAX,
        max_bytes: IPC_MAX_MESSAGE_BYTES,
    })?;
    let end = cursor.checked_add(len).ok_or(IpcPacketError::PayloadTooLarge {
        total_bytes: usize::MAX,
        max_bytes: IPC_MAX_MESSAGE_BYTES,
    })?;
    let limit = max_end.min(src.len());
    if end > limit {
        return Err(IpcPacketError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual: src.len(),
        });
    }
    let s = core::str::from_utf8(&src[*cursor..end])
        .map_err(|_| IpcPacketError::InvalidUtf8)?
        .to_owned();
    *cursor = end;
    Ok(s)
}

fn validate_sensory_slot_name(slot: &str) -> Result<(), IpcPacketError> {
    if slot.is_empty() {
        return Err(IpcPacketError::FrameMismatch {
            reason: "sensory slot name must be non-empty",
        });
    }
    if slot.len() > IPC_MAX_SENSORY_SLOT_NAME_BYTES {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: slot.len(),
            max_bytes: IPC_MAX_SENSORY_SLOT_NAME_BYTES,
        });
    }
    if !slot.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(IpcPacketError::FrameMismatch {
            reason: "sensory slot name must contain only printable ASCII bytes",
        });
    }
    Ok(())
}

fn read_f64_le(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<f64, IpcPacketError> {
    let limit = max_end.min(src.len());
    let end = cursor.checked_add(8).ok_or(IpcPacketError::Truncated {
        expected: usize::MAX,
        actual: src.len(),
    })?;
    if end > limit {
        return Err(IpcPacketError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual: src.len(),
        });
    }
    let v = f64::from_le_bytes([
        src[*cursor],
        src[*cursor + 1],
        src[*cursor + 2],
        src[*cursor + 3],
        src[*cursor + 4],
        src[*cursor + 5],
        src[*cursor + 6],
        src[*cursor + 7],
    ]);
    *cursor = end;
    if !v.is_finite() {
        return Err(IpcPacketError::FrameMismatch {
            reason: "non-finite f64 in v3.5 timings trailer",
        });
    }
    Ok(v)
}

fn read_f32_le(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<f32, IpcPacketError> {
    let bits = read_u32_le(src, cursor, max_end)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(IpcPacketError::FrameMismatch {
            reason: "non-finite f32 in v3.5 timings trailer",
        });
    }
    Ok(v)
}

/// High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled prompt envelope.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IpcLargePromptPayload {
    pub request_id: u64,
    pub max_new_tokens: u32,
    pub temperature_milli: u16,
    pub top_p_milli: u16,
    pub tainted: bool,
    pub stream: bool,
    pub enable_thinking: bool,
    pub seed: Option<u64>,
    pub model_id: String,
    pub prompt_utf8: String,
    pub stop_sequences: Vec<String>,
    pub tools_json: String,
    pub sensory_slots: Vec<String>,
    /// Optional separated system prompt UTF-8 for `PrefixStateSnapshot` parity (empty = legacy format).
    pub system_utf8: String,
    /// Optional tool choice encoding (`""`=`auto`, `"none"`, `"required"`, `"named:<fn>"`).
    pub tool_choice_utf8: String,
}

impl IpcLargePromptPayload {
    const FIXED_HEADER_BYTES: usize = 32;

    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError> {
        if self.stop_sequences.len() > IPC_MAX_STOP_SEQUENCES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: self.stop_sequences.len(),
                max_bytes: IPC_MAX_STOP_SEQUENCES,
            });
        }
        if self.sensory_slots.len() > IPC_MAX_SENSORY_SLOTS {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: self.sensory_slots.len(),
                max_bytes: IPC_MAX_SENSORY_SLOTS,
            });
        }
        for slot in &self.sensory_slots {
            validate_sensory_slot_name(slot)?;
        }
        let mut total = Self::FIXED_HEADER_BYTES
            .checked_add(4)
            .and_then(|n| n.checked_add(self.model_id.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(self.prompt_utf8.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(self.tools_json.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        for s in &self.stop_sequences {
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(s.len()))
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
        }
        let has_sensory_slots = !self.sensory_slots.is_empty();
        if has_sensory_slots {
            total = total
                .checked_add(4)
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
            for slot in &self.sensory_slots {
                total = total
                    .checked_add(4)
                    .and_then(|n| n.checked_add(slot.len()))
                    .ok_or(IpcPacketError::PayloadTooLarge {
                        total_bytes: usize::MAX,
                        max_bytes: IPC_MAX_MESSAGE_BYTES,
                    })?;
            }
        }
        let has_system_and_tool_choice =
            !self.system_utf8.is_empty() || !self.tool_choice_utf8.is_empty();
        if has_system_and_tool_choice {
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(self.system_utf8.len()))
                .and_then(|n| n.checked_add(4))
                .and_then(|n| n.checked_add(self.tool_choice_utf8.len()))
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
        }
        if total > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: total,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        let mut flags = 0u8;
        if self.tainted {
            flags |= LARGE_PROMPT_FLAG_TAINTED;
        }
        if self.stream {
            flags |= LARGE_PROMPT_FLAG_STREAM;
        }
        if self.enable_thinking {
            flags |= LARGE_PROMPT_FLAG_THINKING;
        }
        if self.seed.is_some() {
            flags |= LARGE_PROMPT_FLAG_HAS_SEED;
        }
        if has_sensory_slots {
            flags |= LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS;
        }
        if has_system_and_tool_choice {
            flags |= LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE;
        }

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&IPC_LARGE_PROMPT_MAGIC);
        out.push(IPC_PACKET_VERSION);
        out.push(flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.max_new_tokens.to_le_bytes());
        out.extend_from_slice(&self.temperature_milli.to_le_bytes());
        out.extend_from_slice(&self.top_p_milli.to_le_bytes());
        out.extend_from_slice(&self.seed.unwrap_or(0).to_le_bytes());

        out.extend_from_slice(&(self.model_id.len() as u32).to_le_bytes());
        out.extend_from_slice(self.model_id.as_bytes());
        out.extend_from_slice(&(self.prompt_utf8.len() as u32).to_le_bytes());
        out.extend_from_slice(self.prompt_utf8.as_bytes());
        out.extend_from_slice(&(self.stop_sequences.len() as u32).to_le_bytes());
        for s in &self.stop_sequences {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        out.extend_from_slice(&(self.tools_json.len() as u32).to_le_bytes());
        out.extend_from_slice(self.tools_json.as_bytes());
        if has_sensory_slots {
            out.extend_from_slice(&(self.sensory_slots.len() as u32).to_le_bytes());
            for slot in &self.sensory_slots {
                out.extend_from_slice(&(slot.len() as u32).to_le_bytes());
                out.extend_from_slice(slot.as_bytes());
            }
        }
        if has_system_and_tool_choice {
            out.extend_from_slice(&(self.system_utf8.len() as u32).to_le_bytes());
            out.extend_from_slice(self.system_utf8.as_bytes());
            out.extend_from_slice(&(self.tool_choice_utf8.len() as u32).to_le_bytes());
            out.extend_from_slice(self.tool_choice_utf8.as_bytes());
        }

        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }
        let min_len = Self::FIXED_HEADER_BYTES + 16 + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_LARGE_PROMPT_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !LARGE_PROMPT_VALID_FLAGS_MASK) != 0 || src[6..8] != [0, 0] {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let body_end = src.len() - PACKET_CRC_BYTES;
        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let max_new_tokens = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let temperature_milli = u16::from_le_bytes([src[20], src[21]]);
        let top_p_milli = u16::from_le_bytes([src[22], src[23]]);
        let seed_raw = u64::from_le_bytes([
            src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
        ]);
        let has_seed = (flags & LARGE_PROMPT_FLAG_HAS_SEED) != 0;
        if !has_seed && seed_raw != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let mut cursor = Self::FIXED_HEADER_BYTES;
        let model_id = read_utf8_field(src, &mut cursor, body_end)?;
        let prompt_utf8 = read_utf8_field(src, &mut cursor, body_end)?;
        let stop_count_u32 = read_u32_le(src, &mut cursor, body_end)?;
        let stop_count = usize::try_from(stop_count_u32).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_STOP_SEQUENCES,
            }
        })?;
        if stop_count > IPC_MAX_STOP_SEQUENCES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: stop_count,
                max_bytes: IPC_MAX_STOP_SEQUENCES,
            });
        }
        if stop_count > (body_end.saturating_sub(cursor)) / 4 {
            return Err(IpcPacketError::Truncated {
                expected: cursor
                    .saturating_add(stop_count.saturating_mul(4))
                    .saturating_add(PACKET_CRC_BYTES),
                actual: src.len(),
            });
        }
        let mut stop_sequences = Vec::with_capacity(stop_count);
        for _ in 0..stop_count {
            stop_sequences.push(read_utf8_field(src, &mut cursor, body_end)?);
        }
        let tools_json = read_utf8_field(src, &mut cursor, body_end)?;

        let sensory_slots = if (flags & LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS) != 0 {
            let slot_count_u32 = read_u32_le(src, &mut cursor, body_end)?;
            let slot_count = usize::try_from(slot_count_u32).map_err(|_| {
                IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_SENSORY_SLOTS,
                }
            })?;
            if slot_count == 0 {
                return Err(IpcPacketError::InvalidFlags(flags));
            }
            if slot_count > IPC_MAX_SENSORY_SLOTS {
                return Err(IpcPacketError::PayloadTooLarge {
                    total_bytes: slot_count,
                    max_bytes: IPC_MAX_SENSORY_SLOTS,
                });
            }
            if slot_count > (body_end.saturating_sub(cursor)) / 4 {
                return Err(IpcPacketError::Truncated {
                    expected: cursor
                        .saturating_add(slot_count.saturating_mul(4))
                        .saturating_add(PACKET_CRC_BYTES),
                    actual: src.len(),
                });
            }
            let mut slots = Vec::with_capacity(slot_count);
            for _ in 0..slot_count {
                let slot = read_utf8_field(src, &mut cursor, body_end)?;
                validate_sensory_slot_name(&slot)?;
                slots.push(slot);
            }
            slots
        } else {
            Vec::new()
        };

        let (system_utf8, tool_choice_utf8) =
            if (flags & LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE) != 0 {
                let sys = read_utf8_field(src, &mut cursor, body_end)?;
                let tc = read_utf8_field(src, &mut cursor, body_end)?;
                if sys.is_empty() && tc.is_empty() {
                    return Err(IpcPacketError::InvalidFlags(flags));
                }
                (sys, tc)
            } else {
                (String::new(), String::new())
            };

        if cursor != body_end {
            return Err(IpcPacketError::TrailingBytes {
                expected: cursor + PACKET_CRC_BYTES,
                actual: src.len(),
            });
        }

        Ok(Self {
            request_id,
            max_new_tokens,
            temperature_milli,
            top_p_milli,
            tainted: (flags & LARGE_PROMPT_FLAG_TAINTED) != 0,
            stream: (flags & LARGE_PROMPT_FLAG_STREAM) != 0,
            enable_thinking: (flags & LARGE_PROMPT_FLAG_THINKING) != 0,
            seed: if has_seed { Some(seed_raw) } else { None },
            model_id,
            prompt_utf8,
            stop_sequences,
            tools_json,
            sensory_slots,
            system_utf8,
            tool_choice_utf8,
        })
    }
}

/// High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled response envelope.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IpcLargeResponsePayload {
    pub request_id: u64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish_reason_code: u8,
    pub reflection_turns: u8,
    pub tainted: bool,
    pub text_utf8: String,
    pub tool_calls_json: String,
    pub timings: Option<crate::v35_telemetry::TurnTimingsReport>,
    pub kv_free_pct: f32,
}

impl IpcLargeResponsePayload {
    const FIXED_HEADER_BYTES: usize = 24;

    /// Returns `true` when this response carries an explicit out-of-band backend error flag.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.finish_reason_code == IPC_FINISH_REASON_ERROR
    }

    /// Construct an explicit out-of-band backend error payload (`IPC_FINISH_REASON_ERROR` + `LARGE_RESPONSE_FLAG_ERROR`).
    #[must_use]
    pub fn new_error(request_id: u64, tainted: bool, message: impl Into<String>) -> Self {
        Self {
            request_id,
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason_code: IPC_FINISH_REASON_ERROR,
            reflection_turns: 0,
            tainted,
            text_utf8: message.into(),
            tool_calls_json: String::new(),
            timings: None,
            kv_free_pct: 0.0,
        }
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError> {
        let has_timings = self.timings.is_some();
        if let Some(t) = &self.timings {
            if !t.ttft_ms.is_finite()
                || !t.prefill_tok_s.is_finite()
                || !t.decode_tok_s.is_finite()
                || !t.gpu_hit_pct.is_finite()
                || !t.sol_pct.is_finite()
                || !self.kv_free_pct.is_finite()
            {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "non-finite float in v3.5 timings trailer",
                });
            }
        }
        let timings_bytes = if has_timings {
            V35_TIMINGS_TRAILER_BYTES
        } else {
            0
        };
        let total = Self::FIXED_HEADER_BYTES
            .checked_add(4)
            .and_then(|n| n.checked_add(self.text_utf8.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(self.tool_calls_json.len()))
            .and_then(|n| n.checked_add(timings_bytes))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        if total > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: total,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        let mut flags = 0u8;
        if self.tainted {
            flags |= LARGE_RESPONSE_FLAG_TAINTED;
        }
        if self.is_error() {
            flags |= LARGE_RESPONSE_FLAG_ERROR;
        }
        if has_timings {
            flags |= LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS;
        }
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&IPC_LARGE_RESPONSE_MAGIC);
        out.push(IPC_PACKET_VERSION);
        out.push(flags);
        out.push(self.finish_reason_code);
        out.push(self.reflection_turns);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.prompt_tokens.to_le_bytes());
        out.extend_from_slice(&self.completion_tokens.to_le_bytes());

        out.extend_from_slice(&(self.text_utf8.len() as u32).to_le_bytes());
        out.extend_from_slice(self.text_utf8.as_bytes());
        out.extend_from_slice(&(self.tool_calls_json.len() as u32).to_le_bytes());
        out.extend_from_slice(self.tool_calls_json.as_bytes());

        if let Some(t) = &self.timings {
            out.extend_from_slice(&t.ttft_ms.to_le_bytes());
            out.extend_from_slice(&t.prefill_tok_s.to_le_bytes());
            out.extend_from_slice(&t.decode_tok_s.to_le_bytes());
            out.extend_from_slice(&t.spec_proposed.to_le_bytes());
            out.extend_from_slice(&t.spec_accepted.to_le_bytes());
            out.extend_from_slice(&t.gpu_hit_pct.to_le_bytes());
            out.extend_from_slice(&t.sol_pct.to_le_bytes());
            out.extend_from_slice(&t.cached_prompt_tokens.to_le_bytes());
            out.extend_from_slice(&t.reasoning_tokens.to_le_bytes());
            out.extend_from_slice(&self.kv_free_pct.to_le_bytes());
        }

        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }
        let min_len = Self::FIXED_HEADER_BYTES + 8 + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_LARGE_RESPONSE_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !LARGE_RESPONSE_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let body_end = src.len() - PACKET_CRC_BYTES;
        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let finish_reason_code = if (flags & LARGE_RESPONSE_FLAG_ERROR) != 0 {
            IPC_FINISH_REASON_ERROR
        } else {
            src[6]
        };
        let reflection_turns = src[7];
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let prompt_tokens = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let completion_tokens = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);

        let mut cursor = Self::FIXED_HEADER_BYTES;
        let text_utf8 = read_utf8_field(src, &mut cursor, body_end)?;
        let tool_calls_json = read_utf8_field(src, &mut cursor, body_end)?;

        let (timings, kv_free_pct) = if (flags & LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS) != 0 {
            let ttft_ms = read_f64_le(src, &mut cursor, body_end)?;
            let prefill_tok_s = read_f64_le(src, &mut cursor, body_end)?;
            let decode_tok_s = read_f64_le(src, &mut cursor, body_end)?;
            let spec_proposed = read_u32_le(src, &mut cursor, body_end)?;
            let spec_accepted = read_u32_le(src, &mut cursor, body_end)?;
            let gpu_hit_pct = read_f64_le(src, &mut cursor, body_end)?;
            let sol_pct = read_f64_le(src, &mut cursor, body_end)?;
            let cached_prompt_tokens = read_u32_le(src, &mut cursor, body_end)?;
            let reasoning_tokens = read_u32_le(src, &mut cursor, body_end)?;
            let kv_free_pct = read_f32_le(src, &mut cursor, body_end)?;
            (
                Some(crate::v35_telemetry::TurnTimingsReport {
                    ttft_ms,
                    prefill_tok_s,
                    decode_tok_s,
                    spec_proposed,
                    spec_accepted,
                    gpu_hit_pct,
                    sol_pct,
                    cached_prompt_tokens,
                    reasoning_tokens,
                }),
                kv_free_pct,
            )
        } else {
            (None, 0.0)
        };

        if cursor != body_end {
            return Err(IpcPacketError::TrailingBytes {
                expected: cursor.saturating_add(PACKET_CRC_BYTES),
                actual: src.len(),
            });
        }

        Ok(Self {
            request_id,
            prompt_tokens,
            completion_tokens,
            finish_reason_code,
            reflection_turns,
            tainted: (flags & LARGE_RESPONSE_FLAG_TAINTED) != 0,
            text_utf8,
            tool_calls_json,
            timings,
            kv_free_pct,
        })
    }
}
