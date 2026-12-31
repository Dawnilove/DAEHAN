// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-frame `DHFR` segmentation (`<= 4 MiB` across `<= 1032` frames) and single-allocation
//! bitmap-tracked [`IpcFrameAssembler`] (`2,066 -> 1` heap allocation, single-pass `CRC32C`).

use crate::crypto::{crc32c, crc32c_update};

use super::{
    IpcPacketError, IPC_FRAME_HEADER_BYTES, IPC_FRAME_MAGIC, IPC_FRAME_MAX_PAYLOAD_BYTES,
    IPC_FRAME_VALID_FLAGS_MASK, IPC_MAX_FRAMES_PER_MESSAGE, IPC_MAX_MESSAGE_BYTES,
    IPC_PACKET_MAX_BYTES, IPC_PACKET_VERSION,
};

const FRAME_BITMAP_WORDS: usize = (IPC_MAX_FRAMES_PER_MESSAGE as usize).div_ceil(64);

/// Logical payload kind carried across a segmented `DHFR` multi-frame message.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcFrameKind {
    Prompt = 1,
    Response = 2,
    Control = 3,
    /// Reserved strictly for oversized (`> 4056 B`) `DHFR`-segmented stream deltas if ever needed.
    StreamDelta = 4,
}

impl IpcFrameKind {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Prompt),
            2 => Some(Self::Response),
            3 => Some(Self::Control),
            4 => Some(Self::StreamDelta),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Fixed `28 B` Little-Endian header for multi-frame `DHFR` segmented messages (`DHFR` exclusive).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcFrameHeader {
    pub magic: [u8; 4],
    pub version: u8,
    pub kind: IpcFrameKind,
    pub flags: u16,
    pub msg_id: u64,
    pub frame_idx: u16,
    pub total_frames: u16,
    pub payload_len: u16,
    pub reserved: u16,
    pub payload_crc32c: u32,
}

impl IpcFrameHeader {
    pub(crate) fn write_prefix_24(&self, dst: &mut [u8; 24], payload_len: u16) {
        dst[0..4].copy_from_slice(&self.magic);
        dst[4] = self.version;
        dst[5] = self.kind.as_u8();
        dst[6..8].copy_from_slice(&self.flags.to_le_bytes());
        dst[8..16].copy_from_slice(&self.msg_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.frame_idx.to_le_bytes());
        dst[18..20].copy_from_slice(&self.total_frames.to_le_bytes());
        dst[20..22].copy_from_slice(&payload_len.to_le_bytes());
        dst[22..24].copy_from_slice(&self.reserved.to_le_bytes());
    }

    pub(crate) fn compute_crc32c_for_payload(&self, payload: &[u8]) -> u32 {
        let mut prefix = [0u8; 24];
        self.write_prefix_24(&mut prefix, payload.len() as u16);
        crc32c_update(crc32c(&prefix), payload)
    }
}

fn parse_and_verify_raw_frame(src: &[u8]) -> Result<(IpcFrameHeader, &[u8]), IpcPacketError> {
    if src.len() > IPC_PACKET_MAX_BYTES {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: src.len(),
            max_bytes: IPC_PACKET_MAX_BYTES,
        });
    }
    if src.len() < IPC_FRAME_HEADER_BYTES {
        return Err(IpcPacketError::Truncated {
            expected: IPC_FRAME_HEADER_BYTES,
            actual: src.len(),
        });
    }
    if src[0..4] != IPC_FRAME_MAGIC {
        return Err(IpcPacketError::InvalidMagic);
    }
    if src[4] != IPC_PACKET_VERSION {
        return Err(IpcPacketError::UnsupportedVersion {
            got: src[4],
            expected: IPC_PACKET_VERSION,
        });
    }
    let kind = IpcFrameKind::from_u8(src[5]).ok_or(IpcPacketError::InvalidFlags(src[5]))?;
    let flags = u16::from_le_bytes([src[6], src[7]]);
    if (flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
        return Err(IpcPacketError::InvalidFrameFlags(flags));
    }
    let msg_id = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);
    let frame_idx = u16::from_le_bytes([src[16], src[17]]);
    let total_frames = u16::from_le_bytes([src[18], src[19]]);
    let payload_len = u16::from_le_bytes([src[20], src[21]]);
    let reserved = u16::from_le_bytes([src[22], src[23]]);
    let payload_crc32c = u32::from_le_bytes([src[24], src[25], src[26], src[27]]);

    if reserved != 0 {
        return Err(IpcPacketError::InvalidFrameFlags(reserved));
    }
    if total_frames == 0
        || total_frames > IPC_MAX_FRAMES_PER_MESSAGE
        || frame_idx >= total_frames
    {
        return Err(IpcPacketError::InvalidFrameSequence {
            frame_idx,
            total_frames,
        });
    }
    let payload_len_usize = usize::from(payload_len);
    if payload_len_usize > IPC_FRAME_MAX_PAYLOAD_BYTES {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: IPC_FRAME_HEADER_BYTES + payload_len_usize,
            max_bytes: IPC_PACKET_MAX_BYTES,
        });
    }
    let expected_total = IPC_FRAME_HEADER_BYTES + payload_len_usize;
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

    let payload_slice = &src[IPC_FRAME_HEADER_BYTES..expected_total];
    let actual_crc = crc32c_update(crc32c(&src[0..24]), payload_slice);
    if actual_crc != payload_crc32c {
        return Err(IpcPacketError::CrcMismatch {
            expected: payload_crc32c,
            actual: actual_crc,
        });
    }

    Ok((
        IpcFrameHeader {
            magic: IPC_FRAME_MAGIC,
            version: IPC_PACKET_VERSION,
            kind,
            flags,
            msg_id,
            frame_idx,
            total_frames,
            payload_len,
            reserved,
            payload_crc32c,
        },
        payload_slice,
    ))
}

/// Single `<= 4096 B` `DHFR` wire frame carrying up to `4068 B` of a segmented message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcFramePacket {
    pub header: IpcFrameHeader,
    pub payload: Vec<u8>,
}

impl IpcFramePacket {
    /// Encode this `DHFR` frame into `dst`, returning total bytes written (`28 + payload.len()`).
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        if self.header.magic != IPC_FRAME_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if self.header.version != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: self.header.version,
                expected: IPC_PACKET_VERSION,
            });
        }
        if (self.header.flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(self.header.flags));
        }
        if self.header.reserved != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(self.header.reserved));
        }
        if self.header.total_frames == 0
            || self.header.total_frames > IPC_MAX_FRAMES_PER_MESSAGE
            || self.header.frame_idx >= self.header.total_frames
        {
            return Err(IpcPacketError::InvalidFrameSequence {
                frame_idx: self.header.frame_idx,
                total_frames: self.header.total_frames,
            });
        }
        if self.payload.len() > IPC_FRAME_MAX_PAYLOAD_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_FRAME_HEADER_BYTES.saturating_add(self.payload.len()),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let payload_len_u16 = u16::try_from(self.payload.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;
        if self.header.payload_len != 0 && self.header.payload_len != payload_len_u16 {
            return Err(IpcPacketError::FrameMismatch {
                reason: "header payload_len does not match payload slice length",
            });
        }
        let total_bytes = IPC_FRAME_HEADER_BYTES + self.payload.len();
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }

        let mut prefix = [0u8; 24];
        self.header.write_prefix_24(&mut prefix, payload_len_u16);
        let crc = crc32c_update(crc32c(&prefix), &self.payload);
        dst[0..24].copy_from_slice(&prefix);
        dst[24..28].copy_from_slice(&crc.to_le_bytes());
        dst[IPC_FRAME_HEADER_BYTES..total_bytes].copy_from_slice(&self.payload);
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify a `DHFR` frame from `src`. Rejects any non-`DHFR` magic (`DHST`, etc.).
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        let (header, payload_slice) = parse_and_verify_raw_frame(src)?;
        Ok(Self {
            header,
            payload: payload_slice.to_vec(),
        })
    }
}

/// Segment an arbitrary message body (`<= IPC_MAX_MESSAGE_BYTES`) into `1..=1032` `DHFR` frames.
pub fn encode_message_frames(
    msg_id: u64,
    kind: IpcFrameKind,
    flags: u16,
    full_payload: &[u8],
) -> Result<Vec<IpcFramePacket>, IpcPacketError> {
    if (flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
        return Err(IpcPacketError::InvalidFrameFlags(flags));
    }
    if full_payload.len() > IPC_MAX_MESSAGE_BYTES {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: full_payload.len(),
            max_bytes: IPC_MAX_MESSAGE_BYTES,
        });
    }

    if full_payload.is_empty() {
        let mut header = IpcFrameHeader {
            magic: IPC_FRAME_MAGIC,
            version: IPC_PACKET_VERSION,
            kind,
            flags,
            msg_id,
            frame_idx: 0,
            total_frames: 1,
            payload_len: 0,
            reserved: 0,
            payload_crc32c: 0,
        };
        header.payload_crc32c = header.compute_crc32c_for_payload(&[]);
        return Ok(vec![IpcFramePacket {
            header,
            payload: Vec::new(),
        }]);
    }

    let total_frames_usize = full_payload.len().div_ceil(IPC_FRAME_MAX_PAYLOAD_BYTES);
    let total_frames = u16::try_from(total_frames_usize).map_err(|_| {
        IpcPacketError::PayloadTooLarge {
            total_bytes: full_payload.len(),
            max_bytes: IPC_MAX_MESSAGE_BYTES,
        }
    })?;
    if total_frames > IPC_MAX_FRAMES_PER_MESSAGE {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: full_payload.len(),
            max_bytes: IPC_MAX_MESSAGE_BYTES,
        });
    }

    let mut frames = Vec::with_capacity(total_frames_usize);
    for (idx, chunk) in full_payload.chunks(IPC_FRAME_MAX_PAYLOAD_BYTES).enumerate() {
        let mut header = IpcFrameHeader {
            magic: IPC_FRAME_MAGIC,
            version: IPC_PACKET_VERSION,
            kind,
            flags,
            msg_id,
            frame_idx: idx as u16,
            total_frames,
            payload_len: chunk.len() as u16,
            reserved: 0,
            payload_crc32c: 0,
        };
        header.payload_crc32c = header.compute_crc32c_for_payload(chunk);
        frames.push(IpcFramePacket {
            header,
            payload: chunk.to_vec(),
        });
    }
    Ok(frames)
}

/// Bounded, fail-closed `DHFR` multi-frame reassembler (`<= 4 MiB`, single contiguous slab
/// allocation + inline `17 x u64` bitmap, `0` intermediate per-frame `Vec` allocations when
/// using [`Self::push_raw_slot_bytes`]).
#[derive(Debug, Clone)]
pub struct IpcFrameAssembler {
    expected_msg_id: u64,
    expected_kind: IpcFrameKind,
    expected_total_frames: Option<u16>,
    flags: u16,
    received_count: u16,
    total_bytes: usize,
    received_bitmap: [u64; FRAME_BITMAP_WORDS],
    slab: Vec<u8>,
    last_frame_len: u16,
    non_uniform_lens: Option<Vec<u16>>,
}

impl IpcFrameAssembler {
    #[must_use]
    pub fn new(expected_msg_id: u64, expected_kind: IpcFrameKind) -> Self {
        Self {
            expected_msg_id,
            expected_kind,
            expected_total_frames: None,
            flags: 0,
            received_count: 0,
            total_bytes: 0,
            received_bitmap: [0u64; FRAME_BITMAP_WORDS],
            slab: Vec::new(),
            last_frame_len: 0,
            non_uniform_lens: None,
        }
    }

    /// Ingest a raw `DHFR` ring-slot byte slice directly into the pre-allocated contiguous slab
    /// with a single `CRC32C` pass and `0` per-frame heap allocations.
    pub fn push_raw_slot_bytes(&mut self, raw_slot: &[u8]) -> Result<bool, IpcPacketError> {
        let (hdr, payload) = parse_and_verify_raw_frame(raw_slot)?;
        self.ingest_verified(&hdr, payload)
    }

    /// Returns `Ok(true)` once all `0..total_frames` unique frames have been ingested.
    pub fn push_frame(&mut self, frame: &IpcFramePacket) -> Result<bool, IpcPacketError> {
        let hdr = &frame.header;
        if hdr.magic != IPC_FRAME_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if hdr.version != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: hdr.version,
                expected: IPC_PACKET_VERSION,
            });
        }
        if (hdr.flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(hdr.flags));
        }
        if hdr.reserved != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(hdr.reserved));
        }
        if hdr.total_frames == 0
            || hdr.total_frames > IPC_MAX_FRAMES_PER_MESSAGE
            || hdr.frame_idx >= hdr.total_frames
        {
            return Err(IpcPacketError::InvalidFrameSequence {
                frame_idx: hdr.frame_idx,
                total_frames: hdr.total_frames,
            });
        }
        if frame.payload.len() > IPC_FRAME_MAX_PAYLOAD_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_FRAME_HEADER_BYTES.saturating_add(frame.payload.len()),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if usize::from(hdr.payload_len) != frame.payload.len() {
            return Err(IpcPacketError::FrameMismatch {
                reason: "payload_len mismatch",
            });
        }
        let actual_crc = hdr.compute_crc32c_for_payload(&frame.payload);
        if actual_crc != hdr.payload_crc32c {
            return Err(IpcPacketError::CrcMismatch {
                expected: hdr.payload_crc32c,
                actual: actual_crc,
            });
        }
        self.ingest_verified(hdr, &frame.payload)
    }

    fn ingest_verified(
        &mut self,
        hdr: &IpcFrameHeader,
        payload: &[u8],
    ) -> Result<bool, IpcPacketError> {
        if hdr.msg_id != self.expected_msg_id {
            return Err(IpcPacketError::FrameMismatch {
                reason: "msg_id mismatch",
            });
        }
        if hdr.kind != self.expected_kind {
            return Err(IpcPacketError::FrameMismatch {
                reason: "frame kind mismatch",
            });
        }
        if let Some(expected_total) = self.expected_total_frames {
            if hdr.total_frames != expected_total {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "total_frames mismatch",
                });
            }
            if hdr.flags != self.flags {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "frame flags mismatch",
                });
            }
        }

        let idx = usize::from(hdr.frame_idx);
        let word_idx = idx >> 6;
        let bit_mask = 1u64 << (idx & 63);
        if (self.received_bitmap[word_idx] & bit_mask) != 0 {
            return Err(IpcPacketError::DuplicateFrame {
                frame_idx: hdr.frame_idx,
            });
        }
        let next_total_bytes = self
            .total_bytes
            .checked_add(payload.len())
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        if next_total_bytes > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: next_total_bytes,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        if self.expected_total_frames.is_none() {
            self.expected_total_frames = Some(hdr.total_frames);
            self.flags = hdr.flags;
            if hdr.total_frames == 1 {
                self.slab = vec![0u8; payload.len()];
            } else {
                self.slab = vec![0u8; usize::from(hdr.total_frames) * IPC_FRAME_MAX_PAYLOAD_BYTES];
            }
        }

        let dst_offset = if hdr.total_frames == 1 {
            0
        } else {
            idx * IPC_FRAME_MAX_PAYLOAD_BYTES
        };
        self.slab[dst_offset..dst_offset + payload.len()].copy_from_slice(payload);

        let len_u16 = payload.len() as u16;
        if hdr.frame_idx + 1 == hdr.total_frames {
            self.last_frame_len = len_u16;
            if let Some(ref mut lens) = self.non_uniform_lens {
                lens[idx] = len_u16;
            }
        } else if payload.len() != IPC_FRAME_MAX_PAYLOAD_BYTES {
            let total_usize = usize::from(hdr.total_frames);
            let last_len = self.last_frame_len;
            let lens = self.non_uniform_lens.get_or_insert_with(|| {
                let mut v = vec![IPC_FRAME_MAX_PAYLOAD_BYTES as u16; total_usize];
                v[total_usize - 1] = last_len;
                v
            });
            lens[idx] = len_u16;
        } else if let Some(ref mut lens) = self.non_uniform_lens {
            lens[idx] = len_u16;
        }

        self.received_bitmap[word_idx] |= bit_mask;
        self.total_bytes = next_total_bytes;
        self.received_count = self.received_count.saturating_add(1);
        Ok(self.is_complete())
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self.expected_total_frames, Some(total) if self.received_count == total)
    }

    /// Return the total payload bytes currently buffered across received frames.
    #[must_use]
    pub const fn buffered_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Consume the completed assembler and return `(flags, assembled_bytes)` with zero copy on uniform frames.
    pub fn finish(mut self) -> Result<(u16, Vec<u8>), IpcPacketError> {
        let Some(expected) = self.expected_total_frames else {
            return Err(IpcPacketError::IncompleteFrameSet {
                received: 0,
                expected: 1,
            });
        };
        if self.received_count != expected {
            return Err(IpcPacketError::IncompleteFrameSet {
                received: self.received_count,
                expected,
            });
        }
        if let Some(lens) = self.non_uniform_lens {
            let mut write_pos = 0usize;
            for (idx, &len_u16) in lens.iter().enumerate() {
                let len = usize::from(len_u16);
                let read_pos = idx * IPC_FRAME_MAX_PAYLOAD_BYTES;
                if read_pos != write_pos && len > 0 {
                    self.slab.copy_within(read_pos..read_pos + len, write_pos);
                }
                write_pos += len;
            }
        }
        self.slab.truncate(self.total_bytes);
        Ok((self.flags, self.slab))
    }
}
