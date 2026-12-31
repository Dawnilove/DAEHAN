// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Shared `64 B`-aligned tensor descriptor payload/scale range and non-overlapping interval
//! validator deduplicating `hot_format` (`DHHOT002`) and `vision_format` (`DHVIS001`)
//! (`#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorSpanFailure {
    ArithmeticOverflow,
    Unaligned { offset: u64, align: usize },
    OverlapsHeaderTable { reason: &'static str },
    OutOfBounds { offset: u64, len: u64, image_len: u64 },
    NonZeroScaleOffsetWithZeroLen,
    DataAndScaleOverlap,
}

/// Validate one descriptor's `data_offset..+data_len` and optional `scale_offset..+scale_len`
/// against `meta_end`, `image_len`, and `align`, appending non-empty intervals to `intervals`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_tensor_payload_and_scale_spans(
    data_offset: u64,
    data_len: u64,
    scale_offset: u64,
    scale_len: u64,
    meta_end: u64,
    image_len: u64,
    align: usize,
    intervals: &mut Vec<(u64, u64)>,
) -> Result<(u64, Option<u64>), TensorSpanFailure> {
    let align_u64 = align as u64;
    if data_offset % align_u64 != 0 {
        return Err(TensorSpanFailure::Unaligned {
            offset: data_offset,
            align,
        });
    }
    if data_offset < meta_end {
        return Err(TensorSpanFailure::OverlapsHeaderTable {
            reason: "data_offset overlaps header/descriptor table",
        });
    }
    let data_end = data_offset
        .checked_add(data_len)
        .ok_or(TensorSpanFailure::ArithmeticOverflow)?;
    if data_end > image_len {
        return Err(TensorSpanFailure::OutOfBounds {
            offset: data_offset,
            len: data_len,
            image_len,
        });
    }
    if data_len > 0 {
        intervals.push((data_offset, data_end));
    }

    let scale_end_opt = if scale_len > 0 {
        if scale_offset % align_u64 != 0 {
            return Err(TensorSpanFailure::Unaligned {
                offset: scale_offset,
                align,
            });
        }
        if scale_offset < meta_end {
            return Err(TensorSpanFailure::OverlapsHeaderTable {
                reason: "scale_offset overlaps header/descriptor table",
            });
        }
        let scale_end = scale_offset
            .checked_add(scale_len)
            .ok_or(TensorSpanFailure::ArithmeticOverflow)?;
        if scale_end > image_len {
            return Err(TensorSpanFailure::OutOfBounds {
                offset: scale_offset,
                len: scale_len,
                image_len,
            });
        }
        if !(data_end <= scale_offset || scale_end <= data_offset) {
            return Err(TensorSpanFailure::DataAndScaleOverlap);
        }
        intervals.push((scale_offset, scale_end));
        Some(scale_end)
    } else {
        if scale_offset != 0 {
            return Err(TensorSpanFailure::NonZeroScaleOffsetWithZeroLen);
        }
        None
    };

    Ok((data_end, scale_end_opt))
}

/// Sort `(start, end)` byte intervals and return `true` iff every pair is strictly non-overlapping.
pub(crate) fn intervals_are_disjoint(intervals: &mut [(u64, u64)]) -> bool {
    intervals.sort_unstable_by_key(|&(start, end)| (start, end));
    intervals.windows(2).all(|pair| pair[1].0 >= pair[0].1)
}
