// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Composable CPU `DenseSwiGlu` & `DenseGeGlu` FFN evaluation helpers (`docs/ETHOS.md` Clause 12)
//! reusing [`crate::simd_avx512::gemv_i8_rows_f32_fast`] and
//! [`crate::simd_avx512::gemm_i8_multi_token_f32_fast`] with strict `checked_mul` bounds
//! and `0` `unsafe` (`0 B` hot-loop heap allocation via [`DenseFfnScratch`]).

use core::fmt;

use saebyeok_contract::FfnKind;
use saebyeok_core::{gelu_pytorch_tanh_f32, quantize_row_symmetric_i8, vq165_swiglu_elem_f32};

use crate::simd_avx2::SimdLutBackend;
use crate::simd_avx512::{gemm_i8_multi_token_f32_fast, gemv_i8_rows_f32_fast};

/// Fail-closed validation errors for dense FFN evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseFfnError {
    InvalidDimensions(&'static str),
    ArithmeticOverflow,
    BufferTooSmall { name: &'static str, needed: usize, actual: usize },
    UnsupportedFfnKind,
}

impl fmt::Display for DenseFfnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions(reason) => write!(f, "invalid dense FFN dimensions: {reason}"),
            Self::ArithmeticOverflow => write!(f, "dense FFN checked_mul/checked_add overflow"),
            Self::BufferTooSmall {
                name,
                needed,
                actual,
            } => write!(f, "dense FFN buffer '{name}' too small ({actual} < {needed})"),
            Self::UnsupportedFfnKind => {
                write!(f, "unsupported FfnKind for dense CPU FFN (expected DenseSwiGlu or DenseGeGlu)")
            }
        }
    }
}

impl std::error::Error for DenseFfnError {}

/// Borrowed view over a row-major symmetric `I8RowScale` projection matrix `[rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct DenseI8MatrixView<'a> {
    pub weights_u8: &'a [u8],
    pub row_scales_le: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> DenseI8MatrixView<'a> {
    /// Validate dimensions and byte slice lengths strictly with `checked_mul`.
    pub fn validate(&self) -> Result<(), DenseFfnError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(DenseFfnError::InvalidDimensions(
                "matrix rows and cols must be non-zero",
            ));
        }
        let need_w = self
            .rows
            .checked_mul(self.cols)
            .ok_or(DenseFfnError::ArithmeticOverflow)?;
        let need_s = self
            .rows
            .checked_mul(4)
            .ok_or(DenseFfnError::ArithmeticOverflow)?;
        if self.weights_u8.len() < need_w {
            return Err(DenseFfnError::BufferTooSmall {
                name: "weights_u8",
                needed: need_w,
                actual: self.weights_u8.len(),
            });
        }
        if self.row_scales_le.len() < need_s {
            return Err(DenseFfnError::BufferTooSmall {
                name: "row_scales_le",
                needed: need_s,
                actual: self.row_scales_le.len(),
            });
        }
        Ok(())
    }
}

/// Reusable pre-allocated scratch buffers for zero-allocation dense FFN evaluation
/// (`k in 1..=4` tokens).
#[derive(Debug, Clone)]
pub struct DenseFfnScratch {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub act_i8: [Vec<i8>; 4],
    pub gate_f32: [Vec<f32>; 4],
    pub up_f32: [Vec<f32>; 4],
    pub mid_i8: [Vec<i8>; 4],
}

impl DenseFfnScratch {
    /// Pre-allocate scratch buffers for up to `4` tokens (`0 B` hot-loop heap alloc thereafter).
    pub fn new(hidden_dim: usize, intermediate_dim: usize) -> Result<Self, DenseFfnError> {
        if hidden_dim == 0 || intermediate_dim == 0 {
            return Err(DenseFfnError::InvalidDimensions(
                "hidden_dim and intermediate_dim must be non-zero",
            ));
        }
        let _ = hidden_dim
            .checked_mul(intermediate_dim)
            .ok_or(DenseFfnError::ArithmeticOverflow)?;
        Ok(Self {
            hidden_dim,
            intermediate_dim,
            act_i8: [
                vec![0i8; hidden_dim],
                vec![0i8; hidden_dim],
                vec![0i8; hidden_dim],
                vec![0i8; hidden_dim],
            ],
            gate_f32: [
                vec![0.0f32; intermediate_dim],
                vec![0.0f32; intermediate_dim],
                vec![0.0f32; intermediate_dim],
                vec![0.0f32; intermediate_dim],
            ],
            up_f32: [
                vec![0.0f32; intermediate_dim],
                vec![0.0f32; intermediate_dim],
                vec![0.0f32; intermediate_dim],
                vec![0.0f32; intermediate_dim],
            ],
            mid_i8: [
                vec![0i8; intermediate_dim],
                vec![0i8; intermediate_dim],
                vec![0i8; intermediate_dim],
                vec![0i8; intermediate_dim],
            ],
        })
    }
}

fn validate_dense_ffn_matrices(
    gate: &DenseI8MatrixView<'_>,
    up: &DenseI8MatrixView<'_>,
    down: &DenseI8MatrixView<'_>,
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Result<(), DenseFfnError> {
    gate.validate()?;
    up.validate()?;
    down.validate()?;
    if gate.rows != intermediate_dim || gate.cols != hidden_dim {
        return Err(DenseFfnError::InvalidDimensions(
            "gate_proj shape must be [intermediate_dim, hidden_dim]",
        ));
    }
    if up.rows != intermediate_dim || up.cols != hidden_dim {
        return Err(DenseFfnError::InvalidDimensions(
            "up_proj shape must be [intermediate_dim, hidden_dim]",
        ));
    }
    if down.rows != hidden_dim || down.cols != intermediate_dim {
        return Err(DenseFfnError::InvalidDimensions(
            "down_proj shape must be [hidden_dim, intermediate_dim]",
        ));
    }
    Ok(())
}

/// Evaluate a single-token dense FFN (`DenseSwiGlu` or `DenseGeGlu`) using
/// [`gemv_i8_rows_f32_fast`] (`0 B` hot-loop heap alloc, `checked_mul` validated).
#[allow(clippy::too_many_arguments)]
pub fn eval_dense_ffn_i8_into(
    kind: FfnKind,
    gate: &DenseI8MatrixView<'_>,
    up: &DenseI8MatrixView<'_>,
    down: &DenseI8MatrixView<'_>,
    input_f32: &[f32],
    scratch: &mut DenseFfnScratch,
    out_f32: &mut [f32],
) -> Result<SimdLutBackend, DenseFfnError> {
    if !matches!(kind, FfnKind::DenseSwiGlu | FfnKind::DenseGeGlu) {
        return Err(DenseFfnError::UnsupportedFfnKind);
    }
    let h = scratch.hidden_dim;
    let i_dim = scratch.intermediate_dim;
    validate_dense_ffn_matrices(gate, up, down, h, i_dim)?;
    if input_f32.len() < h {
        return Err(DenseFfnError::BufferTooSmall {
            name: "input_f32",
            needed: h,
            actual: input_f32.len(),
        });
    }
    if out_f32.len() < h {
        return Err(DenseFfnError::BufferTooSmall {
            name: "out_f32",
            needed: h,
            actual: out_f32.len(),
        });
    }

    let act_scale = quantize_row_symmetric_i8(&input_f32[..h], &mut scratch.act_i8[0][..h]);
    let b_gate = gemv_i8_rows_f32_fast(
        gate.weights_u8,
        gate.row_scales_le,
        h,
        0,
        i_dim,
        &scratch.act_i8[0][..h],
        act_scale,
        true,
        &mut scratch.gate_f32[0][..i_dim],
    );
    let b_up = gemv_i8_rows_f32_fast(
        up.weights_u8,
        up.row_scales_le,
        h,
        0,
        i_dim,
        &scratch.act_i8[0][..h],
        act_scale,
        true,
        &mut scratch.up_f32[0][..i_dim],
    );

    match kind {
        FfnKind::DenseSwiGlu => {
            for j in 0..i_dim {
                scratch.gate_f32[0][j] =
                    vq165_swiglu_elem_f32(scratch.gate_f32[0][j], scratch.up_f32[0][j]);
            }
        }
        FfnKind::DenseGeGlu => {
            for j in 0..i_dim {
                scratch.gate_f32[0][j] =
                    gelu_pytorch_tanh_f32(scratch.gate_f32[0][j]) * scratch.up_f32[0][j];
            }
        }
        FfnKind::SparseMoe => unreachable!(),
    }

    let mid_scale =
        quantize_row_symmetric_i8(&scratch.gate_f32[0][..i_dim], &mut scratch.mid_i8[0][..i_dim]);
    let b_down = gemv_i8_rows_f32_fast(
        down.weights_u8,
        down.row_scales_le,
        i_dim,
        0,
        h,
        &scratch.mid_i8[0][..i_dim],
        mid_scale,
        false,
        &mut out_f32[..h],
    );

    Ok(match (b_gate, b_up, b_down) {
        (SimdLutBackend::ScalarFallback, _, _)
        | (_, SimdLutBackend::ScalarFallback, _)
        | (_, _, SimdLutBackend::ScalarFallback) => SimdLutBackend::ScalarFallback,
        _ => b_down,
    })
}

/// Evaluate single-token `DenseSwiGlu` (`down(silu(gate(x)) * up(x))`) reusing `gemv_i8_rows_f32_fast`.
pub fn eval_dense_swiglu_i8_into(
    gate: &DenseI8MatrixView<'_>,
    up: &DenseI8MatrixView<'_>,
    down: &DenseI8MatrixView<'_>,
    input_f32: &[f32],
    scratch: &mut DenseFfnScratch,
    out_f32: &mut [f32],
) -> Result<SimdLutBackend, DenseFfnError> {
    eval_dense_ffn_i8_into(
        FfnKind::DenseSwiGlu,
        gate,
        up,
        down,
        input_f32,
        scratch,
        out_f32,
    )
}

/// Evaluate single-token `DenseGeGlu` (`down(gelu_tanh(gate(x)) * up(x))`) reusing `gemv_i8_rows_f32_fast`.
pub fn eval_dense_geglu_i8_into(
    gate: &DenseI8MatrixView<'_>,
    up: &DenseI8MatrixView<'_>,
    down: &DenseI8MatrixView<'_>,
    input_f32: &[f32],
    scratch: &mut DenseFfnScratch,
    out_f32: &mut [f32],
) -> Result<SimdLutBackend, DenseFfnError> {
    eval_dense_ffn_i8_into(
        FfnKind::DenseGeGlu,
        gate,
        up,
        down,
        input_f32,
        scratch,
        out_f32,
    )
}

/// Evaluate batched `k in 1..=4` tokens through `DenseSwiGlu` or `DenseGeGlu` reusing
/// [`gemm_i8_multi_token_f32_fast`] (`0 B` hot-loop heap alloc, `checked_mul` validated).
#[allow(clippy::too_many_arguments)]
pub fn eval_dense_ffn_multi_token_i8_into(
    kind: FfnKind,
    gate: &DenseI8MatrixView<'_>,
    up: &DenseI8MatrixView<'_>,
    down: &DenseI8MatrixView<'_>,
    k_active: usize,
    inputs: [&[f32]; 4],
    scratch: &mut DenseFfnScratch,
    outs: &mut [&mut [f32]; 4],
) -> Result<SimdLutBackend, DenseFfnError> {
    if !matches!(kind, FfnKind::DenseSwiGlu | FfnKind::DenseGeGlu) {
        return Err(DenseFfnError::UnsupportedFfnKind);
    }
    if k_active == 0 || k_active > 4 {
        return Err(DenseFfnError::InvalidDimensions(
            "k_active must be in 1..=4",
        ));
    }
    if k_active == 1 {
        return eval_dense_ffn_i8_into(kind, gate, up, down, inputs[0], scratch, outs[0]);
    }

    let h = scratch.hidden_dim;
    let i_dim = scratch.intermediate_dim;
    validate_dense_ffn_matrices(gate, up, down, h, i_dim)?;
    for t in 0..k_active {
        if inputs[t].len() < h {
            return Err(DenseFfnError::BufferTooSmall {
                name: "inputs[t]",
                needed: h,
                actual: inputs[t].len(),
            });
        }
        if outs[t].len() < h {
            return Err(DenseFfnError::BufferTooSmall {
                name: "outs[t]",
                needed: h,
                actual: outs[t].len(),
            });
        }
    }

    let mut act_scales = [0.0f32; 4];
    for t in 0..k_active {
        act_scales[t] = quantize_row_symmetric_i8(&inputs[t][..h], &mut scratch.act_i8[t][..h]);
    }

    let b_gate = {
        let acts_ref: [&[i8]; 4] = [
            &scratch.act_i8[0][..h],
            &scratch.act_i8[1][..h],
            &scratch.act_i8[2][..h],
            &scratch.act_i8[3][..h],
        ];
        let [g0, g1, g2, g3] = &mut scratch.gate_f32;
        let mut gate_outs: [&mut [f32]; 4] = [
            &mut g0[..i_dim],
            &mut g1[..i_dim],
            &mut g2[..i_dim],
            &mut g3[..i_dim],
        ];
        gemm_i8_multi_token_f32_fast(
            gate.weights_u8,
            gate.row_scales_le,
            h,
            0,
            i_dim,
            k_active,
            acts_ref,
            act_scales,
            true,
            &mut gate_outs,
        )
    };

    let b_up = {
        let acts_ref: [&[i8]; 4] = [
            &scratch.act_i8[0][..h],
            &scratch.act_i8[1][..h],
            &scratch.act_i8[2][..h],
            &scratch.act_i8[3][..h],
        ];
        let [u0, u1, u2, u3] = &mut scratch.up_f32;
        let mut up_outs: [&mut [f32]; 4] = [
            &mut u0[..i_dim],
            &mut u1[..i_dim],
            &mut u2[..i_dim],
            &mut u3[..i_dim],
        ];
        gemm_i8_multi_token_f32_fast(
            up.weights_u8,
            up.row_scales_le,
            h,
            0,
            i_dim,
            k_active,
            acts_ref,
            act_scales,
            true,
            &mut up_outs,
        )
    };

    let mut mid_scales = [0.0f32; 4];
    for t in 0..k_active {
        match kind {
            FfnKind::DenseSwiGlu => {
                for j in 0..i_dim {
                    scratch.gate_f32[t][j] =
                        vq165_swiglu_elem_f32(scratch.gate_f32[t][j], scratch.up_f32[t][j]);
                }
            }
            FfnKind::DenseGeGlu => {
                for j in 0..i_dim {
                    scratch.gate_f32[t][j] =
                        gelu_pytorch_tanh_f32(scratch.gate_f32[t][j]) * scratch.up_f32[t][j];
                }
            }
            FfnKind::SparseMoe => unreachable!(),
        }
        mid_scales[t] =
            quantize_row_symmetric_i8(&scratch.gate_f32[t][..i_dim], &mut scratch.mid_i8[t][..i_dim]);
    }

    let mid_refs: [&[i8]; 4] = [
        &scratch.mid_i8[0][..i_dim],
        &scratch.mid_i8[1][..i_dim],
        &scratch.mid_i8[2][..i_dim],
        &scratch.mid_i8[3][..i_dim],
    ];
    let b_down = gemm_i8_multi_token_f32_fast(
        down.weights_u8,
        down.row_scales_le,
        i_dim,
        0,
        h,
        k_active,
        mid_refs,
        mid_scales,
        false,
        outs,
    );

    Ok(match (b_gate, b_up, b_down) {
        (SimdLutBackend::ScalarFallback, _, _)
        | (_, SimdLutBackend::ScalarFallback, _)
        | (_, _, SimdLutBackend::ScalarFallback) => SimdLutBackend::ScalarFallback,
        _ => b_down,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_core::quantize_matrix_symmetric_i8;

    fn pack_i8_matrix(rows: usize, cols: usize, f32_vals: &[f32]) -> (Vec<u8>, Vec<u8>) {
        let (q_i8, scales) = quantize_matrix_symmetric_i8(f32_vals, rows, cols);
        let weights_u8: Vec<u8> = q_i8.into_iter().map(|v| v as u8).collect();
        let scales_le: Vec<u8> = scales.into_iter().flat_map(f32::to_le_bytes).collect();
        (weights_u8, scales_le)
    }

    #[test]
    fn test_dense_swiglu_and_geglu_accuracy_and_multi_token_parity() {
        const H: usize = 64;
        const I: usize = 128;

        let make_mat = |rows: usize, cols: usize, seed: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|idx| (((idx as f32) * 0.13 + seed).sin()) * 0.25)
                .collect()
        };
        let gate_f = make_mat(I, H, 0.3);
        let up_f = make_mat(I, H, 1.1);
        let down_f = make_mat(H, I, 2.7);

        let (gw, gs) = pack_i8_matrix(I, H, &gate_f);
        let (uw, us) = pack_i8_matrix(I, H, &up_f);
        let (dw, ds) = pack_i8_matrix(H, I, &down_f);

        let gate_v = DenseI8MatrixView { weights_u8: &gw, row_scales_le: &gs, rows: I, cols: H };
        let up_v = DenseI8MatrixView { weights_u8: &uw, row_scales_le: &us, rows: I, cols: H };
        let down_v = DenseI8MatrixView { weights_u8: &dw, row_scales_le: &ds, rows: H, cols: I };

        let mut inputs = [[0.0f32; H]; 4];
        for t in 0..4 {
            for d in 0..H {
                inputs[t][d] = (((t * 19 + d * 5) as f32) * 0.17).cos() * 0.6;
            }
        }

        let mut scratch = DenseFfnScratch::new(H, I).expect("scratch");

        for kind in [FfnKind::DenseSwiGlu, FfnKind::DenseGeGlu] {
            let mut single_outs = [[0.0f32; H]; 4];
            for t in 0..4 {
                eval_dense_ffn_i8_into(
                    kind,
                    &gate_v,
                    &up_v,
                    &down_v,
                    &inputs[t],
                    &mut scratch,
                    &mut single_outs[t],
                )
                .expect("single-token dense ffn");
            }

            let mut m0 = [0.0f32; H];
            let mut m1 = [0.0f32; H];
            let mut m2 = [0.0f32; H];
            let mut m3 = [0.0f32; H];
            let mut multi_outs: [&mut [f32]; 4] = [&mut m0, &mut m1, &mut m2, &mut m3];
            eval_dense_ffn_multi_token_i8_into(
                kind,
                &gate_v,
                &up_v,
                &down_v,
                4,
                [&inputs[0], &inputs[1], &inputs[2], &inputs[3]],
                &mut scratch,
                &mut multi_outs,
            )
            .expect("multi-token dense ffn");

            for t in 0..4 {
                for d in 0..H {
                    assert_eq!(
                        single_outs[t][d].to_bits(),
                        multi_outs[t][d].to_bits(),
                        "{kind:?} token {t} dim {d} single vs multi bit mismatch"
                    );
                }
            }

            // Check cosine similarity vs exact f32 reference for token 0
            let mut ref_mid = [0.0f32; I];
            for r in 0..I {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..H {
                    g += gate_f[r * H + c] * inputs[0][c];
                    u += up_f[r * H + c] * inputs[0][c];
                }
                ref_mid[r] = match kind {
                    FfnKind::DenseSwiGlu => vq165_swiglu_elem_f32(g, u),
                    FfnKind::DenseGeGlu => gelu_pytorch_tanh_f32(g) * u,
                    FfnKind::SparseMoe => unreachable!(),
                };
            }
            let mut ref_out = [0.0f32; H];
            for r in 0..H {
                let mut acc = 0.0f32;
                for c in 0..I {
                    acc += down_f[r * I + c] * ref_mid[c];
                }
                ref_out[r] = acc;
            }
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for d in 0..H {
                dot += f64::from(ref_out[d]) * f64::from(single_outs[0][d]);
                na += f64::from(ref_out[d]) * f64::from(ref_out[d]);
                nb += f64::from(single_outs[0][d]) * f64::from(single_outs[0][d]);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos >= 0.995, "{kind:?} i8 vs f32 cosine {cos} < 0.995");
        }

        // Checked overflow guard
        let bad_view = DenseI8MatrixView {
            weights_u8: &gw,
            row_scales_le: &gs,
            rows: usize::MAX,
            cols: 8,
        };
        assert!(matches!(bad_view.validate(), Err(DenseFfnError::ArithmeticOverflow)));
    }
}
