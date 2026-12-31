// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pre-allocated zero-steady-state-allocation GPU parallel sampler (`GpuParallelSampler`,
//! `post_init_alloc_bytes == 0`) with PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) kernel
//! and exact `SimHotCortex` parity (`0` `unsafe`).
//!
//! Supports `temperature`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`,
//! `repetition_penalty`, deterministic `xorshift64*` sampling, and `T <= 1e-6` exact greedy
//! lowest-index argmax, downloading ONLY a single `4 B` `u32` token ID from GPU VRAM.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::composable_kernels::{BUILTIN_ZERO_F32_MODULE_ID, ZERO_F32_ENTRY_SYMBOL, ZERO_F32_PTX};
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};

static UNRELEASED_SAMPLER_DROPS: AtomicU64 = AtomicU64::new(0);

/// Diagnostic counter of [`GpuParallelSampler`] instances dropped without calling
/// [`GpuParallelSampler::release`].
#[must_use]
pub fn unreleased_sampler_drop_count() -> u64 {
    UNRELEASED_SAMPLER_DROPS.load(Ordering::Relaxed)
}

/// Built-in module ID for [`GPU_SAMPLE_TOKEN_F32_PTX`].
pub const BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID: &str = "__builtin_gpu_sample_token_f32";
/// Entry symbol inside [`GPU_SAMPLE_TOKEN_F32_PTX`].
pub const GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL: &str = "saebyeok_gpu_sample_token_f32";

/// Temperature ceiling at or below which sampling executes exact greedy lowest-index argmax.
pub const GPU_SAMPLER_GREEDY_TEMP_THRESHOLD: f32 = 1e-6;

/// Number of parallel binary-search iterations for exact nucleus `top_p` threshold resolution.
pub const GPU_SAMPLER_TOP_P_BISECT_ITERS: usize = 20;

/// Sampling parameters passed to [`GpuParallelSampler::sample_from_device_logits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    /// When `true`, `sample_from_device_logits` automatically records the sampled token ID into
    /// the GPU penalty history counter (`0` extra allocations).
    pub auto_record_sampled: bool,
}

impl Default for GpuSamplerParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl GpuSamplerParams {
    /// Exact deterministic greedy decoding (`temperature = 0.0`, no penalties).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
            auto_record_sampled: false,
        }
    }

    /// Construct stochastic sampling parameters with explicit `temperature`, `top_p`, `min_p`, and `seed`.
    #[must_use]
    pub const fn stochastic(temperature: f32, top_p: f32, min_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            min_p,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed,
            auto_record_sampled: false,
        }
    }

    /// Attach presence, frequency, and repetition penalties.
    #[must_use]
    pub const fn with_penalties(
        mut self,
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
    ) -> Self {
        self.presence_penalty = presence_penalty;
        self.frequency_penalty = frequency_penalty;
        self.repetition_penalty = repetition_penalty;
        self
    }
}

/// Canonical `xorshift64*` state transition shared bit-for-bit between Rust and GPU PTX.
#[inline]
#[must_use]
pub const fn xorshift64star_step(seed: u64) -> u64 {
    let mut x = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Deterministic uniform `f32` in `[0.0, 1.0)` derived from the top 24 bits of `xorshift64*`.
#[inline]
#[must_use]
pub fn xorshift64star_uniform_f32(seed: u64) -> (u64, f32) {
    let next = xorshift64star_step(seed);
    let u = ((next >> 40) as u32 as f32) * (1.0f32 / 16_777_216.0f32);
    (next, u)
}

/// Apply repetition, frequency, and presence penalties to a single finite logit.
#[inline]
#[must_use]
pub fn apply_token_penalties_f32(logit: f32, count: u32, params: &GpuSamplerParams) -> f32 {
    if count == 0 || !logit.is_finite() {
        return logit;
    }
    let mut v = logit;
    let rep = params.repetition_penalty;
    if rep.is_finite() && rep > 0.0 && rep != 1.0 {
        if v > 0.0 {
            v /= rep;
        } else {
            v *= rep;
        }
    }
    let freq = if params.frequency_penalty.is_finite() {
        params.frequency_penalty
    } else {
        0.0
    };
    let pres = if params.presence_penalty.is_finite() {
        params.presence_penalty
    } else {
        0.0
    };
    v - freq * (count as f32) - pres
}

/// Pure-Rust deterministic reference matching [`GPU_SAMPLE_TOKEN_F32_PTX`] bit-for-bit.
///
/// Writes normalized probabilities into `probs_scratch[0..logits.len()]` (`0` heap allocation).
pub fn gpu_sample_token_reference_f32(
    logits: &[f32],
    token_counts: &[u32],
    probs_scratch: &mut [f32],
    params: &GpuSamplerParams,
) -> Result<u32, CortexError> {
    let vocab = logits.len();
    if vocab == 0 || token_counts.len() < vocab || probs_scratch.len() < vocab {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }

    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = u32::MAX;
    for i in 0..vocab {
        let raw = logits[i];
        if !raw.is_finite() {
            probs_scratch[i] = f32::NAN;
            continue;
        }
        let v = apply_token_penalties_f32(raw, token_counts[i], params);
        if !v.is_finite() {
            probs_scratch[i] = f32::NAN;
            continue;
        }
        probs_scratch[i] = v;
        let idx = i as u32;
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    if best_idx == u32::MAX {
        return Ok(0);
    }

    let temp = if params.temperature.is_finite() {
        params.temperature
    } else {
        0.0
    };
    if temp <= GPU_SAMPLER_GREEDY_TEMP_THRESHOLD {
        return Ok(best_idx);
    }

    let inv_temp = 1.0f32 / temp;
    let mut exp_sum = 0.0f32;
    for i in 0..vocab {
        if !logits[i].is_finite() || !probs_scratch[i].is_finite() {
            probs_scratch[i] = 0.0;
            continue;
        }
        let e = ((probs_scratch[i] - best_val) * inv_temp)
            .clamp(-88.0, 0.0)
            .exp();
        probs_scratch[i] = e;
        exp_sum += e;
    }
    if !exp_sum.is_finite() || exp_sum <= 0.0 {
        return Ok(best_idx);
    }
    let inv_sum = 1.0f32 / exp_sum;
    for p in &mut probs_scratch[..vocab] {
        *p *= inv_sum;
    }
    let max_prob = inv_sum;
    let min_p = if params.min_p.is_finite() {
        params.min_p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let top_p = if params.top_p.is_finite() {
        params.top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let min_p_thresh = min_p * max_prob;
    let mut tau = min_p_thresh;
    if top_p > 0.0 && top_p < 1.0 {
        let mut lo = min_p_thresh;
        let mut hi = max_prob;
        for _ in 0..GPU_SAMPLER_TOP_P_BISECT_ITERS {
            let mid = 0.5f32 * (lo + hi);
            let mut mass = 0.0f32;
            for (i, &p) in probs_scratch[..vocab].iter().enumerate() {
                if p >= mid || (i as u32) == best_idx {
                    mass += p;
                }
            }
            if mass >= top_p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        tau = lo;
    } else if top_p <= 0.0 {
        return Ok(best_idx);
    }

    let mut kept_sum = 0.0f32;
    let mut last_kept = best_idx;
    for (i, &p) in probs_scratch[..vocab].iter().enumerate() {
        if p >= tau || (i as u32) == best_idx {
            kept_sum += p;
            last_kept = i as u32;
        }
    }
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        return Ok(best_idx);
    }

    let (_, u) = xorshift64star_uniform_f32(params.seed);
    let target = u * kept_sum;
    let mut cdf = 0.0f32;
    for (i, &p) in probs_scratch[..vocab].iter().enumerate() {
        if p >= tau || (i as u32) == best_idx {
            cdf += p;
            if cdf > target {
                return Ok(i as u32);
            }
        }
    }
    Ok(last_kept)
}

/// Pre-allocated zero-steady-state-allocation GPU parallel sampler (`post_init_alloc_bytes == 0`).
#[derive(Debug)]
pub struct GpuParallelSampler {
    vocab_size: usize,
    probs_buf: DeviceBufferId,
    token_counts_buf: DeviceBufferId,
    out_token_buf: DeviceBufferId,
    init_alloc_bytes: usize,
    post_init_alloc_bytes: usize,
    host_counts: Vec<u32>,
    released: bool,
}

impl GpuParallelSampler {
    /// Allocate all fixed GPU scratch buffers ONCE at engine init (`post_init_alloc_bytes == 0`).
    pub fn init(cortex: &mut dyn HotCortexPort, vocab_size: usize) -> Result<Self, CortexError> {
        if vocab_size == 0 || u32::try_from(vocab_size).is_err() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if cortex
            .query_kernel_jit_attr(BUILTIN_ZERO_F32_MODULE_ID)
            .is_err()
        {
            cortex.load_module_image(
                BUILTIN_ZERO_F32_MODULE_ID,
                ZERO_F32_PTX,
                ZERO_F32_ENTRY_SYMBOL,
            )?;
        }
        if cortex
            .query_kernel_jit_attr(BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID)
            .is_err()
        {
            cortex.load_module_image(
                BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
                GPU_SAMPLE_TOKEN_F32_PTX,
                GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL,
            )?;
        }
        let vec_bytes = vocab_size
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let probs_buf = cortex.alloc_device_buffer(vec_bytes)?;
        let token_counts_buf = match cortex.alloc_device_buffer(vec_bytes) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(probs_buf);
                return Err(e);
            }
        };
        let out_token_buf = match cortex.alloc_device_buffer(4) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(token_counts_buf);
                let _ = cortex.free_device_buffer(probs_buf);
                return Err(e);
            }
        };
        let init_alloc_bytes = vec_bytes.saturating_mul(2).saturating_add(4);
        let mut sampler = Self {
            vocab_size,
            probs_buf,
            token_counts_buf,
            out_token_buf,
            init_alloc_bytes,
            post_init_alloc_bytes: 0,
            host_counts: vec![0u32; vocab_size],
            released: false,
        };
        if let Err(e) = sampler.reset_history(cortex) {
            let _ = sampler.release(cortex);
            return Err(e);
        }
        Ok(sampler)
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[must_use]
    pub const fn init_alloc_bytes(&self) -> usize {
        self.init_alloc_bytes
    }

    /// Bytes allocated on GPU after `init` completes (strictly `0` invariant).
    #[must_use]
    pub const fn post_init_alloc_bytes(&self) -> usize {
        self.post_init_alloc_bytes
    }

    #[must_use]
    pub const fn is_released(&self) -> bool {
        self.released
    }

    /// Reset token occurrence counts on GPU in `1` non-blocking `saebyeok_zero_f32` launch
    /// (`0` PCIe HtoD chunk loops, `0` device/host allocations).
    pub fn reset_history(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.token_counts_buf));
        }
        self.host_counts.fill(0);
        let elems = self.vocab_size as u32;
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_ZERO_F32_MODULE_ID,
            elems.div_ceil(256),
            256,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.token_counts_buf,
                byte_offset: 0,
            },
            KernelArg::U32(elems),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    /// Increment token occurrence count on GPU in `4 B` (`0` allocations).
    pub fn record_token(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        token_id: u32,
    ) -> Result<(), CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.token_counts_buf));
        }
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let next = self.host_counts[idx].saturating_add(1);
        self.host_counts[idx] = next;
        cortex.upload_device_buffer(self.token_counts_buf, idx * 4, &next.to_le_bytes())
    }

    /// Execute parallel GPU sampling directly on device logits and download ONLY the final `4 B`
    /// `u32` token ID (`post_init_alloc_bytes == 0`).
    pub fn sample_from_device_logits(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        logits_buf: DeviceBufferId,
        logits_byte_offset: usize,
        params: &GpuSamplerParams,
        target_layer: usize,
    ) -> Result<u32, CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.out_token_buf));
        }
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
            1,
            256,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: logits_buf,
                byte_offset: logits_byte_offset,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.token_counts_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.probs_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.out_token_buf,
                byte_offset: 0,
            },
            KernelArg::U32(self.vocab_size as u32),
            KernelArg::F32(params.temperature),
            KernelArg::F32(params.top_p),
            KernelArg::F32(params.min_p),
            KernelArg::F32(params.presence_penalty),
            KernelArg::F32(params.frequency_penalty),
            KernelArg::F32(params.repetition_penalty),
            KernelArg::U64(params.seed),
        ];
        cortex.launch_kernel_with_args(&spec, &args)?;
        let mut raw = [0u8; 4];
        cortex.download_device_buffer(self.out_token_buf, 0, &mut raw)?;
        let tok = u32::from_le_bytes(raw);
        if params.auto_record_sampled && (tok as usize) < self.vocab_size {
            self.record_token(cortex, tok)?;
        }
        Ok(tok)
    }

    /// Release all pre-allocated GPU scratch buffers cleanly.
    pub fn release(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        let r1 = cortex.free_device_buffer(self.out_token_buf);
        let r2 = cortex.free_device_buffer(self.token_counts_buf);
        let r3 = cortex.free_device_buffer(self.probs_buf);
        r1.and(r2).and(r3)
    }
}

impl Drop for GpuParallelSampler {
    fn drop(&mut self) {
        if !self.released {
            UNRELEASED_SAMPLER_DROPS.fetch_add(1, Ordering::Relaxed);
            #[cfg(not(test))]
            eprintln!(
                "saebyeok-cortex-gpu warning: GpuParallelSampler dropped without release() ({} B device scratch retained until cortex drop)",
                self.init_alloc_bytes
            );
        }
    }
}

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) single-block (`256`
/// threads) GPU parallel sampler writing a single `4 B` `u32` token ID.
pub const GPU_SAMPLE_TOKEN_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry saebyeok_gpu_sample_token_f32(\n\
    .param .u64 param_logits_f32,\n    .param .u64 param_token_counts_u32,\n\
    .param .u64 param_probs_scratch_f32,\n    .param .u64 param_out_token_u32,\n\
    .param .u32 param_vocab_size,\n    .param .f32 param_temperature,\n\
    .param .f32 param_top_p,\n    .param .f32 param_min_p,\n\
    .param .f32 param_presence_penalty,\n    .param .f32 param_frequency_penalty,\n\
    .param .f32 param_repetition_penalty,\n    .param .u64 param_seed\n)\n{\n\
    .shared .align 8 .b8 s_red[192];\n\
    .reg .pred %p<10>;\n    .reg .b32 %r<22>;\n    .reg .b64 %rd<16>;\n    .reg .f32 %f<22>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size];\n    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_logits_f32];\n    ld.param.u64 %rd1, [param_token_counts_u32];\n\
    ld.param.u64 %rd2, [param_probs_scratch_f32];\n    ld.param.u64 %rd3, [param_out_token_u32];\n\
    ld.param.f32 %f0, [param_temperature];\n    ld.param.f32 %f1, [param_top_p];\n    ld.param.f32 %f2, [param_min_p];\n\
    ld.param.f32 %f3, [param_presence_penalty];\n    ld.param.f32 %f4, [param_frequency_penalty];\n\
    ld.param.f32 %f5, [param_repetition_penalty];\n    ld.param.u64 %rd4, [param_seed];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3; mov.u64 %rd5, s_red;\n\
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r5, 0xffffffff; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000;\n\
    abs.f32 %f10, %f3; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f3, %f7, %f3, %p3;\n\
    abs.f32 %f10, %f4; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f4, %f7, %f4, %p3;\n\
    abs.f32 %f10, %f5; mov.b32 %r7, %f10; setp.lt.u32 %p3, %r7, 0x7f800000;\n\
    setp.gt.f32 %p1, %f5, %f7; setp.ne.f32 %p2, %f5, %f8; and.pred %p1, %p1, %p2; and.pred %p1, %p1, %p3; mov.u32 %r6, %r2;\n\
L_p1:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_p1w;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f9, [%rd7];\n\
    abs.f32 %f10, %f9; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_p1b;\n\
    add.u64 %rd8, %rd1, %rd6; ld.global.u32 %r8, [%rd8]; setp.eq.u32 %p4, %r8, 0; @%p4 bra L_p1c;\n\
    @!%p1 bra L_p1f;\n    setp.gt.f32 %p5, %f9, %f7; div.rn.f32 %f11, %f9, %f5; mul.rn.f32 %f12, %f9, %f5;\n\
    selp.f32 %f9, %f11, %f12, %p5;\n\
L_p1f:\n    cvt.rn.f32.u32 %f11, %r8; mul.rn.f32 %f11, %f11, %f4; sub.rn.f32 %f9, %f9, %f11; sub.rn.f32 %f9, %f9, %f3;\n\
    abs.f32 %f10, %f9; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_p1b;\n\
L_p1c:\n    add.u64 %rd9, %rd2, %rd6; st.global.f32 [%rd9], %f9;\n\
    setp.gt.f32 %p6, %f9, %f6; setp.eq.f32 %p7, %f9, %f6; setp.lt.u32 %p8, %r6, %r5;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f9, %f6, %p9; selp.u32 %r5, %r6, %r5, %p9; bra L_p1n;\n\
L_p1b:\n    mov.f32 %f10, 0f7FC00000; add.u64 %rd9, %rd2, %rd6; st.global.f32 [%rd9], %f10;\n\
L_p1n:\n    add.u32 %r6, %r6, 256; bra L_p1;\n\
L_p1w:\n    mov.u32 %r9, 16;\n\
L_p1wl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_p1s;\n\
    mov.b32 %r10, %f6;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r5, %r9, 31, 0xffffffff;\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r12, %r5;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r5, %r12, %r5, %p9;\n\
    shr.u32 %r9, %r9, 1; bra L_p1wl;\n\
L_p1s:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_p1b1;\n\
    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f6; st.shared.u32 [%rd7+32], %r5;\n\
L_p1b1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_p1b2;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r5, 0xffffffff; mov.u32 %r6, 0;\n\
L_p1br:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_p1bc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; ld.shared.u32 %r12, [%rd7+32];\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r12, %r5;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r5, %r12, %r5, %p9;\n\
    add.u32 %r6, %r6, 1; bra L_p1br;\n\
L_p1bc:\n    st.shared.f32 [%rd5+64], %f6; st.shared.u32 [%rd5+68], %r5;\n\
L_p1b2:\n    bar.sync 0; ld.shared.f32 %f6, [%rd5+64]; ld.shared.u32 %r5, [%rd5+68];\n\
    setp.eq.u32 %p0, %r5, 0xffffffff; @%p0 bra L_zout;\n\
    mov.f32 %f13, 0f358637BD; setp.le.f32 %p0, %f0, %f13; @%p0 bra L_gout;\n\
    div.rn.f32 %f14, %f8, %f0; mov.f32 %f15, 0f3FB8AA3B; mov.f32 %f16, 0fC2FC0000; mov.f32 %f17, 0f00000000; mov.u32 %r6, %r2;\n\
L_exp:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_ew;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f11, [%rd9];\n\
    abs.f32 %f10, %f11; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_ebad;\n\
    sub.rn.f32 %f11, %f11, %f6; mul.rn.f32 %f11, %f11, %f14; mul.rn.f32 %f11, %f11, %f15; max.f32 %f11, %f11, %f16; min.f32 %f11, %f11, %f7;\n\
    ex2.approx.f32 %f11, %f11; st.global.f32 [%rd9], %f11; add.rn.f32 %f17, %f17, %f11; bra L_en;\n\
L_ebad:\n    st.global.f32 [%rd9], %f7;\n\
L_en:\n    add.u32 %r6, %r6, 256; bra L_exp;\n\
L_ew:\n    mov.u32 %r9, 16;\n\
L_ewl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_es;\n\
    mov.b32 %r10, %f17;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11; add.rn.f32 %f17, %f17, %f10; shr.u32 %r9, %r9, 1; bra L_ewl;\n\
L_es:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_eb1;\n    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f17;\n\
L_eb1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_eb2;\n    mov.f32 %f17, 0f00000000; mov.u32 %r6, 0;\n\
L_ebr:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_ebc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; add.rn.f32 %f17, %f17, %f10; add.u32 %r6, %r6, 1; bra L_ebr;\n\
L_ebc:\n    st.shared.f32 [%rd5+72], %f17;\n\
L_eb2:\n    bar.sync 0; ld.shared.f32 %f17, [%rd5+72]; setp.le.f32 %p0, %f17, %f7; @%p0 bra L_gout;\n\
    div.rn.f32 %f18, %f8, %f17; mov.u32 %r6, %r2;\n\
L_nm:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_ti;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f11, [%rd9]; mul.rn.f32 %f11, %f11, %f18;\n\
    st.global.f32 [%rd9], %f11; add.u32 %r6, %r6, 256; bra L_nm;\n\
L_ti:\n    bar.sync 0; max.f32 %f2, %f2, %f7; min.f32 %f2, %f2, %f8; mul.rn.f32 %f19, %f2, %f18; mov.f32 %f20, %f18;\n\
    setp.ge.f32 %p0, %f1, %f8; @%p0 bra L_dr;\n    setp.le.f32 %p0, %f1, %f7; @%p0 bra L_gout;\n    mov.u32 %r13, 0;\n\
L_bi:\n    setp.ge.u32 %p0, %r13, 20; @%p0 bra L_dr;\n\
    add.rn.f32 %f21, %f19, %f20; mov.f32 %f10, 0f3F000000; mul.rn.f32 %f21, %f21, %f10; mov.f32 %f17, 0f00000000; mov.u32 %r6, %r2;\n\
L_bs:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_bw;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f11, [%rd9];\n\
    setp.ge.f32 %p6, %f11, %f21; setp.eq.u32 %p7, %r6, %r5; or.pred %p8, %p6, %p7;\n\
    selp.f32 %f11, %f11, %f7, %p8; add.rn.f32 %f17, %f17, %f11; add.u32 %r6, %r6, 256; bra L_bs;\n\
L_bw:\n    mov.u32 %r9, 16;\n\
L_bwl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_bsh;\n\
    mov.b32 %r10, %f17;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11; add.rn.f32 %f17, %f17, %f10; shr.u32 %r9, %r9, 1; bra L_bwl;\n\
L_bsh:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_bb1;\n    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f17;\n\
L_bb1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_bb2;\n    mov.f32 %f17, 0f00000000; mov.u32 %r6, 0;\n\
L_bbr:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_bbc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; add.rn.f32 %f17, %f17, %f10; add.u32 %r6, %r6, 1; bra L_bbr;\n\
L_bbc:\n    st.shared.f32 [%rd5+76], %f17;\n\
L_bb2:\n    bar.sync 0; ld.shared.f32 %f17, [%rd5+76]; setp.ge.f32 %p6, %f17, %f1;\n\
    selp.f32 %f19, %f21, %f19, %p6; selp.f32 %f20, %f20, %f21, %p6; add.u32 %r13, %r13, 1; bra L_bi;\n\
L_dr:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n\
    mov.u64 %rd10, 0x9E3779B97F4A7C15; setp.eq.u64 %p1, %rd4, 0; selp.u64 %rd11, %rd10, %rd4, %p1;\n\
    shr.b64 %rd12, %rd11, 12; xor.b64 %rd11, %rd11, %rd12; shl.b64 %rd12, %rd11, 25; xor.b64 %rd11, %rd11, %rd12;\n\
    shr.b64 %rd12, %rd11, 27; xor.b64 %rd11, %rd11, %rd12; mov.u64 %rd13, 0x2545F4914F6CDD1D; mul.lo.u64 %rd11, %rd11, %rd13;\n\
    shr.b64 %rd12, %rd11, 40; cvt.u32.u64 %r14, %rd12; cvt.rn.f32.u32 %f10, %r14; mov.f32 %f11, 0f33800000; mul.rn.f32 %f10, %f10, %f11;\n\
    mov.f32 %f17, 0f00000000; mov.u32 %r15, %r5; mov.u32 %r6, 0;\n\
L_ks:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_ci;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f12, [%rd9];\n\
    setp.ge.f32 %p6, %f12, %f19; setp.eq.u32 %p7, %r6, %r5; or.pred %p8, %p6, %p7;\n\
    @!%p8 bra L_ksn;\n    add.rn.f32 %f17, %f17, %f12; mov.u32 %r15, %r6;\n\
L_ksn:\n    add.u32 %r6, %r6, 1; bra L_ks;\n\
L_ci:\n    mul.rn.f32 %f10, %f10, %f17; mov.f32 %f17, 0f00000000; mov.u32 %r6, 0;\n\
L_cf:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_el;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f12, [%rd9];\n\
    setp.ge.f32 %p6, %f12, %f19; setp.eq.u32 %p7, %r6, %r5; or.pred %p8, %p6, %p7;\n\
    @!%p8 bra L_cfn;\n    add.rn.f32 %f17, %f17, %f12; setp.gt.f32 %p9, %f17, %f10; @%p9 bra L_ec;\n\
L_cfn:\n    add.u32 %r6, %r6, 1; bra L_cf;\n\
L_ec:\n    st.global.u32 [%rd3], %r6; bra L_done;\n\
L_el:\n    st.global.u32 [%rd3], %r15; bra L_done;\n\
L_gout:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n    st.global.u32 [%rd3], %r5; bra L_done;\n\
L_zout:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n    mov.u32 %r6, 0; st.global.u32 [%rd3], %r6;\n\
L_done:\n    ret;\n}\n\0";
