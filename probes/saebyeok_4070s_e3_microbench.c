// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
/*
 * Calibrated Non-Destructive E3 Hardware Microbenchmark for daehan-4070s (v2 — zero IPA hoisting):
 *   1. CPU All-Core Compute Roofline (8 physical cores, active-core MHz sampling, asm barriers):
 *      - Q4_0 nibble-unpack + FP32 scale + AVX2 FMA GEMV (L2-resident compute ceiling)
 *      - AVX2 256-bit 64-entry 1.65-bit VQ-LUT GEMV
 *      - AVX-512 VBMI+VNNI 512-bit vpermb + vpdpbusd 64-entry 1.65-bit VQ-LUT GEMV
 *   2. DDR4-3200 Memory Hierarchy & DHSLAB02 Cohesion (2.0 GiB Arena >> 16 MiB L3, dynamic routing):
 *      - Peak multi-core sequential DDR4-3200 read bandwidth (GB/s, anti-hoist barrier)
 *      - DHSLAB02 2 MiB MADV_HUGEPAGE SuperSlab dynamic 40L x 4 cold-expert sweep (200 KiB/expert)
 *      - 4 KB MADV_NOHUGEPAGE non-SuperSlab scattered 4KB page sweep across 2.0 GiB (STLB miss cost)
 *   3. RTX 4070 SUPER Pinned-DMA & Warm P8->P0 Wake via libcuda.so.1 + libnvidia-ml.so.1:
 *      - Resting P-state & power, cold context init vs warm P8 -> P0 wake latency (ms)
 *      - Sustained PCIe Pinned-DMA HtoD / DtoH bandwidth (GB/s) & 10.8 GiB DeepSleep restore time
 *      - 40-layer x 8 KB Pinned-DMA per-token round-trip (CU_CTX_SCHED_AUTO vs SPIN vs pipelined)
 *   4. Samsung 970 EVO Plus Gen3 Strictly Read-Only O_DIRECT Hippocampus I/O (0 bytes written).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Sample cpu MHz strictly across the first n_phys active cores (0..n_phys-1) */
static double sample_active_cores_mhz(int n_phys) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0.0;
    char line[256];
    int cur_proc = -1;
    double sum = 0.0;
    int cnt = 0;
    while (fgets(line, sizeof(line), f)) {
        int p = -1;
        double mhz = 0.0;
        if (sscanf(line, "processor : %d", &p) == 1 ||
            sscanf(line, "processor\t: %d", &p) == 1) {
            cur_proc = p;
        } else if (cur_proc >= 0 && cur_proc < n_phys &&
                   (sscanf(line, "cpu MHz : %lf", &mhz) == 1 ||
                    sscanf(line, "cpu MHz\t: %lf", &mhz) == 1)) {
            sum += mhz;
            cnt++;
        }
    }
    fclose(f);
    return cnt > 0 ? (sum / (double)cnt) : 0.0;
}

static long read_self_anon_huge_kb(void) {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "AnonHugePages: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
}

/* =========================================================================
 * 1. CPU All-Core Compute Kernels (Anti-Hoist Compiler Barriers Verified)
 * ========================================================================= */

typedef struct {
    int tid;
    int mode;
    uint64_t iters;
    const uint8_t *weights;
    const float *act_f32;
    const int8_t *act_i8;
    volatile float sink;
    pthread_barrier_t *barrier;
} cpu_worker_t;

__attribute__((noinline, target("avx2,fma")))
static float kernel_q4_fma_avx2(const uint8_t *restrict w_q4, const float *restrict x_f32, uint64_t iters) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256 zp = _mm256_set1_ps(8.0f);
    const __m256 scale = _mm256_set1_ps(0.0625f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (uint64_t it = 0; it < iters; it++) {
        const uint8_t *wp = w_q4;
        __asm__ volatile("" : "+r"(wp) : : "memory");
        for (size_t off = 0; off < 32768; off += 16) {
            __m128i raw = _mm_loadu_si128((const __m128i *)(wp + off));
            __m128i lo = _mm_and_si128(raw, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

            const float *xp = x_f32 + ((off * 2) & 4095);
            __m256 w0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), zp), scale);
            __m256 w1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), zp), scale);
            __m256 w2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), zp), scale);
            __m256 w3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), zp), scale);

            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1);
            acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc2);
            acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc3);
        }
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float tmp[8];
    _mm256_storeu_ps(tmp, sum);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

__attribute__((noinline, target("avx2")))
static float kernel_lut165_avx2(const uint8_t *restrict w_vq, const int8_t *restrict lut_init, uint64_t iters) {
    __m256i tbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut_init + 0)));
    __m256i tbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut_init + 16)));
    __m256i tbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut_init + 32)));
    __m256i tbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut_init + 48)));
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m256i bit4 = _mm256_set1_epi8(0x10);
    const __m256i bit5 = _mm256_set1_epi8(0x20);
    const __m256i mask6 = _mm256_set1_epi8(0x3F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();

    for (uint64_t it = 0; it < iters; it++) {
        const uint8_t *wp = w_vq;
        __asm__ volatile("" : "+r"(wp) : : "memory");
        for (size_t off = 0; off < 12288; off += 96) {
            __m256i b0 = _mm256_loadu_si256((const __m256i *)(wp + off));
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(wp + off + 32));
            __m256i b2 = _mm256_loadu_si256((const __m256i *)(wp + off + 64));

            __m256i idx0 = _mm256_and_si256(b0, mask6);
            __m256i idx1 = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi16(b0, 6), _mm256_slli_epi16(b1, 2)), mask6);
            __m256i idx2 = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi16(b1, 4), _mm256_slli_epi16(b2, 4)), mask6);
            __m256i idx3 = _mm256_and_si256(_mm256_srli_epi16(b2, 2), mask6);

            __m256i idxs[4] = {idx0, idx1, idx2, idx3};
            for (int k = 0; k < 4; k++) {
                __m256i ix = idxs[k];
                __m256i lo = _mm256_and_si256(ix, low4);
                __m256i r0 = _mm256_shuffle_epi8(tbl0, lo);
                __m256i r1 = _mm256_shuffle_epi8(tbl1, lo);
                __m256i r2 = _mm256_shuffle_epi8(tbl2, lo);
                __m256i r3 = _mm256_shuffle_epi8(tbl3, lo);
                __m256i m4 = _mm256_cmpeq_epi8(_mm256_and_si256(ix, bit4), bit4);
                __m256i m5 = _mm256_cmpeq_epi8(_mm256_and_si256(ix, bit5), bit5);
                __m256i r01 = _mm256_blendv_epi8(r0, r1, m4);
                __m256i r23 = _mm256_blendv_epi8(r2, r3, m4);
                __m256i val = _mm256_blendv_epi8(r01, r23, m5);
                __m256i p16 = _mm256_maddubs_epi16(ones_u8, val);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones_i16));
            }
        }
    }
    int32_t out[8];
    _mm256_storeu_si256((__m256i *)out, acc);
    return (float)(out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6] + out[7]) * 0.015625f;
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")))
static float kernel_lut165_avx512_vbmi_vnni(const uint8_t *restrict w_vq, const int8_t *restrict lut_init, uint64_t iters) {
    __m512i lut64 = _mm512_loadu_si512((const void *)lut_init);
    const __m512i mask6 = _mm512_set1_epi8(0x3F);
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();

    for (uint64_t it = 0; it < iters; it++) {
        const uint8_t *wp = w_vq;
        __asm__ volatile("" : "+r"(wp) : : "memory");
        for (size_t off = 0; off < 12288; off += 192) {
            __m512i b0 = _mm512_loadu_si512((const void *)(wp + off));
            __m512i b1 = _mm512_loadu_si512((const void *)(wp + off + 64));
            __m512i b2 = _mm512_loadu_si512((const void *)(wp + off + 128));

            __m512i idx0 = _mm512_and_si512(b0, mask6);
            __m512i idx1 = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi16(b0, 6), _mm512_slli_epi16(b1, 2)), mask6);
            __m512i idx2 = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi16(b1, 4), _mm512_slli_epi16(b2, 4)), mask6);
            __m512i idx3 = _mm512_and_si512(_mm512_srli_epi16(b2, 2), mask6);

            __m512i v0 = _mm512_permutexvar_epi8(idx0, lut64);
            __m512i v1 = _mm512_permutexvar_epi8(idx1, lut64);
            __m512i v2 = _mm512_permutexvar_epi8(idx2, lut64);
            __m512i v3 = _mm512_permutexvar_epi8(idx3, lut64);

            acc0 = _mm512_dpbusd_epi32(acc0, ones_u8, v0);
            acc1 = _mm512_dpbusd_epi32(acc1, ones_u8, v1);
            acc0 = _mm512_dpbusd_epi32(acc0, ones_u8, v2);
            acc1 = _mm512_dpbusd_epi32(acc1, ones_u8, v3);
        }
    }
    __m512i tot = _mm512_add_epi32(acc0, acc1);
    return (float)_mm512_reduce_add_epi32(tot) * 0.015625f;
}

static void *cpu_compute_thread(void *arg) {
    cpu_worker_t *w = (cpu_worker_t *)arg;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(w->tid, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    if (w->mode == 0) w->sink = kernel_q4_fma_avx2(w->weights, w->act_f32, 64);
    else if (w->mode == 1) w->sink = kernel_lut165_avx2(w->weights, w->act_i8, 64);
    else w->sink = kernel_lut165_avx512_vbmi_vnni(w->weights, w->act_i8, 64);

    pthread_barrier_wait(w->barrier);
    float res = 0.0f;
    if (w->mode == 0) res = kernel_q4_fma_avx2(w->weights, w->act_f32, w->iters);
    else if (w->mode == 1) res = kernel_lut165_avx2(w->weights, w->act_i8, w->iters);
    else res = kernel_lut165_avx512_vbmi_vnni(w->weights, w->act_i8, w->iters);
    pthread_barrier_wait(w->barrier);

    w->sink = res;
    return NULL;
}

/* =========================================================================
 * 2. DDR4-3200 Memory Hierarchy (2.0 GiB Arena, Dynamic Token Routing)
 * ========================================================================= */

typedef struct {
    int tid;
    int num_threads;
    const uint8_t *arena;
    size_t arena_bytes;
    int mode; /* 0 = seq peak, 1 = DHSLAB02 2MB HugePage dynamic 160 experts/tok, 2 = 4KB scattered pages */
    int n_tokens;
    size_t slice_bytes;
    volatile uint64_t sink;
    pthread_barrier_t *barrier;
} mem_worker_t;

__attribute__((noinline, target("avx512f")))
static uint64_t stream_range_avx512(const uint8_t *ptr, size_t len) {
    __asm__ volatile("" : "+r"(ptr) : : "memory");
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    for (size_t i = 0; i + 256 <= len; i += 256) {
        __m512i v0 = _mm512_load_si512((const void *)(ptr + i));
        __m512i v1 = _mm512_load_si512((const void *)(ptr + i + 64));
        __m512i v2 = _mm512_load_si512((const void *)(ptr + i + 128));
        __m512i v3 = _mm512_load_si512((const void *)(ptr + i + 192));
        acc0 = _mm512_add_epi64(acc0, _mm512_add_epi64(v0, v1));
        acc1 = _mm512_add_epi64(acc1, _mm512_add_epi64(v2, v3));
    }
    uint64_t out[8];
    _mm512_storeu_si512((void *)out, _mm512_add_epi64(acc0, acc1));
    return out[0] + out[3] + out[7];
}

static void *mem_bench_thread(void *arg) {
    mem_worker_t *w = (mem_worker_t *)arg;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(w->tid, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    /* Warmup pass */
    size_t chunk = (w->arena_bytes / (size_t)w->num_threads) & ~(size_t)255;
    w->sink = stream_range_avx512(w->arena + (size_t)w->tid * chunk, 4 * 1024 * 1024);

    pthread_barrier_wait(w->barrier);
    uint64_t sum = 0;
    if (w->mode == 0) {
        const uint8_t *base = w->arena + (size_t)w->tid * chunk;
        for (int r = 0; r < w->n_tokens; r++) {
            sum += stream_range_avx512(base, chunk);
        }
    } else if (w->mode == 1) {
        /* Dynamic token routing across full 2.0 GiB DHSLAB02 SuperSlab arena:
         * 40 layers x ~3 cold experts/tok = 120 active cold experts/tok (256 KiB each = 30.72 MB/tok).
         * Each core handles 15 cold experts/tok at fresh token-dependent SuperSlab offsets (no L3 cheat).
         */
        uint64_t rng = 0xD1B54A32D192ED03ULL ^ ((uint64_t)(w->tid + 1) * 0x9E3779B97F4A7C15ULL);
        size_t total_slots = w->arena_bytes / w->slice_bytes; /* 8,192 distinct 256 KiB expert slots */
        for (int tok = 0; tok < w->n_tokens; tok++) {
            for (int e = 0; e < 15; e++) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                size_t slot = (size_t)((rng * 0x2545F4914F6CDD1DULL) % total_slots);
                sum += stream_range_avx512(w->arena + slot * w->slice_bytes, w->slice_bytes);
            }
        }
    } else {
        /* 4KB Non-SuperSlab scattered pages across full 2.0 GiB (524,288 4KB PTEs >> 1,536 STLB entries):
         * Exact same useful bytes per token (15 experts/core x 64 x 4KB = 30.72 MB/tok),
         * but each 4KB row-block jumps across distinct 4KB pages -> real L2 STLB + 4-level page-walk cost.
         */
        uint64_t rng = 0xD1B54A32D192ED03ULL ^ ((uint64_t)(w->tid + 1) * 0x9E3779B97F4A7C15ULL);
        size_t total_4k_pages = w->arena_bytes / 4096ULL;
        size_t pages_per_exp = w->slice_bytes / 4096ULL; /* 64 x 4KB = 256 KiB */
        for (int tok = 0; tok < w->n_tokens; tok++) {
            for (int e = 0; e < 15; e++) {
                for (size_t p = 0; p < pages_per_exp; p++) {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    size_t pg = (size_t)((rng * 0x2545F4914F6CDD1DULL) % total_4k_pages);
                    sum += stream_range_avx512(w->arena + pg * 4096ULL, 4096ULL);
                }
            }
        }
    }
    pthread_barrier_wait(w->barrier);
    w->sink = sum;
    return NULL;
}

/* =========================================================================
 * 3. CUDA Driver API + NVML Dynamic Loader (Warm P8->P0 + Link Telemetry)
 * ========================================================================= */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy)(CUcontext);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemHostAlloc)(void **, size_t, unsigned int);
typedef CUresult (*fn_cuMemFreeHost)(void *);
typedef CUresult (*fn_cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamDestroy)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;
typedef nvmlReturn_t (*fn_nvmlInit)(void);
typedef nvmlReturn_t (*fn_nvmlShutdown)(void);
typedef nvmlReturn_t (*fn_nvmlDeviceGetHandleByIndex)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetPowerUsage)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetPerformanceState)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*fn_nvmlDeviceGetPcieInfo)(nvmlDevice_t, unsigned int *);

static void *dlsym_2(void *h, const char *n1, const char *n2) {
    void *p = dlsym(h, n1);
    return p ? p : dlsym(h, n2);
}

typedef struct {
    int available;
    int resting_pstate;
    double resting_watts;
    int resident_idle_pstate;
    double resident_idle_watts;
    int active_pcie_gen;
    int active_pcie_width;
    int max_pcie_gen;
    int max_pcie_width;
    double cold_ctx_init_ms;
    double warm_p8_to_p0_wake_ms;
    double pcie_pinned_htod_gbs;
    double pcie_pinned_dtoh_gbs;
    double reload_10_8gib_est_ms;
    double sync_40x8kb_auto_ms;
    double sync_40x8kb_spin_ms;
    double async_pipelined_40x8kb_ms;
} cuda_bench_result_t;

static void run_cuda_microbench(cuda_bench_result_t *out) {
    memset(out, 0, sizeof(*out));
    out->resting_pstate = -1;
    out->resident_idle_pstate = -1;

    void *hnvml = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    fn_nvmlShutdown p_nvmlShutdown = NULL;
    nvmlDevice_t nvdev = NULL;
    fn_nvmlDeviceGetPowerUsage p_getPower = NULL;
    fn_nvmlDeviceGetPerformanceState p_getPstate = NULL;
    fn_nvmlDeviceGetPcieInfo p_curGen = NULL, p_curWidth = NULL, p_maxGen = NULL, p_maxWidth = NULL;

    if (hnvml) {
        fn_nvmlInit p_init = (fn_nvmlInit)dlsym_2(hnvml, "nvmlInit_v2", "nvmlInit");
        p_nvmlShutdown = (fn_nvmlShutdown)dlsym(hnvml, "nvmlShutdown");
        fn_nvmlDeviceGetHandleByIndex p_getDev =
            (fn_nvmlDeviceGetHandleByIndex)dlsym_2(hnvml, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
        p_getPower = (fn_nvmlDeviceGetPowerUsage)dlsym(hnvml, "nvmlDeviceGetPowerUsage");
        p_getPstate = (fn_nvmlDeviceGetPerformanceState)dlsym(hnvml, "nvmlDeviceGetPerformanceState");
        p_curGen = (fn_nvmlDeviceGetPcieInfo)dlsym(hnvml, "nvmlDeviceGetCurrPcieLinkGeneration");
        p_curWidth = (fn_nvmlDeviceGetPcieInfo)dlsym(hnvml, "nvmlDeviceGetCurrPcieLinkWidth");
        p_maxGen = (fn_nvmlDeviceGetPcieInfo)dlsym(hnvml, "nvmlDeviceGetMaxPcieLinkGeneration");
        p_maxWidth = (fn_nvmlDeviceGetPcieInfo)dlsym(hnvml, "nvmlDeviceGetMaxPcieLinkWidth");
        if (p_init && p_getDev && p_init() == 0 && p_getDev(0, &nvdev) == 0) {
            unsigned int mw = 0, pst = 99, v = 0;
            if (p_getPstate && p_getPstate(nvdev, &pst) == 0) out->resting_pstate = (int)pst;
            if (p_getPower && p_getPower(nvdev, &mw) == 0) out->resting_watts = (double)mw / 1000.0;
            if (p_maxGen && p_maxGen(nvdev, &v) == 0) out->max_pcie_gen = (int)v;
            if (p_maxWidth && p_maxWidth(nvdev, &v) == 0) out->max_pcie_width = (int)v;
        }
    }

    void *hcu = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!hcu) {
        if (p_nvmlShutdown) p_nvmlShutdown();
        if (hnvml) dlclose(hnvml);
        return;
    }

    fn_cuInit p_cuInit = (fn_cuInit)dlsym(hcu, "cuInit");
    fn_cuDeviceGet p_cuDeviceGet = (fn_cuDeviceGet)dlsym(hcu, "cuDeviceGet");
    fn_cuCtxCreate p_cuCtxCreate = (fn_cuCtxCreate)dlsym_2(hcu, "cuCtxCreate_v2", "cuCtxCreate");
    fn_cuCtxDestroy p_cuCtxDestroy = (fn_cuCtxDestroy)dlsym_2(hcu, "cuCtxDestroy_v2", "cuCtxDestroy");
    fn_cuMemAlloc p_cuMemAlloc = (fn_cuMemAlloc)dlsym_2(hcu, "cuMemAlloc_v2", "cuMemAlloc");
    fn_cuMemFree p_cuMemFree = (fn_cuMemFree)dlsym_2(hcu, "cuMemFree_v2", "cuMemFree");
    fn_cuMemHostAlloc p_cuMemHostAlloc = (fn_cuMemHostAlloc)dlsym(hcu, "cuMemHostAlloc");
    fn_cuMemFreeHost p_cuMemFreeHost = (fn_cuMemFreeHost)dlsym(hcu, "cuMemFreeHost");
    fn_cuMemcpyHtoDAsync p_htod = (fn_cuMemcpyHtoDAsync)dlsym_2(hcu, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
    fn_cuMemcpyDtoHAsync p_dtoh = (fn_cuMemcpyDtoHAsync)dlsym_2(hcu, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
    fn_cuStreamCreate p_stCreate = (fn_cuStreamCreate)dlsym(hcu, "cuStreamCreate");
    fn_cuStreamDestroy p_stDestroy = (fn_cuStreamDestroy)dlsym_2(hcu, "cuStreamDestroy_v2", "cuStreamDestroy");
    fn_cuStreamSynchronize p_stSync = (fn_cuStreamSynchronize)dlsym(hcu, "cuStreamSynchronize");

    double tc0 = now_sec();
    if (p_cuInit(0) != 0) return;
    CUdevice dev = 0;
    p_cuDeviceGet(&dev, 0);

    for (int sched_mode = 0; sched_mode < 2; sched_mode++) {
        CUcontext ctx = NULL;
        unsigned int ctx_flags = (sched_mode == 0) ? 0x00U : 0x01U;
        if (p_cuCtxCreate(&ctx, ctx_flags, dev) != 0) continue;

        CUstream st = NULL;
        p_stCreate(&st, 0x01U);

        size_t small_sz = 8192;
        void *h_small_in = NULL, *h_small_out = NULL;
        CUdeviceptr d_small_in = 0, d_small_out = 0;
        p_cuMemHostAlloc(&h_small_in, small_sz * 40, 0x00U);
        p_cuMemHostAlloc(&h_small_out, small_sz * 40, 0x00U);
        p_cuMemAlloc(&d_small_in, small_sz * 40);
        p_cuMemAlloc(&d_small_out, small_sz * 40);
        memset(h_small_in, 0x3C, small_sz * 40);

        p_htod(d_small_in, h_small_in, small_sz, st);
        p_dtoh(h_small_out, d_small_in, small_sz, st);
        p_stSync(st);

        if (sched_mode == 0) {
            out->cold_ctx_init_ms = (now_sec() - tc0) * 1000.0;
            out->available = 1;

            /* Allocate 256 MiB resident VRAM weights and wait up to 12s for GPU to settle into P8
             * while CUDA context + VRAM allocation remain live, then measure TRUE warm P8 -> P0 wake!
             */
            CUdeviceptr d_resident = 0;
            p_cuMemAlloc(&d_resident, 256ULL * 1024ULL * 1024ULL);
            for (int sec = 0; sec < 12; sec++) {
                sleep(1);
                unsigned int pst = 0, mw = 0;
                if (nvdev && p_getPstate && p_getPstate(nvdev, &pst) == 0) {
                    out->resident_idle_pstate = (int)pst;
                    if (p_getPower && p_getPower(nvdev, &mw) == 0) out->resident_idle_watts = (double)mw / 1000.0;
                    if (pst >= 8) break;
                }
            }
            double tw0 = now_sec();
            p_htod(d_small_in, h_small_in, small_sz, st);
            p_dtoh(h_small_out, d_small_in, small_sz, st);
            p_stSync(st);
            out->warm_p8_to_p0_wake_ms = (now_sec() - tw0) * 1000.0;
            p_cuMemFree(d_resident);
        }

        for (int tok = 0; tok < 50; tok++) {
            for (int l = 0; l < 40; l++) {
                p_htod(d_small_in + (size_t)l * small_sz, (const char *)h_small_in + (size_t)l * small_sz, small_sz, st);
                p_dtoh((char *)h_small_out + (size_t)l * small_sz, d_small_out + (size_t)l * small_sz, small_sz, st);
                p_stSync(st);
            }
        }

        int n_toks = 400;
        double t0 = now_sec();
        for (int tok = 0; tok < n_toks; tok++) {
            for (int l = 0; l < 40; l++) {
                p_htod(d_small_in + (size_t)l * small_sz, (const char *)h_small_in + (size_t)l * small_sz, small_sz, st);
                p_dtoh((char *)h_small_out + (size_t)l * small_sz, d_small_out + (size_t)l * small_sz, small_sz, st);
                p_stSync(st);
            }
        }
        double sync_ms = ((now_sec() - t0) * 1000.0) / (double)n_toks;
        if (sched_mode == 0) out->sync_40x8kb_auto_ms = sync_ms;
        else out->sync_40x8kb_spin_ms = sync_ms;

        if (sched_mode == 1) {
            double tp0 = now_sec();
            for (int tok = 0; tok < n_toks; tok++) {
                for (int l = 0; l < 40; l++) {
                    p_htod(d_small_in + (size_t)l * small_sz, (const char *)h_small_in + (size_t)l * small_sz, small_sz, st);
                    p_dtoh((char *)h_small_out + (size_t)l * small_sz, d_small_out + (size_t)l * small_sz, small_sz, st);
                }
                p_stSync(st);
            }
            out->async_pipelined_40x8kb_ms = ((now_sec() - tp0) * 1000.0) / (double)n_toks;

            size_t bulk_sz = 256ULL * 1024ULL * 1024ULL;
            void *h_bulk = NULL;
            CUdeviceptr d_bulk = 0;
            if (p_cuMemHostAlloc(&h_bulk, bulk_sz, 0x00U) == 0 && p_cuMemAlloc(&d_bulk, bulk_sz) == 0) {
                memset(h_bulk, 0x5A, bulk_sz);
                p_htod(d_bulk, h_bulk, bulk_sz, st);
                p_stSync(st);

                /* Query active PCIe link gen & width under load! */
                unsigned int cg = 0, cw = 0;
                if (nvdev && p_curGen && p_curGen(nvdev, &cg) == 0) out->active_pcie_gen = (int)cg;
                if (nvdev && p_curWidth && p_curWidth(nvdev, &cw) == 0) out->active_pcie_width = (int)cw;

                double tb0 = now_sec();
                for (int r = 0; r < 8; r++) p_htod(d_bulk, h_bulk, bulk_sz, st);
                p_stSync(st);
                out->pcie_pinned_htod_gbs = ((double)bulk_sz * 8.0 / 1e9) / (now_sec() - tb0);
                out->reload_10_8gib_est_ms = ((10.8 * 1.073741824) / out->pcie_pinned_htod_gbs) * 1000.0;

                double tb1 = now_sec();
                for (int r = 0; r < 8; r++) p_dtoh(h_bulk, d_bulk, bulk_sz, st);
                p_stSync(st);
                out->pcie_pinned_dtoh_gbs = ((double)bulk_sz * 8.0 / 1e9) / (now_sec() - tb1);

                p_cuMemFree(d_bulk);
                p_cuMemFreeHost(h_bulk);
            }
        }

        p_cuMemFree(d_small_in);
        p_cuMemFree(d_small_out);
        p_cuMemFreeHost(h_small_in);
        p_cuMemFreeHost(h_small_out);
        p_stDestroy(st);
        p_cuCtxDestroy(ctx);
    }

    dlclose(hcu);
    if (p_nvmlShutdown) p_nvmlShutdown();
    if (hnvml) dlclose(hnvml);
}

/* =========================================================================
 * 4. Read-Only O_DIRECT NVMe Gen3 Benchmark (0 Bytes Written)
 * ========================================================================= */

typedef struct {
    int available;
    double seq_2mb_ms;
    double seq_2mb_gbs;
    double rand_4kb_us;
    double rand_4kb_gbs;
} nvme_bench_result_t;

static void run_nvme_odirect_readonly(const char *path, nvme_bench_result_t *out) {
    memset(out, 0, sizeof(*out));
    if (!path || !path[0]) return;
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (32LL * 1024LL * 1024LL)) {
        close(fd);
        return;
    }
    size_t file_aligned_2m = ((size_t)st.st_size / (2ULL * 1024ULL * 1024ULL)) * (2ULL * 1024ULL * 1024ULL);
    size_t file_aligned_4k = ((size_t)st.st_size / 4096ULL) * 4096ULL;

    void *buf = NULL;
    if (posix_memalign(&buf, 2ULL * 1024ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL) != 0) {
        close(fd);
        return;
    }
    if (pread(fd, buf, 2ULL * 1024ULL * 1024ULL, 0) != (ssize_t)(2ULL * 1024ULL * 1024ULL)) {
        free(buf);
        close(fd);
        return;
    }

    int n_2m = 64;
    double t0 = now_sec();
    size_t off = 0;
    for (int i = 0; i < n_2m; i++) {
        if (off + 2ULL * 1024ULL * 1024ULL > file_aligned_2m) off = 0;
        if (pread(fd, buf, 2ULL * 1024ULL * 1024ULL, (off_t)off) <= 0) break;
        off += 2ULL * 1024ULL * 1024ULL;
    }
    double dt_2m = now_sec() - t0;
    out->available = 1;
    out->seq_2mb_ms = (dt_2m * 1000.0) / (double)n_2m;
    out->seq_2mb_gbs = ((double)n_2m * (2.0 * 1.048576) / 1000.0) / dt_2m;

    int n_4k = 2000;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    size_t max_4k_blocks = file_aligned_4k / 4096ULL;
    double t1 = now_sec();
    for (int i = 0; i < n_4k; i++) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        size_t blk = (size_t)((rng * 0x2545F4914F6CDD1DULL) % max_4k_blocks);
        if (pread(fd, buf, 4096ULL, (off_t)(blk * 4096ULL)) <= 0) break;
    }
    double dt_4k = now_sec() - t1;
    out->rand_4kb_us = (dt_4k * 1e6) / (double)n_4k;
    out->rand_4kb_gbs = ((double)n_4k * 4096.0 / 1e9) / dt_4k;

    free(buf);
    close(fd);
}

int main(int argc, char **argv) {
    const char *nvme_file = (argc >= 2) ? argv[1] : "";
    const int n_cores = 8;

    cuda_bench_result_t cu_res;
    run_cuda_microbench(&cu_res);

    uint8_t *w_buf = NULL;
    float *x_f32 = NULL;
    int8_t *lut_i8 = NULL;
    if (posix_memalign((void **)&w_buf, 64, 65536) != 0 ||
        posix_memalign((void **)&x_f32, 64, 4096 * sizeof(float)) != 0 ||
        posix_memalign((void **)&lut_i8, 64, 64) != 0) {
        return 1;
    }
    for (int i = 0; i < 65536; i++) w_buf[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    for (int i = 0; i < 4096; i++) x_f32[i] = (float)((i % 17) - 8) * 0.125f;
    for (int i = 0; i < 64; i++) lut_i8[i] = (int8_t)((i % 25) - 12);

    double gops_q4_fma = 0.0, gops_lut_avx2 = 0.0, gops_lut_avx512 = 0.0;
    double mhz_q4_fma = 0.0, mhz_avx2 = 0.0, mhz_avx512 = 0.0;
    const uint64_t iters_by_mode[3] = {200000ULL, 300000ULL, 900000ULL};

    for (int mode = 0; mode < 3; mode++) {
        pthread_t th[8];
        cpu_worker_t args[8];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)(n_cores + 1));

        for (int t = 0; t < n_cores; t++) {
            args[t].tid = t;
            args[t].mode = mode;
            args[t].iters = iters_by_mode[mode];
            args[t].weights = w_buf;
            args[t].act_f32 = x_f32;
            args[t].act_i8 = lut_i8;
            args[t].barrier = &bar;
            pthread_create(&th[t], NULL, cpu_compute_thread, &args[t]);
        }

        pthread_barrier_wait(&bar);
        double t0 = now_sec();
        usleep(120000);
        double live_mhz = sample_active_cores_mhz(n_cores);
        pthread_barrier_wait(&bar);
        double dt = now_sec() - t0;

        for (int t = 0; t < n_cores; t++) pthread_join(th[t], NULL);
        pthread_barrier_destroy(&bar);

        double total_ops = (double)n_cores * (double)iters_by_mode[mode] * 131072.0;
        double gops = (total_ops / 1e9) / dt;
        if (mode == 0) {
            gops_q4_fma = gops;
            mhz_q4_fma = live_mhz;
        } else if (mode == 1) {
            gops_lut_avx2 = gops;
            mhz_avx2 = live_mhz;
        } else {
            gops_lut_avx512 = gops;
            mhz_avx512 = live_mhz;
        }
    }

    /* 2.0 GiB Arena (1,024 x 2 MiB SuperSlabs vs 524,288 x 4 KiB pages) */
    size_t arena_sz = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t raw_map_sz = arena_sz + 2ULL * 1024ULL * 1024ULL;
    void *raw_hp = mmap(NULL, raw_map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uintptr_t aligned_hp = ((uintptr_t)raw_hp + (2ULL * 1024ULL * 1024ULL - 1ULL)) & ~(2ULL * 1024ULL * 1024ULL - 1ULL);
    uint8_t *arena_hp = (uint8_t *)aligned_hp;
    long anon_hp_before = read_self_anon_huge_kb();
    madvise(arena_hp, arena_sz, MADV_HUGEPAGE);
    memset(arena_hp, 0x42, arena_sz);
    long anon_hp_after = read_self_anon_huge_kb();

    double ddr4_seq_gbs = 0.0, dhslab02_hp_gbs = 0.0, dhslab02_tok_ms = 0.0;
    double scatter_4kb_gbs = 0.0, scatter_4kb_tok_ms = 0.0;

    for (int mmode = 0; mmode <= 1; mmode++) {
        pthread_t th[8];
        mem_worker_t mw[8];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)(n_cores + 1));
        int n_toks = (mmode == 0) ? 10 : 160;
        for (int t = 0; t < n_cores; t++) {
            mw[t].tid = t;
            mw[t].num_threads = n_cores;
            mw[t].arena = arena_hp;
            mw[t].arena_bytes = arena_sz;
            mw[t].mode = mmode;
            mw[t].n_tokens = n_toks;
            mw[t].slice_bytes = 256ULL * 1024ULL;
            mw[t].barrier = &bar;
            pthread_create(&th[t], NULL, mem_bench_thread, &mw[t]);
        }
        pthread_barrier_wait(&bar);
        double t0 = now_sec();
        pthread_barrier_wait(&bar);
        double dt = now_sec() - t0;
        for (int t = 0; t < n_cores; t++) pthread_join(th[t], NULL);
        pthread_barrier_destroy(&bar);

        if (mmode == 0) {
            ddr4_seq_gbs = ((double)arena_sz * (double)n_toks / 1e9) / dt;
        } else {
            double useful_bytes = 8.0 * 15.0 * (256.0 * 1024.0) * (double)n_toks;
            dhslab02_hp_gbs = (useful_bytes / 1e9) / dt;
            dhslab02_tok_ms = (dt * 1000.0) / (double)n_toks;
        }
    }
    munmap(raw_hp, raw_map_sz);

    uint8_t *arena_4k = (uint8_t *)mmap(NULL, arena_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(arena_4k, arena_sz, MADV_NOHUGEPAGE);
    memset(arena_4k, 0x24, arena_sz);
    {
        pthread_t th[8];
        mem_worker_t mw[8];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)(n_cores + 1));
        int n_toks = 160;
        for (int t = 0; t < n_cores; t++) {
            mw[t].tid = t;
            mw[t].num_threads = n_cores;
            mw[t].arena = arena_4k;
            mw[t].arena_bytes = arena_sz;
            mw[t].mode = 2;
            mw[t].n_tokens = n_toks;
            mw[t].slice_bytes = 256ULL * 1024ULL;
            mw[t].barrier = &bar;
            pthread_create(&th[t], NULL, mem_bench_thread, &mw[t]);
        }
        pthread_barrier_wait(&bar);
        double t0 = now_sec();
        pthread_barrier_wait(&bar);
        double dt = now_sec() - t0;
        for (int t = 0; t < n_cores; t++) pthread_join(th[t], NULL);
        pthread_barrier_destroy(&bar);

        double useful_bytes = 8.0 * 15.0 * (256.0 * 1024.0) * (double)n_toks;
        scatter_4kb_gbs = (useful_bytes / 1e9) / dt;
        scatter_4kb_tok_ms = (dt * 1000.0) / (double)n_toks;
    }
    munmap(arena_4k, arena_sz);

    nvme_bench_result_t nv_res;
    run_nvme_odirect_readonly(nvme_file, &nv_res);

    free(w_buf);
    free(x_f32);
    free(lut_i8);

    printf("{\n");
    printf("  \"cpu_compute\": {\n");
    printf("    \"q4_dequant_fma_avx2_gops\": %.2f,\n", gops_q4_fma);
    printf("    \"lut_1_65b_avx2_gops\": %.2f,\n", gops_lut_avx2);
    printf("    \"lut_1_65b_avx512_vbmi_vnni_gops\": %.2f,\n", gops_lut_avx512);
    printf("    \"avx512_vs_q4_fma_speedup\": %.3f,\n", gops_lut_avx512 / (gops_q4_fma > 1e-6 ? gops_q4_fma : 1.0));
    printf("    \"avx512_vs_avx2_lut_speedup\": %.3f,\n", gops_lut_avx512 / (gops_lut_avx2 > 1e-6 ? gops_lut_avx2 : 1.0));
    printf("    \"sustained_q4_fma_mhz\": %.1f,\n", mhz_q4_fma);
    printf("    \"sustained_avx2_mhz\": %.1f,\n", mhz_avx2);
    printf("    \"sustained_avx512_mhz\": %.1f\n", mhz_avx512);
    printf("  },\n");
    printf("  \"ddr4_memory\": {\n");
    printf("    \"seq_peak_gbs\": %.2f,\n", ddr4_seq_gbs);
    printf("    \"dhslab02_2mb_hugepage_gbs\": %.2f,\n", dhslab02_hp_gbs);
    printf("    \"dhslab02_120exp_31mb_ms\": %.3f,\n", dhslab02_tok_ms);
    printf("    \"scatter_4kb_nohugepage_gbs\": %.2f,\n", scatter_4kb_gbs);
    printf("    \"scatter_4kb_120exp_31mb_ms\": %.3f,\n", scatter_4kb_tok_ms);
    printf("    \"dhslab02_eff_cohesion_rho\": %.4f,\n", dhslab02_hp_gbs / (ddr4_seq_gbs > 1e-6 ? ddr4_seq_gbs : 1.0));
    printf("    \"scatter_4kb_eff_cohesion_rho\": %.4f,\n", scatter_4kb_gbs / (ddr4_seq_gbs > 1e-6 ? ddr4_seq_gbs : 1.0));
    printf("    \"anon_hugepages_mapped_mb\": %.1f\n", (double)(anon_hp_after - anon_hp_before) / 1024.0);
    printf("  },\n");
    printf("  \"gpu_cuda_bridge\": {\n");
    printf("    \"available\": %d,\n", cu_res.available);
    printf("    \"resting_pstate\": %d,\n", cu_res.resting_pstate);
    printf("    \"resting_watts\": %.2f,\n", cu_res.resting_watts);
    printf("    \"resident_idle_pstate\": %d,\n", cu_res.resident_idle_pstate);
    printf("    \"resident_idle_watts\": %.2f,\n", cu_res.resident_idle_watts);
    printf("    \"pcie_active_gen\": %d,\n", cu_res.active_pcie_gen);
    printf("    \"pcie_active_width\": %d,\n", cu_res.active_pcie_width);
    printf("    \"pcie_max_gen\": %d,\n", cu_res.max_pcie_gen);
    printf("    \"pcie_max_width\": %d,\n", cu_res.max_pcie_width);
    printf("    \"cold_ctx_init_ms\": %.3f,\n", cu_res.cold_ctx_init_ms);
    printf("    \"warm_p8_to_p0_wake_ms\": %.4f,\n", cu_res.warm_p8_to_p0_wake_ms);
    printf("    \"pcie_pinned_htod_gbs\": %.2f,\n", cu_res.pcie_pinned_htod_gbs);
    printf("    \"pcie_pinned_dtoh_gbs\": %.2f,\n", cu_res.pcie_pinned_dtoh_gbs);
    printf("    \"reload_10_8gib_est_ms\": %.2f,\n", cu_res.reload_10_8gib_est_ms);
    printf("    \"sync_40x8kb_sched_auto_ms\": %.4f,\n", cu_res.sync_40x8kb_auto_ms);
    printf("    \"sync_40x8kb_sched_spin_ms\": %.4f,\n", cu_res.sync_40x8kb_spin_ms);
    printf("    \"async_pipelined_40x8kb_ms\": %.4f\n", cu_res.async_pipelined_40x8kb_ms);
    printf("  },\n");
    printf("  \"nvme_gen3_odirect_readonly\": {\n");
    printf("    \"available\": %d,\n", nv_res.available);
    printf("    \"target_file\": \"%s\",\n", nvme_file);
    printf("    \"seq_2mb_slab_ms\": %.4f,\n", nv_res.seq_2mb_ms);
    printf("    \"seq_2mb_gbs\": %.3f,\n", nv_res.seq_2mb_gbs);
    printf("    \"rand_4kb_us\": %.2f,\n", nv_res.rand_4kb_us);
    printf("    \"rand_4kb_gbs\": %.4f\n", nv_res.rand_4kb_gbs);
    printf("  }\n");
    printf("}\n");
    return 0;
}
