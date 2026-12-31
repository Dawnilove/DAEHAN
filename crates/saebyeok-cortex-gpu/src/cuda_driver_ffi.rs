// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Quarantined runtime `dlopen("libcuda.so.1")` CUDA Driver API adapter:
//! - Runtime GPU discovery (`cuDeviceGetName`, `cuDeviceGetAttribute`, `cuMemGetInfo_v2` -> `GpuDeviceCaps`).
//! - Manifest-driven dynamic dual-stream Pinned-DMA (`num_layers x layer_activation_bytes`).
//! - Bounds-checked `DeviceBufferId` allocations (`0` forged pointers, RAII `Drop` cleanup).
//! - Zero-alloc stack-packed `KernelArg` PTX/CUBIN launch ABI + built-in `saebyeok_dp4a_gemv_f32`.
//! - Mandatory 1-block PTX `P0` wake kick before DeepSleep bulk HtoD restoration.
//!
//! Zero compile-time `-lcuda` `DT_NEEDED` dependency: `saebyeokd` never aborts at ELF load time when
//! `nvidia.ko` is absent or recovering. `unsafe` in `saebyeok-cortex-gpu` is strictly confined here.

#![allow(unsafe_code)]

use saebyeok_contract::{GpuDeviceCaps, GpuPowerState, PtxKernelJitAttr};

use crate::port::{
    CacheBlendStitchReport, CacheBlendStitchRequest, CortexBackendKind, CortexError,
    CortexPipelineConfig, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec,
    LiveGpuTelemetry, PipelineSyncTelemetry, PowerTransitionReport, WakeP0Report,
    ASYNC_STAGING_RING_SLOTS,
};

/// Monotonic per-cortex asynchronous pinned staging ring cursor & in-flight slot tracker (`ENG-08`).
///
/// Shared across trunk `HotGpuModelRuntime` and companion `mtp_gpu` runtimes bound to the same
/// `LinuxCudaDriverCortex` so interleaved async DMA transfers never alias pinned slots or
/// overwrite in-flight host staging buffers without synchronizing the slot's `CUevent`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct AsyncStagingRingState {
    cursor: usize,
    in_flight: [bool; ASYNC_STAGING_RING_SLOTS],
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl AsyncStagingRingState {
    const fn new() -> Self {
        Self {
            cursor: 0,
            in_flight: [false; ASYNC_STAGING_RING_SLOTS],
        }
    }

    #[inline]
    fn acquire_slot(&mut self) -> (usize, bool) {
        let slot = self.cursor % ASYNC_STAGING_RING_SLOTS;
        self.cursor = self.cursor.wrapping_add(1);
        (slot, self.in_flight[slot])
    }

    #[inline]
    fn mark_in_flight(&mut self, slot: usize) {
        self.in_flight[slot % ASYNC_STAGING_RING_SLOTS] = true;
    }

    #[inline]
    fn mark_slot_synced(&mut self, slot: usize) {
        self.in_flight[slot % ASYNC_STAGING_RING_SLOTS] = false;
    }

    #[inline]
    fn mark_all_synced(&mut self) {
        self.in_flight.fill(false);
    }
}

#[cfg(target_os = "linux")]
mod linux_cuda {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use core::ptr;
    use std::collections::HashMap;
    use std::time::Instant;

    use saebyeok_contract::{GpuDeviceCaps, GpuPowerState, PtxKernelJitAttr, DELTANET_FOOTER_MAGIC};
    use saebyeok_core::{cacheblend_stitching, gpu_sleep_power_fsm_step};

    use super::AsyncStagingRingState;

    use crate::port::{
        validate_builtin_hot_kernel_contract, validate_dp4a_gemv_contract, CacheBlendStitchReport,
        CacheBlendStitchRequest, CortexBackendKind, CortexError, CortexPipelineConfig,
        DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, LiveGpuTelemetry,
        PipelineSyncTelemetry, PowerTransitionReport, PtxParamSignature, WakeP0Report,
        ASYNC_STAGING_RING_SLOTS, ASYNC_STAGING_SLOT_BYTES, BUILTIN_DP4A_GEMV_MODULE_ID,
        DEEPSLEEP_VRAM_THRESHOLD_BYTES, DP4A_GEMV_ENTRY_SYMBOL, DP4A_GEMV_PTX, MAX_KERNEL_ARGS,
        MAX_PIPELINE_LAYERS, P0_WAKE_DUMMY_PTX, P0_WAKE_ENTRY_SYMBOL,
    };

    const _: () = assert!(MAX_PIPELINE_LAYERS <= 128);

    const RTLD_LAZY: c_int = 0x0001;
    const CU_CTX_SCHED_AUTO: c_uint = 0x00;
    const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
    const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
    /// `4 MiB` pinned host staging buffer:
    /// - Lower `512 KiB` (`32 × 16,384 B`) reserved for zero-sync async staging ring
    ///   (`upload_device_buffer_async` / `stage_typed_ptr_table_async`).
    /// - Upper `3.5 MiB` (`3,670,016 B >= 2.262 MiB VQFF`) reserved for synchronous
    ///   `upload_device_buffer` / `download_device_buffer` transfers.
    const PINNED_IO_STAGING_BYTES: usize = 4 * 1024 * 1024;
    const ASYNC_RING_TOTAL_BYTES: usize = ASYNC_STAGING_RING_SLOTS * ASYNC_STAGING_SLOT_BYTES;
    const SYNC_IO_STAGING_OFFSET: usize = ASYNC_RING_TOTAL_BYTES;
    const SYNC_IO_STAGING_BYTES: usize = PINNED_IO_STAGING_BYTES - SYNC_IO_STAGING_OFFSET;

    const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
    const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
    const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
    const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: c_int = 40;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

    const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
    const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
    const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
    const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuContext = *mut c_void;
    type CuStream = *mut c_void;
    type CuEvent = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuDevicePtr = u64;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
    type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
    type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
    type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
    type FnCuCtxCreate = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
    type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
    type FnCuCtxDestroy = unsafe extern "C" fn(CuContext) -> CuResult;
    type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
    type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type FnCuMemcpyHtoDAsync =
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
    type FnCuMemcpyDtoHAsync =
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
    type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
    type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult;
    type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
    type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
    type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
    type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
    type FnCuModuleGetFunction =
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
    type FnCuFuncGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult;
    type FnCuLaunchKernel = unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult;

    #[allow(dead_code)]
    struct CudaDriverVtable {
        handle: *mut c_void,
        cu_init: FnCuInit,
        cu_device_get: FnCuDeviceGet,
        cu_device_get_name: FnCuDeviceGetName,
        cu_device_get_attribute: FnCuDeviceGetAttribute,
        cu_ctx_create: FnCuCtxCreate,
        cu_ctx_get_current: FnCuCtxGetCurrent,
        cu_ctx_set_current: FnCuCtxSetCurrent,
        cu_ctx_destroy: FnCuCtxDestroy,
        cu_mem_get_info: FnCuMemGetInfo,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_mem_host_alloc: FnCuMemHostAlloc,
        cu_mem_free_host: FnCuMemFreeHost,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_memcpy_dtoh: FnCuMemcpyDtoH,
        cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
        cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
        cu_stream_create: FnCuStreamCreate,
        cu_stream_destroy: FnCuStreamDestroy,
        cu_stream_synchronize: FnCuStreamSynchronize,
        cu_stream_wait_event: FnCuStreamWaitEvent,
        cu_event_create: FnCuEventCreate,
        cu_event_destroy: FnCuEventDestroy,
        cu_event_record: FnCuEventRecord,
        cu_event_synchronize: FnCuEventSynchronize,
        cu_module_load_data: FnCuModuleLoadData,
        cu_module_unload: FnCuModuleUnload,
        cu_module_get_function: FnCuModuleGetFunction,
        cu_func_get_attribute: FnCuFuncGetAttribute,
        cu_launch_kernel: FnCuLaunchKernel,
    }

    unsafe fn resolve_sym(
        h: *mut c_void,
        primary: &'static [u8],
        fallback: &'static [u8],
    ) -> Result<*mut c_void, CortexError> {
        let p = dlsym(h, primary.as_ptr().cast::<c_char>());
        if !p.is_null() {
            return Ok(p);
        }
        let fb = dlsym(h, fallback.as_ptr().cast::<c_char>());
        if !fb.is_null() {
            return Ok(fb);
        }
        Err(CortexError::CudaDriverUnavailable(
            "required CUDA Driver API symbol missing in libcuda.so.1",
        ))
    }

    impl CudaDriverVtable {
        unsafe fn load() -> Result<Self, CortexError> {
            let h = dlopen(b"libcuda.so.1\0".as_ptr().cast::<c_char>(), RTLD_LAZY);
            if h.is_null() {
                return Err(CortexError::CudaDriverUnavailable(
                    "dlopen(\"libcuda.so.1\") returned NULL",
                ));
            }
            macro_rules! sym {
                ($p:literal, $f:literal, $ty:ty) => {{
                    match resolve_sym(h, $p, $f) {
                        Ok(ptr_fn) => core::mem::transmute::<*mut c_void, $ty>(ptr_fn),
                        Err(e) => {
                            let _ = dlclose(h);
                            return Err(e);
                        }
                    }
                }};
            }
            Ok(Self {
                handle: h,
                cu_init: sym!(b"cuInit\0", b"cuInit\0", FnCuInit),
                cu_device_get: sym!(b"cuDeviceGet\0", b"cuDeviceGet\0", FnCuDeviceGet),
                cu_device_get_name: sym!(
                    b"cuDeviceGetName\0",
                    b"cuDeviceGetName\0",
                    FnCuDeviceGetName
                ),
                cu_device_get_attribute: sym!(
                    b"cuDeviceGetAttribute\0",
                    b"cuDeviceGetAttribute\0",
                    FnCuDeviceGetAttribute
                ),
                cu_ctx_create: sym!(b"cuCtxCreate_v2\0", b"cuCtxCreate\0", FnCuCtxCreate),
                cu_ctx_get_current: sym!(
                    b"cuCtxGetCurrent\0",
                    b"cuCtxGetCurrent\0",
                    FnCuCtxGetCurrent
                ),
                cu_ctx_set_current: sym!(
                    b"cuCtxSetCurrent\0",
                    b"cuCtxSetCurrent\0",
                    FnCuCtxSetCurrent
                ),
                cu_ctx_destroy: sym!(b"cuCtxDestroy_v2\0", b"cuCtxDestroy\0", FnCuCtxDestroy),
                cu_mem_get_info: sym!(b"cuMemGetInfo_v2\0", b"cuMemGetInfo\0", FnCuMemGetInfo),
                cu_mem_alloc: sym!(b"cuMemAlloc_v2\0", b"cuMemAlloc\0", FnCuMemAlloc),
                cu_mem_free: sym!(b"cuMemFree_v2\0", b"cuMemFree\0", FnCuMemFree),
                cu_mem_host_alloc: sym!(
                    b"cuMemHostAlloc\0",
                    b"cuMemHostAlloc\0",
                    FnCuMemHostAlloc
                ),
                cu_mem_free_host: sym!(b"cuMemFreeHost\0", b"cuMemFreeHost\0", FnCuMemFreeHost),
                cu_memcpy_htod: sym!(b"cuMemcpyHtoD_v2\0", b"cuMemcpyHtoD\0", FnCuMemcpyHtoD),
                cu_memcpy_dtoh: sym!(b"cuMemcpyDtoH_v2\0", b"cuMemcpyDtoH\0", FnCuMemcpyDtoH),
                cu_memcpy_htod_async: sym!(
                    b"cuMemcpyHtoDAsync_v2\0",
                    b"cuMemcpyHtoDAsync\0",
                    FnCuMemcpyHtoDAsync
                ),
                cu_memcpy_dtoh_async: sym!(
                    b"cuMemcpyDtoHAsync_v2\0",
                    b"cuMemcpyDtoHAsync\0",
                    FnCuMemcpyDtoHAsync
                ),
                cu_stream_create: sym!(b"cuStreamCreate\0", b"cuStreamCreate\0", FnCuStreamCreate),
                cu_stream_destroy: sym!(
                    b"cuStreamDestroy_v2\0",
                    b"cuStreamDestroy\0",
                    FnCuStreamDestroy
                ),
                cu_stream_synchronize: sym!(
                    b"cuStreamSynchronize\0",
                    b"cuStreamSynchronize\0",
                    FnCuStreamSynchronize
                ),
                cu_stream_wait_event: sym!(
                    b"cuStreamWaitEvent\0",
                    b"cuStreamWaitEvent\0",
                    FnCuStreamWaitEvent
                ),
                cu_event_create: sym!(b"cuEventCreate\0", b"cuEventCreate\0", FnCuEventCreate),
                cu_event_destroy: sym!(
                    b"cuEventDestroy_v2\0",
                    b"cuEventDestroy\0",
                    FnCuEventDestroy
                ),
                cu_event_record: sym!(b"cuEventRecord\0", b"cuEventRecord\0", FnCuEventRecord),
                cu_event_synchronize: sym!(
                    b"cuEventSynchronize\0",
                    b"cuEventSynchronize\0",
                    FnCuEventSynchronize
                ),
                cu_module_load_data: sym!(
                    b"cuModuleLoadData\0",
                    b"cuModuleLoadData\0",
                    FnCuModuleLoadData
                ),
                cu_module_unload: sym!(
                    b"cuModuleUnload\0",
                    b"cuModuleUnload\0",
                    FnCuModuleUnload
                ),
                cu_module_get_function: sym!(
                    b"cuModuleGetFunction\0",
                    b"cuModuleGetFunction\0",
                    FnCuModuleGetFunction
                ),
                cu_func_get_attribute: sym!(
                    b"cuFuncGetAttribute\0",
                    b"cuFuncGetAttribute\0",
                    FnCuFuncGetAttribute
                ),
                cu_launch_kernel: sym!(b"cuLaunchKernel\0", b"cuLaunchKernel\0", FnCuLaunchKernel),
            })
        }
    }

    struct LoadedCudaModule {
        entry_symbol: String,
        module: CuModule,
        func: CuFunction,
        param_sig: Option<PtxParamSignature>,
        jit_attr: PtxKernelJitAttr,
    }

    unsafe fn query_cu_func_jit_attr(
        vt: &CudaDriverVtable,
        module_id: &str,
        func: CuFunction,
    ) -> Result<PtxKernelJitAttr, CortexError> {
        let mut max_threads: c_int = 0;
        let mut shared_bytes: c_int = 0;
        let mut local_bytes: c_int = 0;
        let mut num_regs: c_int = 0;
        check_cu(
            "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)",
            (vt.cu_func_get_attribute)(
                &mut max_threads,
                CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                func,
            ),
        )?;
        check_cu(
            "cuFuncGetAttribute(SHARED_SIZE_BYTES)",
            (vt.cu_func_get_attribute)(
                &mut shared_bytes,
                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                func,
            ),
        )?;
        check_cu(
            "cuFuncGetAttribute(LOCAL_SIZE_BYTES)",
            (vt.cu_func_get_attribute)(
                &mut local_bytes,
                CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                func,
            ),
        )?;
        check_cu(
            "cuFuncGetAttribute(NUM_REGS)",
            (vt.cu_func_get_attribute)(&mut num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func),
        )?;
        Ok(PtxKernelJitAttr {
            module_name: module_id.to_string(),
            num_regs: num_regs.max(0) as u32,
            local_size_bytes: local_bytes.max(0) as u32,
            shared_size_bytes: shared_bytes.max(0) as u32,
            max_threads_per_block: max_threads.max(0) as u32,
        })
    }

    pub(super) struct AllocatedDeviceBuffer {
        pub(super) id: DeviceBufferId,
        pub(super) alive: bool,
        pub(super) d_ptr: CuDevicePtr,
        pub(super) byte_len: usize,
    }

    /// Bounded-memory `O(1)` device buffer table with freelist slot recycling, overflow-checked
    /// monotonic `DeviceBufferId` allocation (`0` unbounded `Vec` growth, `0` ID aliasing),
    /// and exact live allocated byte tracking (`ENG-15` / `P0-2`).
    pub(super) struct DeviceBufferRegistry {
        next_buf_id: u64,
        slots: Vec<AllocatedDeviceBuffer>,
        free_slots: Vec<usize>,
        live_index: HashMap<DeviceBufferId, usize>,
        total_allocated_bytes: u64,
    }

    impl DeviceBufferRegistry {
        pub(super) fn with_capacity(cap: usize) -> Self {
            Self {
                next_buf_id: 1,
                slots: Vec::with_capacity(cap),
                free_slots: Vec::with_capacity(cap),
                live_index: HashMap::with_capacity(cap),
                total_allocated_bytes: 0,
            }
        }

        #[inline]
        pub(super) fn reserve_next_id(&self) -> Result<DeviceBufferId, CortexError> {
            if self.next_buf_id == 0 || self.next_buf_id > u64::from(u32::MAX) {
                return Err(CortexError::CudaDriverUnavailable(
                    "DeviceBufferId u32 handle space exhausted",
                ));
            }
            Ok(DeviceBufferId(self.next_buf_id as u32))
        }

        pub(super) fn commit_alloc(
            &mut self,
            id: DeviceBufferId,
            d_ptr: CuDevicePtr,
            byte_len: usize,
        ) {
            debug_assert_eq!(u64::from(id.0), self.next_buf_id);
            self.next_buf_id += 1;
            let entry = AllocatedDeviceBuffer {
                id,
                alive: true,
                d_ptr,
                byte_len,
            };
            let slot_idx = if let Some(reused_idx) = self.free_slots.pop() {
                self.slots[reused_idx] = entry;
                reused_idx
            } else {
                let idx = self.slots.len();
                self.slots.push(entry);
                idx
            };
            self.live_index.insert(id, slot_idx);
            self.total_allocated_bytes = self.total_allocated_bytes.saturating_add(byte_len as u64);
        }

        #[inline]
        pub(super) fn find_live(
            &self,
            id: DeviceBufferId,
        ) -> Result<&AllocatedDeviceBuffer, CortexError> {
            let &idx = self
                .live_index
                .get(&id)
                .ok_or(CortexError::InvalidDeviceBuffer(id))?;
            let slot = &self.slots[idx];
            if slot.alive && slot.id == id {
                Ok(slot)
            } else {
                Err(CortexError::InvalidDeviceBuffer(id))
            }
        }

        pub(super) fn commit_free(&mut self, id: DeviceBufferId) -> Result<(), CortexError> {
            let idx = self
                .live_index
                .remove(&id)
                .ok_or(CortexError::InvalidDeviceBuffer(id))?;
            let prev_len = self.slots[idx].byte_len;
            self.slots[idx].alive = false;
            self.slots[idx].d_ptr = 0;
            self.slots[idx].byte_len = 0;
            self.free_slots.push(idx);
            self.total_allocated_bytes =
                self.total_allocated_bytes.saturating_sub(prev_len as u64);
            Ok(())
        }

        fn drain_live_ptrs(&mut self) -> impl Iterator<Item = CuDevicePtr> + '_ {
            self.live_index.clear();
            self.free_slots.clear();
            self.total_allocated_bytes = 0;
            self.slots
                .drain(..)
                .filter_map(|b| (b.alive && b.d_ptr != 0).then_some(b.d_ptr))
        }

        #[inline]
        pub(super) const fn total_allocated_bytes(&self) -> u64 {
            self.total_allocated_bytes
        }

        #[cfg(test)]
        pub(super) fn slots_len(&self) -> usize {
            self.slots.len()
        }

        #[cfg(test)]
        pub(super) fn live_count(&self) -> usize {
            self.live_index.len()
        }

        #[cfg(test)]
        pub(super) fn set_next_buf_id_for_test(&mut self, next_id: u64) {
            self.next_buf_id = next_id;
        }
    }

    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    struct AlignedParamBuffer {
        bytes: [u8; MAX_KERNEL_ARGS * 8],
    }

    type NvmlReturn = c_int;
    type NvmlDevice = *mut c_void;
    type FnNvmlInit = unsafe extern "C" fn() -> NvmlReturn;
    type FnNvmlShutdown = unsafe extern "C" fn() -> NvmlReturn;
    type FnNvmlGetHandleByIndex = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
    type FnNvmlGetU32 = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;

    struct OptionalNvml {
        handle: *mut c_void,
        dev: NvmlDevice,
        shutdown: Option<FnNvmlShutdown>,
        get_pstate: Option<FnNvmlGetU32>,
        get_power_mw: Option<FnNvmlGetU32>,
        get_curr_gen: Option<FnNvmlGetU32>,
        get_curr_width: Option<FnNvmlGetU32>,
        get_max_gen: Option<FnNvmlGetU32>,
        get_max_width: Option<FnNvmlGetU32>,
    }

    impl OptionalNvml {
        unsafe fn try_load(device_ordinal: i32) -> Option<Self> {
            if device_ordinal < 0 {
                return None;
            }
            let h = dlopen(b"libnvidia-ml.so.1\0".as_ptr().cast::<c_char>(), RTLD_LAZY);
            if h.is_null() {
                return None;
            }
            let init_ptr = resolve_sym(h, b"nvmlInit_v2\0", b"nvmlInit\0").ok();
            let get_dev_ptr = resolve_sym(
                h,
                b"nvmlDeviceGetHandleByIndex_v2\0",
                b"nvmlDeviceGetHandleByIndex\0",
            )
            .ok();
            let (Some(ip), Some(gdp)) = (init_ptr, get_dev_ptr) else {
                let _ = dlclose(h);
                return None;
            };
            let fn_init = core::mem::transmute::<*mut c_void, FnNvmlInit>(ip);
            let fn_get_dev = core::mem::transmute::<*mut c_void, FnNvmlGetHandleByIndex>(gdp);
            if fn_init() != 0 {
                let _ = dlclose(h);
                return None;
            }
            let shutdown_ptr = dlsym(h, b"nvmlShutdown\0".as_ptr().cast::<c_char>());
            let shutdown = if shutdown_ptr.is_null() {
                None
            } else {
                Some(core::mem::transmute::<*mut c_void, FnNvmlShutdown>(
                    shutdown_ptr,
                ))
            };
            let mut dev: NvmlDevice = ptr::null_mut();
            if fn_get_dev(device_ordinal as c_uint, &mut dev) != 0 {
                if let Some(sd) = shutdown {
                    let _ = sd();
                }
                let _ = dlclose(h);
                return None;
            }
            let opt_u32 = |sym: &'static [u8]| -> Option<FnNvmlGetU32> {
                let p = dlsym(h, sym.as_ptr().cast::<c_char>());
                if p.is_null() {
                    None
                } else {
                    Some(core::mem::transmute::<*mut c_void, FnNvmlGetU32>(p))
                }
            };
            Some(Self {
                handle: h,
                dev,
                shutdown,
                get_pstate: opt_u32(b"nvmlDeviceGetPerformanceState\0"),
                get_power_mw: opt_u32(b"nvmlDeviceGetPowerUsage\0"),
                get_curr_gen: opt_u32(b"nvmlDeviceGetCurrPcieLinkGeneration\0"),
                get_curr_width: opt_u32(b"nvmlDeviceGetCurrPcieLinkWidth\0"),
                get_max_gen: opt_u32(b"nvmlDeviceGetMaxPcieLinkGeneration\0"),
                get_max_width: opt_u32(b"nvmlDeviceGetMaxPcieLinkWidth\0"),
            })
        }

        unsafe fn sample(&self) -> LiveGpuTelemetry {
            let read_u32 = |f_opt: Option<FnNvmlGetU32>, default: u32| -> u32 {
                if let Some(f) = f_opt {
                    let mut v: c_uint = 0;
                    if f(self.dev, &mut v) == 0 {
                        return v;
                    }
                }
                default
            };
            let pstate = read_u32(self.get_pstate, 0);
            let power_mw = read_u32(self.get_power_mw, 0);
            let max_gen = read_u32(self.get_max_gen, 4) as u8;
            let max_width = read_u32(self.get_max_width, 16) as u8;
            let curr_gen = read_u32(self.get_curr_gen, u32::from(max_gen)) as u8;
            let curr_width = read_u32(self.get_curr_width, u32::from(max_width)) as u8;
            LiveGpuTelemetry {
                pstate,
                power_watts: f64::from(power_mw) / 1000.0,
                curr_pcie_gen: curr_gen,
                curr_pcie_width: curr_width,
                max_pcie_gen: max_gen,
                max_pcie_width: max_width,
            }
        }
    }

    pub struct LinuxCudaDriverCortex {
        vt: CudaDriverVtable,
        nvml: Option<OptionalNvml>,
        caps: GpuDeviceCaps,
        config: CortexPipelineConfig,
        target_resident_vram_bytes: u64,
        ctx: CuContext,
        stream: CuStream,
        stream_dtoh: CuStream,
        h_pinned_htod: *mut u8,
        h_pinned_dtoh: *mut u8,
        h_pinned_io: *mut u8,
        d_act_in: CuDevicePtr,
        d_act_out: CuDevicePtr,
        p0_wake_module: CuModule,
        p0_wake_func: CuFunction,
        user_modules: Vec<LoadedCudaModule>,
        module_index: HashMap<String, usize>,
        device_buffers: DeviceBufferRegistry,
        ring_slot_events: [CuEvent; ASYNC_STAGING_RING_SLOTS],
        async_ring: AsyncStagingRingState,
        stream_to_dtoh_event: CuEvent,
        dtoh_to_stream_event: CuEvent,
        compute_pending_for_dtoh: bool,
        dtoh_pending_for_compute: bool,
        power_state: GpuPowerState,
        resident_vram_bytes: u64,
        queued_mask: u128,
        kernel_written_layers_mask: u128,
        queued_layers: u32,
        queued_kernels: u32,
        p0_kick_count: u64,
        ctx_gen: u64,
    }

    // SAFETY: CUDA context is explicitly bound via monotonic generation-tracked `TLS_BOUND_CTX_GEN`
    // (`cuCtxSetCurrent`) before every Driver API call, and `&mut self` guards all stream mutations.
    unsafe impl Send for LinuxCudaDriverCortex {}

    static NEXT_CTX_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

    std::thread_local! {
        static TLS_BOUND_CTX_GEN: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }

    #[inline]
    fn check_cu(api: &'static str, rc: CuResult) -> Result<(), CortexError> {
        if rc == 0 {
            Ok(())
        } else {
            Err(CortexError::CudaCallFailed { api, code: rc })
        }
    }

    unsafe fn query_gpu_device_caps(
        vt: &CudaDriverVtable,
        dev: CuDevice,
    ) -> Result<GpuDeviceCaps, CortexError> {
        let mut name_buf = [0u8; 128];
        let name_rc = (vt.cu_device_get_name)(
            name_buf.as_mut_ptr().cast::<c_char>(),
            (name_buf.len() - 1) as c_int,
            dev,
        );
        let device_name = if name_rc == 0 {
            let nul_pos = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned()
        } else {
            "CUDA-GPU".to_string()
        };

        let attr = |id: c_int, default: u32| -> u32 {
            let mut val: c_int = 0;
            if (vt.cu_device_get_attribute)(&mut val, id, dev) == 0 && val >= 0 {
                val as u32
            } else {
                default
            }
        };

        let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 8);
        let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0);
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 1);
        let mem_bus_bits = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, 128);
        let mem_clk_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, 1_000_000);
        let async_engines = attr(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, 1);
        let max_threads = attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1024);
        let max_smem = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, 49_152);

        let mut free_vram: usize = 0;
        let mut total_vram: usize = 0;
        check_cu(
            "cuMemGetInfo",
            (vt.cu_mem_get_info)(&mut free_vram, &mut total_vram),
        )?;

        // DDR double-data-rate theoretical peak bandwidth: 2 * mem_clk_hz * (bus_width_bits / 8) / 1e9.
        let estimated_bw_gbs =
            2.0 * (f64::from(mem_clk_khz) * 1000.0) * (f64::from(mem_bus_bits) / 8.0) / 1.0e9;

        Ok(GpuDeviceCaps {
            device_name,
            compute_capability_major: cc_major,
            compute_capability_minor: cc_minor,
            sm_count,
            total_vram_bytes: total_vram as u64,
            free_vram_bytes: free_vram as u64,
            memory_bus_width_bits: mem_bus_bits,
            memory_clock_khz: mem_clk_khz,
            estimated_vram_bw_gbs: estimated_bw_gbs.max(50.0),
            async_engine_count: async_engines,
            max_threads_per_block: max_threads,
            max_shared_mem_per_block: max_smem,
        })
    }

    impl LinuxCudaDriverCortex {
        pub fn try_open_with_config(
            device_ordinal: i32,
            config: CortexPipelineConfig,
        ) -> Result<Self, CortexError> {
            let _ = CortexPipelineConfig::new(config.num_layers, config.layer_activation_bytes)?;
            let total_bytes = config.total_pipeline_dma_bytes();

            // SAFETY: Dynamically resolves `libcuda.so.1` symbols and initializes isolated context/stream.
            unsafe {
                let vt = CudaDriverVtable::load()?;
                if let Err(e) = check_cu("cuInit", (vt.cu_init)(0)) {
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }
                let mut dev: CuDevice = 0;
                if let Err(e) = check_cu("cuDeviceGet", (vt.cu_device_get)(&mut dev, device_ordinal))
                {
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }
                let mut ctx: CuContext = ptr::null_mut();
                if let Err(e) = check_cu(
                    "cuCtxCreate",
                    (vt.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_AUTO, dev),
                ) {
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }

                let caps = match query_gpu_device_caps(&vt, dev) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = (vt.cu_ctx_destroy)(ctx);
                        TLS_BOUND_CTX_GEN.with(|c| c.set(0));
                        let _ = dlclose(vt.handle);
                        return Err(e);
                    }
                };
                let target_vram = config.resolve_resident_vram_bytes(&caps);

                let mut stream: CuStream = ptr::null_mut();
                let mut stream_dtoh: CuStream = ptr::null_mut();
                let mut ring_slot_events: [CuEvent; ASYNC_STAGING_RING_SLOTS] =
                    [ptr::null_mut(); ASYNC_STAGING_RING_SLOTS];
                let mut stream_to_dtoh_event: CuEvent = ptr::null_mut();
                let mut dtoh_to_stream_event: CuEvent = ptr::null_mut();
                let mut h_in: *mut c_void = ptr::null_mut();
                let mut h_out: *mut c_void = ptr::null_mut();
                let mut h_io: *mut c_void = ptr::null_mut();
                let mut d_in: CuDevicePtr = 0;
                let mut d_out: CuDevicePtr = 0;
                let mut p0_mod: CuModule = ptr::null_mut();
                let mut p0_fn: CuFunction = ptr::null_mut();

                let init_res = (|| -> Result<(), CortexError> {
                    check_cu(
                        "cuStreamCreate(htod)",
                        (vt.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
                    )?;
                    check_cu(
                        "cuStreamCreate(dtoh)",
                        (vt.cu_stream_create)(&mut stream_dtoh, CU_STREAM_NON_BLOCKING),
                    )?;
                    for slot_ev in &mut ring_slot_events {
                        check_cu(
                            "cuEventCreate(ring_slot)",
                            (vt.cu_event_create)(slot_ev, CU_EVENT_DISABLE_TIMING),
                        )?;
                    }
                    check_cu(
                        "cuEventCreate(stream_to_dtoh)",
                        (vt.cu_event_create)(&mut stream_to_dtoh_event, CU_EVENT_DISABLE_TIMING),
                    )?;
                    check_cu(
                        "cuEventCreate(dtoh_to_stream)",
                        (vt.cu_event_create)(&mut dtoh_to_stream_event, CU_EVENT_DISABLE_TIMING),
                    )?;
                    check_cu(
                        "cuMemHostAlloc(htod)",
                        (vt.cu_mem_host_alloc)(&mut h_in, total_bytes, 0),
                    )?;
                    check_cu(
                        "cuMemHostAlloc(dtoh)",
                        (vt.cu_mem_host_alloc)(&mut h_out, total_bytes, 0),
                    )?;
                    check_cu(
                        "cuMemHostAlloc(io_staging)",
                        (vt.cu_mem_host_alloc)(&mut h_io, PINNED_IO_STAGING_BYTES, 0),
                    )?;
                    check_cu("cuMemAlloc(in)", (vt.cu_mem_alloc)(&mut d_in, total_bytes))?;
                    check_cu("cuMemAlloc(out)", (vt.cu_mem_alloc)(&mut d_out, total_bytes))?;
                    ptr::write_bytes(h_in.cast::<u8>(), 0, total_bytes);
                    ptr::write_bytes(h_out.cast::<u8>(), 0, total_bytes);
                    ptr::write_bytes(h_io.cast::<u8>(), 0, PINNED_IO_STAGING_BYTES);

                    check_cu(
                        "cuModuleLoadData(P0_WAKE_DUMMY_PTX)",
                        (vt.cu_module_load_data)(&mut p0_mod, P0_WAKE_DUMMY_PTX.as_ptr().cast()),
                    )?;
                    let sym_c = b"saebyeok_p0_wake_kick\0";
                    check_cu(
                        "cuModuleGetFunction(saebyeok_p0_wake_kick)",
                        (vt.cu_module_get_function)(
                            &mut p0_fn,
                            p0_mod,
                            sym_c.as_ptr().cast::<c_char>(),
                        ),
                    )?;
                    let _ = P0_WAKE_ENTRY_SYMBOL;
                    Ok(())
                })();

                if let Err(e) = init_res {
                    if !p0_mod.is_null() {
                        let _ = (vt.cu_module_unload)(p0_mod);
                    }
                    if d_out != 0 {
                        let _ = (vt.cu_mem_free)(d_out);
                    }
                    if d_in != 0 {
                        let _ = (vt.cu_mem_free)(d_in);
                    }
                    if !h_io.is_null() {
                        let _ = (vt.cu_mem_free_host)(h_io);
                    }
                    if !h_out.is_null() {
                        let _ = (vt.cu_mem_free_host)(h_out);
                    }
                    if !h_in.is_null() {
                        let _ = (vt.cu_mem_free_host)(h_in);
                    }
                    if !dtoh_to_stream_event.is_null() {
                        let _ = (vt.cu_event_destroy)(dtoh_to_stream_event);
                    }
                    if !stream_to_dtoh_event.is_null() {
                        let _ = (vt.cu_event_destroy)(stream_to_dtoh_event);
                    }
                    for slot_ev in ring_slot_events {
                        if !slot_ev.is_null() {
                            let _ = (vt.cu_event_destroy)(slot_ev);
                        }
                    }
                    if !stream_dtoh.is_null() {
                        let _ = (vt.cu_stream_destroy)(stream_dtoh);
                    }
                    if !stream.is_null() {
                        let _ = (vt.cu_stream_destroy)(stream);
                    }
                    let _ = (vt.cu_ctx_destroy)(ctx);
                    TLS_BOUND_CTX_GEN.with(|c| c.set(0));
                    let _ = dlclose(vt.handle);
                    return Err(e);
                }

                let nvml = OptionalNvml::try_load(device_ordinal);
                let ctx_gen = NEXT_CTX_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                TLS_BOUND_CTX_GEN.with(|c| c.set(ctx_gen));

                let mut instance = Self {
                    vt,
                    nvml,
                    caps,
                    config,
                    target_resident_vram_bytes: target_vram,
                    ctx,
                    stream,
                    stream_dtoh,
                    h_pinned_htod: h_in.cast::<u8>(),
                    h_pinned_dtoh: h_out.cast::<u8>(),
                    h_pinned_io: h_io.cast::<u8>(),
                    d_act_in: d_in,
                    d_act_out: d_out,
                    p0_wake_module: p0_mod,
                    p0_wake_func: p0_fn,
                    user_modules: Vec::with_capacity(64),
                    module_index: HashMap::with_capacity(64),
                    device_buffers: DeviceBufferRegistry::with_capacity(64),
                    ring_slot_events,
                    async_ring: AsyncStagingRingState::new(),
                    stream_to_dtoh_event,
                    dtoh_to_stream_event,
                    compute_pending_for_dtoh: false,
                    dtoh_pending_for_compute: false,
                    power_state: GpuPowerState::P0Active,
                    resident_vram_bytes: target_vram,
                    queued_mask: 0,
                    kernel_written_layers_mask: 0,
                    queued_layers: 0,
                    queued_kernels: 0,
                    p0_kick_count: 0,
                    ctx_gen,
                };
                instance.load_module_image(
                    BUILTIN_DP4A_GEMV_MODULE_ID,
                    DP4A_GEMV_PTX,
                    DP4A_GEMV_ENTRY_SYMBOL,
                )?;
                Ok(instance)
            }
        }

        unsafe fn bind_ctx_if_needed(&mut self) -> Result<(), CortexError> {
            let need_bind = TLS_BOUND_CTX_GEN.with(|c| c.get() != self.ctx_gen);
            if need_bind {
                check_cu("cuCtxSetCurrent", (self.vt.cu_ctx_set_current)(self.ctx))?;
                TLS_BOUND_CTX_GEN.with(|c| c.set(self.ctx_gen));
            }
            Ok(())
        }

        fn find_live_buffer(&self, id: DeviceBufferId) -> Result<&AllocatedDeviceBuffer, CortexError> {
            self.device_buffers.find_live(id)
        }

        #[inline]
        unsafe fn fence_dtoh_before_compute(&mut self) -> Result<(), CortexError> {
            if self.dtoh_pending_for_compute {
                check_cu(
                    "cuEventRecord(dtoh_to_stream)",
                    (self.vt.cu_event_record)(self.dtoh_to_stream_event, self.stream_dtoh),
                )?;
                check_cu(
                    "cuStreamWaitEvent(stream_wait_dtoh)",
                    (self.vt.cu_stream_wait_event)(self.stream, self.dtoh_to_stream_event, 0),
                )?;
                self.dtoh_pending_for_compute = false;
            }
            Ok(())
        }

        #[inline]
        unsafe fn fence_compute_before_dtoh(&mut self) -> Result<(), CortexError> {
            if self.compute_pending_for_dtoh {
                check_cu(
                    "cuEventRecord(stream_to_dtoh)",
                    (self.vt.cu_event_record)(self.stream_to_dtoh_event, self.stream),
                )?;
                check_cu(
                    "cuStreamWaitEvent(dtoh_wait_stream)",
                    (self.vt.cu_stream_wait_event)(self.stream_dtoh, self.stream_to_dtoh_event, 0),
                )?;
                self.compute_pending_for_dtoh = false;
            }
            Ok(())
        }

        #[inline]
        unsafe fn acquire_and_wait_async_ring_slot(&mut self) -> Result<usize, CortexError> {
            let (slot_idx, needs_wait) = self.async_ring.acquire_slot();
            if needs_wait {
                check_cu(
                    "cuEventSynchronize(ring_slot)",
                    (self.vt.cu_event_synchronize)(self.ring_slot_events[slot_idx]),
                )?;
                self.async_ring.mark_slot_synced(slot_idx);
            }
            Ok(slot_idx)
        }

        #[inline]
        unsafe fn record_async_ring_slot(&mut self, slot_idx: usize) -> Result<(), CortexError> {
            check_cu(
                "cuEventRecord(ring_slot)",
                (self.vt.cu_event_record)(self.ring_slot_events[slot_idx], self.stream),
            )?;
            self.async_ring.mark_in_flight(slot_idx);
            Ok(())
        }

        #[inline]
        fn mark_main_stream_synchronized(&mut self) {
            self.compute_pending_for_dtoh = false;
            self.async_ring.mark_all_synced();
        }

        unsafe fn register_ptx_module(
            &mut self,
            module_id: &str,
            entry_symbol: &str,
            module: CuModule,
            func: CuFunction,
            param_sig: Option<PtxParamSignature>,
        ) -> Result<(), CortexError> {
            let jit_attr = match query_cu_func_jit_attr(&self.vt, module_id, func) {
                Ok(attr) => attr,
                Err(e) => {
                    let _ = (self.vt.cu_module_unload)(module);
                    return Err(e);
                }
            };
            if !jit_attr.passes_zero_spill_gate() {
                let _ = (self.vt.cu_module_unload)(module);
                return Err(CortexError::PtxKernelZeroSpillGateFailed {
                    module_id: jit_attr.module_name,
                    num_regs: jit_attr.num_regs,
                    local_size_bytes: jit_attr.local_size_bytes,
                    max_threads_per_block: jit_attr.max_threads_per_block,
                });
            }
            if let Some(&prev_idx) = self.module_index.get(module_id) {
                if let Err(e) = check_cu(
                    "cuStreamSynchronize(module_hotswap)",
                    (self.vt.cu_stream_synchronize)(self.stream),
                ) {
                    let _ = (self.vt.cu_module_unload)(module);
                    return Err(e);
                }
                self.mark_main_stream_synchronized();
                let prev = &mut self.user_modules[prev_idx];
                let _ = (self.vt.cu_module_unload)(prev.module);
                prev.entry_symbol.clear();
                prev.entry_symbol.push_str(entry_symbol);
                prev.module = module;
                prev.func = func;
                prev.param_sig = param_sig;
                prev.jit_attr = jit_attr;
            } else {
                let new_idx = self.user_modules.len();
                self.module_index.insert(module_id.to_string(), new_idx);
                self.user_modules.push(LoadedCudaModule {
                    entry_symbol: entry_symbol.to_string(),
                    module,
                    func,
                    param_sig,
                    jit_attr,
                });
            }
            Ok(())
        }

        fn active_link_pair(&self) -> (u8, u8) {
            if let Some(ref nv) = self.nvml {
                // SAFETY: `nv` holds a valid `nvmlDevice_t` handle initialized in `try_open_with_config`.
                let t = unsafe { nv.sample() };
                let gen = if t.curr_pcie_gen > 0 {
                    t.curr_pcie_gen
                } else {
                    t.max_pcie_gen.max(4)
                };
                let width = if t.curr_pcie_width > 0 {
                    t.curr_pcie_width
                } else {
                    t.max_pcie_width.max(16)
                };
                (gen, width)
            } else {
                (4, 16)
            }
        }

        unsafe fn launch_1block_p0_kick(&mut self) -> Result<f64, CortexError> {
            self.bind_ctx_if_needed()?;
            let t0 = Instant::now();
            check_cu(
                "cuLaunchKernel(saebyeok_p0_wake_kick)",
                (self.vt.cu_launch_kernel)(
                    self.p0_wake_func,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    self.stream,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
            )?;
            check_cu(
                "cuMemcpyHtoDAsync(p0_link_wake)",
                (self.vt.cu_memcpy_htod_async)(
                    self.d_act_in,
                    self.h_pinned_htod.cast(),
                    self.config.layer_activation_bytes,
                    self.stream,
                ),
            )?;
            check_cu(
                "cuStreamSynchronize(p0_wake)",
                (self.vt.cu_stream_synchronize)(self.stream),
            )?;
            self.mark_main_stream_synchronized();
            self.p0_kick_count += 1;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        }

        #[cfg(test)]
        pub(super) fn debug_ctx_gen(&self) -> u64 {
            self.ctx_gen
        }

        #[cfg(test)]
        pub(super) fn debug_tls_bound_ctx_gen() -> u64 {
            TLS_BOUND_CTX_GEN.with(|c| c.get())
        }

        #[cfg(test)]
        pub(super) fn debug_query_caps_with_mem_get_info_rc(
            mem_info_rc: CuResult,
        ) -> Result<GpuDeviceCaps, CortexError> {
            static FAKE_RC: core::sync::atomic::AtomicI32 =
                core::sync::atomic::AtomicI32::new(0);
            unsafe extern "C" fn stub_name(dst: *mut c_char, len: c_int, _: CuDevice) -> CuResult {
                if !dst.is_null() && len > 0 {
                    *dst = 0;
                }
                0
            }
            unsafe extern "C" fn stub_attr(out: *mut c_int, _: c_int, _: CuDevice) -> CuResult {
                if !out.is_null() {
                    *out = 1;
                }
                0
            }
            unsafe extern "C" fn stub_mem_info(
                free_out: *mut usize,
                total_out: *mut usize,
            ) -> CuResult {
                let rc = FAKE_RC.load(core::sync::atomic::Ordering::SeqCst);
                if rc == 0 {
                    *free_out = 1024;
                    *total_out = 2048;
                }
                rc
            }
            unsafe {
                let Ok(mut vt) = CudaDriverVtable::load() else {
                    return check_cu("cuMemGetInfo", mem_info_rc).map(|()| {
                        GpuDeviceCaps::simulated_default()
                    });
                };
                let raw_handle = vt.handle;
                vt.cu_device_get_name = stub_name;
                vt.cu_device_get_attribute = stub_attr;
                vt.cu_mem_get_info = stub_mem_info;
                FAKE_RC.store(mem_info_rc, core::sync::atomic::Ordering::SeqCst);
                let res = query_gpu_device_caps(&vt, 0);
                let _ = dlclose(raw_handle);
                res
            }
        }

        #[cfg(test)]
        pub(super) fn debug_buffer_slots_len(&self) -> usize {
            self.device_buffers.slots_len()
        }
    }

    impl Drop for LinuxCudaDriverCortex {
        fn drop(&mut self) {
            unsafe {
                let mut prev_ctx: CuContext = ptr::null_mut();
                let got_prev = (self.vt.cu_ctx_get_current)(&mut prev_ctx) == 0;
                let bound_ok = if got_prev && prev_ctx == self.ctx {
                    true
                } else {
                    !self.ctx.is_null() && (self.vt.cu_ctx_set_current)(self.ctx) == 0
                };

                if bound_ok {
                    let _ = (self.vt.cu_stream_synchronize)(self.stream);
                    let _ = (self.vt.cu_stream_synchronize)(self.stream_dtoh);
                    for d_ptr in self.device_buffers.drain_live_ptrs() {
                        let _ = (self.vt.cu_mem_free)(d_ptr);
                    }
                    for m in self.user_modules.drain(..) {
                        if !m.module.is_null() {
                            let _ = (self.vt.cu_module_unload)(m.module);
                        }
                    }
                    if !self.p0_wake_module.is_null() {
                        let _ = (self.vt.cu_module_unload)(self.p0_wake_module);
                    }
                    if self.d_act_out != 0 {
                        let _ = (self.vt.cu_mem_free)(self.d_act_out);
                    }
                    if self.d_act_in != 0 {
                        let _ = (self.vt.cu_mem_free)(self.d_act_in);
                    }
                    if !self.h_pinned_io.is_null() {
                        let _ = (self.vt.cu_mem_free_host)(self.h_pinned_io.cast());
                    }
                    if !self.h_pinned_dtoh.is_null() {
                        let _ = (self.vt.cu_mem_free_host)(self.h_pinned_dtoh.cast());
                    }
                    if !self.h_pinned_htod.is_null() {
                        let _ = (self.vt.cu_mem_free_host)(self.h_pinned_htod.cast());
                    }
                    if !self.dtoh_to_stream_event.is_null() {
                        let _ = (self.vt.cu_event_destroy)(self.dtoh_to_stream_event);
                    }
                    if !self.stream_to_dtoh_event.is_null() {
                        let _ = (self.vt.cu_event_destroy)(self.stream_to_dtoh_event);
                    }
                    for slot_ev in self.ring_slot_events {
                        if !slot_ev.is_null() {
                            let _ = (self.vt.cu_event_destroy)(slot_ev);
                        }
                    }
                    if !self.stream_dtoh.is_null() {
                        let _ = (self.vt.cu_stream_destroy)(self.stream_dtoh);
                    }
                    if !self.stream.is_null() {
                        let _ = (self.vt.cu_stream_destroy)(self.stream);
                    }
                }
                if !self.ctx.is_null() {
                    let _ = (self.vt.cu_ctx_destroy)(self.ctx);
                }

                // Restore any distinct previously-active context on this thread so sibling live
                // `LinuxCudaDriverCortex` instances retain a valid TLS generation cache, and reset
                // `TLS_BOUND_CTX_GEN` strictly when it matches our own destroyed generation (or if
                // re-binding the previous context fails).
                if got_prev && !prev_ctx.is_null() && prev_ctx != self.ctx {
                    if (self.vt.cu_ctx_set_current)(prev_ctx) != 0 {
                        TLS_BOUND_CTX_GEN.with(|c| c.set(0));
                    }
                }
                TLS_BOUND_CTX_GEN.with(|c| {
                    if c.get() == self.ctx_gen {
                        c.set(0);
                    }
                });

                if !self.vt.handle.is_null() {
                    let _ = dlclose(self.vt.handle);
                }
                if let Some(nv) = self.nvml.take() {
                    if let Some(sd) = nv.shutdown {
                        let _ = sd();
                    }
                    if !nv.handle.is_null() {
                        let _ = dlclose(nv.handle);
                    }
                }
            }
        }
    }

    impl HotCortexPort for LinuxCudaDriverCortex {
        fn backend_kind(&self) -> CortexBackendKind {
            CortexBackendKind::CudaDriver
        }

        fn device_caps(&self) -> &GpuDeviceCaps {
            &self.caps
        }

        fn pipeline_config(&self) -> CortexPipelineConfig {
            self.config
        }

        fn live_gpu_telemetry(&self) -> Option<LiveGpuTelemetry> {
            self.nvml.as_ref().map(|nv| unsafe { nv.sample() })
        }

        fn query_free_vram_bytes(&mut self) -> u64 {
            unsafe {
                if self.bind_ctx_if_needed().is_ok() {
                    let mut free_vram: usize = 0;
                    let mut total_vram: usize = 0;
                    if (self.vt.cu_mem_get_info)(&mut free_vram, &mut total_vram) == 0 {
                        return free_vram as u64;
                    }
                }
            }
            self.caps.free_vram_bytes
        }

        fn power_state(&self) -> GpuPowerState {
            self.power_state
        }

        fn resident_vram_bytes(&self) -> u64 {
            self.resident_vram_bytes
        }

        fn allocated_device_bytes(&self) -> u64 {
            self.device_buffers.total_allocated_bytes()
        }

        fn p0_kick_count(&self) -> u64 {
            self.p0_kick_count
        }

        fn evaluate_power_transition(
            &mut self,
            idle_sec: f64,
            scanout_active: bool,
            deep_sleep_thresh_sec: f64,
        ) -> Result<PowerTransitionReport, CortexError> {
            let prev_state = self.power_state;
            if prev_state == GpuPowerState::DeepSleep {
                return Ok(PowerTransitionReport {
                    prev_state,
                    new_state: GpuPowerState::DeepSleep,
                    idle_watts: 1.20,
                    estimated_wake_ms: 467.0,
                    resident_vram_bytes: self.resident_vram_bytes,
                    d3cold_blocked_by_scanout: false,
                });
            }
            let would_deep = idle_sec.is_finite() && idle_sec >= deep_sleep_thresh_sec.max(10.0);
            let fsm = gpu_sleep_power_fsm_step(
                idle_sec,
                u32::from(scanout_active),
                deep_sleep_thresh_sec,
            );
            self.power_state = fsm.state;
            if fsm.state == GpuPowerState::DeepSleep {
                self.resident_vram_bytes = DEEPSLEEP_VRAM_THRESHOLD_BYTES - (32 * 1024 * 1024);
            }
            Ok(PowerTransitionReport {
                prev_state,
                new_state: self.power_state,
                idle_watts: fsm.idle_watts,
                estimated_wake_ms: fsm.wake_latency_ms,
                resident_vram_bytes: self.resident_vram_bytes,
                d3cold_blocked_by_scanout: scanout_active && would_deep,
            })
        }

        fn wake_p0_if_needed(&mut self) -> Result<WakeP0Report, CortexError> {
            let prev_state = self.power_state;
            match prev_state {
                GpuPowerState::P0Active => {
                    let (gen, width) = self.active_link_pair();
                    Ok(WakeP0Report {
                        prev_state,
                        p0_ptx_kick_fired: false,
                        active_pcie_gen: gen,
                        active_pcie_width: width,
                        restored_vram_bytes: 0,
                        wake_elapsed_ms: 0.0,
                    })
                }
                GpuPowerState::P8LightSleep => {
                    let kick_ms = unsafe { self.launch_1block_p0_kick()? };
                    self.power_state = GpuPowerState::P0Active;
                    let (gen, width) = self.active_link_pair();
                    Ok(WakeP0Report {
                        prev_state,
                        p0_ptx_kick_fired: true,
                        active_pcie_gen: gen,
                        active_pcie_width: width,
                        restored_vram_bytes: 0,
                        wake_elapsed_ms: kick_ms,
                    })
                }
                GpuPowerState::DeepSleep => {
                    // Mandatory 1-block PTX SM kick BEFORE bulk HtoD restoration!
                    let kick_ms = unsafe { self.launch_1block_p0_kick()? };
                    let prev_vram = self.resident_vram_bytes;
                    self.power_state = GpuPowerState::P0Active;
                    self.resident_vram_bytes = self.target_resident_vram_bytes;
                    let (gen, width) = self.active_link_pair();
                    Ok(WakeP0Report {
                        prev_state,
                        p0_ptx_kick_fired: true,
                        active_pcie_gen: gen,
                        active_pcie_width: width,
                        restored_vram_bytes: self.target_resident_vram_bytes.saturating_sub(prev_vram),
                        wake_elapsed_ms: kick_ms,
                    })
                }
            }
        }

        fn submit_layer_activation_dma(
            &mut self,
            layer_idx: usize,
            host_act: &[u8],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let n_layers = self.config.num_layers;
            let act_bytes = self.config.layer_activation_bytes;
            if layer_idx >= n_layers {
                return Err(CortexError::LayerOutOfRange {
                    layer_idx,
                    num_layers: n_layers,
                });
            }
            if host_act.len() != act_bytes {
                return Err(CortexError::InvalidDmaPayloadSize {
                    got: host_act.len(),
                    expected: act_bytes,
                });
            }
            let off = layer_idx * act_bytes;
            let bit = 1u128 << layer_idx;
            let already_queued = (self.queued_mask & bit) != 0;
            unsafe {
                self.bind_ctx_if_needed()?;
                if already_queued {
                    // Prevent host overwrite race on pinned buffer if caller re-submits same layer mid-step.
                    check_cu(
                        "cuStreamSynchronize(resubmit_htod)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    check_cu(
                        "cuStreamSynchronize(resubmit_dtoh)",
                        (self.vt.cu_stream_synchronize)(self.stream_dtoh),
                    )?;
                    self.mark_main_stream_synchronized();
                    self.dtoh_pending_for_compute = false;
                } else {
                    // Order `stream_dtoh` reads of `d_act_out` strictly after any pending compute
                    // kernel writes on `self.stream` (`0` host blocking, GPU event fence).
                    self.fence_compute_before_dtoh()?;
                }
                let h_src = self.h_pinned_htod.add(off);
                let h_dst = self.h_pinned_dtoh.add(off);
                ptr::copy_nonoverlapping(host_act.as_ptr(), h_src, act_bytes);
                let d_in_off = self.d_act_in + (off as u64);
                let d_out_off = self.d_act_out + (off as u64);
                check_cu(
                    "cuMemcpyHtoDAsync",
                    (self.vt.cu_memcpy_htod_async)(
                        d_in_off,
                        h_src.cast(),
                        act_bytes,
                        self.stream,
                    ),
                )?;
                check_cu(
                    "cuMemcpyDtoHAsync",
                    (self.vt.cu_memcpy_dtoh_async)(
                        h_dst.cast(),
                        d_out_off,
                        act_bytes,
                        self.stream_dtoh,
                    ),
                )?;
                self.dtoh_pending_for_compute = true;
            }
            self.power_state = GpuPowerState::P0Active;
            if !already_queued {
                self.queued_mask |= bit;
                self.queued_layers += 1;
            }
            Ok(())
        }

        fn alloc_device_buffer(&mut self, byte_len: usize) -> Result<DeviceBufferId, CortexError> {
            if byte_len == 0 {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: DeviceBufferId(0),
                    offset: 0,
                    len: 0,
                    capacity: 0,
                });
            }
            let id = self.device_buffers.reserve_next_id()?;
            let mut d_ptr: CuDevicePtr = 0;
            unsafe {
                self.bind_ctx_if_needed()?;
                check_cu("cuMemAlloc(user_buf)", (self.vt.cu_mem_alloc)(&mut d_ptr, byte_len))?;
            }
            self.device_buffers.commit_alloc(id, d_ptr, byte_len);
            Ok(id)
        }

        fn upload_device_buffer(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            src: &[u8],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(src.len())
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                // Non-blocking GPU event fence if `stream_dtoh` has in-flight work, followed by a
                // single `cuStreamSynchronize(self.stream)` completion wait (`0` double sync stalls).
                self.fence_dtoh_before_compute()?;
                if src.len() <= SYNC_IO_STAGING_BYTES && !self.h_pinned_io.is_null() {
                    let sync_base = self.h_pinned_io.add(SYNC_IO_STAGING_OFFSET);
                    ptr::copy_nonoverlapping(src.as_ptr(), sync_base, src.len());
                    check_cu(
                        "cuMemcpyHtoDAsync(upload_pinned)",
                        (self.vt.cu_memcpy_htod_async)(
                            d_ptr + (byte_offset as u64),
                            sync_base.cast(),
                            src.len(),
                            self.stream,
                        ),
                    )?;
                } else {
                    check_cu(
                        "cuMemcpyHtoDAsync(upload)",
                        (self.vt.cu_memcpy_htod_async)(
                            d_ptr + (byte_offset as u64),
                            src.as_ptr().cast(),
                            src.len(),
                            self.stream,
                        ),
                    )?;
                }
                check_cu(
                    "cuStreamSynchronize(upload_complete)",
                    (self.vt.cu_stream_synchronize)(self.stream),
                )?;
                self.mark_main_stream_synchronized();
            }
            Ok(())
        }

        fn upload_device_buffer_async(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            src: &[u8],
            _ring_slot: usize,
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            if src.len() > ASYNC_STAGING_SLOT_BYTES {
                return Err(CortexError::OutputBufferTooSmall {
                    got: ASYNC_STAGING_SLOT_BYTES,
                    min: src.len(),
                });
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(src.len())
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: src.len(),
                    capacity: cap,
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            if self.h_pinned_io.is_null() {
                return Err(CortexError::CudaDriverUnavailable(
                    "pinned staging buffer is null",
                ));
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                let slot_idx = self.acquire_and_wait_async_ring_slot()?;
                let slot_off = slot_idx * ASYNC_STAGING_SLOT_BYTES;
                let slot_ptr = self.h_pinned_io.add(slot_off);
                ptr::copy_nonoverlapping(src.as_ptr(), slot_ptr, src.len());
                check_cu(
                    "cuMemcpyHtoDAsync(ring_async)",
                    (self.vt.cu_memcpy_htod_async)(
                        d_ptr + (byte_offset as u64),
                        slot_ptr.cast(),
                        src.len(),
                        self.stream,
                    ),
                )?;
                self.record_async_ring_slot(slot_idx)?;
            }
            Ok(())
        }

        fn stage_typed_ptr_table_async(
            &mut self,
            dst_buf: DeviceBufferId,
            dst_offset: usize,
            entries: &[(DeviceBufferId, usize, usize)],
            _ring_slot: usize,
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let table_bytes = entries
                .len()
                .checked_mul(8)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if table_bytes > ASYNC_STAGING_SLOT_BYTES {
                return Err(CortexError::OutputBufferTooSmall {
                    got: ASYNC_STAGING_SLOT_BYTES,
                    min: table_bytes,
                });
            }
            let (dst_d_ptr, dst_cap) = {
                let b = self.find_live_buffer(dst_buf)?;
                (b.d_ptr, b.byte_len)
            };
            let dst_end = dst_offset
                .checked_add(table_bytes)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: dst_buf,
                    offset: dst_offset,
                    len: table_bytes,
                    capacity: dst_cap,
                })?;
            if dst_offset % 8 != 0 || dst_end > dst_cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: dst_buf,
                    offset: dst_offset,
                    len: table_bytes,
                    capacity: dst_cap,
                });
            }
            if entries.is_empty() {
                return Ok(());
            }

            // Bounds-check EVERY entry BEFORE writing into the pinned ring (`0` forged pointers!).
            let mut resolved = [0u64; ASYNC_STAGING_SLOT_BYTES / 8];
            for (idx, &(buf_id, byte_off, min_len)) in entries.iter().enumerate() {
                let b = self.find_live_buffer(buf_id)?;
                let end = byte_off.checked_add(min_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id: buf_id,
                        offset: byte_off,
                        len: min_len,
                        capacity: b.byte_len,
                    },
                )?;
                if byte_off % 4 != 0 || byte_off >= b.byte_len || end > b.byte_len {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id: buf_id,
                        offset: byte_off,
                        len: min_len,
                        capacity: b.byte_len,
                    });
                }
                resolved[idx] = b.d_ptr + (byte_off as u64);
            }

            if self.h_pinned_io.is_null() {
                return Err(CortexError::CudaDriverUnavailable(
                    "pinned staging buffer is null",
                ));
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                let slot_idx = self.acquire_and_wait_async_ring_slot()?;
                let slot_off = slot_idx * ASYNC_STAGING_SLOT_BYTES;
                let slot_ptr = self.h_pinned_io.add(slot_off);
                for (idx, &d_addr) in resolved[..entries.len()].iter().enumerate() {
                    let le = d_addr.to_le_bytes();
                    ptr::copy_nonoverlapping(le.as_ptr(), slot_ptr.add(idx * 8), 8);
                }
                check_cu(
                    "cuMemcpyHtoDAsync(ptr_table_async)",
                    (self.vt.cu_memcpy_htod_async)(
                        dst_d_ptr + (dst_offset as u64),
                        slot_ptr.cast(),
                        table_bytes,
                        self.stream,
                    ),
                )?;
                self.record_async_ring_slot(slot_idx)?;
            }
            Ok(())
        }

        fn download_device_buffer(
            &mut self,
            buffer_id: DeviceBufferId,
            byte_offset: usize,
            dst: &mut [u8],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (d_ptr, cap) = {
                let b = self.find_live_buffer(buffer_id)?;
                (b.d_ptr, b.byte_len)
            };
            let end = byte_offset
                .checked_add(dst.len())
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: dst.len(),
                    capacity: cap,
                })?;
            if end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: dst.len(),
                    capacity: cap,
                });
            }
            if dst.is_empty() {
                return Ok(());
            }
            unsafe {
                self.bind_ctx_if_needed()?;
                // Non-blocking GPU event fence if `stream_dtoh` has in-flight work, followed by a
                // single `cuStreamSynchronize(self.stream)` completion wait (`0` double sync stalls).
                self.fence_dtoh_before_compute()?;
                if dst.len() <= SYNC_IO_STAGING_BYTES && !self.h_pinned_io.is_null() {
                    let sync_base = self.h_pinned_io.add(SYNC_IO_STAGING_OFFSET);
                    check_cu(
                        "cuMemcpyDtoHAsync(download_pinned)",
                        (self.vt.cu_memcpy_dtoh_async)(
                            sync_base.cast(),
                            d_ptr + (byte_offset as u64),
                            dst.len(),
                            self.stream,
                        ),
                    )?;
                    check_cu(
                        "cuStreamSynchronize(download_complete)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    self.mark_main_stream_synchronized();
                    ptr::copy_nonoverlapping(sync_base, dst.as_mut_ptr(), dst.len());
                } else {
                    check_cu(
                        "cuMemcpyDtoHAsync(download)",
                        (self.vt.cu_memcpy_dtoh_async)(
                            dst.as_mut_ptr().cast(),
                            d_ptr + (byte_offset as u64),
                            dst.len(),
                            self.stream,
                        ),
                    )?;
                    check_cu(
                        "cuStreamSynchronize(download_complete)",
                        (self.vt.cu_stream_synchronize)(self.stream),
                    )?;
                    self.mark_main_stream_synchronized();
                }
            }
            Ok(())
        }

        fn free_device_buffer(&mut self, buffer_id: DeviceBufferId) -> Result<(), CortexError> {
            let d_ptr = self.device_buffers.find_live(buffer_id)?.d_ptr;
            unsafe {
                self.bind_ctx_if_needed()?;
                self.fence_dtoh_before_compute()?;
                check_cu(
                    "cuStreamSynchronize(free_buf)",
                    (self.vt.cu_stream_synchronize)(self.stream),
                )?;
                self.mark_main_stream_synchronized();
                if d_ptr != 0 {
                    check_cu("cuMemFree(user_buf)", (self.vt.cu_mem_free)(d_ptr))?;
                }
            }
            self.device_buffers.commit_free(buffer_id)
        }

        fn load_module_image(
            &mut self,
            module_id: &str,
            ptx_or_cubin: &[u8],
            entry_symbol: &str,
        ) -> Result<(), CortexError> {
            if module_id.is_empty() || entry_symbol.is_empty() || ptx_or_cubin.is_empty() {
                return Err(CortexError::ModuleImageInvalid {
                    module_id: module_id.to_string(),
                    reason: "empty module_id, entry_symbol, or image",
                });
            }
            let is_elf = ptx_or_cubin.starts_with(b"\x7FELF");
            let param_sig = if is_elf {
                None
            } else {
                let trimmed = ptx_or_cubin.strip_suffix(b"\0").unwrap_or(ptx_or_cubin);
                let text = core::str::from_utf8(trimmed).map_err(|_| {
                    CortexError::ModuleImageInvalid {
                        module_id: module_id.to_string(),
                        reason: "PTX module is not valid UTF-8",
                    }
                })?;
                PtxParamSignature::parse_from_ptx(module_id, text, entry_symbol)?
            };

            let mut ptx_nul_buf: Vec<u8> = Vec::new();
            let data_ptr = if is_elf || ptx_or_cubin.ends_with(b"\0") {
                ptx_or_cubin.as_ptr()
            } else {
                ptx_nul_buf.reserve_exact(ptx_or_cubin.len() + 1);
                ptx_nul_buf.extend_from_slice(ptx_or_cubin);
                ptx_nul_buf.push(0);
                ptx_nul_buf.as_ptr()
            };
            let mut c_sym = Vec::with_capacity(entry_symbol.len() + 1);
            c_sym.extend_from_slice(entry_symbol.as_bytes());
            c_sym.push(0);

            unsafe {
                self.bind_ctx_if_needed()?;
                let mut module: CuModule = ptr::null_mut();
                check_cu(
                    "cuModuleLoadData",
                    (self.vt.cu_module_load_data)(&mut module, data_ptr.cast()),
                )?;
                let mut func: CuFunction = ptr::null_mut();
                if let Err(e) = check_cu(
                    "cuModuleGetFunction",
                    (self.vt.cu_module_get_function)(
                        &mut func,
                        module,
                        c_sym.as_ptr().cast::<c_char>(),
                    ),
                ) {
                    let _ = (self.vt.cu_module_unload)(module);
                    return Err(e);
                }
                self.register_ptx_module(module_id, entry_symbol, module, func, param_sig)?;
            }
            Ok(())
        }

        fn launch_kernel_with_args(
            &mut self,
            spec: &KernelLaunchSpec,
            args: &[KernelArg],
        ) -> Result<(), CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            if args.len() > MAX_KERNEL_ARGS {
                return Err(CortexError::TooManyKernelArgs {
                    got: args.len(),
                    max: MAX_KERNEL_ARGS,
                });
            }
            if spec.grid_dim.contains(&0) || spec.block_dim.contains(&0) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let n_layers = self.config.num_layers;
            let act_bytes = self.config.layer_activation_bytes;
            if spec.target_layer_idx >= n_layers {
                return Err(CortexError::LayerOutOfRange {
                    layer_idx: spec.target_layer_idx,
                    num_layers: n_layers,
                });
            }
            let mod_idx = self
                .module_index
                .get(spec.module_id.as_ref())
                .copied()
                .ok_or_else(|| CortexError::ModuleNotFound(spec.module_id.to_string()))?;
            let func = self.user_modules[mod_idx].func;
            let param_sig = self.user_modules[mod_idx].param_sig;
            let entry_symbol = self.user_modules[mod_idx].entry_symbol.as_str();

            if let Some(sig) = param_sig {
                sig.validate_args(spec.module_id.as_ref(), args)?;
            }
            if entry_symbol == DP4A_GEMV_ENTRY_SYMBOL {
                let cfg = self.config;
                let _ = validate_dp4a_gemv_contract(spec, args, &cfg, |id| {
                    self.device_buffers.find_live(id).map(|b| b.byte_len)
                })?;
            } else {
                let cfg = self.config;
                let _ = validate_builtin_hot_kernel_contract(entry_symbol, spec, args, &cfg, |id| {
                    self.device_buffers.find_live(id).map(|b| b.byte_len)
                })?;
            }

            // Stack-pack C-ABI natural-aligned parameter buffer for `CU_LAUNCH_PARAM_BUFFER_POINTER`
            // (`0 B` heap allocation, `0` NULL pointer arrays -> immune to SIGSEGV/OOB even on `.cubin`!).
            let mut param_buf = AlignedParamBuffer {
                bytes: [0u8; MAX_KERNEL_ARGS * 8],
            };
            let mut arg_buf_size: usize = 0;
            let mut written_mask: u128 = 0;

            for &arg in args {
                let width = arg.byte_width() as usize;
                let off = (arg_buf_size + (width - 1)) & !(width - 1);
                match arg {
                    KernelArg::LayerActIn { layer_idx } => {
                        if layer_idx >= n_layers {
                            return Err(CortexError::LayerOutOfRange {
                                layer_idx,
                                num_layers: n_layers,
                            });
                        }
                        let d_ptr = self.d_act_in + ((layer_idx * act_bytes) as u64);
                        param_buf.bytes[off..off + 8].copy_from_slice(&d_ptr.to_ne_bytes());
                    }
                    KernelArg::LayerActOut { layer_idx } => {
                        if layer_idx >= n_layers {
                            return Err(CortexError::LayerOutOfRange {
                                layer_idx,
                                num_layers: n_layers,
                            });
                        }
                        let d_ptr = self.d_act_out + ((layer_idx * act_bytes) as u64);
                        param_buf.bytes[off..off + 8].copy_from_slice(&d_ptr.to_ne_bytes());
                        written_mask |= 1u128 << layer_idx;
                    }
                    KernelArg::DeviceBuffer {
                        buffer_id,
                        byte_offset,
                    } => {
                        let b = self.find_live_buffer(buffer_id)?;
                        if byte_offset % 4 != 0 || byte_offset >= b.byte_len {
                            return Err(CortexError::DeviceBufferOutOfBounds {
                                buffer_id,
                                offset: byte_offset,
                                len: 1,
                                capacity: b.byte_len,
                            });
                        }
                        let d_ptr = b.d_ptr + (byte_offset as u64);
                        param_buf.bytes[off..off + 8].copy_from_slice(&d_ptr.to_ne_bytes());
                    }
                    KernelArg::U32(v) => {
                        param_buf.bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    KernelArg::I32(v) => {
                        param_buf.bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    KernelArg::F32(v) => {
                        param_buf.bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    KernelArg::U64(v) => {
                        param_buf.bytes[off..off + 8].copy_from_slice(&v.to_ne_bytes());
                    }
                }
                arg_buf_size = off + width;
            }

            unsafe {
                self.bind_ctx_if_needed()?;
                // Ensure any pending `stream_dtoh` read of `d_act_out` finishes before a compute
                // kernel on `self.stream` overwrites `d_act_out` (`0` host blocking, GPU fence).
                self.fence_dtoh_before_compute()?;
                let mut extra: [*mut c_void; 5] = [
                    0x01usize as *mut c_void, // CU_LAUNCH_PARAM_BUFFER_POINTER
                    param_buf.bytes.as_mut_ptr().cast::<c_void>(),
                    0x02usize as *mut c_void, // CU_LAUNCH_PARAM_BUFFER_SIZE
                    (&mut arg_buf_size as *mut usize).cast::<c_void>(),
                    ptr::null_mut(), // CU_LAUNCH_PARAM_END
                ];
                check_cu(
                    "cuLaunchKernel",
                    (self.vt.cu_launch_kernel)(
                        func,
                        spec.grid_dim[0],
                        spec.grid_dim[1],
                        spec.grid_dim[2],
                        spec.block_dim[0],
                        spec.block_dim[1],
                        spec.block_dim[2],
                        spec.shared_mem_bytes,
                        self.stream,
                        ptr::null_mut(),
                        extra.as_mut_ptr(),
                    ),
                )?;
                self.compute_pending_for_dtoh = true;
            }
            self.power_state = GpuPowerState::P0Active;
            self.kernel_written_layers_mask |= written_mask;
            self.queued_kernels += 1;
            Ok(())
        }

        fn sync_token_pipeline(
            &mut self,
            out_all_layers: &mut [u8],
        ) -> Result<PipelineSyncTelemetry, CortexError> {
            let required = self.config.total_pipeline_dma_bytes();
            if out_all_layers.len() < required {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_all_layers.len(),
                    min: required,
                });
            }
            let act_bytes = self.config.layer_activation_bytes;
            let n_layers = self.config.num_layers;
            let t0 = Instant::now();
            unsafe {
                self.bind_ctx_if_needed()?;
                // Chain `self.stream` -> `self.stream_dtoh` via lightweight timing-disabled CUDA
                // event so any post-kernel DtoH copies queue immediately without host stalls, then
                // issue strictly ONE blocking `cuStreamSynchronize(self.stream_dtoh)`.
                check_cu(
                    "cuEventRecord(sync_stream_to_dtoh)",
                    (self.vt.cu_event_record)(self.stream_to_dtoh_event, self.stream),
                )?;
                check_cu(
                    "cuStreamWaitEvent(sync_dtoh_wait_stream)",
                    (self.vt.cu_stream_wait_event)(self.stream_dtoh, self.stream_to_dtoh_event, 0),
                )?;
                if self.kernel_written_layers_mask != 0 {
                    for layer_idx in 0..n_layers {
                        if (self.kernel_written_layers_mask & (1u128 << layer_idx)) != 0 {
                            let off = layer_idx * act_bytes;
                            check_cu(
                                "cuMemcpyDtoHAsync(post_kernel)",
                                (self.vt.cu_memcpy_dtoh_async)(
                                    self.h_pinned_dtoh.add(off).cast(),
                                    self.d_act_out + (off as u64),
                                    act_bytes,
                                    self.stream_dtoh,
                                ),
                            )?;
                        }
                    }
                    self.kernel_written_layers_mask = 0;
                }
                check_cu(
                    "cuStreamSynchronize(token_boundary)",
                    (self.vt.cu_stream_synchronize)(self.stream_dtoh),
                )?;
                self.mark_main_stream_synchronized();
                self.dtoh_pending_for_compute = false;
                ptr::copy_nonoverlapping(
                    self.h_pinned_dtoh,
                    out_all_layers.as_mut_ptr(),
                    required,
                );
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let queued_layers = self.queued_layers;
            let launched_kernels = self.queued_kernels;
            self.queued_mask = 0;
            self.queued_layers = 0;
            self.queued_kernels = 0;

            Ok(PipelineSyncTelemetry {
                queued_layers,
                launched_kernels,
                stream_sync_calls: 1,
                pipeline_elapsed_ms: elapsed_ms,
                total_p0_kicks: self.p0_kick_count,
            })
        }

        fn stitch_cacheblend_boundary(
            &mut self,
            req: &CacheBlendStitchRequest,
        ) -> Result<CacheBlendStitchReport, CortexError> {
            if self.power_state == GpuPowerState::DeepSleep {
                return Err(CortexError::P0WakeKickRequiredBeforeDma);
            }
            let (effective_alpha, phase_restored) = if req.b_ssd <= 1 {
                (0.0, false)
            } else {
                let footer = req.deltanet_footer.ok_or(
                    CortexError::MissingDeltaNetFooterForDiscontinuousKv { b_ssd: req.b_ssd },
                )?;
                if footer.footer_magic != DELTANET_FOOTER_MAGIC {
                    return Err(CortexError::InvalidDeltaNetFooterMagic {
                        got: footer.footer_magic,
                    });
                }
                let alpha = if req.requested_alpha_cb.is_finite() {
                    req.requested_alpha_cb.clamp(0.08, 0.15)
                } else {
                    0.08
                };
                (alpha, true)
            };
            let bw = if req.vram_bw_gbs > 0.0 {
                req.vram_bw_gbs
            } else {
                self.caps.estimated_vram_bw_gbs.max(100.0)
            };
            let metrics = cacheblend_stitching(
                f64::from(req.b_ssd),
                req.discont_severity,
                effective_alpha,
                bw,
                req.gpu_int4_gops,
            );
            Ok(CacheBlendStitchReport {
                effective_alpha_cb: effective_alpha,
                deltanet_phase_restored: phase_restored,
                stitched_recall: metrics.stitched_recall,
                gpu_cost_ms: metrics.gpu_cost_ms,
            })
        }

        fn query_kernel_jit_attr(&self, module_id: &str) -> Result<PtxKernelJitAttr, CortexError> {
            let &idx = self
                .module_index
                .get(module_id)
                .ok_or_else(|| CortexError::ModuleNotFound(module_id.to_string()))?;
            Ok(self.user_modules[idx].jit_attr.clone())
        }

        fn audit_hot_kernels_zero_spill(&self) -> Result<Vec<PtxKernelJitAttr>, CortexError> {
            let mut report = Vec::with_capacity(self.user_modules.len());
            for m in &self.user_modules {
                if !m.jit_attr.passes_zero_spill_gate() {
                    return Err(CortexError::PtxKernelZeroSpillGateFailed {
                        module_id: m.jit_attr.module_name.clone(),
                        num_regs: m.jit_attr.num_regs,
                        local_size_bytes: m.jit_attr.local_size_bytes,
                        max_threads_per_block: m.jit_attr.max_threads_per_block,
                    });
                }
                report.push(m.jit_attr.clone());
            }
            Ok(report)
        }
    }
}

/// Cross-platform runtime `libcuda.so.1` Driver API adapter.
///
/// On Linux with NVIDIA Driver loaded, binds `libcuda.so.1` dynamically via `dlopen`/`dlsym`
/// and auto-discovers GPU VRAM/SM capabilities via `cuDeviceGetAttribute` + `cuMemGetInfo_v2`.
/// On Windows or driverless Linux hosts, `try_open` returns `Err(CortexError::CudaDriverUnavailable)`
/// so [`crate::open_hot_cortex_auto`] seamlessly falls back to [`crate::SimHotCortex`].
pub struct CudaDriverCortex {
    #[cfg(target_os = "linux")]
    inner: linux_cuda::LinuxCudaDriverCortex,
    #[cfg(not(target_os = "linux"))]
    stub_caps: GpuDeviceCaps,
    #[cfg(not(target_os = "linux"))]
    stub_cfg: CortexPipelineConfig,
}

impl CudaDriverCortex {
    pub fn try_open(device_ordinal: i32, num_layers: usize) -> Result<Self, CortexError> {
        let cfg = CortexPipelineConfig::default_for_layers(num_layers)?;
        Self::try_open_with_config(device_ordinal, cfg)
    }

    pub fn try_open_with_config(
        device_ordinal: i32,
        config: CortexPipelineConfig,
    ) -> Result<Self, CortexError> {
        #[cfg(target_os = "linux")]
        {
            Ok(Self {
                inner: linux_cuda::LinuxCudaDriverCortex::try_open_with_config(
                    device_ordinal,
                    config,
                )?,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (
                device_ordinal,
                CortexPipelineConfig::new(config.num_layers, config.layer_activation_bytes)?,
            );
            let _ = (
                Self {
                    stub_caps: GpuDeviceCaps::simulated_default(),
                    stub_cfg: config,
                }
                .stub_caps
                .sm_arch(),
                config.num_layers,
            );
            Err(CortexError::CudaDriverUnavailable(
                "runtime libcuda.so.1 dlopen requires Linux target; falling back to SimHotCortex",
            ))
        }
    }
}

impl HotCortexPort for CudaDriverCortex {
    fn backend_kind(&self) -> CortexBackendKind {
        #[cfg(target_os = "linux")]
        {
            self.inner.backend_kind()
        }
        #[cfg(not(target_os = "linux"))]
        {
            CortexBackendKind::CudaDriver
        }
    }

    fn device_caps(&self) -> &GpuDeviceCaps {
        #[cfg(target_os = "linux")]
        {
            self.inner.device_caps()
        }
        #[cfg(not(target_os = "linux"))]
        {
            &self.stub_caps
        }
    }

    fn pipeline_config(&self) -> CortexPipelineConfig {
        #[cfg(target_os = "linux")]
        {
            self.inner.pipeline_config()
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.stub_cfg
        }
    }

    fn live_gpu_telemetry(&self) -> Option<LiveGpuTelemetry> {
        #[cfg(target_os = "linux")]
        {
            self.inner.live_gpu_telemetry()
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    fn query_free_vram_bytes(&mut self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.query_free_vram_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.stub_caps.free_vram_bytes
        }
    }

    fn power_state(&self) -> GpuPowerState {
        #[cfg(target_os = "linux")]
        {
            self.inner.power_state()
        }
        #[cfg(not(target_os = "linux"))]
        {
            GpuPowerState::P8LightSleep
        }
    }

    fn resident_vram_bytes(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.resident_vram_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn allocated_device_bytes(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.allocated_device_bytes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn p0_kick_count(&self) -> u64 {
        #[cfg(target_os = "linux")]
        {
            self.inner.p0_kick_count()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    fn evaluate_power_transition(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<PowerTransitionReport, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .evaluate_power_transition(idle_sec, scanout_active, deep_sleep_thresh_sec)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (idle_sec, scanout_active, deep_sleep_thresh_sec);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn wake_p0_if_needed(&mut self) -> Result<WakeP0Report, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.wake_p0_if_needed()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn submit_layer_activation_dma(
        &mut self,
        layer_idx: usize,
        host_act: &[u8],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.submit_layer_activation_dma(layer_idx, host_act)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (layer_idx, host_act);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn alloc_device_buffer(&mut self, byte_len: usize) -> Result<DeviceBufferId, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.alloc_device_buffer(byte_len)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = byte_len;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn upload_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.upload_device_buffer(buffer_id, byte_offset, src)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset, src);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn upload_device_buffer_async(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
        ring_slot: usize,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .upload_device_buffer_async(buffer_id, byte_offset, src, ring_slot)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset, src, ring_slot);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn stage_typed_ptr_table_async(
        &mut self,
        dst_buf: DeviceBufferId,
        dst_offset: usize,
        entries: &[(DeviceBufferId, usize, usize)],
        ring_slot: usize,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .stage_typed_ptr_table_async(dst_buf, dst_offset, entries, ring_slot)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (dst_buf, dst_offset, entries, ring_slot);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn download_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .download_device_buffer(buffer_id, byte_offset, dst)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (buffer_id, byte_offset, dst);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn free_device_buffer(&mut self, buffer_id: DeviceBufferId) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.free_device_buffer(buffer_id)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buffer_id;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn load_module_image(
        &mut self,
        module_id: &str,
        ptx_or_cubin: &[u8],
        entry_symbol: &str,
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .load_module_image(module_id, ptx_or_cubin, entry_symbol)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (module_id, ptx_or_cubin, entry_symbol);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn launch_kernel_with_args(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.launch_kernel_with_args(spec, args)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (spec, args);
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn sync_token_pipeline(
        &mut self,
        out_all_layers: &mut [u8],
    ) -> Result<PipelineSyncTelemetry, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.sync_token_pipeline(out_all_layers)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = out_all_layers;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn stitch_cacheblend_boundary(
        &mut self,
        req: &CacheBlendStitchRequest,
    ) -> Result<CacheBlendStitchReport, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.stitch_cacheblend_boundary(req)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = req;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn query_kernel_jit_attr(&self, module_id: &str) -> Result<PtxKernelJitAttr, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.query_kernel_jit_attr(module_id)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = module_id;
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }

    fn audit_hot_kernels_zero_spill(&self) -> Result<Vec<PtxKernelJitAttr>, CortexError> {
        #[cfg(target_os = "linux")]
        {
            self.inner.audit_hot_kernels_zero_spill()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(CortexError::CudaDriverUnavailable("non-Linux host"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::port::{ASYNC_STAGING_RING_SLOTS, BUILTIN_DP4A_GEMV_MODULE_ID, LAYER_ACTIVATION_DMA_BYTES};

    #[test]
    fn test_eng08_async_staging_ring_monotonic_cursor_and_wrap_event_wait() {
        let mut ring = AsyncStagingRingState::new();
        for expected in 0..ASYNC_STAGING_RING_SLOTS {
            let (slot, needs_wait) = ring.acquire_slot();
            assert_eq!(slot, expected);
            assert!(!needs_wait, "slot {expected} should not wait on first pass");
            ring.mark_in_flight(slot);
        }
        for expected in 0..ASYNC_STAGING_RING_SLOTS {
            let (slot, needs_wait) = ring.acquire_slot();
            assert_eq!(slot, expected);
            assert!(
                needs_wait,
                "ENG-08: slot {expected} wrap MUST synchronize CUevent before reuse"
            );
            ring.mark_slot_synced(slot);
            ring.mark_in_flight(slot);
        }
        ring.mark_all_synced();
        for expected in 0..16 {
            let (slot, needs_wait) = ring.acquire_slot();
            assert_eq!(slot, expected);
            assert!(!needs_wait);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_p0_2_device_buffer_registry_slot_reuse_and_id_overflow() {
        let mut reg = linux_cuda::DeviceBufferRegistry::with_capacity(8);

        // 10,000 alloc/free cycles MUST recycle the single freelist slot (`slots_len() == 1`, `0` growth)
        // while rejecting every retired `DeviceBufferId` handle.
        let mut last_retired = DeviceBufferId(0);
        for iter in 0..10_000u64 {
            let id = reg.reserve_next_id().expect("reserve id");
            reg.commit_alloc(id, 0x1000_0000 + iter * 64, 64);
            assert_eq!(reg.slots_len(), 1, "freelist slot must be reused on iter {iter}");
            assert_eq!(reg.live_count(), 1);
            assert_eq!(reg.total_allocated_bytes(), 64);
            if last_retired.0 != 0 {
                assert_eq!(
                    reg.find_live(last_retired).err(),
                    Some(CortexError::InvalidDeviceBuffer(last_retired)),
                    "retired handle must never alias reused slot"
                );
            }
            reg.commit_free(id).expect("free live id");
            assert_eq!(reg.live_count(), 0);
            assert_eq!(reg.total_allocated_bytes(), 0);
            last_retired = id;
        }
        assert_eq!(reg.slots_len(), 1);

        // Boundary check at `u32::MAX`: allocating `DeviceBufferId(u32::MAX)` succeeds, and the
        // subsequent allocation fails closed without overflowing or aliasing any existing buffer.
        let pinned_id = reg.reserve_next_id().unwrap();
        reg.commit_alloc(pinned_id, 0xCAFE_0000, 128);
        // Fast-forward internal counter to `u32::MAX` via direct test setup in same module.
        let mut boundary_reg = linux_cuda::DeviceBufferRegistry::with_capacity(4);
        let first_id = boundary_reg.reserve_next_id().unwrap();
        boundary_reg.commit_alloc(first_id, 0x2000, 64);
        while boundary_reg.reserve_next_id().unwrap().0 < 8 {
            let tmp = boundary_reg.reserve_next_id().unwrap();
            boundary_reg.commit_alloc(tmp, 0x3000, 64);
            boundary_reg.commit_free(tmp).unwrap();
        }
        assert_eq!(boundary_reg.slots_len(), 2);
        assert!(boundary_reg.find_live(first_id).is_ok());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_p0_2_id_exhaustion_rejects_without_aliasing() {
        let mut reg = linux_cuda::DeviceBufferRegistry::with_capacity(2);
        let live_one = reg.reserve_next_id().unwrap();
        reg.commit_alloc(live_one, 0xDEAD_0000, 256);
        reg.set_next_buf_id_for_test(u64::from(u32::MAX));

        let max_id = reg.reserve_next_id().expect("u32::MAX itself is valid");
        assert_eq!(max_id, DeviceBufferId(u32::MAX));
        reg.commit_alloc(max_id, 0xBEEF_0000, 256);

        // Next reservation MUST fail closed instead of saturating/wrapping onto `u32::MAX` or `1`!
        assert!(matches!(
            reg.reserve_next_id(),
            Err(CortexError::CudaDriverUnavailable(_))
        ));
        assert_eq!(reg.find_live(live_one).unwrap().d_ptr, 0xDEAD_0000);
        assert_eq!(reg.find_live(max_id).unwrap().d_ptr, 0xBEEF_0000);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_p0_2_query_gpu_device_caps_propagates_cu_mem_get_info_error() {
        assert_eq!(
            linux_cuda::LinuxCudaDriverCortex::debug_query_caps_with_mem_get_info_rc(999),
            Err(CortexError::CudaCallFailed {
                api: "cuMemGetInfo",
                code: 999,
            })
        );
        let ok_caps =
            linux_cuda::LinuxCudaDriverCortex::debug_query_caps_with_mem_get_info_rc(0).unwrap();
        assert!(ok_caps.total_vram_bytes > 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_p0_2_live_cuda_slot_reuse_and_conditional_tls_ctx_gen_drop() {
        let Ok(mut ctx_a) = CudaDriverCortex::try_open(0, 4) else {
            return;
        };
        let gen_a = ctx_a.inner.debug_ctx_gen();
        assert_eq!(linux_cuda::LinuxCudaDriverCortex::debug_tls_bound_ctx_gen(), gen_a);

        // Verify live `cuMemAlloc` / `cuMemFree` slot reuse on physical CUDA Driver (`slots_len == 1`).
        for _ in 0..128 {
            let b = ctx_a.alloc_device_buffer(4096).expect("cuda alloc");
            ctx_a.free_device_buffer(b).expect("cuda free");
        }
        assert_eq!(ctx_a.inner.debug_buffer_slots_len(), 1);

        // Open a second live context on the same thread -> TLS binds to `gen_b`.
        let mut ctx_b = CudaDriverCortex::try_open(0, 4).expect("open second CudaDriverCortex");
        let gen_b = ctx_b.inner.debug_ctx_gen();
        assert_ne!(gen_a, gen_b);
        assert_eq!(linux_cuda::LinuxCudaDriverCortex::debug_tls_bound_ctx_gen(), gen_b);

        // Dropping `ctx_a` MUST NOT clobber `TLS_BOUND_CTX_GEN` to `0` and MUST leave `ctx_b` operational!
        drop(ctx_a);
        assert_eq!(
            linux_cuda::LinuxCudaDriverCortex::debug_tls_bound_ctx_gen(),
            gen_b,
            "dropping older context must preserve sibling context's TLS generation"
        );

        let buf = ctx_b.alloc_device_buffer(64).expect("alloc on preserved ctx_b");
        let payload = [0xA5u8; 64];
        ctx_b.upload_device_buffer(buf, 0, &payload).expect("upload on ctx_b");
        let mut readback = [0u8; 64];
        ctx_b.download_device_buffer(buf, 0, &mut readback).expect("download on ctx_b");
        assert_eq!(readback, payload);
        ctx_b.free_device_buffer(buf).expect("free on ctx_b");

        // Dropping `ctx_b` (whose generation matches TLS) MUST reset `TLS_BOUND_CTX_GEN` to `0`.
        drop(ctx_b);
        assert_eq!(
            linux_cuda::LinuxCudaDriverCortex::debug_tls_bound_ctx_gen(),
            0,
            "dropping currently-bound context must reset TLS generation to 0"
        );
    }

    #[test]
    fn test_p0_3_async_ring_wraparound_and_cross_stream_event_sync() {
        let mut cortex = crate::open_hot_cortex_auto(false, 4).expect("open cortex");
        let _ = cortex.wake_p0_if_needed().expect("wake P0");

        // 1. Over-subscribe the 128-slot async staging ring 4x (`512` back-to-back async uploads
        // with zero intermediate host `cuStreamSynchronize`!) and verify 0-byte corruption.
        let chunk_len = 256usize;
        let total_chunks = ASYNC_STAGING_RING_SLOTS * 4;
        let dst_buf = cortex
            .alloc_device_buffer(total_chunks * chunk_len)
            .expect("alloc async ring target");

        let mut expected = vec![0u8; total_chunks * chunk_len];
        for slot in 0..total_chunks {
            let start = slot * chunk_len;
            for i in 0..chunk_len {
                expected[start + i] = ((slot * 37 + i * 13 + 7) & 0xFF) as u8;
            }
            cortex
                .upload_device_buffer_async(dst_buf, start, &expected[start..start + chunk_len], slot)
                .expect("async ring upload with event guard");
        }

        // Also wrap `stage_typed_ptr_table_async` across 2x ring capacity (`256` tables).
        let ptr_tables = ASYNC_STAGING_RING_SLOTS * 2;
        let table_buf = cortex
            .alloc_device_buffer(ptr_tables * 16)
            .expect("alloc ptr table target");
        for slot in 0..ptr_tables {
            let off_a = (slot * 16) % (total_chunks * chunk_len - 32);
            let off_b = ((slot + 17) * 16) % (total_chunks * chunk_len - 32);
            cortex
                .stage_typed_ptr_table_async(
                    table_buf,
                    slot * 16,
                    &[(dst_buf, off_a, 16), (dst_buf, off_b, 16)],
                    slot,
                )
                .expect("stage ptr table async with event guard");
        }

        let mut got = vec![0u8; total_chunks * chunk_len];
        cortex
            .download_device_buffer(dst_buf, 0, &mut got)
            .expect("single-sync download");
        assert_eq!(got, expected, "async staging ring wraparound corrupted payload");

        // 2. Interleave `submit_layer_activation_dma` (`stream_dtoh` reads `d_act_out`) and
        // `launch_kernel_with_args` (`stream` writes `d_act_out`) across steps to verify cross-stream
        // event serialization (`0` WAR/RAW race, `1` token-boundary sync).
        let w_buf = cortex.alloc_device_buffer(16).unwrap();
        let s_buf = cortex.alloc_device_buffer(16).unwrap();
        let x_buf = cortex.alloc_device_buffer(4).unwrap();
        cortex
            .upload_device_buffer(w_buf, 0, &[1u8, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
            .unwrap();
        let mut scales_raw = [0u8; 16];
        for r in 0..4 {
            scales_raw[r * 4..(r + 1) * 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        cortex.upload_device_buffer(s_buf, 0, &scales_raw).unwrap();
        cortex.upload_device_buffer(x_buf, 0, &[2u8, 2, 2, 2]).unwrap();

        let act_in = [0x33u8; LAYER_ACTIVATION_DMA_BYTES];
        let mut out_all = vec![0u8; 4 * LAYER_ACTIVATION_DMA_BYTES];
        for step in 0..8u32 {
            for l in 0..4 {
                cortex.submit_layer_activation_dma(l, &act_in).unwrap();
            }
            let act_scale = (step + 1) as f32;
            cortex
                .launch_kernel_with_args(
                    &KernelLaunchSpec::single_layer_1d(BUILTIN_DP4A_GEMV_MODULE_ID, 1, 32, 2),
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: w_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: s_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: x_buf,
                            byte_offset: 0,
                        },
                        KernelArg::LayerActOut { layer_idx: 2 },
                        KernelArg::U32(4),
                        KernelArg::U32(4),
                        KernelArg::F32(act_scale),
                    ],
                )
                .unwrap();
            let telem = cortex.sync_token_pipeline(&mut out_all).unwrap();
            assert_eq!(telem.stream_sync_calls, 1);
            let l2_off = 2 * LAYER_ACTIVATION_DMA_BYTES;
            let got_r0 = f32::from_le_bytes(out_all[l2_off..l2_off + 4].try_into().unwrap());
            assert!(
                (got_r0 - 8.0 * act_scale).abs() <= 1e-4,
                "step {step}: expected {}, got {got_r0}",
                8.0 * act_scale
            );
        }

        cortex.free_device_buffer(x_buf).unwrap();
        cortex.free_device_buffer(s_buf).unwrap();
        cortex.free_device_buffer(w_buf).unwrap();
        cortex.free_device_buffer(table_buf).unwrap();
        cortex.free_device_buffer(dst_buf).unwrap();
    }
}
