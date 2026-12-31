// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Quarantined aligned memory arena (`64 B` cacheline / `2 MiB` HugePage alignment) with
//! unprivileged Linux `madvise(MADV_HUGEPAGE / MADV_DONTNEED)` integration and RAII `Drop`.
//!
//! `unsafe` is strictly isolated to this module (`simd_avx2.rs` and `simd_avx512.rs` for SIMD).

#![allow(unsafe_code)]

use core::fmt;
use core::ptr::NonNull;
use std::alloc::{alloc_zeroed, dealloc, Layout};

/// `64 B` (`AVX-512`) cacheline alignment.
pub const CACHELINE_ALIGN: usize = 64;
/// `2 MiB` HugePage alignment matching canonical `DHSLAB02` (`SUPERSLAB_ALIGN_BYTES`).
pub const HUGEPAGE_ALIGN: usize = 2 * 1024 * 1024;

#[cfg(target_os = "linux")]
const LINUX_MADV_DONTNEED: i32 = 4;
#[cfg(target_os = "linux")]
const LINUX_MADV_HUGEPAGE: i32 = 14;
#[cfg(target_os = "linux")]
const LINUX_POSIX_FADV_DONTNEED: i32 = 4;
#[cfg(target_os = "linux")]
const LINUX_PROT_NONE: i32 = 0x0;
#[cfg(target_os = "linux")]
const LINUX_PROT_READ: i32 = 0x1;
#[cfg(target_os = "linux")]
const LINUX_PROT_READ_WRITE: i32 = 0x1 | 0x2;
#[cfg(target_os = "linux")]
const LINUX_MAP_SHARED: i32 = 0x01;
#[cfg(target_os = "linux")]
const LINUX_MAP_FIXED: i32 = 0x10;
#[cfg(target_os = "linux")]
const LINUX_MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
#[cfg(target_os = "linux")]
const LINUX_SC_PAGESIZE: i32 = 30;
#[cfg(target_os = "linux")]
const LINUX_PRIO_PROCESS: i32 = 0;

#[cfg(target_os = "linux")]
#[repr(C)]
struct LinuxStatFs {
    f_type: core::ffi::c_long,
    _pad: [u64; 31],
}

#[cfg(target_os = "linux")]
const LINUX_TMPFS_MAGIC: u64 = 0x0102_1994;
#[cfg(target_os = "linux")]
const LINUX_RAMFS_MAGIC: u64 = 0x8584_58f6;
#[cfg(target_os = "linux")]
const LINUX_BTRFS_MAGIC: u64 = saebyeok_contract::LINUX_BTRFS_SUPER_MAGIC;
#[cfg(target_os = "linux")]
const LINUX_EXT4_MAGIC: u64 = 0x0000_EF53;
#[cfg(target_os = "linux")]
const LINUX_XFS_MAGIC: u64 = 0x5846_5342;
#[cfg(target_os = "linux")]
const LINUX_OVERLAYFS_MAGIC: u64 = 0x794C_7630;
#[cfg(target_os = "linux")]
const LINUX_FS_NOCOW_FLAG: core::ffi::c_long =
    saebyeok_contract::LINUX_FS_NOCOW_FL as core::ffi::c_long;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const LINUX_FS_IOC_GETFLAGS: core::ffi::c_ulong = 0x8008_6601;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const LINUX_FS_IOC_SETFLAGS: core::ffi::c_ulong = 0x4008_6602;
#[cfg(all(target_os = "linux", target_pointer_width = "32"))]
const LINUX_FS_IOC_GETFLAGS: core::ffi::c_ulong = 0x8004_6601;
#[cfg(all(target_os = "linux", target_pointer_width = "32"))]
const LINUX_FS_IOC_SETFLAGS: core::ffi::c_ulong = 0x4004_6602;
#[cfg(target_os = "linux")]
const LINUX_O_RDWR_FLAG: core::ffi::c_int = 2;
#[cfg(target_os = "linux")]
const LINUX_O_DSYNC_FLAG: core::ffi::c_int = 0x1000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const LINUX_O_DIRECT_FLAG: core::ffi::c_int = 0x10000;
#[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
const LINUX_O_DIRECT_FLAG: core::ffi::c_int = 0x4000;
#[cfg(target_os = "linux")]
const LINUX_O_CLOEXEC_FLAG: core::ffi::c_int = 0x80000;

/// Reserved OS + runtime DDR headroom (`6 GiB`) subtracted from `/proc/meminfo` `MemAvailable`
/// when computing the default warm DDR5 page-cache budget for `DHSLAB02` loads and hot-swaps.
pub const DEFAULT_SLAB_PAGE_CACHE_HEADROOM_BYTES: usize = 6 * 1024 * 1024 * 1024;

#[cfg(target_os = "linux")]
extern "C" {
    fn open(pathname: *const core::ffi::c_char, flags: core::ffi::c_int, ...) -> core::ffi::c_int;
    fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
    fn ioctl(fd: core::ffi::c_int, request: core::ffi::c_ulong, ...) -> core::ffi::c_int;
    fn fallocate(
        fd: core::ffi::c_int,
        mode: core::ffi::c_int,
        offset: i64,
        len: i64,
    ) -> core::ffi::c_int;
    fn gettid() -> core::ffi::c_int;
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    fn posix_fadvise(
        fd: core::ffi::c_int,
        offset: i64,
        len: i64,
        advice: core::ffi::c_int,
    ) -> core::ffi::c_int;
    fn sched_getaffinity(
        pid: core::ffi::c_int,
        cpusetsize: usize,
        mask: *mut u8,
    ) -> core::ffi::c_int;
    fn sched_setaffinity(
        pid: core::ffi::c_int,
        cpusetsize: usize,
        mask: *const u8,
    ) -> core::ffi::c_int;
    fn getpriority(
        which: core::ffi::c_int,
        who: core::ffi::c_uint,
    ) -> core::ffi::c_int;
    fn setpriority(
        which: core::ffi::c_int,
        who: core::ffi::c_uint,
        prio: core::ffi::c_int,
    ) -> core::ffi::c_int;
    fn __errno_location() -> *mut core::ffi::c_int;
    fn sysconf(name: i32) -> core::ffi::c_long;
    fn fstatfs(fd: i32, buf: *mut LinuxStatFs) -> i32;
}

#[cfg(target_os = "linux")]
#[inline]
fn linux_os_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and takes no pointers.
    let ps = unsafe { sysconf(LINUX_SC_PAGESIZE) };
    if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096
    }
}

/// Read process-wide `AnonHugePages` (`kB`) from `/proc/self/smaps_rollup` on Linux (`None` elsewhere).
#[must_use]
pub fn read_linux_anon_hugepages_kb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/smaps_rollup").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("AnonHugePages:") {
                let num = rest.trim().strip_suffix("kB")?.trim();
                return num.parse::<u64>().ok();
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Read system-wide `MemAvailable` in bytes from `/proc/meminfo` on Linux using a stack buffer
/// (`0 B` heap allocation; returns `None` on non-Linux or if `/proc/meminfo` is unavailable).
#[must_use]
pub fn read_linux_mem_available_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/proc/meminfo").ok()?;
        let mut buf = [0u8; 4096];
        let n = f.read(&mut buf).ok()?;
        let text = core::str::from_utf8(&buf[..n]).ok().or_else(|| {
            // Trim to last newline if 4096 cut mid-line.
            let end = buf[..n].iter().rposition(|&b| b == b'\n')?;
            core::str::from_utf8(&buf[..end]).ok()
        })?;
        parse_mem_available_bytes_from_meminfo(text)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = parse_mem_available_bytes_from_meminfo;
        None
    }
}

#[inline]
fn parse_mem_available_bytes_from_meminfo(text: &str) -> Option<usize> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let trimmed = rest.trim();
            let num_str = trimmed.strip_suffix("kB").unwrap_or(trimmed).trim();
            let kb = num_str.parse::<u64>().ok()?;
            let bytes = kb.checked_mul(1024)?;
            return usize::try_from(bytes).ok();
        }
    }
    None
}

/// Compute the default warm DDR5 page-cache budget (`MemAvailable - 6 GiB` headroom) on Linux so
/// `23 GiB` `DHSLAB02` cold-expert images stay warm in kernel page cache on `32 GiB+` hosts
/// instead of being unconditionally evicted to NVMe.
#[must_use]
pub fn recommended_linux_slab_warm_budget_bytes() -> Option<usize> {
    read_linux_mem_available_bytes()
        .map(|avail| avail.saturating_sub(DEFAULT_SLAB_PAGE_CACHE_HEADROOM_BYTES))
}

/// Read per-VMA `AnonHugePages` (`kB`) from `/proc/self/smaps` for the exact VMA containing `addr`
/// (`None` on non-Linux or if `addr` is unmapped). Thread-isolated against concurrent arena drops.
#[must_use]
pub fn read_linux_vma_anon_hugepages_kb(addr: usize) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/smaps").ok()?;
        let mut in_target_vma = false;
        for line in text.lines() {
            let first = line.as_bytes().first().copied().unwrap_or(b' ');
            if first.is_ascii_hexdigit() && line.contains('-') {
                if in_target_vma {
                    return Some(0);
                }
                if let Some((range, _)) = line.split_once(' ') {
                    if let Some((s_hex, e_hex)) = range.split_once('-') {
                        if let (Ok(start), Ok(end)) = (
                            usize::from_str_radix(s_hex, 16),
                            usize::from_str_radix(e_hex, 16),
                        ) {
                            if addr >= start && addr < end {
                                in_target_vma = true;
                            }
                        }
                    }
                }
            } else if in_target_vma {
                if let Some(rest) = line.strip_prefix("AnonHugePages:") {
                    let num = rest.trim().strip_suffix("kB")?.trim();
                    return num.parse::<u64>().ok();
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = addr;
        None
    }
}

/// Errors returned during arena allocation, file mapping, or bounds-checked writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaError {
    InvalidAlignment { align: usize },
    InvalidLayout { len: usize, align: usize },
    AllocationFailed { len: usize, align: usize },
    OutOfBounds { offset: usize, src_len: usize, capacity: usize },
    FileMapFailed { path: String, reason: String },
    MadviseFailed { errno: i32 },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAlignment { align } => {
                write!(f, "invalid arena alignment {align} (must be power of two >= 64)")
            }
            Self::InvalidLayout { len, align } => {
                write!(f, "invalid arena layout (len={len}, align={align})")
            }
            Self::AllocationFailed { len, align } => {
                write!(f, "failed to allocate aligned arena (len={len}, align={align})")
            }
            Self::OutOfBounds {
                offset,
                src_len,
                capacity,
            } => {
                write!(
                    f,
                    "arena copy out of bounds (offset={offset}, src_len={src_len}, capacity={capacity})"
                )
            }
            Self::FileMapFailed { path, reason } => {
                write!(f, "failed to map read-only file '{path}': {reason}")
            }
            Self::MadviseFailed { errno } => {
                write!(f, "page reclamation advisory failed (errno={errno})")
            }
        }
    }
}

impl std::error::Error for ArenaError {}

/// Pre-allocated, alignment-guaranteed byte arena with deterministic RAII `Drop`.
///
/// On Linux (`Ubuntu 24.04.5+`), `new_hugepage_aligned` automatically advises transparent `2 MiB`
/// PMD backing via unprivileged `madvise(MADV_HUGEPAGE)` without requiring root `MAP_HUGETLB`.
pub struct AlignedArena {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
    layout: Option<Layout>,
    #[cfg(target_os = "linux")]
    mmap_len: usize,
    hugepage_advised: bool,
}

// SAFETY: `AlignedArena` uniquely owns its heap/mmap allocation, identical to `Box<[u8]>`.
unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    /// Allocate a zero-initialized buffer of `len` bytes aligned to `align` (`align >= 64`, power of 2).
    ///
    /// On Linux with `align >= HUGEPAGE_ALIGN`, maps an exact `2 MiB`-aligned anonymous VMA via
    /// `mmap`, sets `MADV_HUGEPAGE` **before** first page touch, and pre-faults zeroed `2 MiB` PMD
    /// `AnonHugePages` synchronously (`0` `4 KiB` first-touch fragmentation, `0` `glibc` `brk` reuse).
    pub fn new_zeroed(len: usize, align: usize) -> Result<Self, ArenaError> {
        if !align.is_power_of_two() || align < CACHELINE_ALIGN {
            return Err(ArenaError::InvalidAlignment { align });
        }
        if len == 0 {
            let dangling =
                NonNull::new(align as *mut u8).ok_or(ArenaError::InvalidAlignment { align })?;
            return Ok(Self {
                ptr: dangling,
                len: 0,
                align,
                layout: None,
                #[cfg(target_os = "linux")]
                mmap_len: 0,
                hugepage_advised: false,
            });
        }

        #[cfg(target_os = "linux")]
        if align >= HUGEPAGE_ALIGN {
            let mapped_len = len
                .checked_add(align - 1)
                .ok_or(ArenaError::InvalidLayout { len, align })?
                & !(align - 1);
            let over_len = mapped_len
                .checked_add(align)
                .ok_or(ArenaError::InvalidLayout { len, align })?;
            if over_len > (isize::MAX as usize) {
                return Err(ArenaError::InvalidLayout { len, align });
            }
            // SAFETY: Anonymous private mapping; leading/trailing unaligned spans are trimmed via
            // checked `munmap`, `madvise(MADV_HUGEPAGE)` is issued before first touch, and `[0..len]` is zeroed.
            unsafe {
                let raw = mmap(
                    core::ptr::null_mut(),
                    over_len,
                    LINUX_PROT_READ_WRITE,
                    LINUX_MAP_PRIVATE_ANON,
                    -1,
                    0,
                );
                if raw.is_null() || (raw as isize) == -1 {
                    return Err(ArenaError::AllocationFailed { len, align });
                }
                let raw_addr = raw as usize;
                let aligned_addr = (raw_addr + (align - 1)) & !(align - 1);
                let prefix = aligned_addr - raw_addr;
                if prefix > 0 && munmap(raw, prefix) != 0 {
                    let _ = munmap(raw, over_len);
                    return Err(ArenaError::AllocationFailed { len, align });
                }
                let suffix = over_len - prefix - mapped_len;
                if suffix > 0
                    && munmap((aligned_addr + mapped_len) as *mut core::ffi::c_void, suffix) != 0
                {
                    let _ = munmap(aligned_addr as *mut core::ffi::c_void, mapped_len + suffix);
                    return Err(ArenaError::AllocationFailed { len, align });
                }
                let aligned_void = aligned_addr as *mut core::ffi::c_void;
                let advised = madvise(aligned_void, mapped_len, LINUX_MADV_HUGEPAGE) == 0;
                core::ptr::write_bytes(aligned_addr as *mut u8, 0, len);
                let ptr = NonNull::new(aligned_addr as *mut u8)
                    .ok_or(ArenaError::AllocationFailed { len, align })?;
                return Ok(Self {
                    ptr,
                    len,
                    align,
                    layout: None,
                    mmap_len: mapped_len,
                    hugepage_advised: advised,
                });
            }
        }

        let layout = Layout::from_size_align(len, align)
            .map_err(|_| ArenaError::InvalidLayout { len, align })?;
        // SAFETY: `layout.size() > 0` and `layout.align()` is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(ArenaError::AllocationFailed { len, align })?;
        let mut arena = Self {
            ptr,
            len,
            align,
            layout: Some(layout),
            #[cfg(target_os = "linux")]
            mmap_len: 0,
            hugepage_advised: false,
        };
        if align >= HUGEPAGE_ALIGN {
            arena.hugepage_advised = arena.advise_hugepage();
        }
        Ok(arena)
    }

    /// Allocate a `64 B`-aligned zeroed arena.
    pub fn new_cacheline_aligned(len: usize) -> Result<Self, ArenaError> {
        Self::new_zeroed(len, CACHELINE_ALIGN)
    }

    /// Allocate a `2 MiB`-aligned zeroed arena for `DHSLAB02` SuperSlab residency.
    pub fn new_hugepage_aligned(len: usize) -> Result<Self, ArenaError> {
        Self::new_zeroed(len, HUGEPAGE_ALIGN)
    }

    /// Advise `MADV_HUGEPAGE` on Linux (`true` if kernel accepted advice, `false` on non-Linux).
    pub fn advise_hugepage(&mut self) -> bool {
        if self.len == 0 || self.align < HUGEPAGE_ALIGN {
            return false;
        }
        #[cfg(target_os = "linux")]
        {
            let page_sz = linux_os_page_size();
            let advise_len = self.len & !(page_sz - 1);
            if advise_len == 0 {
                return false;
            }
            // SAFETY: `self.ptr` is 2 MiB-aligned (>= OS page size) and valid for `advise_len` bytes.
            let rc = unsafe {
                madvise(
                    self.ptr.as_ptr().cast::<core::ffi::c_void>(),
                    advise_len,
                    LINUX_MADV_HUGEPAGE,
                )
            };
            rc == 0
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Instant `< 16 GiB` `Elastic` PSI memory reclamation (`MADV_DONTNEED` on `4 KiB`-aligned range).
    pub fn advise_dontneed_range(&mut self, offset: usize, len: usize) -> Result<bool, ArenaError> {
        let end = offset.checked_add(len).ok_or(ArenaError::OutOfBounds {
            offset,
            src_len: len,
            capacity: self.len,
        })?;
        if end > self.len {
            return Err(ArenaError::OutOfBounds {
                offset,
                src_len: len,
                capacity: self.len,
            });
        }
        if len == 0 {
            return Ok(false);
        }
        #[cfg(target_os = "linux")]
        {
            let page_sz = linux_os_page_size();
            let addr = unsafe { self.ptr.as_ptr().add(offset) };
            if self.mmap_len > 0 && (addr as usize) % page_sz == 0 && len % page_sz == 0 {
                // SAFETY: `self` owns an isolated `mmap` VMA; `addr` and `len` are OS-page-aligned within `[0..self.len]`.
                let rc = unsafe {
                    madvise(
                        addr.cast::<core::ffi::c_void>(),
                        len,
                        LINUX_MADV_DONTNEED,
                    )
                };
                if rc == 0 {
                    return Ok(true);
                }
            }
            self.as_mut_slice()[offset..end].fill(0);
            Ok(false)
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.as_mut_slice()[offset..end].fill(0);
            Ok(false)
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn align(&self) -> usize {
        self.align
    }

    #[must_use]
    pub const fn hugepage_advised(&self) -> bool {
        self.hugepage_advised
    }

    #[must_use]
    pub fn as_ptr_addr(&self) -> usize {
        self.ptr.as_ptr() as usize
    }

    #[must_use]
    pub fn is_aligned_to(&self, align: usize) -> bool {
        align.is_power_of_two() && (self.as_ptr_addr() & (align - 1)) == 0
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized bytes for the lifetime of `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` initialized bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Bounds-checked copy into `self[offset..offset + src.len()]` with zero heap allocation.
    pub fn copy_from_slice_at(&mut self, offset: usize, src: &[u8]) -> Result<(), ArenaError> {
        let end = offset.checked_add(src.len()).ok_or(ArenaError::OutOfBounds {
            offset,
            src_len: src.len(),
            capacity: self.len,
        })?;
        if end > self.len {
            return Err(ArenaError::OutOfBounds {
                offset,
                src_len: src.len(),
                capacity: self.len,
            });
        }
        self.as_mut_slice()[offset..end].copy_from_slice(src);
        Ok(())
    }

    /// Overwrite the entire arena with zeros in place.
    pub fn zero_fill(&mut self) {
        self.as_mut_slice().fill(0);
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mmap_len > 0 {
            // SAFETY: `self.ptr` and `self.mmap_len` own the trimmed anonymous VMA from `mmap`.
            unsafe {
                let _ = munmap(
                    self.ptr.as_ptr().cast::<core::ffi::c_void>(),
                    self.mmap_len,
                );
            }
            return;
        }
        if let Some(layout) = self.layout.take() {
            // SAFETY: `self.ptr` was allocated by `alloc_zeroed(layout)` and has not been freed.
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

impl fmt::Debug for AlignedArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedArena")
            .field("addr", &format_args!("0x{:x}", self.as_ptr_addr()))
            .field("len", &self.len)
            .field("align", &self.align)
            .field("hugepage_advised", &self.hugepage_advised)
            .finish()
    }
}

/// Active kernel/fallback backend used by [`DirectArenaReader`] and [`DirectArenaWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectIoBackendKind {
    /// Native Linux `io_uring` (`SYS_io_uring_setup` / `SYS_io_uring_enter`, `IORING_OP_READ` / `IORING_OP_WRITE`).
    LinuxKernelIoUring,
    /// Safe cross-platform positioned file I/O (Windows, CI, or `io_uring`-restricted sandbox).
    SafeFileFallback,
}

/// One asynchronous read request into a pre-allocated [`AlignedArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectReadReq {
    pub file_offset: u64,
    pub arena_offset: usize,
    pub byte_len: usize,
}

/// One asynchronous write request from a pre-allocated [`AlignedArena`] onto raw block/file media.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectWriteReq {
    pub file_offset: u64,
    pub arena_offset: usize,
    pub byte_len: usize,
}

/// Telemetry emitted by [`DirectArenaReader::read_batch_into_arena`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectBatchReadTelemetry {
    pub backend: DirectIoBackendKind,
    pub o_direct_active: bool,
    pub submitted_sqes: u32,
    pub completed_cqes: u32,
    pub total_bytes_read: usize,
    pub elapsed_ms: f64,
}

/// Telemetry emitted by [`DirectArenaWriter::write_batch_from_arena`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectBatchWriteTelemetry {
    pub backend: DirectIoBackendKind,
    pub o_direct_active: bool,
    pub dsync_active: bool,
    pub submitted_sqes: u32,
    pub completed_cqes: u32,
    pub total_bytes_written: usize,
    pub elapsed_ms: f64,
}

/// Maximum `io_uring` / `DirectArenaReader` / `DirectArenaWriter` queue depth (`128` SQEs).
pub const MAX_DIRECT_IO_QUEUE_DEPTH: u32 = 128;

/// Maximum bytes permitted in a single `DirectReadReq` or `DirectWriteReq` (`1 GiB`, strictly
/// `< i32::MAX` and Linux `MAX_RW_COUNT = 0x7fff_f000` so `u32` SQE lengths and `i32` CQE results never truncate).
pub const MAX_DIRECT_READ_BYTES: usize = 0x4000_0000;

/// Fail-closed errors emitted by [`DirectArenaReader`] and [`DirectArenaWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectIoError {
    InvalidQueueDepth { depth: u32 },
    InvalidBlockAlignment { align: usize },
    EmptyBatchOrExceedsDepth { count: usize, max_depth: usize },
    RequestTooLarge { byte_len: usize, max_bytes: usize },
    UnalignedRequest {
        file_offset: u64,
        arena_addr: usize,
        byte_len: usize,
        align: usize,
    },
    ArenaOutOfBounds {
        arena_offset: usize,
        byte_len: usize,
        capacity: usize,
    },
    FileOffsetOverflow {
        file_offset: u64,
        byte_len: usize,
    },
    OverlappingArenaRanges,
    OverlappingFileRanges,
    RingPoisoned,
    CorruptCqeUserData { got: u64 },
    OpenFailed { path: String, errno: i32 },
    IoUringSetupFailed { errno: i32 },
    IoUringEnterFailed { errno: i32 },
    ShortOrFailedRead { req_idx: usize, res: i32, expected: usize },
    ShortOrFailedWrite { req_idx: usize, res: i32, expected: usize },
    DsyncFailed { errno: i32 },
}

impl fmt::Display for DirectIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQueueDepth { depth } => {
                write!(
                    f,
                    "io_uring queue depth {depth} must be in 1..={MAX_DIRECT_IO_QUEUE_DEPTH}"
                )
            }
            Self::InvalidBlockAlignment { align } => {
                write!(f, "direct I/O block alignment {align} must be power-of-two >= 512")
            }
            Self::EmptyBatchOrExceedsDepth { count, max_depth } => {
                write!(f, "batch I/O count {count} must be in 1..={max_depth}")
            }
            Self::RequestTooLarge {
                byte_len,
                max_bytes,
            } => {
                write!(
                    f,
                    "direct I/O byte_len {byte_len} exceeds MAX_DIRECT_READ_BYTES ({max_bytes})"
                )
            }
            Self::UnalignedRequest {
                file_offset,
                arena_addr,
                byte_len,
                align,
            } => {
                write!(
                    f,
                    "unaligned O_DIRECT request (file_off={file_offset}, addr=0x{arena_addr:x}, len={byte_len}, align={align})"
                )
            }
            Self::ArenaOutOfBounds {
                arena_offset,
                byte_len,
                capacity,
            } => {
                write!(
                    f,
                    "direct I/O target [{arena_offset}..+{byte_len}) exceeds arena capacity {capacity}"
                )
            }
            Self::FileOffsetOverflow {
                file_offset,
                byte_len,
            } => {
                write!(
                    f,
                    "direct I/O file_offset {file_offset} + {byte_len} overflowed u64"
                )
            }
            Self::OverlappingArenaRanges => {
                write!(f, "concurrent batch direct reads must target disjoint arena slices")
            }
            Self::OverlappingFileRanges => {
                write!(f, "concurrent batch direct writes must target disjoint file ranges")
            }
            Self::RingPoisoned => {
                write!(f, "io_uring instance poisoned after interrupted/fatal kernel state")
            }
            Self::CorruptCqeUserData { got } => {
                write!(f, "io_uring CQE carried invalid or duplicate user_data 0x{got:016x}")
            }
            Self::OpenFailed { path, errno } => {
                write!(f, "direct I/O open failed for '{path}' (errno={errno})")
            }
            Self::IoUringSetupFailed { errno } => {
                write!(f, "io_uring_setup failed (errno={errno})")
            }
            Self::IoUringEnterFailed { errno: i } => {
                write!(f, "io_uring_enter failed (errno={i})")
            }
            Self::ShortOrFailedRead {
                req_idx,
                res,
                expected,
            } => {
                write!(
                    f,
                    "direct read[{req_idx}] returned {res} (expected {expected} bytes)"
                )
            }
            Self::ShortOrFailedWrite {
                req_idx,
                res,
                expected,
            } => {
                write!(
                    f,
                    "direct write[{req_idx}] returned {res} (expected {expected} bytes)"
                )
            }
            Self::DsyncFailed { errno } => {
                write!(f, "direct write fdatasync failed (errno={errno})")
            }
        }
    }
}

impl std::error::Error for DirectIoError {}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux_uring {
    use core::ffi::{c_char, c_int, c_long, c_uint, c_void};
    use core::ptr;
    use core::sync::atomic::{AtomicU32, Ordering};
    use std::path::Path;
    use std::time::Instant;

    use super::{
        mmap, munmap, AlignedArena, DirectBatchReadTelemetry, DirectBatchWriteTelemetry,
        DirectIoBackendKind, DirectIoError, DirectReadReq, DirectWriteReq, LINUX_PROT_READ_WRITE,
        MAX_DIRECT_IO_QUEUE_DEPTH,
    };

    const MAX_URING_OPS: usize = MAX_DIRECT_IO_QUEUE_DEPTH as usize;
    const SEEN_MASK_WORDS: usize = MAX_URING_OPS.div_ceil(64);

    const SYS_IO_URING_SETUP: c_long = 425;
    const SYS_IO_URING_ENTER: c_long = 426;
    const IORING_OP_READ: u8 = 22;
    const IORING_OP_WRITE: u8 = 23;
    const IORING_ENTER_GETEVENTS: c_uint = 1;
    const IORING_OFF_SQ_RING: isize = 0;
    const IORING_OFF_CQ_RING: isize = 0x0800_0000;
    const IORING_OFF_SQES: isize = 0x1000_0000;
    const LINUX_MAP_SHARED: c_int = 0x01;
    const LINUX_O_RDONLY: c_int = 0;
    const LINUX_O_WRONLY: c_int = 1;
    const LINUX_O_DSYNC: c_int = 0x1000;
    const LINUX_O_DIRECT: c_int = 0x4000;
    const LINUX_O_CLOEXEC: c_int = 0x80000;

    #[derive(Clone, Copy)]
    enum UringArenaPtr {
        ReadDst(*mut u8),
        WriteSrc(*const u8),
    }

    impl UringArenaPtr {
        #[inline]
        unsafe fn addr_at(self, arena_offset: usize) -> u64 {
            match self {
                Self::ReadDst(base) => base.add(arena_offset) as usize as u64,
                Self::WriteSrc(base) => base.add(arena_offset) as usize as u64,
            }
        }

        #[inline]
        const fn is_write(self) -> bool {
            matches!(self, Self::WriteSrc(_))
        }
    }

    #[derive(Clone, Copy, Default)]
    struct RawUringOp {
        file_offset: u64,
        arena_offset: usize,
        byte_len: usize,
    }

    extern "C" {
        fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn syscall(num: c_long, ...) -> c_long;
        fn __errno_location() -> *mut c_int;
    }

    #[inline]
    unsafe fn last_errno() -> i32 {
        let p = __errno_location();
        if p.is_null() {
            -1
        } else {
            *p
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        pad: [u8; 24],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    pub struct LinuxIoUringState {
        file_fd: c_int,
        ring_fd: c_int,
        o_direct_active: bool,
        dsync_active: bool,
        sq_ring_ptr: *mut u8,
        sq_ring_size: usize,
        cq_ring_ptr: *mut u8,
        cq_ring_size: usize,
        sqes_ptr: *mut IoUringSqe,
        sqes_size: usize,
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
        sq_entries: usize,
        cq_entries: usize,
        queue_depth: usize,
        batch_seq: u32,
        poisoned: bool,
    }

    // SAFETY: Owns private file descriptors and shared kernel ring mappings accessed strictly under `&mut self`.
    unsafe impl Send for LinuxIoUringState {}

    impl LinuxIoUringState {
        pub fn try_open(
            path: &Path,
            queue_depth: u32,
            require_o_direct: bool,
        ) -> Result<Self, DirectIoError> {
            Self::try_open_mode(path, queue_depth, require_o_direct, false, false)
        }

        pub fn try_open_mode(
            path: &Path,
            queue_depth: u32,
            require_o_direct: bool,
            writable: bool,
            require_dsync: bool,
        ) -> Result<Self, DirectIoError> {
            let _ = [0u8; 120 - core::mem::size_of::<IoUringParams>()];
            let _ = [0u8; 64 - core::mem::size_of::<IoUringSqe>()];
            let _ = [0u8; 16 - core::mem::size_of::<IoUringCqe>()];

            let path_str = path.to_string_lossy();
            if path_str.as_bytes().contains(&0) {
                return Err(DirectIoError::OpenFailed {
                    path: path_str.into_owned(),
                    errno: 22,
                });
            }
            let mut c_path = Vec::with_capacity(path_str.len() + 1);
            c_path.extend_from_slice(path_str.as_bytes());
            c_path.push(0);

            unsafe {
                // Never pass `O_CREAT`: raw block targets under `/dev/` must pre-exist and can never
                // accidentally be created as regular files.
                let mut flags = if writable {
                    LINUX_O_WRONLY | LINUX_O_CLOEXEC
                } else {
                    LINUX_O_RDONLY | LINUX_O_CLOEXEC
                };
                if require_o_direct {
                    flags |= LINUX_O_DIRECT;
                }
                if writable && require_dsync {
                    flags |= LINUX_O_DSYNC;
                }
                let file_fd = open(c_path.as_ptr().cast::<c_char>(), flags);
                if file_fd < 0 {
                    return Err(DirectIoError::OpenFailed {
                        path: path_str.into_owned(),
                        errno: last_errno(),
                    });
                }

                let mut params = IoUringParams::default();
                let ring_rc = syscall(
                    SYS_IO_URING_SETUP,
                    queue_depth as c_uint,
                    (&mut params as *mut IoUringParams).cast::<c_void>(),
                );
                if ring_rc < 0 {
                    let err = last_errno();
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: err });
                }
                let ring_fd = ring_rc as c_int;

                let Some(sq_ring_size) = (params.sq_entries as usize)
                    .checked_mul(4)
                    .and_then(|n| (params.sq_off.array as usize).checked_add(n))
                    .filter(|&sz| sz > 0)
                else {
                    let _ = close(ring_fd);
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: 22 });
                };
                let Some(cq_ring_size) = (params.cq_entries as usize)
                    .checked_mul(core::mem::size_of::<IoUringCqe>())
                    .and_then(|n| (params.cq_off.cqes as usize).checked_add(n))
                    .filter(|&sz| sz > 0)
                else {
                    let _ = close(ring_fd);
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: 22 });
                };
                let Some(sqes_size) = (params.sq_entries as usize)
                    .checked_mul(core::mem::size_of::<IoUringSqe>())
                    .filter(|&sz| sz > 0)
                else {
                    let _ = close(ring_fd);
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: 22 });
                };

                let sq_map = mmap(
                    ptr::null_mut(),
                    sq_ring_size,
                    LINUX_PROT_READ_WRITE,
                    LINUX_MAP_SHARED,
                    ring_fd,
                    IORING_OFF_SQ_RING,
                );
                if sq_map.is_null() || (sq_map as isize) == -1 {
                    let err = last_errno();
                    let _ = close(ring_fd);
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: err });
                }

                let cq_map = mmap(
                    ptr::null_mut(),
                    cq_ring_size,
                    LINUX_PROT_READ_WRITE,
                    LINUX_MAP_SHARED,
                    ring_fd,
                    IORING_OFF_CQ_RING,
                );
                if cq_map.is_null() || (cq_map as isize) == -1 {
                    let err = last_errno();
                    let _ = munmap(sq_map, sq_ring_size);
                    let _ = close(ring_fd);
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: err });
                }

                let sqes_map = mmap(
                    ptr::null_mut(),
                    sqes_size,
                    LINUX_PROT_READ_WRITE,
                    LINUX_MAP_SHARED,
                    ring_fd,
                    IORING_OFF_SQES,
                );
                if sqes_map.is_null() || (sqes_map as isize) == -1 {
                    let err = last_errno();
                    let _ = munmap(cq_map, cq_ring_size);
                    let _ = munmap(sq_map, sq_ring_size);
                    let _ = close(ring_fd);
                    let _ = close(file_fd);
                    return Err(DirectIoError::IoUringSetupFailed { errno: err });
                }

                Ok(Self {
                    file_fd,
                    ring_fd,
                    o_direct_active: require_o_direct,
                    dsync_active: writable && require_dsync,
                    sq_ring_ptr: sq_map.cast::<u8>(),
                    sq_ring_size,
                    cq_ring_ptr: cq_map.cast::<u8>(),
                    cq_ring_size,
                    sqes_ptr: sqes_map.cast::<IoUringSqe>(),
                    sqes_size,
                    sq_off: params.sq_off,
                    cq_off: params.cq_off,
                    sq_entries: params.sq_entries as usize,
                    cq_entries: params.cq_entries as usize,
                    queue_depth: (params.sq_entries as usize)
                        .min(params.cq_entries as usize)
                        .min(queue_depth as usize)
                        .min(MAX_URING_OPS),
                    batch_seq: 1,
                    poisoned: false,
                })
            }
        }

        pub const fn queue_depth(&self) -> usize {
            self.queue_depth
        }

        pub const fn o_direct_active(&self) -> bool {
            self.o_direct_active
        }

        pub const fn dsync_active(&self) -> bool {
            self.dsync_active
        }

        unsafe fn poison_and_drain_kernel_ring(&mut self) {
            self.poisoned = true;
            // Caller MUST ensure 0 in-flight kernel SQEs remain before invoking this cleanup:
            // on Linux 6.x `close(ring_fd)` (`io_ring_ctx_wait_and_kill`) schedules
            // `io_ring_exit_work` onto `system_unbound_wq` asynchronously and does NOT wait for
            // live `O_DIRECT` NVMe DMAs to finish. Unmap all 3 shared ring VMAs before closing
            // `ring_fd` so `ring_file->f_count` drops cleanly to `0`.
            if !self.sqes_ptr.is_null() && self.sqes_size > 0 {
                let _ = munmap(self.sqes_ptr.cast::<c_void>(), self.sqes_size);
                self.sqes_ptr = ptr::null_mut();
                self.sqes_size = 0;
            }
            if !self.cq_ring_ptr.is_null() && self.cq_ring_size > 0 {
                let _ = munmap(self.cq_ring_ptr.cast::<c_void>(), self.cq_ring_size);
                self.cq_ring_ptr = ptr::null_mut();
                self.cq_ring_size = 0;
            }
            if !self.sq_ring_ptr.is_null() && self.sq_ring_size > 0 {
                let _ = munmap(self.sq_ring_ptr.cast::<c_void>(), self.sq_ring_size);
                self.sq_ring_ptr = ptr::null_mut();
                self.sq_ring_size = 0;
            }
            if self.ring_fd >= 0 {
                let _ = close(self.ring_fd);
                self.ring_fd = -1;
            }
        }

        fn submit_and_wait_ops(
            &mut self,
            opcode: u8,
            ops: &[RawUringOp],
            arena_ptr: UringArenaPtr,
        ) -> Result<(u32, usize, f64), DirectIoError> {
            const LINUX_EINTR: i32 = 4;

            if self.poisoned || self.ring_fd < 0 {
                return Err(DirectIoError::RingPoisoned);
            }
            let count = ops.len();
            if count == 0 || count > MAX_URING_OPS {
                return Err(DirectIoError::EmptyBatchOrExceedsDepth {
                    count,
                    max_depth: self.queue_depth.min(MAX_URING_OPS),
                });
            }
            let is_write = arena_ptr.is_write();
            let t0 = Instant::now();
            let batch_tag = self.batch_seq;
            self.batch_seq = self.batch_seq.wrapping_add(1).max(1);

            unsafe {
                let sq_head_ptr = self.sq_ring_ptr.add(self.sq_off.head as usize).cast::<u32>();
                let sq_tail_ptr = self.sq_ring_ptr.add(self.sq_off.tail as usize).cast::<u32>();
                let sq_mask = *self
                    .sq_ring_ptr
                    .add(self.sq_off.ring_mask as usize)
                    .cast::<u32>();
                let sq_array_ptr = self.sq_ring_ptr.add(self.sq_off.array as usize).cast::<u32>();

                let cq_head_ptr = self.cq_ring_ptr.add(self.cq_off.head as usize).cast::<u32>();
                let cq_tail_ptr = self.cq_ring_ptr.add(self.cq_off.tail as usize).cast::<u32>();
                let cq_mask = *self
                    .cq_ring_ptr
                    .add(self.cq_off.ring_mask as usize)
                    .cast::<u32>();
                let cqes_ptr = self
                    .cq_ring_ptr
                    .add(self.cq_off.cqes as usize)
                    .cast::<IoUringCqe>();

                let initial_sq_head = AtomicU32::from_ptr(sq_head_ptr).load(Ordering::Acquire);
                let initial_sq_tail = AtomicU32::from_ptr(sq_tail_ptr).load(Ordering::Relaxed);
                let initial_cq_head = AtomicU32::from_ptr(cq_head_ptr).load(Ordering::Relaxed);
                let initial_cq_tail = AtomicU32::from_ptr(cq_tail_ptr).load(Ordering::Acquire);

                let in_flight_sq = initial_sq_tail.wrapping_sub(initial_sq_head) as usize;
                let pending_cq = initial_cq_tail.wrapping_sub(initial_cq_head) as usize;
                if in_flight_sq != 0
                    || pending_cq != 0
                    || count > self.sq_entries
                    || count > self.cq_entries
                {
                    self.poison_and_drain_kernel_ring();
                    return Err(DirectIoError::RingPoisoned);
                }

                let mut sq_tail = initial_sq_tail;
                for (req_idx, op) in ops.iter().enumerate() {
                    let slot = (sq_tail & sq_mask) as usize;
                    let buf_ptr = arena_ptr.addr_at(op.arena_offset);
                    let tagged_ud = (u64::from(batch_tag) << 16) | (req_idx as u64);
                    let sqe = IoUringSqe {
                        opcode,
                        flags: 0,
                        ioprio: 0,
                        fd: self.file_fd,
                        off: op.file_offset,
                        addr: buf_ptr,
                        len: op.byte_len as u32,
                        rw_flags: 0,
                        user_data: tagged_ud,
                        pad: [0u8; 24],
                    };
                    ptr::write(self.sqes_ptr.add(slot), sqe);
                    ptr::write(sq_array_ptr.add(slot), slot as u32);
                    sq_tail = sq_tail.wrapping_add(1);
                }
                AtomicU32::from_ptr(sq_tail_ptr).store(sq_tail, Ordering::Release);

                // Phase 1: Submit all `count` SQEs (retrying on `EINTR` via kernel-consumed `sq_head`).
                // On any non-`EINTR` submit error, if `consumed > 0` SQEs already entered the kernel,
                // we MUST NOT return before draining every CQE for those `consumed` in-flight DMAs.
                let mut submit_err: Option<DirectIoError> = None;
                let mut target_completions = count;
                loop {
                    let cur_sq_head = AtomicU32::from_ptr(sq_head_ptr).load(Ordering::Acquire);
                    let consumed = cur_sq_head.wrapping_sub(initial_sq_head) as usize;
                    if consumed >= count {
                        break;
                    }
                    let rem_submit = count - consumed;
                    let cur_cq_tail = AtomicU32::from_ptr(cq_tail_ptr).load(Ordering::Acquire);
                    let ready_cq = cur_cq_tail.wrapping_sub(initial_cq_head) as usize;
                    let rem_wait = count.saturating_sub(ready_cq);

                    let enter_rc = syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd,
                        rem_submit as c_uint,
                        rem_wait as c_uint,
                        IORING_ENTER_GETEVENTS,
                        ptr::null::<c_void>(),
                        0usize,
                    );
                    if enter_rc < 0 {
                        let err = last_errno();
                        if err == LINUX_EINTR {
                            continue;
                        }
                        let post_sq_head = AtomicU32::from_ptr(sq_head_ptr).load(Ordering::Acquire);
                        let post_consumed = post_sq_head.wrapping_sub(initial_sq_head) as usize;
                        let post_cq_tail = AtomicU32::from_ptr(cq_tail_ptr).load(Ordering::Acquire);
                        if post_consumed == 0 && post_cq_tail == initial_cq_head {
                            // Zero SQEs entered the kernel: safely rewind `sq_tail` and poison.
                            AtomicU32::from_ptr(sq_tail_ptr)
                                .store(initial_sq_tail, Ordering::Release);
                            self.poison_and_drain_kernel_ring();
                            return Err(DirectIoError::IoUringEnterFailed { errno: err });
                        }
                        if post_consumed == 0 || post_consumed > count {
                            // Ring state inconsistent (CQE appeared without SQ consumption or
                            // SQ head overshot batch): abort fail-stop to prevent DMA UAF/UB.
                            std::process::abort();
                        }
                        // Rewind unconsumed SQEs and drain all `post_consumed` in-flight CQEs.
                        AtomicU32::from_ptr(sq_tail_ptr).store(post_sq_head, Ordering::Release);
                        submit_err = Some(DirectIoError::IoUringEnterFailed { errno: err });
                        target_completions = post_consumed;
                        break;
                    }
                }

                // Phase 2: Synchronously drain every CQE for all `target_completions` kernel-consumed
                // SQEs before releasing the `arena` borrow (`0` live DMA allowed after return).
                let mut cq_head = initial_cq_head;
                let mut valid_completed = 0usize;
                let mut seen_mask = [0u64; SEEN_MASK_WORDS];
                let mut total_bytes = 0usize;
                let mut first_err: Option<DirectIoError> = None;
                let mut corrupt_seen = false;

                while valid_completed < target_completions {
                    let cq_tail = AtomicU32::from_ptr(cq_tail_ptr).load(Ordering::Acquire);
                    if cq_head == cq_tail {
                        if corrupt_seen {
                            // Corrupt/duplicate/foreign CQE prevented `valid_completed` from
                            // reaching `target_completions` while the CQ ring is empty: abort
                            // fail-stop rather than returning with live kernel DMA into `arena`.
                            std::process::abort();
                        }
                        let rem_wait = (target_completions - valid_completed) as c_uint;
                        let wait_rc = syscall(
                            SYS_IO_URING_ENTER,
                            self.ring_fd,
                            0u32,
                            rem_wait,
                            IORING_ENTER_GETEVENTS,
                            ptr::null::<c_void>(),
                            0usize,
                        );
                        if wait_rc < 0 {
                            let err = last_errno();
                            if err == LINUX_EINTR {
                                continue;
                            }
                            // Non-EINTR wait failure while in-flight DMAs remain: Linux 6.x
                            // `close(ring_fd)` drains asynchronously, so fail-stop abort is the
                            // only sound guard against `&mut AlignedArena` / `&AlignedArena` UAF.
                            std::process::abort();
                        }
                        continue;
                    }

                    while cq_head != cq_tail && valid_completed < target_completions {
                        let cqe_slot = (cq_head & cq_mask) as usize;
                        let cqe = ptr::read(cqes_ptr.add(cqe_slot));
                        cq_head = cq_head.wrapping_add(1);

                        // Full 48-bit tag check (no `as u32` truncation of upper 16 bits)
                        // and bounds-checked 128-bit `seen_mask` (zero `1u64 << 64` shift UB).
                        let cqe_tag = cqe.user_data >> 16;
                        let idx = (cqe.user_data & 0xFFFF) as usize;
                        let word_idx = idx / 64;
                        let bit_mask = 1u64 << (idx % 64);
                        if cqe_tag != u64::from(batch_tag)
                            || idx >= target_completions
                            || word_idx >= SEEN_MASK_WORDS
                            || (seen_mask[word_idx] & bit_mask) != 0
                        {
                            corrupt_seen = true;
                            if first_err.is_none() {
                                first_err =
                                    Some(DirectIoError::CorruptCqeUserData { got: cqe.user_data });
                            }
                            continue;
                        }
                        seen_mask[word_idx] |= bit_mask;
                        valid_completed += 1;

                        let expected = ops[idx].byte_len;
                        if cqe.res < 0 || (cqe.res as usize) != expected {
                            if first_err.is_none() {
                                first_err = Some(if is_write {
                                    DirectIoError::ShortOrFailedWrite {
                                        req_idx: idx,
                                        res: cqe.res,
                                        expected,
                                    }
                                } else {
                                    DirectIoError::ShortOrFailedRead {
                                        req_idx: idx,
                                        res: cqe.res,
                                        expected,
                                    }
                                });
                            }
                        } else {
                            total_bytes += cqe.res as usize;
                        }
                    }
                    AtomicU32::from_ptr(cq_head_ptr).store(cq_head, Ordering::Release);
                }

                // All `target_completions` kernel-submitted SQEs have posted CQEs (`0` in-flight DMA).
                if submit_err.is_some() || corrupt_seen {
                    self.poison_and_drain_kernel_ring();
                }
                if let Some(err) = submit_err {
                    return Err(err);
                }
                if let Some(err) = first_err {
                    return Err(err);
                }

                Ok((
                    valid_completed as u32,
                    total_bytes,
                    t0.elapsed().as_secs_f64() * 1000.0,
                ))
            }
        }

        pub fn submit_and_wait_reads(
            &mut self,
            requests: &[DirectReadReq],
            arena: &mut AlignedArena,
        ) -> Result<DirectBatchReadTelemetry, DirectIoError> {
            if requests.is_empty()
                || requests.len() > self.queue_depth
                || requests.len() > MAX_URING_OPS
            {
                return Err(DirectIoError::EmptyBatchOrExceedsDepth {
                    count: requests.len(),
                    max_depth: self.queue_depth.min(MAX_URING_OPS),
                });
            }
            let mut ops = [RawUringOp::default(); MAX_URING_OPS];
            for (i, r) in requests.iter().enumerate() {
                ops[i] = RawUringOp {
                    file_offset: r.file_offset,
                    arena_offset: r.arena_offset,
                    byte_len: r.byte_len,
                };
            }
            let arena_ptr = UringArenaPtr::ReadDst(arena.as_mut_slice().as_mut_ptr());
            let (completed, total_bytes, elapsed_ms) =
                self.submit_and_wait_ops(IORING_OP_READ, &ops[..requests.len()], arena_ptr)?;
            Ok(DirectBatchReadTelemetry {
                backend: DirectIoBackendKind::LinuxKernelIoUring,
                o_direct_active: self.o_direct_active,
                submitted_sqes: requests.len() as u32,
                completed_cqes: completed,
                total_bytes_read: total_bytes,
                elapsed_ms,
            })
        }

        pub fn submit_and_wait_writes(
            &mut self,
            requests: &[DirectWriteReq],
            arena: &AlignedArena,
        ) -> Result<DirectBatchWriteTelemetry, DirectIoError> {
            if requests.is_empty()
                || requests.len() > self.queue_depth
                || requests.len() > MAX_URING_OPS
            {
                return Err(DirectIoError::EmptyBatchOrExceedsDepth {
                    count: requests.len(),
                    max_depth: self.queue_depth.min(MAX_URING_OPS),
                });
            }
            let mut ops = [RawUringOp::default(); MAX_URING_OPS];
            for (i, r) in requests.iter().enumerate() {
                ops[i] = RawUringOp {
                    file_offset: r.file_offset,
                    arena_offset: r.arena_offset,
                    byte_len: r.byte_len,
                };
            }
            let arena_ptr = UringArenaPtr::WriteSrc(arena.as_slice().as_ptr());
            let (completed, total_bytes, elapsed_ms) =
                self.submit_and_wait_ops(IORING_OP_WRITE, &ops[..requests.len()], arena_ptr)?;
            Ok(DirectBatchWriteTelemetry {
                backend: DirectIoBackendKind::LinuxKernelIoUring,
                o_direct_active: self.o_direct_active,
                dsync_active: self.dsync_active,
                submitted_sqes: requests.len() as u32,
                completed_cqes: completed,
                total_bytes_written: total_bytes,
                elapsed_ms,
            })
        }
    }

    impl Drop for LinuxIoUringState {
        fn drop(&mut self) {
            unsafe {
                self.poison_and_drain_kernel_ring();
                if self.file_fd >= 0 {
                    let _ = close(self.file_fd);
                    self.file_fd = -1;
                }
            }
        }
    }
}

enum DirectReaderBackend {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    IoUring(linux_uring::LinuxIoUringState),
    SafeFile(std::fs::File),
}

/// Strictly read-only (`O_RDONLY`) asynchronous `io_uring` + `O_DIRECT` arena slab reader
/// (`0` bytes ever written to target device; cross-platform `SafeFileFallback` on Windows/CI).
pub struct DirectArenaReader {
    backend: DirectReaderBackend,
    queue_depth: usize,
    logical_block_align: usize,
}

impl DirectArenaReader {
    /// Open `path` strictly read-only (`O_RDONLY`).
    ///
    /// When `require_o_direct` is `true` on Linux `x86_64`, enforces `O_DIRECT` + `io_uring`
    /// without silent page-cache fallback (`openspec/ipc-and-longrun-os` §3).
    pub fn open_read_only(
        path: &std::path::Path,
        queue_depth: u32,
        require_o_direct: bool,
        logical_block_align: usize,
    ) -> Result<Self, DirectIoError> {
        if queue_depth == 0 || queue_depth > MAX_DIRECT_IO_QUEUE_DEPTH {
            return Err(DirectIoError::InvalidQueueDepth { depth: queue_depth });
        }
        if !logical_block_align.is_power_of_two() || logical_block_align < 512 {
            return Err(DirectIoError::InvalidBlockAlignment {
                align: logical_block_align,
            });
        }

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            match linux_uring::LinuxIoUringState::try_open(path, queue_depth, require_o_direct) {
                Ok(uring) => {
                    let qd = uring.queue_depth();
                    return Ok(Self {
                        backend: DirectReaderBackend::IoUring(uring),
                        queue_depth: qd,
                        logical_block_align,
                    });
                }
                Err(e) if require_o_direct => return Err(e),
                Err(_) => {}
            }
        }

        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = require_o_direct;

        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(false)
            .open(path)
            .map_err(|e| DirectIoError::OpenFailed {
                path: path.to_string_lossy().into_owned(),
                errno: e.raw_os_error().unwrap_or(-1),
            })?;
        Ok(Self {
            backend: DirectReaderBackend::SafeFile(file),
            queue_depth: queue_depth as usize,
            logical_block_align,
        })
    }

    #[must_use]
    pub const fn backend_kind(&self) -> DirectIoBackendKind {
        match self.backend {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            DirectReaderBackend::IoUring(_) => DirectIoBackendKind::LinuxKernelIoUring,
            DirectReaderBackend::SafeFile(_) => DirectIoBackendKind::SafeFileFallback,
        }
    }

    #[must_use]
    pub const fn o_direct_active(&self) -> bool {
        match &self.backend {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            DirectReaderBackend::IoUring(u) => u.o_direct_active(),
            DirectReaderBackend::SafeFile(_) => false,
        }
    }

    /// Validate alignment/bounds (`0 B` heap alloc when `requests.len() <= 64`) and execute a
    /// batched read directly into `arena`.
    pub fn read_batch_into_arena(
        &mut self,
        requests: &[DirectReadReq],
        arena: &mut AlignedArena,
    ) -> Result<DirectBatchReadTelemetry, DirectIoError> {
        if requests.is_empty() || requests.len() > self.queue_depth {
            return Err(DirectIoError::EmptyBatchOrExceedsDepth {
                count: requests.len(),
                max_depth: self.queue_depth,
            });
        }
        let align = self.logical_block_align;
        let align_u64 = align as u64;
        let base_addr = arena.as_ptr_addr();
        let cap = arena.len();

        for (i, req) in requests.iter().enumerate() {
            if req.byte_len > MAX_DIRECT_READ_BYTES {
                return Err(DirectIoError::RequestTooLarge {
                    byte_len: req.byte_len,
                    max_bytes: MAX_DIRECT_READ_BYTES,
                });
            }
            let dst_addr = base_addr.wrapping_add(req.arena_offset);
            if req.byte_len == 0
                || req.file_offset % align_u64 != 0
                || dst_addr % align != 0
                || req.byte_len % align != 0
            {
                return Err(DirectIoError::UnalignedRequest {
                    file_offset: req.file_offset,
                    arena_addr: dst_addr,
                    byte_len: req.byte_len,
                    align,
                });
            }
            let _ = req
                .file_offset
                .checked_add(req.byte_len as u64)
                .ok_or(DirectIoError::FileOffsetOverflow {
                    file_offset: req.file_offset,
                    byte_len: req.byte_len,
                })?;
            let end = req
                .arena_offset
                .checked_add(req.byte_len)
                .ok_or(DirectIoError::ArenaOutOfBounds {
                    arena_offset: req.arena_offset,
                    byte_len: req.byte_len,
                    capacity: cap,
                })?;
            if end > cap {
                return Err(DirectIoError::ArenaOutOfBounds {
                    arena_offset: req.arena_offset,
                    byte_len: req.byte_len,
                    capacity: cap,
                });
            }
            for other in &requests[..i] {
                let o_start = other.arena_offset;
                let o_end = o_start + other.byte_len;
                if req.arena_offset < o_end && o_start < end {
                    return Err(DirectIoError::OverlappingArenaRanges);
                }
            }
        }

        match &mut self.backend {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            DirectReaderBackend::IoUring(uring) => uring.submit_and_wait_reads(requests, arena),
            DirectReaderBackend::SafeFile(file) => {
                use std::io::{Read, Seek, SeekFrom};
                let t0 = std::time::Instant::now();
                let mut total_bytes = 0usize;
                let slice = arena.as_mut_slice();
                for (idx, req) in requests.iter().enumerate() {
                    file.seek(SeekFrom::Start(req.file_offset)).map_err(|e| {
                        DirectIoError::ShortOrFailedRead {
                            req_idx: idx,
                            res: -e.raw_os_error().unwrap_or(1),
                            expected: req.byte_len,
                        }
                    })?;
                    let dst = &mut slice[req.arena_offset..req.arena_offset + req.byte_len];
                    file.read_exact(dst)
                        .map_err(|e| DirectIoError::ShortOrFailedRead {
                            req_idx: idx,
                            res: -e.raw_os_error().unwrap_or(1),
                            expected: req.byte_len,
                        })?;
                    total_bytes += req.byte_len;
                }
                Ok(DirectBatchReadTelemetry {
                    backend: DirectIoBackendKind::SafeFileFallback,
                    o_direct_active: false,
                    submitted_sqes: requests.len() as u32,
                    completed_cqes: requests.len() as u32,
                    total_bytes_read: total_bytes,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                })
            }
        }
    }
}

/// Strictly write-only (`O_WRONLY`, never `O_CREAT`) asynchronous `io_uring` + `O_DIRECT`
/// (+ optional `O_DSYNC`) arena extent writer (`0 B` hot-loop heap alloc; cross-platform
/// `SafeFileFallback` on Windows/CI).
///
/// Configured with `extent_align = 2 MiB` on raw Direct-NVMe hippocampus targets so any eager
/// `4 KiB` write attempt is rejected at the I/O boundary before submitting a single SQE.
pub struct DirectArenaWriter {
    backend: DirectReaderBackend,
    queue_depth: usize,
    extent_align: usize,
    dsync_active: bool,
}

impl DirectArenaWriter {
    /// Open an **existing** raw block partition or pre-allocated file strictly for writing
    /// (`0` `O_CREAT` so missing `/dev/*` nodes can never be created as regular files).
    pub fn open_existing(
        path: &std::path::Path,
        queue_depth: u32,
        require_o_direct: bool,
        require_dsync: bool,
        extent_align: usize,
    ) -> Result<Self, DirectIoError> {
        if queue_depth == 0 || queue_depth > MAX_DIRECT_IO_QUEUE_DEPTH {
            return Err(DirectIoError::InvalidQueueDepth { depth: queue_depth });
        }
        if !extent_align.is_power_of_two() || extent_align < 512 {
            return Err(DirectIoError::InvalidBlockAlignment {
                align: extent_align,
            });
        }

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            match linux_uring::LinuxIoUringState::try_open_mode(
                path,
                queue_depth,
                require_o_direct,
                true,
                require_dsync,
            ) {
                Ok(uring) => {
                    let qd = uring.queue_depth();
                    let ds = uring.dsync_active();
                    return Ok(Self {
                        backend: DirectReaderBackend::IoUring(uring),
                        queue_depth: qd,
                        extent_align,
                        dsync_active: ds,
                    });
                }
                Err(e) if require_o_direct => return Err(e),
                Err(_) => {}
            }
        }

        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = require_o_direct;

        let file = std::fs::OpenOptions::new()
            .read(false)
            .write(true)
            .create(false)
            .open(path)
            .map_err(|e| DirectIoError::OpenFailed {
                path: path.to_string_lossy().into_owned(),
                errno: e.raw_os_error().unwrap_or(-1),
            })?;
        Ok(Self {
            backend: DirectReaderBackend::SafeFile(file),
            queue_depth: queue_depth as usize,
            extent_align,
            dsync_active: require_dsync,
        })
    }

    #[must_use]
    pub const fn backend_kind(&self) -> DirectIoBackendKind {
        match self.backend {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            DirectReaderBackend::IoUring(_) => DirectIoBackendKind::LinuxKernelIoUring,
            DirectReaderBackend::SafeFile(_) => DirectIoBackendKind::SafeFileFallback,
        }
    }

    #[must_use]
    pub const fn o_direct_active(&self) -> bool {
        match &self.backend {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            DirectReaderBackend::IoUring(u) => u.o_direct_active(),
            DirectReaderBackend::SafeFile(_) => false,
        }
    }

    #[must_use]
    pub const fn dsync_active(&self) -> bool {
        self.dsync_active
    }

    /// Validate `extent_align`, bounds, and disjoint file ranges (`0 B` heap alloc) and submit
    /// batched writes from `arena` onto target media.
    pub fn write_batch_from_arena(
        &mut self,
        requests: &[DirectWriteReq],
        arena: &AlignedArena,
    ) -> Result<DirectBatchWriteTelemetry, DirectIoError> {
        if requests.is_empty() || requests.len() > self.queue_depth {
            return Err(DirectIoError::EmptyBatchOrExceedsDepth {
                count: requests.len(),
                max_depth: self.queue_depth,
            });
        }
        let align = self.extent_align;
        let align_u64 = align as u64;
        let base_addr = arena.as_ptr_addr();
        let cap = arena.len();

        for (i, req) in requests.iter().enumerate() {
            if req.byte_len > MAX_DIRECT_READ_BYTES {
                return Err(DirectIoError::RequestTooLarge {
                    byte_len: req.byte_len,
                    max_bytes: MAX_DIRECT_READ_BYTES,
                });
            }
            let src_addr = base_addr.wrapping_add(req.arena_offset);
            if req.byte_len == 0
                || req.file_offset % align_u64 != 0
                || src_addr % align != 0
                || req.byte_len % align != 0
            {
                return Err(DirectIoError::UnalignedRequest {
                    file_offset: req.file_offset,
                    arena_addr: src_addr,
                    byte_len: req.byte_len,
                    align,
                });
            }
            let end = req
                .arena_offset
                .checked_add(req.byte_len)
                .ok_or(DirectIoError::ArenaOutOfBounds {
                    arena_offset: req.arena_offset,
                    byte_len: req.byte_len,
                    capacity: cap,
                })?;
            if end > cap {
                return Err(DirectIoError::ArenaOutOfBounds {
                    arena_offset: req.arena_offset,
                    byte_len: req.byte_len,
                    capacity: cap,
                });
            }
            let file_end = req
                .file_offset
                .checked_add(req.byte_len as u64)
                .ok_or(DirectIoError::FileOffsetOverflow {
                    file_offset: req.file_offset,
                    byte_len: req.byte_len,
                })?;
            for other in &requests[..i] {
                let o_start = other.file_offset;
                let o_end = o_start + (other.byte_len as u64);
                if req.file_offset < o_end && o_start < file_end {
                    return Err(DirectIoError::OverlappingFileRanges);
                }
            }
        }

        match &mut self.backend {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            DirectReaderBackend::IoUring(uring) => uring.submit_and_wait_writes(requests, arena),
            DirectReaderBackend::SafeFile(file) => {
                use std::io::{Seek, SeekFrom, Write};
                let t0 = std::time::Instant::now();
                let mut total_bytes = 0usize;
                let slice = arena.as_slice();
                for (idx, req) in requests.iter().enumerate() {
                    file.seek(SeekFrom::Start(req.file_offset)).map_err(|e| {
                        DirectIoError::ShortOrFailedWrite {
                            req_idx: idx,
                            res: -e.raw_os_error().unwrap_or(1),
                            expected: req.byte_len,
                        }
                    })?;
                    let src = &slice[req.arena_offset..req.arena_offset + req.byte_len];
                    file.write_all(src)
                        .map_err(|e| DirectIoError::ShortOrFailedWrite {
                            req_idx: idx,
                            res: -e.raw_os_error().unwrap_or(1),
                            expected: req.byte_len,
                        })?;
                    total_bytes += req.byte_len;
                }
                if self.dsync_active {
                    file.sync_data().map_err(|e| DirectIoError::DsyncFailed {
                        errno: e.raw_os_error().unwrap_or(-1),
                    })?;
                }
                Ok(DirectBatchWriteTelemetry {
                    backend: DirectIoBackendKind::SafeFileFallback,
                    o_direct_active: false,
                    dsync_active: self.dsync_active,
                    submitted_sqes: requests.len() as u32,
                    completed_cqes: requests.len() as u32,
                    total_bytes_written: total_bytes,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                })
            }
        }
    }
}

/// Fail-closed errors returned by [`SharedMemoryArena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedMemoryError {
    InsecurePath(String),
    InvalidSize { byte_len: usize },
    IoFailed { path: String, reason: String },
    NotRegularFile { path: String },
    InsecurePermissions { path: String, mode: u32 },
    SizeMismatch { expected: u64, actual: u64 },
    MapFailed { path: String, reason: String },
    UnalignedAccess { offset: usize, align: usize },
    OutOfBounds { offset: usize, len: usize, capacity: usize },
}

impl fmt::Display for SharedMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsecurePath(msg) => write!(f, "insecure shared memory path: {msg}"),
            Self::InvalidSize { byte_len } => {
                write!(f, "invalid shared memory size {byte_len} (must be > 0 and 64B-aligned)")
            }
            Self::IoFailed { path, reason } => {
                write!(f, "shared memory I/O failed for '{path}': {reason}")
            }
            Self::NotRegularFile { path } => {
                write!(f, "shared memory target '{path}' is not a regular file")
            }
            Self::InsecurePermissions { path, mode } => write!(
                f,
                "shared memory target '{path}' has insecure permissions 0o{mode:o} (world-accessible forbidden)"
            ),
            Self::SizeMismatch { expected, actual } => write!(
                f,
                "shared memory file size {actual} B != expected {expected} B"
            ),
            Self::MapFailed { path, reason } => {
                write!(f, "failed to map shared memory '{path}': {reason}")
            }
            Self::UnalignedAccess { offset, align } => {
                write!(f, "shared memory offset {offset} is not {align} B-aligned")
            }
            Self::OutOfBounds {
                offset,
                len,
                capacity,
            } => write!(
                f,
                "shared memory access [{offset}..+{len}) exceeds capacity {capacity}"
            ),
        }
    }
}

impl std::error::Error for SharedMemoryError {}

#[cfg(target_os = "windows")]
mod win_shm {
    use core::ffi::c_void;

    pub const PAGE_READONLY: u32 = 0x02;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const FILE_MAP_READ: u32 = 0x0004;
    pub const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

    extern "system" {
        pub fn CreateFileMappingW(
            hfile: *mut c_void,
            attrs: *const c_void,
            flprotect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFile(
            hfile_mapping: *mut c_void,
            desired_access: u32,
            file_offset_high: u32,
            file_offset_low: u32,
            bytes_to_map: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(base_addr: *const c_void) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }
}

/// Quarantined cross-process file-backed shared-memory arena (`MAP_SHARED` on Linux with
/// `O_NOFOLLOW`, `0660` permissions, regular-file & exact-size checks; `MapViewOfFile`
/// on Windows) exposing strictly safe `64 B`-aligned atomic accessors so `saebyeokd` and
/// `saebyeokctl` maintain `#![forbid(unsafe_code)]`.
pub struct SharedMemoryArena {
    ptr: NonNull<u8>,
    len: usize,
    mmap_shared: bool,
    _file: std::fs::File,
    #[cfg(target_os = "windows")]
    win_mapping_handle: *mut core::ffi::c_void,
}

// SAFETY: All cross-process/cross-thread access to the mapped region goes strictly through
// atomic operations (`AtomicU64`/`AtomicU32`/`AtomicU8`) over a page-aligned mapping owned
// until `Drop`.
unsafe impl Send for SharedMemoryArena {}
unsafe impl Sync for SharedMemoryArena {}

impl SharedMemoryArena {
    fn validate_path(path: &std::path::Path) -> Result<(), SharedMemoryError> {
        let s = path.to_string_lossy();
        if s.is_empty() || s.contains('\0') {
            return Err(SharedMemoryError::InsecurePath(
                "path must be non-empty and contain no NUL bytes".to_owned(),
            ));
        }
        if s.starts_with("/dev/shm") {
            return Err(SharedMemoryError::InsecurePath(format!(
                "world-writable /dev/shm forbidden for shared ring: '{s}'"
            )));
        }
        Ok(())
    }

    fn open_impl(
        path: &std::path::Path,
        byte_len: usize,
        create: bool,
        require_volatile_ram: bool,
    ) -> Result<Self, SharedMemoryError> {
        Self::validate_path(path)?;
        if byte_len == 0 || byte_len % CACHELINE_ALIGN != 0 {
            return Err(SharedMemoryError::InvalidSize { byte_len });
        }
        let path_str = path.display().to_string();

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
            use std::os::unix::io::AsRawFd;

            #[cfg(target_arch = "aarch64")]
            const O_NOFOLLOW_FLAG: i32 = 0x100000;
            #[cfg(not(target_arch = "aarch64"))]
            const O_NOFOLLOW_FLAG: i32 = 0x20000;
            const O_CLOEXEC_FLAG: i32 = 0x80000;
            const LINUX_MAP_SHARED_FLAG: i32 = 0x01;

            let existed_before = path.exists();
            let mut opts = std::fs::OpenOptions::new();
            opts.read(true)
                .write(true)
                .custom_flags(O_NOFOLLOW_FLAG | O_CLOEXEC_FLAG);
            if create {
                opts.create(true).mode(0o660);
            }
            let file = opts.open(path).map_err(|e| SharedMemoryError::IoFailed {
                path: path_str.clone(),
                reason: e.to_string(),
            })?;
            let meta = file.metadata().map_err(|e| SharedMemoryError::IoFailed {
                path: path_str.clone(),
                reason: e.to_string(),
            })?;
            if !meta.file_type().is_file() {
                return Err(SharedMemoryError::NotRegularFile { path: path_str });
            }
            let mode = meta.mode() & 0o7777;
            if (mode & 0o007) != 0 {
                return Err(SharedMemoryError::InsecurePermissions {
                    path: path_str,
                    mode,
                });
            }
            let fd = file.as_raw_fd();
            if require_volatile_ram {
                let mut sf = LinuxStatFs {
                    f_type: 0,
                    _pad: [0u64; 31],
                };
                // SAFETY: `fd` is a valid open file descriptor and `sf` is a 256-byte C struct buffer
                // strictly larger than Linux `struct statfs` (`120 B`).
                let rc = unsafe { fstatfs(fd, &mut sf) };
                if rc != 0 {
                    drop(file);
                    if create && !existed_before {
                        let _ = std::fs::remove_file(path);
                    }
                    return Err(SharedMemoryError::IoFailed {
                        path: path_str,
                        reason: format!("fstatfs failed: {}", std::io::Error::last_os_error()),
                    });
                }
                let fs_magic = sf.f_type as u64;
                if fs_magic != LINUX_TMPFS_MAGIC && fs_magic != LINUX_RAMFS_MAGIC {
                    drop(file);
                    if create && !existed_before {
                        let _ = std::fs::remove_file(path);
                    }
                    return Err(SharedMemoryError::InsecurePath(format!(
                        "volatile shared memory '{path_str}' must reside on tmpfs/ramfs (got fs_magic=0x{fs_magic:x})"
                    )));
                }
            }
            if create {
                if meta.len() != byte_len as u64 {
                    file.set_len(byte_len as u64)
                        .map_err(|e| SharedMemoryError::IoFailed {
                            path: path_str.clone(),
                            reason: e.to_string(),
                        })?;
                }
            } else if meta.len() != byte_len as u64 {
                return Err(SharedMemoryError::SizeMismatch {
                    expected: byte_len as u64,
                    actual: meta.len(),
                });
            }

            // SAFETY: Valid regular file fd of exact `byte_len` bytes, mapped `PROT_READ|PROT_WRITE`
            // with `MAP_SHARED`, unmapped deterministically in `Drop`.
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    byte_len,
                    LINUX_PROT_READ_WRITE,
                    LINUX_MAP_SHARED_FLAG,
                    fd,
                    0,
                )
            };
            if raw.is_null() || (raw as isize) == -1 {
                return Err(SharedMemoryError::MapFailed {
                    path: path_str,
                    reason: std::io::Error::last_os_error().to_string(),
                });
            }
            let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(|| {
                SharedMemoryError::MapFailed {
                    path: path_str,
                    reason: "mmap returned null".to_owned(),
                }
            })?;
            Ok(Self {
                ptr,
                len: byte_len,
                mmap_shared: true,
                _file: file,
            })
        }

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::AsRawHandle;
            let _ = require_volatile_ram;

            let mut opts = std::fs::OpenOptions::new();
            opts.read(true).write(true);
            if create {
                opts.create(true);
            }
            let file = opts.open(path).map_err(|e| SharedMemoryError::IoFailed {
                path: path_str.clone(),
                reason: e.to_string(),
            })?;
            let meta = file.metadata().map_err(|e| SharedMemoryError::IoFailed {
                path: path_str.clone(),
                reason: e.to_string(),
            })?;
            if !meta.file_type().is_file() {
                return Err(SharedMemoryError::NotRegularFile { path: path_str });
            }
            if create {
                if meta.len() != byte_len as u64 {
                    file.set_len(byte_len as u64)
                        .map_err(|e| SharedMemoryError::IoFailed {
                            path: path_str.clone(),
                            reason: e.to_string(),
                        })?;
                }
            } else if meta.len() != byte_len as u64 {
                return Err(SharedMemoryError::SizeMismatch {
                    expected: byte_len as u64,
                    actual: meta.len(),
                });
            }

            let size_u64 = byte_len as u64;
            let hi = (size_u64 >> 32) as u32;
            let lo = (size_u64 & 0xFFFF_FFFF) as u32;
            // SAFETY: Valid regular file handle of exact `byte_len` bytes; both view and mapping
            // handle are released deterministically in `Drop`.
            let hmap = unsafe {
                win_shm::CreateFileMappingW(
                    file.as_raw_handle().cast(),
                    core::ptr::null(),
                    win_shm::PAGE_READWRITE,
                    hi,
                    lo,
                    core::ptr::null(),
                )
            };
            if hmap.is_null() {
                return Err(SharedMemoryError::MapFailed {
                    path: path_str,
                    reason: std::io::Error::last_os_error().to_string(),
                });
            }
            let view = unsafe {
                win_shm::MapViewOfFile(hmap, win_shm::FILE_MAP_ALL_ACCESS, 0, 0, byte_len)
            };
            if view.is_null() {
                let err = std::io::Error::last_os_error().to_string();
                unsafe {
                    let _ = win_shm::CloseHandle(hmap);
                }
                return Err(SharedMemoryError::MapFailed {
                    path: path_str,
                    reason: err,
                });
            }
            let ptr = NonNull::new(view.cast::<u8>()).ok_or_else(|| {
                unsafe {
                    let _ = win_shm::UnmapViewOfFile(view);
                    let _ = win_shm::CloseHandle(hmap);
                }
                SharedMemoryError::MapFailed {
                    path: path_str,
                    reason: "MapViewOfFile returned null".to_owned(),
                }
            })?;
            Ok(Self {
                ptr,
                len: byte_len,
                mmap_shared: true,
                _file: file,
                win_mapping_handle: hmap,
            })
        }

        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (path_str, create, require_volatile_ram);
            Err(SharedMemoryError::MapFailed {
                path: path.display().to_string(),
                reason: "unsupported platform for SharedMemoryArena".to_owned(),
            })
        }
    }

    /// Create or open a `64 B`-aligned cross-process shared-memory ring file of `byte_len` bytes.
    pub fn create_or_open(
        path: &std::path::Path,
        byte_len: usize,
    ) -> Result<Self, SharedMemoryError> {
        Self::open_impl(path, byte_len, true, false)
    }

    /// Create or open a volatile RAM-backed shared-memory ring file (`fstatfs` `TMPFS_MAGIC`/`RAMFS_MAGIC`
    /// verified on Linux; persistent disk filesystems fail closed).
    pub fn create_or_open_volatile(
        path: &std::path::Path,
        byte_len: usize,
    ) -> Result<Self, SharedMemoryError> {
        Self::open_impl(path, byte_len, true, true)
    }

    /// Open an existing shared-memory ring file, enforcing exact `expected_byte_len`.
    pub fn open_existing(
        path: &std::path::Path,
        expected_byte_len: usize,
    ) -> Result<Self, SharedMemoryError> {
        Self::open_impl(path, expected_byte_len, false, false)
    }

    /// Open an existing volatile RAM-backed shared-memory ring file (`fstatfs` verified on Linux).
    pub fn open_existing_volatile(
        path: &std::path::Path,
        expected_byte_len: usize,
    ) -> Result<Self, SharedMemoryError> {
        Self::open_impl(path, expected_byte_len, false, true)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn is_mmap_shared(&self) -> bool {
        self.mmap_shared
    }

    /// Borrow an `8 B`-aligned [`core::sync::atomic::AtomicU64`] inside the shared mapping.
    pub fn atomic_u64(
        &self,
        byte_offset: usize,
    ) -> Result<&core::sync::atomic::AtomicU64, SharedMemoryError> {
        if byte_offset % 8 != 0 {
            return Err(SharedMemoryError::UnalignedAccess {
                offset: byte_offset,
                align: 8,
            });
        }
        let end = byte_offset
            .checked_add(8)
            .ok_or(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: 8,
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: 8,
                capacity: self.len,
            });
        }
        // SAFETY: `self.ptr` is OS page-aligned (>= 4096 B >= 8 B), `byte_offset` is 8 B-aligned,
        // and `[byte_offset..byte_offset+8)` is in-bounds for the lifetime of `&self`.
        unsafe {
            Ok(&*self
                .ptr
                .as_ptr()
                .add(byte_offset)
                .cast::<core::sync::atomic::AtomicU64>())
        }
    }

    /// Borrow a `4 B`-aligned [`core::sync::atomic::AtomicU32`] inside the shared mapping.
    pub fn atomic_u32(
        &self,
        byte_offset: usize,
    ) -> Result<&core::sync::atomic::AtomicU32, SharedMemoryError> {
        if byte_offset % 4 != 0 {
            return Err(SharedMemoryError::UnalignedAccess {
                offset: byte_offset,
                align: 4,
            });
        }
        let end = byte_offset
            .checked_add(4)
            .ok_or(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: 4,
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: 4,
                capacity: self.len,
            });
        }
        // SAFETY: `self.ptr` is OS page-aligned (>= 4 B), `byte_offset` is 4 B-aligned,
        // and `[byte_offset..byte_offset+4)` is in-bounds for the lifetime of `&self`.
        unsafe {
            Ok(&*self
                .ptr
                .as_ptr()
                .add(byte_offset)
                .cast::<core::sync::atomic::AtomicU32>())
        }
    }

    /// Atomically copy `dst.len()` bytes out of shared memory (data-race-free across processes).
    pub fn read_bytes_atomic(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), SharedMemoryError> {
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: dst.len(),
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: dst.len(),
                capacity: self.len,
            });
        }
        // SAFETY: Bounds checked above; `AtomicU8` has alignment 1 and identical layout to `u8`.
        unsafe {
            let base = self
                .ptr
                .as_ptr()
                .add(byte_offset)
                .cast::<core::sync::atomic::AtomicU8>();
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = (*base.add(i)).load(core::sync::atomic::Ordering::Relaxed);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        Ok(())
    }

    /// Atomically write `src` bytes into shared memory (data-race-free across processes).
    pub fn write_bytes_atomic(
        &self,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), SharedMemoryError> {
        let end = byte_offset
            .checked_add(src.len())
            .ok_or(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: src.len(),
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(SharedMemoryError::OutOfBounds {
                offset: byte_offset,
                len: src.len(),
                capacity: self.len,
            });
        }
        // SAFETY: Bounds checked above; `AtomicU8` has alignment 1 and identical layout to `u8`.
        unsafe {
            let base = self
                .ptr
                .as_ptr()
                .add(byte_offset)
                .cast::<core::sync::atomic::AtomicU8>();
            for (i, &b) in src.iter().enumerate() {
                (*base.add(i)).store(b, core::sync::atomic::Ordering::Relaxed);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Atomically overwrite the entire shared-memory region with zeros (`sensory-off` wipe).
    pub fn zeroize_atomic(&self) {
        // SAFETY: `self.ptr` is valid for `self.len` bytes; atomic byte stores prevent UB/DCE.
        unsafe {
            let base = self.ptr.as_ptr().cast::<core::sync::atomic::AtomicU8>();
            for i in 0..self.len {
                (*base.add(i)).store(0, core::sync::atomic::Ordering::Relaxed);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for SharedMemoryArena {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast::<core::ffi::c_void>(), self.len);
        }
        #[cfg(target_os = "windows")]
        unsafe {
            let _ = win_shm::UnmapViewOfFile(self.ptr.as_ptr().cast::<core::ffi::c_void>());
            if !self.win_mapping_handle.is_null() {
                let _ = win_shm::CloseHandle(self.win_mapping_handle);
            }
        }
    }
}

impl fmt::Debug for SharedMemoryArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMemoryArena")
            .field("len", &self.len)
            .field("mmap_shared", &self.mmap_shared)
            .finish()
    }
}

/// Read-only kernel-reclaimable file-backed memory mapping (`PROT_READ | MAP_SHARED` on Linux
/// with optional `2 MiB`-aligned `MAP_FIXED` placement + `MADV_HUGEPAGE`, `MapViewOfFile`
/// `FILE_MAP_READ` on Windows) exposing `0`-anonymous-copy immutable views over `DHSLAB02` and
/// `DHHOT002` files.
pub struct ReadOnlyFileMmap {
    #[cfg(target_os = "linux")]
    _file: std::fs::File,
    #[cfg(target_os = "linux")]
    ptr: NonNull<u8>,
    #[cfg(target_os = "linux")]
    mapped_len: usize,
    #[cfg(target_os = "windows")]
    _file: std::fs::File,
    #[cfg(target_os = "windows")]
    win_mapping_handle: *mut core::ffi::c_void,
    #[cfg(target_os = "windows")]
    ptr: NonNull<u8>,
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    arena: AlignedArena,
    len: usize,
    hugepage_advised: bool,
}

// SAFETY: `ReadOnlyFileMmap` exposes strictly immutable read-only bytes for the lifetime of the
// mapping and releases OS handles/mappings deterministically in `Drop`.
unsafe impl Send for ReadOnlyFileMmap {}
unsafe impl Sync for ReadOnlyFileMmap {}

impl ReadOnlyFileMmap {
    /// Existing string-error constructor preserved for `ColdI8ExpertMmapStore::open`.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        Self::open_arena(path).map_err(|e| e.to_string())
    }

    /// Typed constructor used by `LoadedSuperSlabGeneration::from_file` (`0` anonymous full-file copy).
    pub fn open_arena(path: &std::path::Path) -> Result<Self, ArenaError> {
        let path_str = path.display().to_string();

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let file = std::fs::File::open(path).map_err(|e| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: format!("open read-only failed: {e}"),
            })?;
            let meta = file.metadata().map_err(|e| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: format!("stat failed: {e}"),
            })?;
            let len_u64 = meta.len();
            let len = usize::try_from(len_u64).map_err(|_| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: "file length exceeds usize".to_owned(),
            })?;
            if len == 0 {
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: "cannot map empty file".to_owned(),
                });
            }
            if len > (isize::MAX as usize) {
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: "file length exceeds isize::MAX".to_owned(),
                });
            }
            let page_sz = linux_os_page_size();
            let mapped_len = len
                .checked_add(page_sz - 1)
                .map(|n| n & !(page_sz - 1))
                .ok_or_else(|| ArenaError::FileMapFailed {
                    path: path_str.clone(),
                    reason: "page-aligned mapped_len overflow".to_owned(),
                })?;
            let fd = file.as_raw_fd();
            let map_failed = (!0usize) as *mut core::ffi::c_void;

            // SAFETY: `file` is a valid open read-only fd of length `len > 0`; `PROT_READ | MAP_SHARED`
            // never mutates the underlying file and is unmapped using exact `mapped_len` in `Drop`.
            let raw_ptr = unsafe {
                let mut aligned_raw: *mut core::ffi::c_void = core::ptr::null_mut();
                if len >= HUGEPAGE_ALIGN {
                    if let Some(over_len) = mapped_len.checked_add(HUGEPAGE_ALIGN) {
                        if over_len <= (isize::MAX as usize) {
                            let base = mmap(
                                core::ptr::null_mut(),
                                over_len,
                                LINUX_PROT_NONE,
                                LINUX_MAP_PRIVATE_ANON,
                                -1,
                                0,
                            );
                            if !base.is_null() && base != map_failed {
                                let base_addr = base as usize;
                                let aligned_addr =
                                    (base_addr + (HUGEPAGE_ALIGN - 1)) & !(HUGEPAGE_ALIGN - 1);
                                let prefix = aligned_addr - base_addr;
                                let suffix = over_len - prefix - mapped_len;
                                let fixed = mmap(
                                    aligned_addr as *mut core::ffi::c_void,
                                    mapped_len,
                                    LINUX_PROT_READ,
                                    LINUX_MAP_SHARED | LINUX_MAP_FIXED,
                                    fd,
                                    0,
                                );
                                if fixed.is_null() || fixed == map_failed {
                                    // Immediately release the entire untouched reservation (`0` leaked VMA fragments).
                                    let _ = munmap(base, over_len);
                                } else {
                                    if prefix > 0 {
                                        let _ = munmap(base, prefix);
                                    }
                                    if suffix > 0 {
                                        let _ = munmap(
                                            (aligned_addr + mapped_len) as *mut core::ffi::c_void,
                                            suffix,
                                        );
                                    }
                                    aligned_raw = fixed;
                                }
                            }
                        }
                    }
                }
                if aligned_raw.is_null() {
                    mmap(
                        core::ptr::null_mut(),
                        mapped_len,
                        LINUX_PROT_READ,
                        LINUX_MAP_SHARED,
                        fd,
                        0,
                    )
                } else {
                    aligned_raw
                }
            };

            if raw_ptr.is_null() || raw_ptr == map_failed {
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: format!(
                        "mmap(PROT_READ|MAP_SHARED, len={len}) failed: {}",
                        std::io::Error::last_os_error()
                    ),
                });
            }
            let ptr = NonNull::new(raw_ptr.cast::<u8>()).ok_or_else(|| {
                ArenaError::FileMapFailed {
                    path: path_str.clone(),
                    reason: "mmap returned null pointer".to_owned(),
                }
            })?;
            // Best-effort `MADV_HUGEPAGE` hint (`EINVAL` on filesystems without file-THP is non-fatal).
            let hugepage_advised = unsafe {
                madvise(
                    ptr.as_ptr().cast::<core::ffi::c_void>(),
                    mapped_len,
                    LINUX_MADV_HUGEPAGE,
                ) == 0
            };
            Ok(Self {
                _file: file,
                ptr,
                mapped_len,
                len,
                hugepage_advised,
            })
        }

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::AsRawHandle;
            let file = std::fs::File::open(path).map_err(|e| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: format!("open read-only failed: {e}"),
            })?;
            let meta = file.metadata().map_err(|e| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: format!("stat failed: {e}"),
            })?;
            let len_u64 = meta.len();
            let len = usize::try_from(len_u64).map_err(|_| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: "file length exceeds usize".to_owned(),
            })?;
            if len == 0 {
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: "cannot map empty file".to_owned(),
                });
            }
            // SAFETY: Valid read-only file handle of length `len > 0`; `MapViewOfFile` returns a
            // 64 KiB-aligned (`% 64 == 0`) read-only view released deterministically in `Drop`.
            let hmap = unsafe {
                win_shm::CreateFileMappingW(
                    file.as_raw_handle().cast(),
                    core::ptr::null(),
                    win_shm::PAGE_READONLY,
                    0,
                    0,
                    core::ptr::null(),
                )
            };
            if hmap.is_null() {
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: format!(
                        "CreateFileMappingW(PAGE_READONLY) failed: {}",
                        std::io::Error::last_os_error()
                    ),
                });
            }
            let view = unsafe {
                win_shm::MapViewOfFile(hmap, win_shm::FILE_MAP_READ, 0, 0, len)
            };
            if view.is_null() {
                let err = std::io::Error::last_os_error().to_string();
                unsafe {
                    let _ = win_shm::CloseHandle(hmap);
                }
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: format!("MapViewOfFile(FILE_MAP_READ, len={len}) failed: {err}"),
                });
            }
            let ptr = NonNull::new(view.cast::<u8>()).ok_or_else(|| {
                unsafe {
                    let _ = win_shm::UnmapViewOfFile(view);
                    let _ = win_shm::CloseHandle(hmap);
                }
                ArenaError::FileMapFailed {
                    path: path_str,
                    reason: "MapViewOfFile returned null".to_owned(),
                }
            })?;
            Ok(Self {
                _file: file,
                win_mapping_handle: hmap,
                ptr,
                len,
                hugepage_advised: false,
            })
        }

        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let data = std::fs::read(path).map_err(|e| ArenaError::FileMapFailed {
                path: path_str.clone(),
                reason: format!("read failed: {e}"),
            })?;
            if data.is_empty() {
                return Err(ArenaError::FileMapFailed {
                    path: path_str,
                    reason: "cannot map empty file".to_owned(),
                });
            }
            let mut arena = AlignedArena::new_cacheline_aligned(data.len())?;
            arena.copy_from_slice_at(0, &data)?;
            let len = arena.len();
            Ok(Self {
                arena,
                len,
                hugepage_advised: false,
            })
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub const fn hugepage_advised(&self) -> bool {
        self.hugepage_advised
    }

    #[inline]
    #[must_use]
    pub fn as_ptr_addr(&self) -> usize {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            self.ptr.as_ptr() as usize
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            self.arena.as_ptr_addr()
        }
    }

    #[inline]
    #[must_use]
    pub fn is_aligned_to(&self, align: usize) -> bool {
        align.is_power_of_two() && (self.as_ptr_addr() & (align - 1)) == 0
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        // SAFETY: `self.ptr` is a valid read-only file mapping of `self.len` immutable bytes.
        unsafe {
            core::slice::from_raw_parts(self.ptr.as_ptr(), self.len)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            self.arena.as_slice()
        }
    }

    /// Release BOTH process page-table mappings AND Linux global page-cache pages for this file:
    /// on Linux, issues `madvise(MADV_DONTNEED)` followed immediately by
    /// `posix_fadvise(POSIX_FADV_DONTNEED)`. Safe no-op (`Ok(())`) on Windows / non-Linux.
    pub fn reclaim_cold_pages(&self) -> Result<(), ArenaError> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: `self.ptr` / `self.mapped_len` own an active read-only `MAP_SHARED` VMA,
            // and `self._file` remains open for the lifetime of `&self`.
            let rc_madv = unsafe {
                madvise(
                    self.ptr.as_ptr().cast::<core::ffi::c_void>(),
                    self.mapped_len,
                    LINUX_MADV_DONTNEED,
                )
            };
            if rc_madv != 0 {
                let errno = unsafe {
                    let p = __errno_location();
                    if p.is_null() {
                        -1
                    } else {
                        *p
                    }
                };
                return Err(ArenaError::MadviseFailed { errno });
            }
            let fadv_len = i64::try_from(self.len).unwrap_or(0);
            let rc_fadv = unsafe {
                posix_fadvise(
                    self._file.as_raw_fd(),
                    0,
                    fadv_len,
                    LINUX_POSIX_FADV_DONTNEED,
                )
            };
            if rc_fadv != 0 {
                return Err(ArenaError::MadviseFailed { errno: rc_fadv });
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(())
        }
    }

    /// Release process page-table mappings and Linux page-cache pages for a byte subrange
    /// `[offset .. offset + len)`. `offset` is rounded down to the OS page size if needed, and
    /// `offset >= self.len || len == 0` is a safe `Ok(())` no-op.
    pub fn reclaim_cold_pages_range(&self, offset: usize, len: usize) -> Result<(), ArenaError> {
        if len == 0 || offset >= self.len {
            return Ok(());
        }
        let clamped_len = len.min(self.len - offset);
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let page_sz = linux_os_page_size();
            let aligned_off = offset & !(page_sz - 1);
            let aligned_end = offset.saturating_add(clamped_len).min(self.mapped_len);
            if aligned_end <= aligned_off {
                return Ok(());
            }
            let madv_len = aligned_end - aligned_off;
            // SAFETY: `self.ptr` / `self.mapped_len` own an active read-only `MAP_SHARED` VMA,
            // `aligned_off` is page-aligned and `aligned_off + madv_len <= self.mapped_len`.
            let rc_madv = unsafe {
                madvise(
                    self.ptr.as_ptr().add(aligned_off).cast::<core::ffi::c_void>(),
                    madv_len,
                    LINUX_MADV_DONTNEED,
                )
            };
            if rc_madv != 0 {
                let errno = unsafe {
                    let p = __errno_location();
                    if p.is_null() {
                        -1
                    } else {
                        *p
                    }
                };
                return Err(ArenaError::MadviseFailed { errno });
            }
            let fadv_off = i64::try_from(aligned_off).unwrap_or(0);
            let fadv_len = i64::try_from(madv_len).unwrap_or(0);
            let rc_fadv = unsafe {
                posix_fadvise(
                    self._file.as_raw_fd(),
                    fadv_off,
                    fadv_len,
                    LINUX_POSIX_FADV_DONTNEED,
                )
            };
            if rc_fadv != 0 {
                return Err(ArenaError::MadviseFailed { errno: rc_fadv });
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = clamped_len;
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ReadOnlyFileMmap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` / `self.mapped_len` came directly from a successful `mmap`.
        unsafe {
            let _ = munmap(
                self.ptr.as_ptr().cast::<core::ffi::c_void>(),
                self.mapped_len,
            );
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for ReadOnlyFileMmap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.win_mapping_handle` came directly from `MapViewOfFile` /
        // `CreateFileMappingW` and have not been released.
        unsafe {
            let _ = win_shm::UnmapViewOfFile(self.ptr.as_ptr().cast::<core::ffi::c_void>());
            if !self.win_mapping_handle.is_null() {
                let _ = win_shm::CloseHandle(self.win_mapping_handle);
            }
        }
    }
}

impl fmt::Debug for ReadOnlyFileMmap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadOnlyFileMmap")
            .field("addr", &format_args!("0x{:x}", self.as_ptr_addr()))
            .field("len", &self.len)
            .field("hugepage_advised", &self.hugepage_advised)
            .finish()
    }
}

/// Parse a Linux `sysfs` CPU range list (e.g. `"0-15"`, `"8,10,0-6"`) into sorted unique logical CPU IDs.
fn parse_linux_cpu_list(raw: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in raw.trim().split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((a_str, b_str)) = tok.split_once('-') {
            if let (Ok(start), Ok(end)) = (a_str.trim().parse::<usize>(), b_str.trim().parse::<usize>()) {
                if start <= end && end < 1024 {
                    for c in start..=end {
                        cpus.push(c);
                    }
                }
            }
        } else if let Ok(single) = tok.parse::<usize>() {
            if single < 1024 {
                cpus.push(single);
            }
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

#[cfg(target_os = "linux")]
fn probe_linux_physical_p_cores_uncached() -> Vec<usize> {
    let p_candidates = std::fs::read_to_string("/sys/devices/cpu_core/cpus")
        .ok()
        .map(|s| parse_linux_cpu_list(&s))
        .filter(|v| !v.is_empty());

    let candidates = if let Some(p_list) = p_candidates {
        p_list
    } else {
        let mut online = std::fs::read_to_string("/sys/devices/system/cpu/online")
            .ok()
            .map(|s| parse_linux_cpu_list(&s))
            .unwrap_or_default();
        if online.is_empty() {
            let n = std::thread::available_parallelism()
                .map(|p| p.get().min(1024))
                .unwrap_or(1);
            online.extend(0..n);
        }
        if let Ok(atom_raw) = std::fs::read_to_string("/sys/devices/cpu_atom/cpus") {
            let atom_cpus = parse_linux_cpu_list(&atom_raw);
            if !atom_cpus.is_empty() && atom_cpus.len() < online.len() {
                online.retain(|c| !atom_cpus.contains(c));
            }
        }
        online
    };

    let mut primaries: Vec<usize> = Vec::with_capacity(candidates.len());
    for &cpu in &candidates {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let primary = std::fs::read_to_string(&sib_path)
            .ok()
            .map(|s| parse_linux_cpu_list(&s))
            .and_then(|sibs| {
                sibs.iter()
                    .copied()
                    .filter(|s| candidates.contains(s))
                    .min()
                    .or_else(|| sibs.first().copied())
            })
            .unwrap_or(cpu);
        if !primaries.contains(&primary) {
            primaries.push(primary);
        }
    }

    let mut scored: Vec<(usize, u64)> = primaries
        .into_iter()
        .map(|cpu| {
            let max_freq_path =
                format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
            let scaling_max_path =
                format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq");
            let freq = std::fs::read_to_string(&max_freq_path)
                .or_else(|_| std::fs::read_to_string(&scaling_max_path))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            (cpu, freq)
        })
        .collect();

    // Sort strictly by max frequency descending (e.g. 5.4 GHz favored cores [8, 10] first on
    // i7-13700K), breaking ties deterministically by primary logical CPU ID ascending.
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.into_iter().map(|(cpu, _)| cpu).collect()
}

#[cfg(target_os = "linux")]
fn cached_linux_physical_p_cores() -> &'static [usize] {
    static P_CORES: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    P_CORES.get_or_init(probe_linux_physical_p_cores_uncached).as_slice()
}

/// Discover distinct physical P-core primary logical CPU IDs on Linux (`1` thread per physical
/// P-core, excluding SMT siblings and Atom E-cores), ordered by `cpuinfo_max_freq` descending
/// then CPU ID ascending (e.g. `[8, 10, 0, 2, 4, 6, 12, 14]` on `i7-13700K`).
///
/// Falls back cleanly to non-hybrid physical cores via `topology/thread_siblings_list` on AMD/Xeon
/// or `available_parallelism()` when `sysfs` is unavailable; returns an empty `Vec` on non-Linux.
#[must_use]
pub fn discover_linux_physical_p_cores() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        cached_linux_physical_p_cores().to_vec()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = parse_linux_cpu_list;
        Vec::new()
    }
}

/// Compute the default physical P-core worker count intersected with the calling process's
/// `sched_getaffinity` mask and clamped to `1..=max_cap.max(1)`.
#[must_use]
pub fn default_physical_p_core_worker_count(max_cap: usize) -> usize {
    let cap = max_cap.max(1);
    #[cfg(target_os = "linux")]
    {
        const CPUSET_BYTES: usize = 128;
        let p_cores = cached_linux_physical_p_cores();
        let mut allowed_mask = [0u8; CPUSET_BYTES];
        // SAFETY: `allowed_mask` is a valid stack buffer of `CPUSET_BYTES` bytes.
        if unsafe { sched_getaffinity(0, CPUSET_BYTES, allowed_mask.as_mut_ptr()) } == 0 {
            let allowed_p = p_cores
                .iter()
                .filter(|&&cpu| {
                    cpu / 8 < CPUSET_BYTES && (allowed_mask[cpu / 8] & (1u8 << (cpu % 8))) != 0
                })
                .count();
            if allowed_p > 0 {
                return allowed_p.clamp(1, cap);
            }
            let allowed_any: usize = allowed_mask.iter().map(|b| b.count_ones() as usize).sum();
            if allowed_any > 0 {
                return allowed_any.clamp(1, cap);
            }
        }
        if !p_cores.is_empty() {
            return p_cores.len().clamp(1, cap);
        }
    }
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(1, cap))
        .unwrap_or(1)
}

/// Best-effort result of [`apply_worker_thread_affinity_and_nice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerThreadControlReport {
    pub pinned_cpu: Option<usize>,
    pub nice_applied: bool,
}

/// Pin cold-pool worker `worker_idx` (`0..total_workers`) deterministically 1:1 onto an allowed
/// physical P-core primary thread (preferring highest-boost P-cores first and leaving SMT siblings
/// & E-cores untouched) while preserving `nice <= 0` (`nice 0` default, zero `+5` demotion) on
/// Linux (`0 B` steady-state heap allocation). Safe no-op on non-Linux.
pub fn apply_worker_thread_affinity_and_nice(
    worker_idx: usize,
    total_workers: usize,
) -> WorkerThreadControlReport {
    #[cfg(target_os = "linux")]
    {
        const CPUSET_BYTES: usize = 128; // covers 1024 logical CPUs on stack (0 B heap alloc)
        let p_cores = cached_linux_physical_p_cores();
        let mut allowed_mask = [0u8; CPUSET_BYTES];
        let mut pinned_cpu = None;

        // SAFETY: `allowed_mask` is a valid stack buffer of `CPUSET_BYTES` bytes.
        if unsafe { sched_getaffinity(0, CPUSET_BYTES, allowed_mask.as_mut_ptr()) } == 0 {
            let mut allowed_p_buf = [0usize; 256];
            let mut allowed_p_len = 0usize;
            for &cpu in p_cores {
                if cpu / 8 < CPUSET_BYTES
                    && (allowed_mask[cpu / 8] & (1u8 << (cpu % 8))) != 0
                    && allowed_p_len < allowed_p_buf.len()
                {
                    allowed_p_buf[allowed_p_len] = cpu;
                    allowed_p_len += 1;
                }
            }

            let chosen_cpu = if allowed_p_len > 0 {
                let target_ord = if total_workers > 0 && allowed_p_len > total_workers {
                    (worker_idx.saturating_add(1)) % allowed_p_len
                } else {
                    worker_idx % allowed_p_len
                };
                Some(allowed_p_buf[target_ord])
            } else {
                let allowed_count: usize =
                    allowed_mask.iter().map(|b| b.count_ones() as usize).sum();
                if allowed_count > 0 {
                    let target_ord = if total_workers > 0 && allowed_count > total_workers {
                        (worker_idx.saturating_add(1)) % allowed_count
                    } else {
                        worker_idx % allowed_count
                    };
                    let mut seen = 0usize;
                    let mut found = None;
                    'outer: for (byte_idx, &byte) in allowed_mask.iter().enumerate() {
                        if byte == 0 {
                            continue;
                        }
                        for bit in 0..8usize {
                            if (byte & (1u8 << bit)) != 0 {
                                if seen == target_ord {
                                    found = Some(byte_idx * 8 + bit);
                                    break 'outer;
                                }
                                seen += 1;
                            }
                        }
                    }
                    found
                } else {
                    None
                }
            };

            if let Some(cpu) = chosen_cpu {
                if cpu / 8 < CPUSET_BYTES {
                    let mut pin_mask = [0u8; CPUSET_BYTES];
                    pin_mask[cpu / 8] = 1u8 << (cpu % 8);
                    // SAFETY: `pin_mask` is a valid stack buffer of `CPUSET_BYTES` bytes.
                    if unsafe { sched_setaffinity(0, CPUSET_BYTES, pin_mask.as_ptr()) } == 0 {
                        pinned_cpu = Some(cpu);
                    }
                }
            }
        }

        // Preserve privileged negative nice (`< 0`, e.g. systemd `Nice=-5`) if already active;
        // otherwise keep the inference worker at `nice 0` (eliminating the legacy `+5` demotion).
        let nice_applied = unsafe {
            let err_ptr = __errno_location();
            if !err_ptr.is_null() {
                *err_ptr = 0;
            }
            let cur_nice = getpriority(LINUX_PRIO_PROCESS, 0);
            let get_ok = !err_ptr.is_null() && *err_ptr == 0;
            if get_ok && cur_nice < 0 {
                true
            } else {
                setpriority(LINUX_PRIO_PROCESS, 0, 0) == 0
            }
        };
        WorkerThreadControlReport {
            pinned_cpu,
            nice_applied,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (worker_idx, total_workers);
        WorkerThreadControlReport {
            pinned_cpu: None,
            nice_applied: false,
        }
    }
}

/// Zero-allocation RAII guard pinning the calling inference thread (worker 0) onto the highest-boost
/// physical P-core (`allowed_p[0]`, e.g. `cpu8` `5.4 GHz` Favored Core on `i7-13700K`) for the
/// duration of an active turn and restoring its original `sched_getaffinity` mask on [`Drop`].
///
/// Eliminates caller E-core drift (`4.2 GHz`) and P-core spin contention with background workers
/// (`allowed_p[1..N]`).
#[must_use = "dropping CallerThreadAffinityGuard immediately restores the caller's previous CPU mask"]
pub struct CallerThreadAffinityGuard {
    #[cfg(target_os = "linux")]
    owner_tid: core::ffi::c_int,
    #[cfg(target_os = "linux")]
    saved_mask: [u8; 128],
    pinned_cpu: Option<usize>,
    restorable: bool,
}

impl CallerThreadAffinityGuard {
    /// Physical P-core logical CPU ID that the caller thread is pinned to while this guard lives.
    #[inline]
    #[must_use]
    pub const fn pinned_cpu(&self) -> Option<usize> {
        self.pinned_cpu
    }

    /// Returns `true` if [`Drop`] will issue `sched_setaffinity` to restore a wider previous mask.
    #[inline]
    #[must_use]
    pub const fn will_restore_on_drop(&self) -> bool {
        self.restorable
    }
}

impl fmt::Debug for CallerThreadAffinityGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallerThreadAffinityGuard")
            .field("pinned_cpu", &self.pinned_cpu)
            .field("restorable", &self.restorable)
            .finish()
    }
}

impl Drop for CallerThreadAffinityGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.restorable && self.owner_tid > 0 {
            // SAFETY: `self.saved_mask` was captured via `sched_getaffinity` on `self.owner_tid`
            // and is a valid `128 B` stack cpuset buffer.
            unsafe {
                let _ = sched_setaffinity(self.owner_tid, self.saved_mask.len(), self.saved_mask.as_ptr());
            }
        }
    }
}

/// Save the calling thread's current `sched_getaffinity` mask (`0 B` heap allocation) and pin it
/// onto `allowed_p[0]` (`cpu8` `5.4 GHz` Favored Core on `i7-13700K`), keeping `nice <= 0`.
pub fn pin_caller_thread_to_primary_p_core() -> CallerThreadAffinityGuard {
    #[cfg(target_os = "linux")]
    {
        const CPUSET_BYTES: usize = 128;
        let p_cores = cached_linux_physical_p_cores();
        // SAFETY: `gettid()` takes no arguments and returns the kernel thread ID of the caller.
        let owner_tid = unsafe { gettid() };
        let mut saved_mask = [0u8; CPUSET_BYTES];

        // SAFETY: `saved_mask` is a valid stack buffer of `CPUSET_BYTES` bytes.
        if owner_tid > 0
            && unsafe { sched_getaffinity(owner_tid, CPUSET_BYTES, saved_mask.as_mut_ptr()) } == 0
        {
            let chosen_cpu = p_cores
                .iter()
                .copied()
                .find(|&cpu| {
                    cpu / 8 < CPUSET_BYTES && (saved_mask[cpu / 8] & (1u8 << (cpu % 8))) != 0
                })
                .or_else(|| {
                    for (byte_idx, &byte) in saved_mask.iter().enumerate() {
                        if byte != 0 {
                            return Some(byte_idx * 8 + (byte.trailing_zeros() as usize));
                        }
                    }
                    None
                });

            if let Some(cpu) = chosen_cpu {
                if cpu / 8 < CPUSET_BYTES {
                    let mut pin_mask = [0u8; CPUSET_BYTES];
                    pin_mask[cpu / 8] = 1u8 << (cpu % 8);
                    if saved_mask == pin_mask {
                        // Already exclusively pinned to `cpu` (e.g. nested `ColdTurnSpinGuard`):
                        // `0` syscalls on enter and `0` syscalls on inner drop.
                        return CallerThreadAffinityGuard {
                            owner_tid,
                            saved_mask,
                            pinned_cpu: Some(cpu),
                            restorable: false,
                        };
                    }
                    // SAFETY: `pin_mask` is a valid `128 B` stack cpuset buffer.
                    if unsafe { sched_setaffinity(owner_tid, CPUSET_BYTES, pin_mask.as_ptr()) } == 0
                    {
                        return CallerThreadAffinityGuard {
                            owner_tid,
                            saved_mask,
                            pinned_cpu: Some(cpu),
                            restorable: true,
                        };
                    }
                }
            }
        }

        CallerThreadAffinityGuard {
            owner_tid,
            saved_mask,
            pinned_cpu: None,
            restorable: false,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        CallerThreadAffinityGuard {
            pinned_cpu: None,
            restorable: false,
        }
    }
}

/// Result of OS-level `statfs` + `FS_IOC_GETFLAGS`/`FS_IOC_SETFLAGS` + `O_DIRECT` verification
/// for a Tier-2 [`saebyeok_contract::HippocampusTier::NocowFileArena`] backing file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NocowArenaOsProbeReport {
    pub fs_magic: u64,
    pub fs_type: String,
    pub is_btrfs: bool,
    pub nocow_verified: bool,
    pub o_direct_verified: bool,
    pub capacity_bytes: u64,
    pub failure_reason: Option<String>,
}

/// Probe and prepare a `2 MiB`-aligned Tier-2 Hippocampus backing arena at `arena_path` inside
/// `dir`, strictly enforcing Linux `FS_NOCOW_FL` (`chattr +C`) readback verification on Btrfs and
/// real `O_DIRECT | O_DSYNC` openability.
///
/// Fail-closed: NEVER falls back to buffered Btrfs `pwrite`. Whenever `FS_NOCOW_FL == false` on
/// Btrfs or `O_DIRECT` is rejected (e.g., `tmpfs`/`ramfs`/`overlayfs`/non-Linux), returns a
/// report with `nocow_verified == false` or `o_direct_verified == false` so the caller transitions
/// cleanly to [`saebyeok_contract::HippocampusTier::VolatileRamOnly`].
pub fn probe_and_prepare_nocow_arena_os(
    dir: &std::path::Path,
    arena_path: &std::path::Path,
    capacity_bytes: u64,
) -> Result<NocowArenaOsProbeReport, DirectIoError> {
    if capacity_bytes == 0 || capacity_bytes % (HUGEPAGE_ALIGN as u64) != 0 {
        return Err(DirectIoError::UnalignedRequest {
            file_offset: 0,
            arena_addr: 0,
            byte_len: usize::try_from(capacity_bytes).unwrap_or(usize::MAX),
            align: HUGEPAGE_ALIGN,
        });
    }

    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::io::AsRawFd;

        if let Err(e) = std::fs::create_dir_all(dir) {
            return Ok(NocowArenaOsProbeReport {
                fs_magic: 0,
                fs_type: "unknown".to_owned(),
                is_btrfs: false,
                nocow_verified: false,
                o_direct_verified: false,
                capacity_bytes: 0,
                failure_reason: Some(format!("create_dir_all failed: {e}")),
            });
        }
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));

        let dir_file = match std::fs::File::open(dir) {
            Ok(f) => f,
            Err(e) => {
                return Ok(NocowArenaOsProbeReport {
                    fs_magic: 0,
                    fs_type: "unknown".to_owned(),
                    is_btrfs: false,
                    nocow_verified: false,
                    o_direct_verified: false,
                    capacity_bytes: 0,
                    failure_reason: Some(format!("open arena dir failed: {e}")),
                });
            }
        };

        let mut statfs_buf = LinuxStatFs {
            f_type: 0,
            _pad: [0u64; 31],
        };
        // SAFETY: `dir_file` is an open file descriptor and `statfs_buf` is valid writable storage.
        let stat_rc =
            unsafe { fstatfs(dir_file.as_raw_fd(), &mut statfs_buf as *mut LinuxStatFs) };
        if stat_rc != 0 {
            return Ok(NocowArenaOsProbeReport {
                fs_magic: 0,
                fs_type: "unknown".to_owned(),
                is_btrfs: false,
                nocow_verified: false,
                o_direct_verified: false,
                capacity_bytes: 0,
                failure_reason: Some("fstatfs failed on arena directory".to_owned()),
            });
        }

        let fs_magic = statfs_buf.f_type as u64;
        let is_btrfs = fs_magic == LINUX_BTRFS_MAGIC;
        let fs_type = match fs_magic {
            LINUX_BTRFS_MAGIC => "btrfs".to_owned(),
            LINUX_EXT4_MAGIC => "ext4".to_owned(),
            LINUX_XFS_MAGIC => "xfs".to_owned(),
            LINUX_TMPFS_MAGIC => "tmpfs".to_owned(),
            LINUX_RAMFS_MAGIC => "ramfs".to_owned(),
            LINUX_OVERLAYFS_MAGIC => "overlayfs".to_owned(),
            other => format!("linux_fs_0x{other:x}"),
        };

        if fs_magic == LINUX_TMPFS_MAGIC
            || fs_magic == LINUX_RAMFS_MAGIC
            || fs_magic == LINUX_OVERLAYFS_MAGIC
        {
            return Ok(NocowArenaOsProbeReport {
                fs_magic,
                fs_type: fs_type.clone(),
                is_btrfs: false,
                nocow_verified: false,
                o_direct_verified: false,
                capacity_bytes: 0,
                failure_reason: Some(format!(
                    "filesystem '{fs_type}' does not support O_DIRECT; failing closed to VolatileRamOnly"
                )),
            });
        }

        // On Btrfs, set FS_NOCOW_FL on the parent directory BEFORE creating/preallocating the arena file.
        if is_btrfs {
            let mut dir_flags: core::ffi::c_long = 0;
            // SAFETY: `FS_IOC_GETFLAGS` writes a single `c_long` into `dir_flags`.
            if unsafe {
                ioctl(
                    dir_file.as_raw_fd(),
                    LINUX_FS_IOC_GETFLAGS,
                    &mut dir_flags as *mut core::ffi::c_long,
                )
            } == 0
                && (dir_flags & LINUX_FS_NOCOW_FLAG) == 0
            {
                let mut wanted = dir_flags | LINUX_FS_NOCOW_FLAG;
                // SAFETY: `FS_IOC_SETFLAGS` reads a single `c_long` from `wanted`.
                let _ = unsafe {
                    ioctl(
                        dir_file.as_raw_fd(),
                        LINUX_FS_IOC_SETFLAGS,
                        &mut wanted as *mut core::ffi::c_long,
                    )
                };
            }
        }

        let file = match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(arena_path)
        {
            Ok(f) => f,
            Err(e) => {
                return Ok(NocowArenaOsProbeReport {
                    fs_magic,
                    fs_type,
                    is_btrfs,
                    nocow_verified: false,
                    o_direct_verified: false,
                    capacity_bytes: 0,
                    failure_reason: Some(format!("failed to open/create arena file: {e}")),
                });
            }
        };

        let existing_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if is_btrfs && existing_len == 0 {
            let mut f_flags: core::ffi::c_long = 0;
            // SAFETY: `FS_IOC_GETFLAGS` writes a single `c_long` into `f_flags`.
            if unsafe {
                ioctl(
                    file.as_raw_fd(),
                    LINUX_FS_IOC_GETFLAGS,
                    &mut f_flags as *mut core::ffi::c_long,
                )
            } == 0
                && (f_flags & LINUX_FS_NOCOW_FLAG) == 0
            {
                let mut wanted = f_flags | LINUX_FS_NOCOW_FLAG;
                // SAFETY: `FS_IOC_SETFLAGS` reads a single `c_long` from `wanted`.
                let _ = unsafe {
                    ioctl(
                        file.as_raw_fd(),
                        LINUX_FS_IOC_SETFLAGS,
                        &mut wanted as *mut core::ffi::c_long,
                    )
                };
            }
        }

        if existing_len < capacity_bytes {
            let cap_i64 = i64::try_from(capacity_bytes).unwrap_or(i64::MAX);
            // SAFETY: `fallocate` preallocates `[0..cap_i64)` on open fd `file`.
            let falloc_rc = unsafe { fallocate(file.as_raw_fd(), 0, 0, cap_i64) };
            if falloc_rc != 0 {
                if let Err(e) = file.set_len(capacity_bytes) {
                    return Ok(NocowArenaOsProbeReport {
                        fs_magic,
                        fs_type,
                        is_btrfs,
                        nocow_verified: false,
                        o_direct_verified: false,
                        capacity_bytes: 0,
                        failure_reason: Some(format!("arena preallocation failed: {e}")),
                    });
                }
            }
        }

        // Strict readback verification of FS_NOCOW_FL on Btrfs (after preallocation!).
        let nocow_verified = if is_btrfs {
            let mut verify_flags: core::ffi::c_long = 0;
            // SAFETY: `FS_IOC_GETFLAGS` writes a single `c_long` into `verify_flags`.
            let rc = unsafe {
                ioctl(
                    file.as_raw_fd(),
                    LINUX_FS_IOC_GETFLAGS,
                    &mut verify_flags as *mut core::ffi::c_long,
                )
            };
            rc == 0 && (verify_flags & LINUX_FS_NOCOW_FLAG) != 0
        } else {
            true
        };

        let final_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        drop(file);

        if is_btrfs && !nocow_verified {
            return Ok(NocowArenaOsProbeReport {
                fs_magic,
                fs_type,
                is_btrfs: true,
                nocow_verified: false,
                o_direct_verified: false,
                capacity_bytes: 0,
                failure_reason: Some(
                    "Btrfs FS_NOCOW_FL readback verification returned false; failing closed to VolatileRamOnly"
                        .to_owned(),
                ),
            });
        }

        // Verify real O_DIRECT | O_DSYNC openability.
        let c_path = match CString::new(arena_path.as_os_str().as_bytes()) {
            Ok(p) => p,
            Err(_) => {
                return Err(DirectIoError::OpenFailed {
                    path: arena_path.display().to_string(),
                    errno: 22,
                });
            }
        };
        // SAFETY: `c_path` is a NUL-terminated path string; fd is immediately closed if >= 0.
        let od_fd = unsafe {
            open(
                c_path.as_ptr(),
                LINUX_O_RDWR_FLAG
                    | LINUX_O_DIRECT_FLAG
                    | LINUX_O_DSYNC_FLAG
                    | LINUX_O_CLOEXEC_FLAG,
            )
        };
        let o_direct_verified = if od_fd >= 0 {
            // SAFETY: `od_fd` is a valid open descriptor returned by `open`.
            unsafe {
                let _ = close(od_fd);
            }
            true
        } else {
            false
        };

        let failure_reason = if !o_direct_verified {
            Some(format!(
                "O_DIRECT|O_DSYNC open rejected on '{fs_type}'; failing closed to VolatileRamOnly"
            ))
        } else {
            None
        };

        Ok(NocowArenaOsProbeReport {
            fs_magic,
            fs_type,
            is_btrfs,
            nocow_verified,
            o_direct_verified,
            capacity_bytes: if o_direct_verified {
                final_len & !((HUGEPAGE_ALIGN as u64) - 1)
            } else {
                0
            },
            failure_reason,
        })
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (dir, arena_path);
        Ok(NocowArenaOsProbeReport {
            fs_magic: 0,
            fs_type: "non-linux".to_owned(),
            is_btrfs: false,
            nocow_verified: false,
            o_direct_verified: false,
            capacity_bytes: 0,
            failure_reason: Some(
                "Linux FS_NOCOW_FL / O_DIRECT probe unavailable on non-Linux host; failing closed to VolatileRamOnly"
                    .to_owned(),
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cacheline_and_hugepage_alignment_and_dontneed() {
        let mut a64 = AlignedArena::new_cacheline_aligned(4096).expect("64B arena");
        assert!(a64.is_aligned_to(CACHELINE_ALIGN));
        a64.copy_from_slice_at(16, b"saebyeok").expect("copy ok");
        assert_eq!(&a64.as_slice()[16..24], b"saebyeok");
        a64.advise_dontneed_range(0, 4096).expect("dontneed ok");

        #[allow(unused_mut)]
        let mut a2m = AlignedArena::new_hugepage_aligned(16 * 1024 * 1024).expect("16MB arena");
        assert!(a2m.is_aligned_to(HUGEPAGE_ALIGN));
        assert_eq!(a2m.len(), 16 * 1024 * 1024);

        #[cfg(target_os = "linux")]
        {
            assert!(a2m.hugepage_advised());
            if let Ok(thp) = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled") {
                if thp.contains("[always]") || thp.contains("[madvise]") {
                    let vma_kb = read_linux_vma_anon_hugepages_kb(a2m.as_ptr_addr())
                        .expect("smaps VMA entry present");
                    assert_eq!(
                        vma_kb,
                        16 * 1024,
                        "expected 100% 2 MiB PMD AnonHugePages (16384 kB), got {vma_kb} kB"
                    );
                    assert!(a2m.advise_dontneed_range(0, 16 * 1024 * 1024).unwrap());
                    let after_reclaim_kb =
                        read_linux_vma_anon_hugepages_kb(a2m.as_ptr_addr()).unwrap_or(0);
                    assert_eq!(after_reclaim_kb, 0, "MADV_DONTNEED must reclaim PMD pages");
                }
            }
        }
    }

    #[test]
    fn test_arena_error_paths() {
        assert!(matches!(
            AlignedArena::new_zeroed(64, 32),
            Err(ArenaError::InvalidAlignment { align: 32 })
        ));
        let mut a = AlignedArena::new_cacheline_aligned(64).expect("arena");
        assert!(matches!(
            a.copy_from_slice_at(60, &[1u8; 8]),
            Err(ArenaError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn test_direct_arena_reader_alignment_and_batched_io() {
        let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let probe_file = tmp_dir.join(format!("direct_reader_probe_{}.bin", std::process::id()));
        let mut img = vec![0u8; 16 * 4096];
        for (i, b) in img.iter_mut().enumerate() {
            *b = ((i * 19 + 7) & 0xFF) as u8;
        }
        std::fs::write(&probe_file, &img).unwrap();

        let mut reader =
            DirectArenaReader::open_read_only(&probe_file, 8, false, 4096).expect("open reader");
        let mut arena = AlignedArena::new_hugepage_aligned(2 * 1024 * 1024).expect("2MB arena");

        // Unaligned file_offset MUST fail closed!
        let bad_req = [DirectReadReq {
            file_offset: 512,
            arena_offset: 0,
            byte_len: 4096,
        }];
        assert!(matches!(
            reader.read_batch_into_arena(&bad_req, &mut arena),
            Err(DirectIoError::UnalignedRequest { .. })
        ));

        // Overlapping arena ranges MUST fail closed!
        let overlap_reqs = [
            DirectReadReq {
                file_offset: 0,
                arena_offset: 0,
                byte_len: 8192,
            },
            DirectReadReq {
                file_offset: 8192,
                arena_offset: 4096,
                byte_len: 4096,
            },
        ];
        assert_eq!(
            reader.read_batch_into_arena(&overlap_reqs, &mut arena),
            Err(DirectIoError::OverlappingArenaRanges)
        );

        // Request exceeding MAX_DIRECT_READ_BYTES (u32/i32 truncation guard) MUST fail closed!
        let oversize_req = [DirectReadReq {
            file_offset: 0,
            arena_offset: 0,
            byte_len: MAX_DIRECT_READ_BYTES + 4096,
        }];
        assert!(matches!(
            reader.read_batch_into_arena(&oversize_req, &mut arena),
            Err(DirectIoError::RequestTooLarge { .. })
        ));

        // Disjoint batched lookahead read into 2 MiB-aligned arena
        let reqs = [
            DirectReadReq {
                file_offset: 4096,
                arena_offset: 0,
                byte_len: 8192,
            },
            DirectReadReq {
                file_offset: 8 * 4096,
                arena_offset: 8192,
                byte_len: 8192,
            },
        ];
        let telem = reader
            .read_batch_into_arena(&reqs, &mut arena)
            .expect("batched read ok");
        assert_eq!(telem.submitted_sqes, 2);
        assert_eq!(telem.completed_cqes, 2);
        assert_eq!(telem.total_bytes_read, 16_384);
        assert_eq!(&arena.as_slice()[0..8192], &img[4096..12_288]);
        assert_eq!(&arena.as_slice()[8192..16_384], &img[8 * 4096..10 * 4096]);

        drop(reader);

        // QD=128 batched read (> 64 requests) exercising seen_mask > 64 bits & *mut u8 DMA target
        let big_img: Vec<u8> = (0..(96 * 4096))
            .map(|i| (((i / 4096) * 37 + (i % 251)) & 0xFF) as u8)
            .collect();
        std::fs::write(&probe_file, &big_img).unwrap();
        let mut reader128 = DirectArenaReader::open_read_only(&probe_file, 128, false, 4096)
            .expect("open QD=128 reader");
        let mut reqs96 = Vec::with_capacity(96);
        for s in 0..96usize {
            reqs96.push(DirectReadReq {
                file_offset: (s * 4096) as u64,
                arena_offset: s * 4096,
                byte_len: 4096,
            });
        }
        let telem96 = reader128
            .read_batch_into_arena(&reqs96, &mut arena)
            .expect("96-SQE batched read ok");
        assert_eq!(telem96.submitted_sqes, 96);
        assert_eq!(telem96.completed_cqes, 96);
        assert_eq!(telem96.total_bytes_read, 96 * 4096);
        assert_eq!(&arena.as_slice()[..96 * 4096], big_img.as_slice());
        drop(reader128);
        let _ = std::fs::remove_file(&probe_file);
    }

    #[test]
    fn test_direct_arena_writer_2mib_alignment_and_roundtrip() {
        let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let probe_file = tmp_dir.join(format!("direct_writer_probe_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&probe_file);

        // Missing file MUST fail closed (`0` O_CREAT so `/dev/*` nodes can never be created as regular files).
        assert!(matches!(
            DirectArenaWriter::open_existing(&probe_file, 8, false, true, HUGEPAGE_ALIGN),
            Err(DirectIoError::OpenFailed { .. })
        ));

        // Pre-allocate backing file for 2 x 2 MiB extents.
        std::fs::write(&probe_file, vec![0u8; 4 * 1024 * 1024]).unwrap();

        let mut writer =
            DirectArenaWriter::open_existing(&probe_file, 8, false, true, HUGEPAGE_ALIGN)
                .expect("open writer");
        let mut src_arena =
            AlignedArena::new_hugepage_aligned(4 * 1024 * 1024).expect("4 MiB src arena");
        for (i, b) in src_arena.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 31 + 11) & 0xFF) as u8;
        }

        // Sub-2MiB eager 4 KiB write MUST be rejected when `extent_align = 2 MiB`.
        let small_4k = [DirectWriteReq {
            file_offset: 0,
            arena_offset: 0,
            byte_len: 4096,
        }];
        assert!(matches!(
            writer.write_batch_from_arena(&small_4k, &src_arena),
            Err(DirectIoError::UnalignedRequest { .. })
        ));

        // Overlapping file-offset extents MUST be rejected.
        let overlap_writes = [
            DirectWriteReq {
                file_offset: 0,
                arena_offset: 0,
                byte_len: HUGEPAGE_ALIGN,
            },
            DirectWriteReq {
                file_offset: 0,
                arena_offset: HUGEPAGE_ALIGN,
                byte_len: HUGEPAGE_ALIGN,
            },
        ];
        assert_eq!(
            writer.write_batch_from_arena(&overlap_writes, &src_arena),
            Err(DirectIoError::OverlappingFileRanges)
        );

        let valid_writes = [
            DirectWriteReq {
                file_offset: 0,
                arena_offset: 0,
                byte_len: HUGEPAGE_ALIGN,
            },
            DirectWriteReq {
                file_offset: HUGEPAGE_ALIGN as u64,
                arena_offset: HUGEPAGE_ALIGN,
                byte_len: HUGEPAGE_ALIGN,
            },
        ];
        let w_rep = writer
            .write_batch_from_arena(&valid_writes, &src_arena)
            .expect("2x2MiB batched write ok");
        assert_eq!(w_rep.total_bytes_written, 4 * 1024 * 1024);
        assert!(w_rep.dsync_active);
        drop(writer);

        let mut reader = DirectArenaReader::open_read_only(&probe_file, 8, false, HUGEPAGE_ALIGN)
            .expect("open reader");
        let mut dst_arena =
            AlignedArena::new_hugepage_aligned(4 * 1024 * 1024).expect("4 MiB dst arena");
        let read_reqs = [
            DirectReadReq {
                file_offset: 0,
                arena_offset: 0,
                byte_len: HUGEPAGE_ALIGN,
            },
            DirectReadReq {
                file_offset: HUGEPAGE_ALIGN as u64,
                arena_offset: HUGEPAGE_ALIGN,
                byte_len: HUGEPAGE_ALIGN,
            },
        ];
        let r_rep = reader
            .read_batch_into_arena(&read_reqs, &mut dst_arena)
            .expect("2x2MiB batched readback ok");
        assert_eq!(r_rep.total_bytes_read, 4 * 1024 * 1024);
        assert_eq!(dst_arena.as_slice(), src_arena.as_slice());

        drop(reader);
        let _ = std::fs::remove_file(&probe_file);

        // Embedded NUL byte in path MUST fail closed (`EINVAL=22` on Linux `io_uring`).
        let nul_path = std::path::Path::new("/dev/null\0extra");
        assert!(matches!(
            DirectArenaReader::open_read_only(nul_path, 4, true, 4096),
            Err(DirectIoError::OpenFailed { .. })
        ));
    }

    #[test]
    fn test_read_only_file_mmap_and_worker_thread_control() {
        let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let path = tmp_dir.join(format!("ro_mmap_probe_{}.bin", std::process::id()));
        let mut img = vec![0u8; 2 * 1024 * 1024 + 4096];
        for (i, b) in img.iter_mut().enumerate() {
            *b = ((i * 29 + 3) & 0xFF) as u8;
        }
        std::fs::write(&path, &img).unwrap();

        let mmap = ReadOnlyFileMmap::open_arena(&path).expect("open_arena ok");
        assert_eq!(mmap.len(), img.len());
        assert!(!mmap.is_empty());
        assert!(mmap.is_aligned_to(CACHELINE_ALIGN));
        assert_eq!(mmap.as_slice(), img.as_slice());
        mmap.reclaim_cold_pages().expect("reclaim_cold_pages ok");
        // Re-reading after reclaim reloads cleanly from backing file
        assert_eq!(&mmap.as_slice()[..64], &img[..64]);
        drop(mmap);
        let _ = std::fs::remove_file(&path);

        // Worker thread control helper is non-fatal and zero-panic across platforms
        let rep = std::thread::spawn(|| apply_worker_thread_affinity_and_nice(0, 4))
            .join()
            .expect("worker thread join");
        #[cfg(not(target_os = "linux"))]
        {
            assert_eq!(rep.pinned_cpu, None);
            assert!(!rep.nice_applied);
        }
        #[cfg(target_os = "linux")]
        {
            let _ = rep;
        }
    }

    #[test]
    fn test_discover_linux_physical_p_cores_and_1to1_pinning_nice0() {
        assert_eq!(parse_linux_cpu_list("0-3, 8, 10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_linux_cpu_list(" 4 , 2 , 4 , "), vec![2, 4]);
        assert!(parse_linux_cpu_list("").is_empty());

        let p_cores = discover_linux_physical_p_cores();
        let worker_cnt = default_physical_p_core_worker_count(8);
        assert!((1..=8).contains(&worker_cnt));

        #[cfg(target_os = "linux")]
        {
            assert!(!p_cores.is_empty(), "Linux physical P-core discovery must not be empty");
            // Verify zero duplicates and zero SMT sibling collisions
            for i in 0..p_cores.len() {
                for j in (i + 1)..p_cores.len() {
                    assert_ne!(p_cores[i], p_cores[j], "duplicate physical P-core ID");
                    let sib_path = format!(
                        "/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list",
                        p_cores[i]
                    );
                    if let Ok(raw) = std::fs::read_to_string(&sib_path) {
                        let sibs = parse_linux_cpu_list(&raw);
                        assert!(
                            !sibs.contains(&p_cores[j]),
                            "SMT sibling collision between cpu{} and cpu{}",
                            p_cores[i],
                            p_cores[j]
                        );
                    }
                }
            }

            // On Intel Hybrid i7-13700K (`cpu_core/cpus == "0-15"` with 5.4 GHz favored cores 8,10),
            // verify exact `[8, 10, 0, 2, 4, 6, 12, 14]` ordering.
            if let Ok(core_raw) = std::fs::read_to_string("/sys/devices/cpu_core/cpus") {
                if core_raw.trim() == "0-15" {
                    let f8 = std::fs::read_to_string(
                        "/sys/devices/system/cpu/cpu8/cpufreq/cpuinfo_max_freq",
                    )
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                    let f0 = std::fs::read_to_string(
                        "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq",
                    )
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                    if f8 == Some(5_400_000) && f0 == Some(5_300_000) {
                        assert_eq!(p_cores, vec![8, 10, 0, 2, 4, 6, 12, 14]);
                    }
                }
            }

            // Verify 1:1 disjoint physical P-core pinning and nice <= 0 (`0`, not `+5`!)
            let n_test = worker_cnt.min(p_cores.len());
            let mut pinned = Vec::with_capacity(n_test);
            for idx in 0..n_test {
                let (rep, obs_nice) = std::thread::spawn(move || {
                    let rep = apply_worker_thread_affinity_and_nice(idx, n_test);
                    let ni = unsafe {
                        let ep = __errno_location();
                        if !ep.is_null() {
                            *ep = 0;
                        }
                        getpriority(LINUX_PRIO_PROCESS, 0)
                    };
                    (rep, ni)
                })
                .join()
                .expect("join affinity probe");
                assert!(
                    obs_nice <= 0,
                    "worker nice must stay <= 0 (no +5 demotion), got {obs_nice}"
                );
                if let Some(cpu) = rep.pinned_cpu {
                    assert!(
                        !pinned.contains(&cpu),
                        "1:1 pinning collision on cpu{cpu}: {pinned:?}"
                    );
                    pinned.push(cpu);
                }
            }
            assert_eq!(pinned.len(), n_test);

            // Verify `[C-OPT-1]` CallerThreadAffinityGuard pins caller to `allowed_p[0]` (`cpu8`
            // 5.4 GHz on i7-13700K), handles nested guards with 0 redundant syscalls, and restores
            // the full original `sched_getaffinity` mask on Drop!
            let caller_restore_ok = std::thread::spawn(move || {
                let mut before_mask = [0u8; 128];
                let rc0 = unsafe { sched_getaffinity(0, 128, before_mask.as_mut_ptr()) };
                assert_eq!(rc0, 0);
                let before_ones: u32 = before_mask.iter().map(|b| b.count_ones()).sum();

                let p_cores = discover_linux_physical_p_cores();
                let expected_primary = p_cores.iter().copied().find(|&c| {
                    c / 8 < 128 && (before_mask[c / 8] & (1u8 << (c % 8))) != 0
                });

                {
                    let outer = pin_caller_thread_to_primary_p_core();
                    assert_eq!(outer.pinned_cpu(), expected_primary);
                    if before_ones > 1 {
                        assert!(outer.will_restore_on_drop());
                    }
                    let mut mid_mask = [0u8; 128];
                    assert_eq!(unsafe { sched_getaffinity(0, 128, mid_mask.as_mut_ptr()) }, 0);
                    assert_eq!(
                        mid_mask.iter().map(|b| b.count_ones()).sum::<u32>(),
                        1,
                        "caller thread must be pinned to exactly 1 physical P-core during active turn"
                    );
                    if let Some(cpu) = expected_primary {
                        assert_ne!(mid_mask[cpu / 8] & (1u8 << (cpu % 8)), 0);
                    }

                    // Nested guard must recognize single-CPU mask and NOT restore prematurely on inner drop.
                    {
                        let inner = pin_caller_thread_to_primary_p_core();
                        assert_eq!(inner.pinned_cpu(), expected_primary);
                        assert!(!inner.will_restore_on_drop());
                    }
                    let mut after_inner = [0u8; 128];
                    assert_eq!(
                        unsafe { sched_getaffinity(0, 128, after_inner.as_mut_ptr()) },
                        0
                    );
                    assert_eq!(after_inner, mid_mask);
                }

                let mut after_mask = [0u8; 128];
                assert_eq!(unsafe { sched_getaffinity(0, 128, after_mask.as_mut_ptr()) }, 0);
                after_mask == before_mask
            })
            .join()
            .expect("join caller affinity probe");
            assert!(
                caller_restore_ok,
                "CallerThreadAffinityGuard failed to restore original sched_getaffinity mask on Drop"
            );

            // Verify `/proc/meminfo` MemAvailable parser & live probe.
            assert_eq!(
                parse_mem_available_bytes_from_meminfo(
                    "MemTotal:       32600000 kB\nMemFree:         2000000 kB\nMemAvailable:   25165824 kB\n"
                ),
                Some(25_165_824usize * 1024)
            );
            let live_avail = read_linux_mem_available_bytes();
            assert!(
                live_avail.is_some_and(|b| b > 64 * 1024 * 1024),
                "expected > 64 MiB MemAvailable on Linux host, got {live_avail:?}"
            );
        }
    }
}
