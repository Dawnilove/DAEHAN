// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Persistent zero-spawn Layer-0 `DHPLE001` PLE lookup overlap worker (`saebyeok-ple-l0`,
//! `#![forbid(unsafe_code)]`, `0` per-step OS thread syscalls, `0 B` hot-loop heap allocation).
//!
//! Includes [`PleWorkerAliveGuard`] so an unexpected thread exit or unwind immediately latches
//! `worker_exited = true`, wakes any waiting caller on the [`Condvar`] (zero deadlock risk),
//! decrements [`active_ple_overlap_worker_count`], and cleanly joins on `Drop`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use saebyeok_contract::{PLE_HEAD_DIM, PLE_TOTAL_HEADS};
use saebyeok_cortex_gpu::MAX_BATCH_M;
use saebyeok_slab::{PleDirectStore, PleLookupStats};

pub(crate) const PLE_VEC_LEN: usize = PLE_TOTAL_HEADS * PLE_HEAD_DIM;

static ACTIVE_PLE_OVERLAP_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Number of live persistent Layer-0 [`PleOverlapWorker`] background threads across the process
/// (`0` expected after all [`crate::HeterogeneousInferenceEngine`] instances drop or unload).
#[must_use]
pub fn active_ple_overlap_worker_count() -> usize {
    ACTIVE_PLE_OVERLAP_WORKERS.load(Ordering::Acquire)
}

#[derive(Clone, Copy)]
struct PleBatchJob {
    job_gen: u64,
    m_width: usize,
    tokens: [u32; MAX_BATCH_M],
    eos: u32,
    p1: u32,
    p2: u32,
    seg_pos: usize,
    raw_single: Option<(u64, u64, u64, usize)>,
}

struct PleOverlapShared {
    shutdown: bool,
    worker_exited: bool,
    pending_job: Option<PleBatchJob>,
    completed_gen: u64,
    last_result: Result<(u64, u64, PleLookupStats), String>,
    out_emb_batch: Box<[[f32; PLE_VEC_LEN]; MAX_BATCH_M]>,
    store: Option<PleDirectStore>,
}

struct PleWorkerAliveGuard {
    shared: Arc<(Mutex<PleOverlapShared>, Condvar)>,
}

impl Drop for PleWorkerAliveGuard {
    fn drop(&mut self) {
        let mut g = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
        g.worker_exited = true;
        self.shared.1.notify_all();
        drop(g);
        ACTIVE_PLE_OVERLAP_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

fn run_ple_job_on_store(
    ple_store: &mut PleDirectStore,
    job: &PleBatchJob,
    local_emb: &mut [[f32; PLE_VEC_LEN]; MAX_BATCH_M],
) -> Result<(u64, u64, PleLookupStats), String> {
    if let Some((w_curr, w_prev1, w_prev2, sp)) = job.raw_single {
        let st = ple_store
            .lookup_token_ple_into(w_curr, w_prev1, w_prev2, sp, &mut local_emb[0])
            .map_err(|e| format!("PleDirectStore::lookup_token_ple_into failed: {e}"))?;
        return Ok((st.cache_hits as u64, st.cache_misses as u64, st));
    }

    let eos = job.eos;
    let mut p1 = job.p1;
    let mut p2 = job.p2;
    let mut sp = job.seg_pos;
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut first_stats = PleLookupStats::default();
    let m_clamped = job.m_width.min(MAX_BATCH_M);
    for (m, slot) in local_emb.iter_mut().take(m_clamped).enumerate() {
        let tok = job.tokens[m];
        let st = ple_store
            .lookup_token_ple_into(u64::from(tok), u64::from(p1), u64::from(p2), sp, slot)
            .map_err(|e| format!("PleDirectStore::lookup_token_ple_into failed: {e}"))?;
        if m == 0 {
            first_stats = st;
        }
        hits = hits.saturating_add(st.cache_hits as u64);
        misses = misses.saturating_add(st.cache_misses as u64);
        if tok == eos {
            p1 = eos;
            p2 = eos;
            sp = 0;
        } else {
            p2 = p1;
            p1 = tok;
            sp = sp.saturating_add(1);
        }
    }
    Ok((hits, misses, first_stats))
}

/// Persistent zero-spawn Layer-0 PLE lookup worker (`saebyeok-ple-l0`, `0` `unsafe`,
/// `0` per-step OS thread syscalls, `0 B` hot-loop heap allocation, cleanly joined on `Drop`).
pub struct PleOverlapWorker {
    shared: Arc<(Mutex<PleOverlapShared>, Condvar)>,
    next_gen: u64,
    join_handle: Option<JoinHandle<()>>,
}

impl PleOverlapWorker {
    /// Spawn a persistent `saebyeok-ple-l0` background thread; falls back cleanly to inline
    /// synchronous execution if OS thread creation (`pids.max` / `EAGAIN`) is constrained.
    pub(crate) fn spawn(store: PleDirectStore) -> Result<Self, String> {
        let shared = Arc::new((
            Mutex::new(PleOverlapShared {
                shutdown: false,
                worker_exited: false,
                pending_job: None,
                completed_gen: 0,
                last_result: Ok((0, 0, PleLookupStats::default())),
                out_emb_batch: Box::new([[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M]),
                store: Some(store),
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        ACTIVE_PLE_OVERLAP_WORKERS.fetch_add(1, Ordering::AcqRel);
        let join_handle = match thread::Builder::new()
            .name("saebyeok-ple-l0".to_owned())
            .spawn(move || {
                let _alive = PleWorkerAliveGuard {
                    shared: Arc::clone(&worker_shared),
                };
                let mut local_emb = Box::new([[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M]);
                let (lock, cvar) = &*worker_shared;
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                loop {
                    if guard.shutdown {
                        break;
                    }
                    let Some(job) = guard.pending_job.take() else {
                        guard = match cvar.wait(guard) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                        continue;
                    };
                    let mut store_opt = guard.store.take();
                    drop(guard);

                    let res = if let Some(ref mut ple_store) = store_opt {
                        run_ple_job_on_store(ple_store, &job, &mut local_emb)
                    } else {
                        Err("PleDirectStore missing from PleOverlapWorker".to_owned())
                    };

                    guard = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    guard.store = store_opt;
                    let copy_m = job.m_width.min(MAX_BATCH_M);
                    if res.is_ok() && copy_m > 0 {
                        guard.out_emb_batch[..copy_m].copy_from_slice(&local_emb[..copy_m]);
                    }
                    guard.last_result = res;
                    guard.completed_gen = job.job_gen;
                    cvar.notify_all();
                }
            }) {
            Ok(h) => Some(h),
            Err(_) => {
                ACTIVE_PLE_OVERLAP_WORKERS.fetch_sub(1, Ordering::AcqRel);
                None
            }
        };
        Ok(Self {
            shared,
            next_gen: 0,
            join_handle,
        })
    }

    #[inline]
    pub(crate) fn submit_batch(
        &mut self,
        m_width: usize,
        tokens: [u32; MAX_BATCH_M],
        eos: u32,
        p1: u32,
        p2: u32,
        seg_pos: usize,
    ) -> Result<u64, String> {
        let m_clamped = m_width.min(MAX_BATCH_M);
        self.next_gen = self.next_gen.saturating_add(1);
        let job_gen = self.next_gen;
        let job = PleBatchJob {
            job_gen,
            m_width: m_clamped,
            tokens,
            eos,
            p1,
            p2,
            seg_pos,
            raw_single: None,
        };
        let mut g = self
            .shared
            .0
            .lock()
            .map_err(|_| "PleOverlapWorker mutex poisoned".to_owned())?;
        if self.join_handle.is_none() {
            let mut store_opt = g.store.take();
            let mut local_emb = [[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M];
            let res = match store_opt.as_mut() {
                Some(st) => run_ple_job_on_store(st, &job, &mut local_emb),
                None => Err("PleDirectStore missing from inline PleOverlapWorker".to_owned()),
            };
            g.store = store_opt;
            if res.is_ok() && m_clamped > 0 {
                g.out_emb_batch[..m_clamped].copy_from_slice(&local_emb[..m_clamped]);
            }
            g.last_result = res;
            g.completed_gen = job_gen;
            return Ok(job_gen);
        }
        if g.worker_exited {
            return Err("PleOverlapWorker thread exited unexpectedly".to_owned());
        }
        g.pending_job = Some(job);
        self.shared.1.notify_one();
        Ok(job_gen)
    }

    #[inline]
    pub(crate) fn wait_batch(
        &self,
        job_gen: u64,
        m_width: usize,
        dst_emb: &mut [[f32; PLE_VEC_LEN]; MAX_BATCH_M],
    ) -> Result<(u64, u64), String> {
        let m_clamped = m_width.min(MAX_BATCH_M);
        let mut g = self
            .shared
            .0
            .lock()
            .map_err(|_| "PleOverlapWorker mutex poisoned".to_owned())?;
        while g.completed_gen < job_gen {
            if g.worker_exited {
                return Err("PleOverlapWorker thread exited during batch lookup".to_owned());
            }
            g = self
                .shared
                .1
                .wait(g)
                .map_err(|_| "PleOverlapWorker condvar wait poisoned".to_owned())?;
        }
        match &g.last_result {
            Ok((hits, misses, _)) => {
                if m_clamped > 0 {
                    dst_emb[..m_clamped].copy_from_slice(&g.out_emb_batch[..m_clamped]);
                }
                Ok((*hits, *misses))
            }
            Err(err) => Err(err.clone()),
        }
    }

    /// Single-token overlapped lookup helper for `CompactComposableBackend` (`ComposableV3Engine`).
    pub(crate) fn execute_overlapped_single<R, F>(
        &mut self,
        w_curr: u64,
        w_prev1: u64,
        w_prev2: u64,
        seg_pos: usize,
        out_single: &mut [f32; PLE_VEC_LEN],
        main_work: F,
    ) -> (Result<PleLookupStats, String>, R)
    where
        F: FnOnce() -> R,
    {
        self.next_gen = self.next_gen.saturating_add(1);
        let job_gen = self.next_gen;
        let job = PleBatchJob {
            job_gen,
            m_width: 1,
            tokens: [0u32; MAX_BATCH_M],
            eos: u32::MAX,
            p1: 0,
            p2: 0,
            seg_pos,
            raw_single: Some((w_curr, w_prev1, w_prev2, seg_pos)),
        };

        if self.join_handle.is_none() {
            let main_res = main_work();
            let ple_res = match self.shared.0.lock() {
                Ok(mut g) => match g.store.as_mut() {
                    Some(st) => st
                        .lookup_token_ple_into(w_curr, w_prev1, w_prev2, seg_pos, out_single)
                        .map_err(|e| format!("PleDirectStore lookup failed: {e}")),
                    None => Err("PleDirectStore missing from PleOverlapWorker".to_owned()),
                },
                Err(_) => Err("PleOverlapWorker mutex poisoned".to_owned()),
            };
            return (ple_res, main_res);
        }

        {
            let mut g = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
            if g.worker_exited {
                drop(g);
                let main_res = main_work();
                return (
                    Err("PleOverlapWorker thread exited unexpectedly".to_owned()),
                    main_res,
                );
            }
            g.pending_job = Some(job);
            self.shared.1.notify_one();
        }

        let main_res = main_work();

        let mut g = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
        while g.completed_gen < job_gen {
            if g.worker_exited {
                return (
                    Err("PleOverlapWorker thread exited during single lookup".to_owned()),
                    main_res,
                );
            }
            g = self.shared.1.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        let ple_res = match &g.last_result {
            Ok((_, _, st)) => {
                out_single.copy_from_slice(&g.out_emb_batch[0]);
                Ok(*st)
            }
            Err(e) => Err(e.clone()),
        };
        (ple_res, main_res)
    }

    #[inline]
    pub(crate) fn with_store<R>(&self, f: impl FnOnce(&PleDirectStore) -> R) -> Option<R> {
        let g = self.shared.0.lock().ok()?;
        g.store.as_ref().map(f)
    }

    #[inline]
    pub(crate) fn with_store_mut<R>(
        &mut self,
        f: impl FnOnce(&mut PleDirectStore) -> R,
    ) -> Option<R> {
        let mut g = self.shared.0.lock().ok()?;
        g.store.as_mut().map(f)
    }

    #[must_use]
    pub(crate) fn allocated_cache_bytes(&self) -> usize {
        self.with_store(PleDirectStore::allocated_cache_bytes)
            .unwrap_or(0)
    }

    #[must_use]
    pub(crate) fn cache_slots_and_bytes(&self) -> (usize, usize) {
        self.with_store(|st| (st.active_cache_slots(), st.allocated_cache_bytes()))
            .unwrap_or((0, 0))
    }

    pub(crate) fn resize_to_budget_mib(&self, target_mib: f64) -> Result<(), String> {
        let mut g = self
            .shared
            .0
            .lock()
            .map_err(|_| "PleOverlapWorker mutex poisoned".to_owned())?;
        if let Some(st) = g.store.as_mut() {
            let _ = st
                .resize_to_budget_mib(target_mib)
                .map_err(|e| format!("PleDirectStore::resize_to_budget_mib({target_mib}): {e}"))?;
        }
        Ok(())
    }
}

impl Drop for PleOverlapWorker {
    fn drop(&mut self) {
        {
            let mut g = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
            g.shutdown = true;
            self.shared.1.notify_all();
        }
        if let Some(h) = self.join_handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_alive_guard_unblocks_waiters_immediately_on_unexpected_thread_exit() {
        let shared = Arc::new((
            Mutex::new(PleOverlapShared {
                shutdown: false,
                worker_exited: false,
                pending_job: None,
                completed_gen: 0,
                last_result: Ok((0, 0, PleLookupStats::default())),
                out_emb_batch: Box::new([[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M]),
                store: None,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        ACTIVE_PLE_OVERLAP_WORKERS.fetch_add(1, Ordering::AcqRel);
        let h = thread::spawn(move || {
            let _guard = PleWorkerAliveGuard {
                shared: worker_shared,
            };
            // Simulate abrupt worker termination before completing job_gen 1
        });
        let _ = h.join();
        let worker = PleOverlapWorker {
            shared,
            next_gen: 1,
            join_handle: None,
        };
        let mut dst = [[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M];
        let err = worker
            .wait_batch(1, 1, &mut dst)
            .expect_err("exited worker must fail closed without hanging");
        assert!(err.contains("exited"), "got: {err}");
    }
}
