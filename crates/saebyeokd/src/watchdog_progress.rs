// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Progress-gated `sd_notify("WATCHDOG=1")` supervisor for `saebyeokd` (`#![forbid(unsafe_code)]`).
//!
//! Replaces unconditional `wd_in_long_op` exemption with an atomic `wd_progress_epoch` counter
//! bumped on every prefill batch, vision patch step, decode token, and model hot-swap stage:
//! - Legitimate multi-minute prefills / long generations / 35B hot-swaps keep advancing
//!   `wd_progress_epoch` and receive uninterrupted `WATCHDOG=1` keepalives.
//! - True hangs (deadlocked worker condvar, wedged GPU stream, stuck socket) stop advancing
//!   `wd_progress_epoch`; once stalled for `>= max_long_op_stall` (default `60 s`), keepalives
//!   cease so `systemd` (`WatchdogSec=15s`) deterministically recovers the service.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use saebyeok_gate::sd_notify_state;

/// Default maximum zero-progress duration tolerated during an active long operation (`60 s`).
pub const DEFAULT_LONG_OP_MAX_STALL: Duration = Duration::from_secs(60);

/// Default idle main-loop grace window before ceasing `WATCHDOG=1` (`10 s`).
pub const DEFAULT_IDLE_LOOP_MAX_STALL: Duration = Duration::from_secs(10);

/// Default watchdog check cadence (`4 s`, well under `systemd` `WatchdogSec=15s`).
pub const DEFAULT_WATCHDOG_TICK_INTERVAL: Duration = Duration::from_secs(4);

/// Shared lock-free progress & heartbeat state inspected by the watchdog supervisor thread.
#[derive(Debug)]
pub struct ProgressWatchdogState {
    stop: AtomicBool,
    in_long_op: AtomicBool,
    beat: AtomicU64,
    progress_epoch: AtomicU64,
    pings_emitted: AtomicU64,
    stall_latched: AtomicBool,
}

impl ProgressWatchdogState {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stop: AtomicBool::new(false),
            in_long_op: AtomicBool::new(false),
            beat: AtomicU64::new(1),
            progress_epoch: AtomicU64::new(1),
            pings_emitted: AtomicU64::new(0),
            stall_latched: AtomicBool::new(false),
        }
    }

    /// Bump the main-loop heartbeat counter (`1` relaxed atomic add).
    #[inline]
    pub fn record_loop_beat(&self) {
        self.beat.fetch_add(1, Ordering::Release);
    }

    /// Bump `wd_progress_epoch` on forward inference/load progress (`1` atomic add).
    #[inline]
    pub fn record_progress(&self) -> u64 {
        self.progress_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[must_use]
    #[inline]
    pub fn progress_epoch(&self) -> u64 {
        self.progress_epoch.load(Ordering::Acquire)
    }

    #[must_use]
    #[inline]
    pub fn pings_emitted(&self) -> u64 {
        self.pings_emitted.load(Ordering::Acquire)
    }

    #[must_use]
    #[inline]
    pub fn is_stall_latched(&self) -> bool {
        self.stall_latched.load(Ordering::Acquire)
    }

    /// Mark entry into a multi-step operation (prefill/decode/model load) with an RAII guard
    /// that automatically clears `in_long_op` on exit or early `?` return.
    #[must_use]
    pub fn enter_long_op(self: &Arc<Self>) -> LongOpProgressGuard {
        self.record_progress();
        self.in_long_op.store(true, Ordering::Release);
        LongOpProgressGuard {
            state: Arc::clone(self),
        }
    }
}

impl Default for ProgressWatchdogState {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII scope guard clearing `in_long_op` and bumping final progress when a turn/load finishes.
pub struct LongOpProgressGuard {
    state: Arc<ProgressWatchdogState>,
}

impl LongOpProgressGuard {
    #[inline]
    pub fn record_progress(&self) {
        let _ = self.state.record_progress();
    }
}

impl Drop for LongOpProgressGuard {
    fn drop(&mut self) {
        let _ = self.state.record_progress();
        self.state.in_long_op.store(false, Ordering::Release);
    }
}

/// Background progress-gated `sd_notify("WATCHDOG=1")` thread cleanly joined on `Drop`.
pub struct ProgressWatchdog {
    state: Arc<ProgressWatchdogState>,
    handle: Option<JoinHandle<()>>,
}

impl ProgressWatchdog {
    /// Spawn the production `sd_notify("WATCHDOG=1")` watchdog (`4 s` cadence, `60 s` long-op stall cap).
    #[must_use]
    pub fn spawn_default() -> Self {
        Self::spawn_with_notifier(
            DEFAULT_WATCHDOG_TICK_INTERVAL,
            DEFAULT_IDLE_LOOP_MAX_STALL,
            DEFAULT_LONG_OP_MAX_STALL,
            || {
                let _ = sd_notify_state("WATCHDOG=1");
            },
        )
    }

    /// Spawn with custom timing intervals and a custom notify callback (used by deterministic tests).
    #[must_use]
    pub fn spawn_with_notifier<F>(
        tick_interval: Duration,
        idle_max_stall: Duration,
        long_op_max_stall: Duration,
        mut notify_fn: F,
    ) -> Self
    where
        F: FnMut() + Send + 'static,
    {
        let state = Arc::new(ProgressWatchdogState::new());
        let st = Arc::clone(&state);
        let sleep_slice = tick_interval
            .checked_div(20)
            .unwrap_or(Duration::from_millis(10))
            .max(Duration::from_millis(5))
            .min(Duration::from_millis(100));

        let handle = thread::Builder::new()
            .name("saebyeok-wd".to_owned())
            .spawn(move || {
                let mut last_beat = st.beat.load(Ordering::Acquire);
                let mut last_prog = st.progress_epoch.load(Ordering::Acquire);
                let mut last_advance_at = Instant::now();

                while !st.stop.load(Ordering::Acquire) {
                    let tick_start = Instant::now();
                    while tick_start.elapsed() < tick_interval {
                        if st.stop.load(Ordering::Acquire) {
                            return;
                        }
                        thread::sleep(sleep_slice.min(
                            tick_interval.saturating_sub(tick_start.elapsed()),
                        ));
                    }
                    if st.stop.load(Ordering::Acquire) {
                        return;
                    }

                    let now = Instant::now();
                    let cur_beat = st.beat.load(Ordering::Acquire);
                    let cur_prog = st.progress_epoch.load(Ordering::Acquire);
                    let in_long = st.in_long_op.load(Ordering::Acquire);

                    let advanced = cur_beat != last_beat || cur_prog != last_prog;
                    if advanced {
                        last_beat = cur_beat;
                        last_prog = cur_prog;
                        last_advance_at = now;
                        st.stall_latched.store(false, Ordering::Release);
                        st.pings_emitted.fetch_add(1, Ordering::AcqRel);
                        notify_fn();
                    } else {
                        let allowed_stall = if in_long {
                            long_op_max_stall
                        } else {
                            idle_max_stall
                        };
                        if now.duration_since(last_advance_at) < allowed_stall {
                            st.pings_emitted.fetch_add(1, Ordering::AcqRel);
                            notify_fn();
                        } else {
                            st.stall_latched.store(true, Ordering::Release);
                        }
                    }
                }
            })
            .ok();

        Self { state, handle }
    }

    #[must_use]
    pub fn state(&self) -> &Arc<ProgressWatchdogState> {
        &self.state
    }
}

impl Drop for ProgressWatchdog {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_watchdog_protects_advancing_long_ops_and_stops_pinging_on_true_deadlock() {
        let ping_count = Arc::new(AtomicU64::new(0));
        let ping_c = Arc::clone(&ping_count);
        let wd = ProgressWatchdog::spawn_with_notifier(
            Duration::from_millis(25),
            Duration::from_millis(60),
            Duration::from_millis(110),
            move || {
                ping_c.fetch_add(1, Ordering::AcqRel);
            },
        );

        let guard = wd.state().enter_long_op();
        // 1. Advancing progress_epoch past 110 ms stall cap keeps watchdog pinging cleanly.
        for _ in 0..8 {
            thread::sleep(Duration::from_millis(25));
            guard.record_progress();
        }
        assert!(!wd.state().is_stall_latched());
        let active_pings = ping_count.load(Ordering::Acquire);
        assert!(active_pings >= 4, "expected ongoing pings, got {active_pings}");

        // 2. Simulate deadlock inside long op (0 progress updates for > 110 ms): pings MUST stop!
        thread::sleep(Duration::from_millis(180));
        assert!(
            wd.state().is_stall_latched(),
            "deadlocked long op must latch stall"
        );
        let frozen_pings = ping_count.load(Ordering::Acquire);
        thread::sleep(Duration::from_millis(80));
        assert_eq!(
            ping_count.load(Ordering::Acquire),
            frozen_pings,
            "stalled watchdog must emit 0 further WATCHDOG=1 pings"
        );

        // 3. Resuming progress clears stall latch immediately.
        guard.record_progress();
        thread::sleep(Duration::from_millis(50));
        assert!(!wd.state().is_stall_latched());
        assert!(ping_count.load(Ordering::Acquire) > frozen_pings);
        drop(guard);
    }
}
