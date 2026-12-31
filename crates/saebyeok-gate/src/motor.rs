// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Seat-isolated Linux Wayland GUI motor actuation (`VirtWayland` vs `SharedPrimary`),
//! `< 10 ms` `evdev` spinal preemption with `0xDAE4:0x0001` self-event filtering,
//! honest simulation vs live-helper `MotorExecReceipt`, bounded `500 ms` / `4096 B`
//! `ActuatorHelperBridge`, and ephemeral virtual-session child-process registry.

mod helper;
mod process;

use std::time::Instant;

use saebyeok_contract::{
    BoundedGuiOp, MotorSurfaceMode, LINUX_BUS_VIRTUAL, SAEBYEOK_VIRTUAL_INPUT_PID,
    SAEBYEOK_VIRTUAL_INPUT_VID,
};
use saebyeok_core::{
    evaluate_motor_reflex_step, is_saebyeok_virtual_self_device, MotorReflexDecision,
};

use crate::cfg::{hash_lp_bytes, validate_safe_text};
use crate::crypto::Sha256;
use crate::error::GateError;

pub use self::helper::{
    ActuatorHelperActuationReply, ActuatorHelperBridge, ActuatorHelperStatus,
    HELPER_MAX_LINE_BYTES, HELPER_RPC_TIMEOUT,
};
pub use self::process::{
    ActionOutcomeTelemetry, MetacognitiveRollbackReport, ProcessReapReport, VirtualProcessRegistry,
};

/// Default headless virtual Wayland display socket name (non-`seat0`).
pub const DEFAULT_VIRT_WAYLAND_DISPLAY: &str = "saebyeok-virt-0";
/// Mandatory prefix for isolated `VirtWayland` displays.
pub const VIRT_WAYLAND_DISPLAY_PREFIX: &str = "saebyeok-virt-";
/// Dedicated non-`seat0` Linux seat identifier for background AI workspaces.
pub const VIRT_WAYLAND_SEAT_ID: &str = "seat_saebyeok";
/// Primary physical desktop seat identifier.
pub const SHARED_PRIMARY_SEAT_ID: &str = "seat0";
/// Default human sovereignty holdoff window (`1,500 ms`) after physical `evdev` preemption.
pub const DEFAULT_HOLDOFF_COOLDOWN_MS: u64 = 1_500;
/// Upper bound for configurable holdoff cooldown (`60,000 ms`).
pub const MAX_HOLDOFF_COOLDOWN_MS: u64 = 60_000;
/// Maximum closed `BoundedGuiOp` primitives per `GuiMotorSpec` batch.
pub const MAX_GUI_MOTOR_OPS: usize = 64;
/// Maximum simultaneously tracked virtual pressed keys/buttons (`<= 16`).
pub const MAX_TRACKED_PRESSED_KEYS: usize = 16;
/// Hard latency ceiling (`< 10.0 ms`) for physical `evdev` spinal preemption.
pub const MOTOR_PREEMPT_SLA_MS: f64 = 10.0;
/// Hard latency ceiling (`< 240.0 ms` = `< 0.24 s`) for atomic virtual-process + WAL rollback.
pub const ATOMIC_ROLLBACK_SLA_MS: f64 = 240.0;

/// Closed, seat-scoped GUI motor actuation specification (`0` raw shell, `0` free argv).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiMotorSpec {
    pub surface_mode: MotorSurfaceMode,
    pub ops: Vec<BoundedGuiOp>,
    pub wayland_display: String,
    pub seat_id: String,
    pub holdoff_cooldown_ms: u64,
}

impl GuiMotorSpec {
    /// Constructs a background headless `VirtWayland` motor spec (`ID_SEAT=seat_saebyeok`).
    #[must_use]
    pub fn virt_wayland(wayland_display: impl Into<String>, ops: Vec<BoundedGuiOp>) -> Self {
        Self {
            surface_mode: MotorSurfaceMode::VirtWayland,
            ops,
            wayland_display: wayland_display.into(),
            seat_id: VIRT_WAYLAND_SEAT_ID.to_string(),
            holdoff_cooldown_ms: DEFAULT_HOLDOFF_COOLDOWN_MS,
        }
    }

    /// Constructs an explicit `SharedPrimary` (`seat0`) motor spec guarded by `< 10 ms` `evdev` yield.
    #[must_use]
    pub fn shared_primary(
        wayland_display: impl Into<String>,
        ops: Vec<BoundedGuiOp>,
        holdoff_cooldown_ms: u64,
    ) -> Self {
        Self {
            surface_mode: MotorSurfaceMode::SharedPrimary,
            ops,
            wayland_display: wayland_display.into(),
            seat_id: SHARED_PRIMARY_SEAT_ID.to_string(),
            holdoff_cooldown_ms,
        }
    }

    /// Returns `true` when this packet consists strictly of emergency [`BoundedGuiOp::ReleaseAll`] ops.
    #[must_use]
    pub fn is_emergency_release_only(&self) -> bool {
        !self.ops.is_empty()
            && self
                .ops
                .iter()
                .all(|op| matches!(op, BoundedGuiOp::ReleaseAll))
    }

    /// Fail-closed structural, seat-isolation, and bounds validation.
    pub fn validate(&self) -> Result<(), GateError> {
        validate_safe_text(&self.wayland_display)?;
        validate_safe_text(&self.seat_id)?;

        if self.ops.is_empty() {
            return Err(GateError::InvalidCfg(
                "GuiMotorSpec ops cannot be empty".into(),
            ));
        }
        if self.ops.len() > MAX_GUI_MOTOR_OPS {
            return Err(GateError::InvalidCfg(format!(
                "GuiMotorSpec ops count {} exceeds cap {}",
                self.ops.len(),
                MAX_GUI_MOTOR_OPS
            )));
        }
        for (idx, op) in self.ops.iter().enumerate() {
            if !op.is_valid() {
                return Err(GateError::InvalidCfg(format!(
                    "GuiMotorSpec op[{idx}] failed BoundedGuiOp::is_valid(): {op:?}"
                )));
            }
        }
        if self.holdoff_cooldown_ms == 0 || self.holdoff_cooldown_ms > MAX_HOLDOFF_COOLDOWN_MS {
            return Err(GateError::InvalidCfg(format!(
                "GuiMotorSpec holdoff_cooldown_ms {} out of range (1..={})",
                self.holdoff_cooldown_ms, MAX_HOLDOFF_COOLDOWN_MS
            )));
        }

        validate_wayland_token(&self.wayland_display, "wayland_display")?;
        validate_wayland_token(&self.seat_id, "seat_id")?;

        match self.surface_mode {
            MotorSurfaceMode::VirtWayland => {
                if !self.wayland_display.starts_with(VIRT_WAYLAND_DISPLAY_PREFIX)
                    || self.wayland_display.len() <= VIRT_WAYLAND_DISPLAY_PREFIX.len()
                {
                    return Err(GateError::ConfinementViolation(format!(
                        "VirtWayland requires wayland_display prefix '{VIRT_WAYLAND_DISPLAY_PREFIX}' (got '{}')",
                        self.wayland_display
                    )));
                }
                if self.wayland_display.to_ascii_lowercase().contains("seat0") {
                    return Err(GateError::ConfinementViolation(
                        "VirtWayland display must not reference seat0".into(),
                    ));
                }
                if self.seat_id != VIRT_WAYLAND_SEAT_ID {
                    return Err(GateError::ConfinementViolation(format!(
                        "VirtWayland requires isolated seat '{VIRT_WAYLAND_SEAT_ID}' (got '{}')",
                        self.seat_id
                    )));
                }
            }
            MotorSurfaceMode::SharedPrimary => {
                if self.seat_id != SHARED_PRIMARY_SEAT_ID {
                    return Err(GateError::ConfinementViolation(format!(
                        "SharedPrimary requires seat '{SHARED_PRIMARY_SEAT_ID}' (got '{}')",
                        self.seat_id
                    )));
                }
            }
        }

        Ok(())
    }

    /// Length-prefixed canonical SHA-256 serialization for HMAC-SHA256 operator approval binding.
    pub fn hash_into(&self, h: &mut Sha256) {
        h.update(&[self.surface_mode.as_u8()]);
        hash_lp_bytes(h, self.wayland_display.as_bytes());
        hash_lp_bytes(h, self.seat_id.as_bytes());
        h.update(&self.holdoff_cooldown_ms.to_le_bytes());
        h.update(&(self.ops.len() as u64).to_le_bytes());
        for op in &self.ops {
            match *op {
                BoundedGuiOp::PointerMove { x_px, y_px } => {
                    h.update(&[1u8]);
                    h.update(&x_px.to_le_bytes());
                    h.update(&y_px.to_le_bytes());
                }
                BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
                    h.update(&[2u8, button]);
                    h.update(&x_px.to_le_bytes());
                    h.update(&y_px.to_le_bytes());
                }
                BoundedGuiOp::KeyTap { keycode } => {
                    h.update(&[3u8]);
                    h.update(&keycode.to_le_bytes());
                }
                BoundedGuiOp::ReleaseAll => {
                    h.update(&[4u8]);
                }
            }
        }
    }
}

pub(super) fn validate_wayland_token(val: &str, field: &str) -> Result<(), GateError> {
    if val.is_empty() || val.len() > 64 {
        return Err(GateError::InvalidCfg(format!(
            "{field} length must be 1..=64 bytes"
        )));
    }
    if val.contains("..") {
        return Err(GateError::ConfinementViolation(format!(
            "{field} must not contain '..'"
        )));
    }
    if !val
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(GateError::InvalidCfg(format!(
            "{field} contains forbidden characters: '{val}'"
        )));
    }
    Ok(())
}

/// Physical or virtual `evdev` device event observed by `saebyeok-gated` outside the LLM loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvdevInputEvent {
    pub bus_type: u16,
    pub vendor_id: u16,
    pub product_id: u16,
    pub event_mono_ms: u64,
    pub epoll_dispatch_us: u64,
}

impl EvdevInputEvent {
    /// Constructs an event tagged with SAEBYEOK's own virtual input descriptor (`0x0006`, `0xDAE4:0x0001`).
    #[must_use]
    pub const fn saebyeok_virtual_self(event_mono_ms: u64, epoll_dispatch_us: u64) -> Self {
        Self {
            bus_type: LINUX_BUS_VIRTUAL,
            vendor_id: SAEBYEOK_VIRTUAL_INPUT_VID,
            product_id: SAEBYEOK_VIRTUAL_INPUT_PID,
            event_mono_ms,
            epoll_dispatch_us,
        }
    }

    /// Constructs a physical USB HID human input event (`BUS_USB = 0x0003`).
    #[must_use]
    pub const fn physical_usb_human(
        vendor_id: u16,
        product_id: u16,
        event_mono_ms: u64,
        epoll_dispatch_us: u64,
    ) -> Self {
        Self {
            bus_type: 0x0003,
            vendor_id,
            product_id,
            event_mono_ms,
            epoll_dispatch_us,
        }
    }
}

/// Receipt emitted whenever `MotorSpinalController` processes an `evdev` event.
#[derive(Debug, Clone, PartialEq)]
pub struct PreemptEventReceipt {
    pub surface_mode: MotorSurfaceMode,
    pub is_virtual_self_event: bool,
    pub preempted: bool,
    pub released_key_count: usize,
    pub remaining_stuck_keys: usize,
    pub emitted_ops: Vec<BoundedGuiOp>,
    pub holdoff_until_mono_ms: u64,
    pub preempt_total_us: u64,
    pub within_10ms_sla: bool,
    pub decision: MotorReflexDecision,
}

/// Honest motor actuation receipt returned in [`crate::gate::GateOutcome::GuiMotorExecuted`]:
/// - When `--helper-bin` is NOT attached (`simulated == true`), `ops_executed` is strictly `0`
///   (zero kernel/Wayland input events were genuinely injected!) and `ops_simulated` records
///   the policy-evaluated op count.
/// - When `--helper-bin` IS attached (`simulated == false`), `ops_executed` records the exact
///   count of operations confirmed by the live C11 Wayland/evdev helper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotorExecReceipt {
    pub surface_mode: MotorSurfaceMode,
    pub wayland_display: String,
    pub seat_id: String,
    pub ops_executed: usize,
    pub ops_simulated: usize,
    pub simulated: bool,
    pub preempted: bool,
    pub release_all_emitted: bool,
    pub stuck_keys: usize,
    pub seat0_uinput_accessed: bool,
    pub seat0_interference: bool,
    pub holdoff_until_mono_ms: u64,
    pub preempt_total_us: u64,
    pub within_10ms_sla: bool,
}

impl MotorExecReceipt {
    #[must_use]
    pub fn preempt_total_ms(&self) -> f64 {
        self.preempt_total_us as f64 / 1000.0
    }
}

/// Ring-3 spinal motor reflex controller enforcing Wayland seat isolation and `< 10 ms` human yield.
#[derive(Debug, Clone)]
pub struct MotorSpinalController {
    pressed_keys: Vec<u16>,
    last_physical_evdev_mono_ms: Option<u64>,
    holdoff_until_mono_ms: u64,
    last_epoll_dispatch_us: u64,
    uinput_seat0_opens: u64,
    total_virt_wayland_ops: u64,
    total_shared_primary_ops: u64,
    total_preemptions: u64,
    total_self_events_filtered: u64,
}

impl Default for MotorSpinalController {
    fn default() -> Self {
        Self::new()
    }
}

impl MotorSpinalController {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pressed_keys: Vec::with_capacity(MAX_TRACKED_PRESSED_KEYS),
            last_physical_evdev_mono_ms: None,
            holdoff_until_mono_ms: 0,
            last_epoll_dispatch_us: 150,
            uinput_seat0_opens: 0,
            total_virt_wayland_ops: 0,
            total_shared_primary_ops: 0,
            total_preemptions: 0,
            total_self_events_filtered: 0,
        }
    }

    #[must_use]
    pub fn pressed_keys(&self) -> &[u16] {
        &self.pressed_keys
    }

    pub fn clear_pressed_keys(&mut self) {
        self.pressed_keys.clear();
    }

    #[must_use]
    pub fn uinput_seat0_opens(&self) -> u64 {
        self.uinput_seat0_opens
    }

    #[must_use]
    pub fn total_virt_wayland_ops(&self) -> u64 {
        self.total_virt_wayland_ops
    }

    #[must_use]
    pub fn total_shared_primary_ops(&self) -> u64 {
        self.total_shared_primary_ops
    }

    #[must_use]
    pub fn total_preemptions(&self) -> u64 {
        self.total_preemptions
    }

    #[must_use]
    pub fn total_self_events_filtered(&self) -> u64 {
        self.total_self_events_filtered
    }

    #[must_use]
    pub fn holdoff_until_mono_ms(&self) -> u64 {
        self.holdoff_until_mono_ms
    }

    pub fn set_epoll_dispatch_us(&mut self, epoll_dispatch_us: u64) {
        self.last_epoll_dispatch_us = epoll_dispatch_us;
    }

    /// Registers an active held virtual keycode (capped at `<= 16`) for `SharedPrimary` release tracking.
    pub fn hold_virtual_key(&mut self, keycode: u16) -> Result<(), GateError> {
        if !(BoundedGuiOp::KeyTap { keycode }).is_valid() {
            return Err(GateError::InvalidCfg(format!(
                "invalid virtual keycode {keycode}"
            )));
        }
        if self.pressed_keys.contains(&keycode) {
            return Ok(());
        }
        if self.pressed_keys.len() >= MAX_TRACKED_PRESSED_KEYS {
            return Err(GateError::QuotaExceeded(format!(
                "tracked virtual pressed keys cap ({MAX_TRACKED_PRESSED_KEYS}) reached"
            )));
        }
        self.pressed_keys.push(keycode);
        Ok(())
    }

    /// Processes an incoming `evdev` event outside the LLM inference loop.
    pub fn on_evdev_event(
        &mut self,
        surface_mode: MotorSurfaceMode,
        event: EvdevInputEvent,
        holdoff_cooldown_ms: u64,
    ) -> PreemptEventReceipt {
        let t0 = Instant::now();
        let cooldown = if holdoff_cooldown_ms == 0 {
            DEFAULT_HOLDOFF_COOLDOWN_MS
        } else {
            holdoff_cooldown_ms.min(MAX_HOLDOFF_COOLDOWN_MS)
        };
        let is_self =
            is_saebyeok_virtual_self_device(event.bus_type, event.vendor_id, event.product_id);
        self.last_epoll_dispatch_us = event.epoll_dispatch_us;

        if is_self {
            self.total_self_events_filtered = self.total_self_events_filtered.saturating_add(1);
            let decision = evaluate_motor_reflex_step(
                surface_mode,
                true,
                0.0,
                cooldown as f64,
                self.pressed_keys.len() as u32,
                event.epoll_dispatch_us as f64,
            );
            let model_us = (decision.preempt_total_ms * 1000.0).round() as u64;
            let wall_us = t0.elapsed().as_micros() as u64;
            let total_us = model_us.max(wall_us);
            return PreemptEventReceipt {
                surface_mode,
                is_virtual_self_event: true,
                preempted: false,
                released_key_count: 0,
                remaining_stuck_keys: self.pressed_keys.len(),
                emitted_ops: Vec::new(),
                holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                preempt_total_us: total_us,
                within_10ms_sla: decision.within_10ms_sla
                    && (total_us as f64 / 1000.0) < MOTOR_PREEMPT_SLA_MS,
                decision,
            };
        }

        self.last_physical_evdev_mono_ms = Some(event.event_mono_ms);
        let decision = evaluate_motor_reflex_step(
            surface_mode,
            false,
            0.0,
            cooldown as f64,
            self.pressed_keys.len() as u32,
            event.epoll_dispatch_us as f64,
        );

        let mut emitted_ops = Vec::new();
        let mut released_key_count = 0usize;
        let preempted = surface_mode == MotorSurfaceMode::SharedPrimary && decision.yield_active;

        if preempted {
            released_key_count = self.pressed_keys.len();
            self.pressed_keys.clear();
            emitted_ops.push(BoundedGuiOp::ReleaseAll);
            let new_until = event.event_mono_ms.saturating_add(cooldown);
            if new_until > self.holdoff_until_mono_ms {
                self.holdoff_until_mono_ms = new_until;
            }
            self.total_preemptions = self.total_preemptions.saturating_add(1);
        }

        let wall_us = t0.elapsed().as_micros() as u64;
        let model_us = (decision.preempt_total_ms * 1000.0).round() as u64;
        let total_us = model_us.max(wall_us);
        let within_sla =
            decision.within_10ms_sla && ((total_us as f64) / 1000.0) < MOTOR_PREEMPT_SLA_MS;

        PreemptEventReceipt {
            surface_mode,
            is_virtual_self_event: false,
            preempted,
            released_key_count,
            remaining_stuck_keys: self.pressed_keys.len(),
            emitted_ops,
            holdoff_until_mono_ms: self.holdoff_until_mono_ms,
            preempt_total_us: total_us,
            within_10ms_sla: within_sla,
            decision,
        }
    }

    /// Evaluates seat isolation & spinal reflex state without claiming live OS injection unless
    /// `ActuatorHelperBridge` confirms execution (`simulated: true`, `ops_executed: 0`).
    pub fn execute_gui_motor(
        &mut self,
        spec: &GuiMotorSpec,
        now_mono_ms: u64,
    ) -> Result<MotorExecReceipt, GateError> {
        spec.validate()?;
        let t0 = Instant::now();

        let human_delta_ms = match self.last_physical_evdev_mono_ms {
            Some(last) if now_mono_ms >= last => (now_mono_ms - last) as f64,
            Some(_) => 0.0,
            None => f64::from(u32::MAX),
        };

        let decision = evaluate_motor_reflex_step(
            spec.surface_mode,
            false,
            human_delta_ms,
            spec.holdoff_cooldown_ms as f64,
            self.pressed_keys.len() as u32,
            self.last_epoll_dispatch_us as f64,
        );

        let wall_us = t0.elapsed().as_micros() as u64;
        let model_us = (decision.preempt_total_ms * 1000.0).round() as u64;
        let preempt_total_us = model_us.max(wall_us);
        let within_10ms_sla = decision.within_10ms_sla
            && ((preempt_total_us as f64) / 1000.0) < MOTOR_PREEMPT_SLA_MS;

        match spec.surface_mode {
            MotorSurfaceMode::VirtWayland => {
                let release_all_emitted = spec
                    .ops
                    .iter()
                    .any(|op| matches!(op, BoundedGuiOp::ReleaseAll));
                self.total_virt_wayland_ops = self
                    .total_virt_wayland_ops
                    .saturating_add(spec.ops.len() as u64);
                Ok(MotorExecReceipt {
                    surface_mode: MotorSurfaceMode::VirtWayland,
                    wayland_display: spec.wayland_display.clone(),
                    seat_id: spec.seat_id.clone(),
                    ops_executed: 0,
                    ops_simulated: spec.ops.len(),
                    simulated: true,
                    preempted: false,
                    release_all_emitted,
                    stuck_keys: 0,
                    seat0_uinput_accessed: false,
                    seat0_interference: decision.seat0_interference,
                    holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                    preempt_total_us,
                    within_10ms_sla,
                })
            }
            MotorSurfaceMode::SharedPrimary => {
                // GATE-18: Emergency ReleaseAll-only always clears held keys even during holdoff!
                if spec.is_emergency_release_only() {
                    self.pressed_keys.clear();
                    return Ok(MotorExecReceipt {
                        surface_mode: MotorSurfaceMode::SharedPrimary,
                        wayland_display: spec.wayland_display.clone(),
                        seat_id: spec.seat_id.clone(),
                        ops_executed: 0,
                        ops_simulated: spec.ops.len(),
                        simulated: true,
                        preempted: false,
                        release_all_emitted: true,
                        stuck_keys: 0,
                        seat0_uinput_accessed: false,
                        seat0_interference: false,
                        holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                        preempt_total_us,
                        within_10ms_sla,
                    });
                }

                let holdoff_active = now_mono_ms < self.holdoff_until_mono_ms;
                if !decision.allow_actuation || decision.yield_active || holdoff_active {
                    self.pressed_keys.clear();
                    self.total_preemptions = self.total_preemptions.saturating_add(1);
                    return Ok(MotorExecReceipt {
                        surface_mode: MotorSurfaceMode::SharedPrimary,
                        wayland_display: spec.wayland_display.clone(),
                        seat_id: spec.seat_id.clone(),
                        ops_executed: 0,
                        ops_simulated: 0,
                        simulated: true,
                        preempted: true,
                        release_all_emitted: true,
                        stuck_keys: 0,
                        seat0_uinput_accessed: false,
                        seat0_interference: false,
                        holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                        preempt_total_us,
                        within_10ms_sla,
                    });
                }

                let mut release_all_emitted = false;
                for op in &spec.ops {
                    if matches!(op, BoundedGuiOp::ReleaseAll) {
                        self.pressed_keys.clear();
                        release_all_emitted = true;
                    }
                }
                self.total_shared_primary_ops = self
                    .total_shared_primary_ops
                    .saturating_add(spec.ops.len() as u64);

                Ok(MotorExecReceipt {
                    surface_mode: MotorSurfaceMode::SharedPrimary,
                    wayland_display: spec.wayland_display.clone(),
                    seat_id: spec.seat_id.clone(),
                    ops_executed: 0,
                    ops_simulated: spec.ops.len(),
                    simulated: true,
                    preempted: false,
                    release_all_emitted,
                    stuck_keys: self.pressed_keys.len(),
                    seat0_uinput_accessed: false,
                    seat0_interference: false,
                    holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                    preempt_total_us,
                    within_10ms_sla,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_motor_spec_enforces_seat_isolation_and_bounds() {
        let ok_virt = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![
                BoundedGuiOp::PointerMove { x_px: 320, y_px: 240 },
                BoundedGuiOp::ButtonClick {
                    button: 1,
                    x_px: 320,
                    y_px: 240,
                },
                BoundedGuiOp::KeyTap { keycode: 30 },
            ],
        );
        assert!(ok_virt.validate().is_ok());

        let mut bad_display = ok_virt.clone();
        bad_display.wayland_display = "wayland-0".into();
        assert!(matches!(
            bad_display.validate(),
            Err(GateError::ConfinementViolation(_))
        ));

        let mut bad_seat = ok_virt.clone();
        bad_seat.seat_id = "seat0".into();
        assert!(matches!(
            bad_seat.validate(),
            Err(GateError::ConfinementViolation(_))
        ));

        let bad_key = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::KeyTap { keycode: 116 }],
        );
        assert!(matches!(bad_key.validate(), Err(GateError::InvalidCfg(_))));

        let too_many = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::ReleaseAll; MAX_GUI_MOTOR_OPS + 1],
        );
        assert!(matches!(too_many.validate(), Err(GateError::InvalidCfg(_))));

        let bidi_disp = GuiMotorSpec::virt_wayland(
            "saebyeok-virt-\u{202E}0",
            vec![BoundedGuiOp::ReleaseAll],
        );
        assert!(matches!(
            bidi_disp.validate(),
            Err(GateError::BidiOrControlChar(_))
        ));
    }

    #[test]
    fn shared_primary_filters_self_device_and_reports_honest_simulation_receipt() {
        let mut ctrl = MotorSpinalController::new();
        ctrl.hold_virtual_key(30).unwrap();
        ctrl.hold_virtual_key(31).unwrap();
        ctrl.hold_virtual_key(32).unwrap();
        ctrl.hold_virtual_key(33).unwrap();
        assert_eq!(ctrl.pressed_keys().len(), 4);

        let self_ev = EvdevInputEvent::saebyeok_virtual_self(10_000, 120);
        let self_rec = ctrl.on_evdev_event(MotorSurfaceMode::SharedPrimary, self_ev, 1_500);
        assert!(self_rec.is_virtual_self_event);
        assert!(!self_rec.preempted);
        assert_eq!(self_rec.remaining_stuck_keys, 4);

        let human_ev = EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 10_050, 180);
        let preempt = ctrl.on_evdev_event(MotorSurfaceMode::SharedPrimary, human_ev, 1_500);
        assert!(!preempt.is_virtual_self_event);
        assert!(preempt.preempted);
        assert_eq!(preempt.released_key_count, 4);
        assert_eq!(preempt.remaining_stuck_keys, 0);
        assert_eq!(preempt.emitted_ops, vec![BoundedGuiOp::ReleaseAll]);
        assert!(preempt.within_10ms_sla);
        assert_eq!(preempt.holdoff_until_mono_ms, 11_550);

        let shared_spec = GuiMotorSpec::shared_primary(
            "wayland-0",
            vec![BoundedGuiOp::PointerMove { x_px: 100, y_px: 100 }],
            1_500,
        );
        let during_holdoff = ctrl.execute_gui_motor(&shared_spec, 10_500).unwrap();
        assert!(during_holdoff.preempted);
        assert!(during_holdoff.simulated);
        assert_eq!(during_holdoff.ops_executed, 0);
        assert_eq!(during_holdoff.ops_simulated, 0);
        assert!(during_holdoff.release_all_emitted);

        let virt_spec = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::PointerMove { x_px: 400, y_px: 300 }],
        );
        let virt_res = ctrl.execute_gui_motor(&virt_spec, 10_500).unwrap();
        assert!(!virt_res.preempted);
        assert!(virt_res.simulated);
        assert_eq!(virt_res.ops_executed, 0);
        assert_eq!(virt_res.ops_simulated, 1);
        assert!(!virt_res.seat0_uinput_accessed);
        assert!(!virt_res.seat0_interference);

        let after_holdoff = ctrl.execute_gui_motor(&shared_spec, 11_600).unwrap();
        assert!(!after_holdoff.preempted);
        assert!(after_holdoff.simulated);
        assert_eq!(after_holdoff.ops_executed, 0);
        assert_eq!(after_holdoff.ops_simulated, 1);
    }
}
