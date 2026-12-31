// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Bounded `500 ms` / `4096 B` RAII stdin/stdout pipe bridge (`ActuatorHelperBridge`) to the
//! C11 `linux_motor_wayland_probe --daemon-helper` process (`0` shell calls, immediate child
//! kill on line overflow or RPC timeout).

#[cfg(feature = "desktop-motor")]
use std::fs;
#[cfg(feature = "desktop-motor")]
use std::io::{BufRead, BufReader, Read};
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin};
#[cfg(feature = "desktop-motor")]
use std::process::{Command, Stdio};
use std::sync::mpsc::Receiver;
#[cfg(feature = "desktop-motor")]
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_contract::{BoundedGuiOp, MotorSurfaceMode};

#[cfg(feature = "desktop-motor")]
use crate::cfg::validate_safe_text;
use crate::error::GateError;

use super::process::kill_linux_descendants;
#[cfg(feature = "desktop-motor")]
use super::{validate_wayland_token, VIRT_WAYLAND_DISPLAY_PREFIX, VIRT_WAYLAND_SEAT_ID};

/// Maximum single response line length (`4,096 B`) accepted from the C11 actuator helper (`M3`).
pub const HELPER_MAX_LINE_BYTES: usize = 4096;

/// Hard per-command response deadline (`500 ms`) on `ActuatorHelperBridge`; exceeding this
/// deadline immediately kills and reaps the helper process (`M3` / `GATE-08`).
pub const HELPER_RPC_TIMEOUT: Duration = Duration::from_millis(500);

#[cfg(feature = "desktop-motor")]
const HELPER_STARTUP_TIMEOUT: Duration = Duration::from_secs(2);

/// Live telemetry reported by the C11 `--daemon-helper` actuator/evdev bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActuatorHelperStatus {
    pub display_path: String,
    pub seat_id: String,
    pub evdev_fds: u64,
    pub preempt_events: u64,
    pub wayland_clients: u64,
    pub seat0_uinput_opens: u64,
    pub stuck_keys: u64,
}

/// Response parsed from `ACTUATE` or `RELEASE_ALL` on the C11 `--daemon-helper` pipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActuatorHelperActuationReply {
    pub preempted: bool,
    pub latency_us: u64,
    pub stuck_keys: u64,
    pub raw_line: String,
}

/// Safe (`#![forbid(unsafe_code)]`) RAII stdin/stdout pipe bridge to the C11
/// `linux_motor_wayland_probe --daemon-helper` actuator/evdev process (`0` shell calls).
pub struct ActuatorHelperBridge {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout_rx: Receiver<Result<String, String>>,
    status: ActuatorHelperStatus,
}

impl std::fmt::Debug for ActuatorHelperBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActuatorHelperBridge")
            .field("child_pid", &self.child.id())
            .field("status", &self.status)
            .finish()
    }
}

impl ActuatorHelperBridge {
    /// Spawns `helper_bin --daemon-helper --runtime-dir <DIR> --display <NAME>` directly
    /// (`0` shell calls) and waits for the `READY` banner.
    /// Fails closed immediately with `GateError::FeatureDisabled("desktop-motor")` when built
    /// without `desktop-motor` (default headless build).
    pub fn spawn(
        helper_bin: &Path,
        runtime_dir: &Path,
        display_name: &str,
    ) -> Result<Self, GateError> {
        #[cfg(not(feature = "desktop-motor"))]
        {
            let _ = (helper_bin, runtime_dir, display_name);
            Err(GateError::FeatureDisabled("desktop-motor"))
        }

        #[cfg(feature = "desktop-motor")]
        {
            validate_safe_text(display_name)?;
            validate_wayland_token(display_name, "wayland_display")?;
            if !display_name.starts_with(VIRT_WAYLAND_DISPLAY_PREFIX)
                || display_name.len() <= VIRT_WAYLAND_DISPLAY_PREFIX.len()
            {
                return Err(GateError::ConfinementViolation(format!(
                    "ActuatorHelperBridge display must start with '{VIRT_WAYLAND_DISPLAY_PREFIX}' (got '{display_name}')"
                )));
            }
            fs::create_dir_all(runtime_dir)?;

            let mut child = Command::new(helper_bin)
                .arg("--daemon-helper")
                .arg("--runtime-dir")
                .arg(runtime_dir)
                .arg("--display")
                .arg(display_name)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| {
                    GateError::ExecError(format!(
                        "failed to spawn actuator helper '{}': {e}",
                        helper_bin.display()
                    ))
                })?;

            let Some(stdin) = child.stdin.take() else {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(
                    "actuator helper missing piped stdin".into(),
                ));
            };
            let Some(stdout_pipe) = child.stdout.take() else {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(
                    "actuator helper missing piped stdout".into(),
                ));
            };

            let (tx, stdout_rx) = sync_channel::<Result<String, String>>(8);
            let _ = thread::Builder::new()
                .name("saebyeok-helper-stdout".to_owned())
                .spawn(move || {
                    let mut reader = BufReader::new(stdout_pipe);
                    loop {
                        let mut raw = Vec::new();
                        match reader
                            .by_ref()
                            .take((HELPER_MAX_LINE_BYTES + 1) as u64)
                            .read_until(b'\n', &mut raw)
                        {
                            Ok(0) => {
                                let _ = tx.send(Err(
                                    "actuator helper closed stdout unexpectedly (EOF)".to_owned(),
                                ));
                                break;
                            }
                            Ok(n) if n > HELPER_MAX_LINE_BYTES => {
                                let _ = tx.send(Err(format!(
                                    "actuator helper line exceeded {HELPER_MAX_LINE_BYTES} B cap"
                                )));
                                break;
                            }
                            Ok(_) => {
                                let line = String::from_utf8_lossy(&raw).trim().to_owned();
                                if tx.send(Ok(line)).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(Err(format!("actuator helper read failed: {e}")));
                                break;
                            }
                        }
                    }
                });

            let ready_line = match stdout_rx.recv_timeout(HELPER_STARTUP_TIMEOUT) {
                Ok(Ok(line)) => line,
                Ok(Err(e)) => {
                    kill_linux_descendants(child.id());
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(GateError::ExecError(format!(
                        "failed reading actuator helper READY line: {e}"
                    )));
                }
                Err(_) => {
                    kill_linux_descendants(child.id());
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(GateError::ExecError(format!(
                        "actuator helper READY timed out after {} ms",
                        HELPER_STARTUP_TIMEOUT.as_millis()
                    )));
                }
            };

            let trimmed = ready_line.trim();
            if !trimmed.starts_with("READY ") {
                kill_linux_descendants(child.id());
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(format!(
                    "actuator helper unexpected startup banner: '{trimmed}'"
                )));
            }

            let display_path = parse_kv_str(trimmed, "display").unwrap_or_default();
            let seat_id = parse_kv_str(trimmed, "seat").unwrap_or_default();
            let evdev_fds = parse_kv_u64(trimmed, "evdev_fds").unwrap_or(0);
            let seat0_uinput_opens = parse_kv_u64(trimmed, "seat0_uinput_opens").unwrap_or(1);

            if seat_id != VIRT_WAYLAND_SEAT_ID || seat0_uinput_opens != 0 || display_path.is_empty()
            {
                kill_linux_descendants(child.id());
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ConfinementViolation(format!(
                    "actuator helper violated VirtWayland seat invariants: '{trimmed}'"
                )));
            }

            Ok(Self {
                child,
                stdin: Some(stdin),
                stdout_rx,
                status: ActuatorHelperStatus {
                    display_path,
                    seat_id,
                    evdev_fds,
                    preempt_events: 0,
                    wayland_clients: 0,
                    seat0_uinput_opens,
                    stuck_keys: 0,
                },
            })
        }
    }

    #[must_use]
    pub fn status(&self) -> &ActuatorHelperStatus {
        &self.status
    }

    #[must_use]
    pub fn child_pid(&self) -> u32 {
        self.child.id()
    }

    /// Immediately terminates and reaps the helper process (used on `500 ms` timeout,
    /// `4096 B` line overflow, or failed emergency `RELEASE_ALL`).
    pub fn force_kill_child(&mut self) {
        self.stdin.take();
        kill_linux_descendants(self.child.id());
        let _ = self.child.kill();
        let deadline = Instant::now() + Duration::from_millis(150);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
            }
        }
    }

    /// Best-effort `RELEASE_ALL` that forcefully kills the helper process if `RELEASE_ALL` fails
    /// or times out (`0` stuck keys left behind). Returns `true` when `RELEASE_ALL` succeeded cleanly.
    pub fn emergency_release_or_kill(&mut self) -> bool {
        if self.stdin.is_none() {
            self.force_kill_child();
            return false;
        }
        if self.release_all().is_ok() {
            true
        } else {
            self.force_kill_child();
            false
        }
    }

    fn send_line_and_read(&mut self, line: &str) -> Result<String, GateError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| GateError::ExecError("actuator helper stdin is closed".into()))?;
        if let Err(e) = stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
        {
            self.force_kill_child();
            return Err(GateError::ExecError(format!(
                "actuator helper write/flush failed (child killed): {e}"
            )));
        }

        match self.stdout_rx.recv_timeout(HELPER_RPC_TIMEOUT) {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(e)) => {
                self.force_kill_child();
                Err(GateError::ExecError(format!("{e} (child killed)")))
            }
            Err(_) => {
                self.force_kill_child();
                Err(GateError::ExecError(format!(
                    "actuator helper response timed out after {} ms (child killed)",
                    HELPER_RPC_TIMEOUT.as_millis()
                )))
            }
        }
    }

    /// Queries helper health (`PING` -> `PONG ...`) and refreshes cached counters.
    pub fn ping(&mut self) -> Result<ActuatorHelperStatus, GateError> {
        let resp = self.send_line_and_read("PING")?;
        if !resp.starts_with("PONG ") {
            return Err(GateError::ExecError(format!(
                "actuator helper unexpected PING response: '{resp}'"
            )));
        }
        if let Some(v) = parse_kv_u64(&resp, "evdev_fds") {
            self.status.evdev_fds = v;
        }
        if let Some(v) = parse_kv_u64(&resp, "preempt_events") {
            self.status.preempt_events = v;
        }
        if let Some(v) = parse_kv_u64(&resp, "wayland_clients") {
            self.status.wayland_clients = v;
        }
        if let Some(v) = parse_kv_u64(&resp, "stuck_keys") {
            self.status.stuck_keys = v;
        }
        Ok(self.status.clone())
    }

    /// Dispatches one bounded GUI op over `ACTUATE <Surface> <Op>` and parses `OK`/`PREEMPTED`.
    pub fn actuate(
        &mut self,
        surface_mode: MotorSurfaceMode,
        op: &BoundedGuiOp,
    ) -> Result<ActuatorHelperActuationReply, GateError> {
        if !op.is_valid() {
            return Err(GateError::InvalidCfg(format!(
                "invalid BoundedGuiOp for actuator helper: {op:?}"
            )));
        }
        let surface_tok = match surface_mode {
            MotorSurfaceMode::VirtWayland => "VirtWayland",
            MotorSurfaceMode::SharedPrimary => "SharedPrimary",
        };
        let op_tok = format_bounded_gui_op(op);
        let cmd = format!("ACTUATE {surface_tok} {op_tok}");
        let resp = self.send_line_and_read(&cmd)?;
        let latency_us = parse_kv_u64(&resp, "latency_us").unwrap_or(0);
        let stuck_keys = parse_kv_u64(&resp, "stuck_keys").unwrap_or(0);
        self.status.stuck_keys = stuck_keys;
        if resp.starts_with("OK ") {
            Ok(ActuatorHelperActuationReply {
                preempted: false,
                latency_us,
                stuck_keys,
                raw_line: resp,
            })
        } else if resp.starts_with("PREEMPTED ") {
            self.status.preempt_events = self.status.preempt_events.saturating_add(1);
            Ok(ActuatorHelperActuationReply {
                preempted: true,
                latency_us,
                stuck_keys,
                raw_line: resp,
            })
        } else {
            Err(GateError::ExecError(format!(
                "actuator helper unexpected ACTUATE response: '{resp}'"
            )))
        }
    }

    /// Immediately clears all virtual held keys (`RELEASE_ALL` -> `RELEASED ...`).
    pub fn release_all(&mut self) -> Result<ActuatorHelperActuationReply, GateError> {
        let resp = self.send_line_and_read("RELEASE_ALL")?;
        if !resp.starts_with("RELEASED ") {
            return Err(GateError::ExecError(format!(
                "actuator helper unexpected RELEASE_ALL response: '{resp}'"
            )));
        }
        let latency_us = parse_kv_u64(&resp, "latency_us").unwrap_or(0);
        let stuck_keys = parse_kv_u64(&resp, "stuck_keys").unwrap_or(0);
        self.status.stuck_keys = stuck_keys;
        Ok(ActuatorHelperActuationReply {
            preempted: false,
            latency_us,
            stuck_keys,
            raw_line: resp,
        })
    }

    /// Gracefully sends `QUIT`, waits briefly for clean socket unlink, and kills/reaps on timeout.
    pub fn shutdown(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.write_all(b"QUIT\n");
            let _ = stdin.flush();
            drop(stdin);
        }
        let deadline = Instant::now() + Duration::from_millis(250);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
        self.force_kill_child();
    }
}

impl Drop for ActuatorHelperBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn format_bounded_gui_op(op: &BoundedGuiOp) -> String {
    match *op {
        BoundedGuiOp::PointerMove { x_px, y_px } => format!("PointerMove({x_px},{y_px})"),
        BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
            format!("ButtonClick({button},{x_px},{y_px})")
        }
        BoundedGuiOp::KeyTap { keycode } => format!("KeyTap({keycode})"),
        BoundedGuiOp::ReleaseAll => "ReleaseAll".to_string(),
    }
}

fn parse_kv_str(line: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    for tok in line.split_whitespace() {
        if let Some(val) = tok.strip_prefix(&prefix) {
            return Some(val.to_string());
        }
    }
    None
}

fn parse_kv_u64(line: &str, key: &str) -> Option<u64> {
    parse_kv_str(line, key)?.parse::<u64>().ok()
}
