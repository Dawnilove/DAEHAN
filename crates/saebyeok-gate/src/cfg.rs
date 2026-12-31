// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Closed `SafeExecSpec` deterministic CFG parser, Unicode Bidi/control guard (`[N3]`),
//! hardened `git` direct execution (`GATE-01`), bounded `10 s` / `32 KiB` child execution
//! (`GATE-08`), and length-prefixed canonical `ActionPacket::action_sha256` (`GATE-21`).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_contract::MotorSurfaceMode;

use crate::confinement::{is_forbidden_dot_git_segment, SandboxRoot};
use crate::crypto::Sha256;
use crate::error::GateError;
use crate::motor::GuiMotorSpec;
use crate::taint::ActionTier;

/// Maximum wall-clock execution time (`10 s`) for a single closed `SafeExecSpec` child (`GATE-08`).
pub const SAFE_EXEC_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum captured stdout or stderr bytes (`32 KiB`) per `SafeExecSpec` child; exceeding this cap
/// immediately kills the child process and fails closed (`GATE-08`).
pub const SAFE_EXEC_MAX_OUTPUT_BYTES: usize = 32 * 1024;

#[inline]
const fn is_shell_metachar(ch: char) -> bool {
    matches!(
        ch,
        ';' | '|'
            | '&'
            | '$'
            | '`'
            | '('
            | ')'
            | '{'
            | '}'
            | '<'
            | '>'
            | '*'
            | '?'
            | '['
            | ']'
            | '~'
            | '!'
            | '\''
            | '"'
            | '\\'
            | '#'
            | '%'
    )
}

pub(crate) fn hash_lp_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Rejects ASCII control characters (`\0`, `\r`, `\n`, C0/DEL) and Unicode Bidi override/isolate
/// characters (`U+202A..=U+202E`, `U+2066..=U+2069`, plus `U+200E`, `U+200F`, `U+061C`) (`[N3]`).
pub fn validate_safe_text(input: &str) -> Result<(), GateError> {
    for ch in input.chars() {
        let cp = ch as u32;
        if cp < 0x20 || cp == 0x7F {
            return Err(GateError::BidiOrControlChar(format!(
                "disallowed control character U+{cp:04X}"
            )));
        }
        if matches!(
            cp,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E | 0x200F | 0x061C
        ) {
            return Err(GateError::BidiOrControlChar(format!(
                "disallowed Unicode Bidi character U+{cp:04X}"
            )));
        }
    }
    Ok(())
}

/// Rejects shell metacharacters, raw option prefixes, traversal, `.git` segments, and `/proc/self/fd`.
pub fn validate_cfg_arg_token(token: &str) -> Result<(), GateError> {
    validate_safe_text(token)?;
    if token.is_empty() {
        return Err(GateError::InvalidCfg("empty CFG token".into()));
    }
    if token.starts_with('-') {
        return Err(GateError::InvalidCfg(format!(
            "leading option dash forbidden: '{token}'"
        )));
    }
    if token.starts_with('/') || token.contains(':') {
        return Err(GateError::ConfinementViolation(format!(
            "absolute path or drive/URI specifier forbidden: '{token}'"
        )));
    }
    if token.contains('=') {
        return Err(GateError::InvalidCfg(format!(
            "env/assignment '=' forbidden: '{token}'"
        )));
    }
    for ch in token.chars() {
        if is_shell_metachar(ch) {
            return Err(GateError::InvalidCfg(format!(
                "shell metacharacter '{ch}' forbidden"
            )));
        }
    }
    let lower = token.to_ascii_lowercase();
    if lower.contains("..")
        || lower.contains("/proc/self/fd")
        || lower.contains("/proc/")
        || lower.contains("/dev/fd")
    {
        return Err(GateError::ConfinementViolation(format!(
            "unsafe path segment forbidden: '{token}'"
        )));
    }
    for seg in token.split('/') {
        if is_forbidden_dot_git_segment(seg) {
            return Err(GateError::ConfinementViolation(format!(
                "forbidden '.git' path component: '{token}'"
            )));
        }
    }
    Ok(())
}

fn reject_scratch_exec_target(rel: &str) -> Result<(), GateError> {
    let first = rel.split('/').next().unwrap_or("");
    if first.eq_ignore_ascii_case("scratch") {
        return Err(GateError::ConfinementViolation(format!(
            "ExecDirectSpec targeting scratch/ directory is forbidden: '{rel}'"
        )));
    }
    Ok(())
}

/// Strictly closed direct-execution variants (`[B2]`): zero raw shell or free `(bin, argv)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafeExecSpec {
    GitStatus {
        repo_rel_dir: String,
    },
    GitDiff {
        repo_rel_dir: String,
        file_rel_path: Option<String>,
    },
    DfLocal {
        target_rel_dir: String,
    },
    UnameKernel,
}

/// Verified non-shell execution plan derived solely from `SafeExecSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectExecPlan {
    pub abs_bin: PathBuf,
    pub args: Vec<String>,
    pub env_clear: bool,
    pub unprivileged_worker: bool,
}

/// Output captured from a closed `SafeExecSpec` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectExecOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

///Deterministic CFG parser accepting ONLY the 4 closed `SafeExecSpec` productions:
/// - `git status <rel_dir>`
/// - `git diff <rel_dir> [<rel_file>]`
/// - `df <rel_dir>`
/// - `uname`
pub fn parse_safe_exec_request(raw: &str) -> Result<SafeExecSpec, GateError> {
    validate_safe_text(raw)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GateError::InvalidCfg("empty command request".into()));
    }

    for ch in trimmed.chars() {
        if is_shell_metachar(ch) || ch == '=' {
            return Err(GateError::InvalidCfg(format!(
                "shell metacharacter '{ch}' rejected by CFG"
            )));
        }
    }

    let tokens: Vec<&str> = trimmed.split(' ').filter(|t| !t.is_empty()).collect();
    if tokens.is_empty() {
        return Err(GateError::InvalidCfg("no tokens".into()));
    }
    if tokens[0].contains('/') {
        return Err(GateError::InvalidCfg(format!(
            "binary path '{}' is outside closed SafeExecSpec grammar",
            tokens[0]
        )));
    }
    for tok in &tokens {
        let low = tok.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "do" | "then" | "fi" | "done" | "eval" | "exec"
        ) {
            return Err(GateError::InvalidCfg(format!(
                "shell control keyword '{tok}' rejected by CFG"
            )));
        }
        if tok.starts_with('-') {
            return Err(GateError::InvalidCfg(format!(
                "leading option flag '{tok}' rejected by closed CFG"
            )));
        }
    }

    match tokens.as_slice() {
        ["git", "status", repo_dir] => {
            validate_cfg_arg_token(repo_dir)?;
            reject_scratch_exec_target(repo_dir)?;
            Ok(SafeExecSpec::GitStatus {
                repo_rel_dir: (*repo_dir).to_string(),
            })
        }
        ["git", "diff", repo_dir] => {
            validate_cfg_arg_token(repo_dir)?;
            reject_scratch_exec_target(repo_dir)?;
            Ok(SafeExecSpec::GitDiff {
                repo_rel_dir: (*repo_dir).to_string(),
                file_rel_path: None,
            })
        }
        ["git", "diff", repo_dir, file_path] => {
            validate_cfg_arg_token(repo_dir)?;
            reject_scratch_exec_target(repo_dir)?;
            validate_cfg_arg_token(file_path)?;
            Ok(SafeExecSpec::GitDiff {
                repo_rel_dir: (*repo_dir).to_string(),
                file_rel_path: Some((*file_path).to_string()),
            })
        }
        ["df", target_dir] => {
            validate_cfg_arg_token(target_dir)?;
            reject_scratch_exec_target(target_dir)?;
            Ok(SafeExecSpec::DfLocal {
                target_rel_dir: (*target_dir).to_string(),
            })
        }
        ["uname"] => Ok(SafeExecSpec::UnameKernel),
        _ => Err(GateError::InvalidCfg(format!(
            "request does not match any closed SafeExecSpec grammar: '{trimmed}'"
        ))),
    }
}

struct ChildKillGuard(Option<Child>);

impl ChildKillGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn kill_and_reap(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

impl SafeExecSpec {
    /// Builds the verified absolute-path `DirectExecPlan` with `SandboxRoot` confinement (`GATE-05`),
    /// hardened Git config overrides (`GATE-01`), explicit `"--"` separator, and `.env_clear()`.
    pub fn build_plan(&self, confined_root: &Path) -> Result<DirectExecPlan, GateError> {
        let sandbox = SandboxRoot::new(confined_root)?;
        self.build_plan_in_sandbox(&sandbox)
    }

    /// Builds a verified `DirectExecPlan` using an already-canonicalized [`SandboxRoot`].
    pub fn build_plan_in_sandbox(&self, sandbox: &SandboxRoot) -> Result<DirectExecPlan, GateError> {
        match self {
            SafeExecSpec::GitStatus { repo_rel_dir } => {
                validate_cfg_arg_token(repo_rel_dir)?;
                reject_scratch_exec_target(repo_rel_dir)?;
                let target = confine_exec_dir(sandbox, repo_rel_dir)?;
                let abs_bin = verified_git_bin();
                Ok(DirectExecPlan {
                    abs_bin,
                    args: vec![
                        "-c".into(),
                        "core.fsmonitor=false".into(),
                        "-c".into(),
                        "core.hooksPath=/dev/null".into(),
                        "-c".into(),
                        "diff.external=".into(),
                        "-c".into(),
                        "core.pager=cat".into(),
                        "-C".into(),
                        target.to_string_lossy().into_owned(),
                        "status".into(),
                        "--porcelain".into(),
                        "--".into(),
                    ],
                    env_clear: true,
                    unprivileged_worker: false,
                })
            }
            SafeExecSpec::GitDiff {
                repo_rel_dir,
                file_rel_path,
            } => {
                validate_cfg_arg_token(repo_rel_dir)?;
                reject_scratch_exec_target(repo_rel_dir)?;
                let target = confine_exec_dir(sandbox, repo_rel_dir)?;
                let abs_bin = verified_git_bin();
                let mut args = vec![
                    "-c".into(),
                    "core.fsmonitor=false".into(),
                    "-c".into(),
                    "core.hooksPath=/dev/null".into(),
                    "-c".into(),
                    "diff.external=".into(),
                    "-c".into(),
                    "core.pager=cat".into(),
                    "-C".into(),
                    target.to_string_lossy().into_owned(),
                    "diff".into(),
                    "--no-ext-diff".into(),
                    "--no-textconv".into(),
                    "--".into(),
                ];
                if let Some(rel) = file_rel_path {
                    validate_cfg_arg_token(rel)?;
                    reject_scratch_exec_target(rel)?;
                    let joined = if repo_rel_dir == "." {
                        rel.clone()
                    } else {
                        format!("{repo_rel_dir}/{rel}")
                    };
                    reject_scratch_exec_target(&joined)?;
                    let _ = sandbox.confine_relative(&joined, false)?;
                    args.push(rel.clone());
                }
                Ok(DirectExecPlan {
                    abs_bin,
                    args,
                    env_clear: true,
                    unprivileged_worker: false,
                })
            }
            SafeExecSpec::DfLocal { target_rel_dir } => {
                validate_cfg_arg_token(target_rel_dir)?;
                reject_scratch_exec_target(target_rel_dir)?;
                let target = confine_exec_dir(sandbox, target_rel_dir)?;
                Ok(DirectExecPlan {
                    abs_bin: PathBuf::from("/usr/bin/df"),
                    args: vec![
                        "-P".into(),
                        "-k".into(),
                        "--".into(),
                        target.to_string_lossy().into_owned(),
                    ],
                    env_clear: true,
                    unprivileged_worker: false,
                })
            }
            SafeExecSpec::UnameKernel => Ok(DirectExecPlan {
                abs_bin: PathBuf::from("/usr/bin/uname"),
                args: vec!["-s".into(), "-r".into(), "-m".into()],
                env_clear: true,
                unprivileged_worker: false,
            }),
        }
    }

    /// Executes the closed `SafeExecSpec` directly via `Command::new(abs_bin).env_clear().args(...)`
    /// without ever spawning any shell interpreter, enforcing a `10 s` timeout and `32 KiB` output
    /// cap with immediate child kill on overflow (`GATE-08`).
    pub fn execute(&self, confined_root: &Path) -> Result<DirectExecOutput, GateError> {
        let sandbox = SandboxRoot::new(confined_root)?;
        self.execute_in_sandbox(&sandbox)
    }

    /// Executes using an already-canonicalized [`SandboxRoot`].
    pub fn execute_in_sandbox(&self, sandbox: &SandboxRoot) -> Result<DirectExecOutput, GateError> {
        self.execute_in_sandbox_with_limits(sandbox, SAFE_EXEC_TIMEOUT, SAFE_EXEC_MAX_OUTPUT_BYTES)
    }

    /// Executes with explicit wall-clock timeout and stdout/stderr byte cap (kills child on overflow).
    pub fn execute_in_sandbox_with_limits(
        &self,
        sandbox: &SandboxRoot,
        timeout: Duration,
        max_output_bytes: usize,
    ) -> Result<DirectExecOutput, GateError> {
        let plan = self.build_plan_in_sandbox(sandbox)?;
        run_direct_plan_bounded(&plan, sandbox.root().parent(), timeout, max_output_bytes)
    }

    pub fn hash_into(&self, h: &mut Sha256) {
        match self {
            SafeExecSpec::GitStatus { repo_rel_dir } => {
                h.update(&[1u8]);
                hash_lp_bytes(h, repo_rel_dir.as_bytes());
            }
            SafeExecSpec::GitDiff {
                repo_rel_dir,
                file_rel_path,
            } => {
                h.update(&[2u8]);
                hash_lp_bytes(h, repo_rel_dir.as_bytes());
                match file_rel_path {
                    Some(f) => {
                        h.update(&[1u8]);
                        hash_lp_bytes(h, f.as_bytes());
                    }
                    None => h.update(&[0u8]),
                }
            }
            SafeExecSpec::DfLocal { target_rel_dir } => {
                h.update(&[3u8]);
                hash_lp_bytes(h, target_rel_dir.as_bytes());
            }
            SafeExecSpec::UnameKernel => {
                h.update(&[4u8]);
            }
        }
    }
}

pub(crate) fn run_direct_plan_bounded(
    plan: &DirectExecPlan,
    ceiling_dir: Option<&Path>,
    timeout: Duration,
    max_output_bytes: usize,
) -> Result<DirectExecOutput, GateError> {
    let landlock_helper = std::env::var("SAEBYEOK_LANDLOCK_HELPER")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_absolute() && p.is_file());
    let mut cmd = if let (Some(ref helper), Some(parent)) = (landlock_helper, ceiling_dir) {
        let mut c = Command::new(helper);
        c.arg("--cwd")
            .arg(parent)
            .arg("--home")
            .arg(parent)
            .arg("--")
            .arg(&plan.abs_bin);
        c
    } else {
        Command::new(&plan.abs_bin)
    };
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0");
    if let Some(parent) = ceiling_dir {
        cmd.env("GIT_CEILING_DIRECTORIES", parent);
    }
    cmd.args(&plan.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| GateError::ExecError(format!("{}: {e}", plan.abs_bin.display())))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let overflow_flag = Arc::new(AtomicBool::new(false));

    let out_flag = Arc::clone(&overflow_flag);
    let out_handle = thread::spawn(move || read_pipe_capped(stdout_pipe, max_output_bytes, &out_flag));
    let err_flag = Arc::clone(&overflow_flag);
    let err_handle = thread::spawn(move || read_pipe_capped(stderr_pipe, max_output_bytes, &err_flag));

    let mut guard = ChildKillGuard::new(child);
    let deadline = Instant::now() + timeout;

    let status = loop {
        if overflow_flag.load(Ordering::Acquire) {
            guard.kill_and_reap();
            let _ = out_handle.join();
            let _ = err_handle.join();
            return Err(GateError::ExecError(format!(
                "{}: output exceeded {} B cap (child killed)",
                plan.abs_bin.display(),
                max_output_bytes
            )));
        }

        match guard.0.as_mut().map(Child::try_wait) {
            Some(Ok(Some(st))) => {
                let _ = guard.0.take();
                break st;
            }
            Some(Ok(None)) => {
                if Instant::now() >= deadline {
                    guard.kill_and_reap();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(GateError::ExecError(format!(
                        "{}: timed out after {} ms (child killed)",
                        plan.abs_bin.display(),
                        timeout.as_millis()
                    )));
                }
                thread::sleep(Duration::from_millis(2));
            }
            Some(Err(e)) => {
                guard.kill_and_reap();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(GateError::ExecError(format!(
                    "{}: wait failed: {e}",
                    plan.abs_bin.display()
                )));
            }
            None => {
                return Err(GateError::ExecError(
                    "direct child handle unexpectedly missing".into(),
                ));
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    if overflow_flag.load(Ordering::Acquire) {
        return Err(GateError::ExecError(format!(
            "{}: output exceeded {} B cap",
            plan.abs_bin.display(),
            max_output_bytes
        )));
    }

    Ok(DirectExecOutput {
        exit_code: status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    })
}

fn read_pipe_capped<R: Read>(pipe: Option<R>, cap: usize, overflow: &AtomicBool) -> Vec<u8> {
    let Some(mut reader) = pipe else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > cap {
                    let take = cap.saturating_sub(out.len());
                    if take > 0 {
                        out.extend_from_slice(&chunk[..take]);
                    }
                    overflow.store(true, Ordering::Release);
                    break;
                }
                out.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    out
}

fn confine_exec_dir(sandbox: &SandboxRoot, rel: &str) -> Result<PathBuf, GateError> {
    let dir = if rel == "." {
        sandbox.root().to_path_buf()
    } else {
        sandbox.confine_relative(rel, false)?
    };
    if !dir.is_dir() {
        return Err(GateError::ConfinementViolation(format!(
            "exec target '{rel}' is not a directory"
        )));
    }
    Ok(dir)
}

fn verified_git_bin() -> PathBuf {
    for candidate in ["/usr/bin/git", "/bin/git"] {
        let p = Path::new(candidate);
        if p.is_file() {
            return p.to_path_buf();
        }
    }
    PathBuf::from("/usr/bin/git")
}

/// Closed read-only telemetry variants (`Tier 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetryKind {
    CpuPsi,
    MemPsi,
    HugePagePool,
    RingStats,
}

/// Closed D-Bus services permitted on `L5` Legacy Bridge (`Tier 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedDbusService {
    Systemd1,
    NetworkManager,
}

/// Closed D-Bus methods permitted on `L5` Legacy Bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedDbusMethod {
    GetUnitState,
    ReloadUnit,
    GetConnectivity,
}

/// Single file mutation inside a transactional `MutateFiles` packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileMutationOp {
    WriteFile {
        rel_path: String,
        contents: Vec<u8>,
        mode: Option<u32>,
    },
    DeleteFile {
        rel_path: String,
    },
}

/// Closed deterministic `ActionPacket` union.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionPacket {
    ReadTelemetry {
        kind: TelemetryKind,
    },
    ScratchWrite {
        rel_path: String,
        contents: Vec<u8>,
    },
    MutateFiles {
        ops: Vec<FileMutationOp>,
    },
    ExecDirectSpec {
        spec: SafeExecSpec,
    },
    DbusCall {
        service: AllowedDbusService,
        method: AllowedDbusMethod,
        unit: String,
    },
    AtSpiQuery {
        app_id: String,
        role_filter: String,
    },
    ExternalSend {
        endpoint: String,
        payload_sha256: [u8; 32],
    },
    GuiMotorAct {
        spec: GuiMotorSpec,
    },
}

impl ActionPacket {
    #[must_use]
    pub fn tier(&self) -> ActionTier {
        match self {
            ActionPacket::ReadTelemetry { .. }
            | ActionPacket::ExecDirectSpec { .. }
            | ActionPacket::AtSpiQuery { .. } => ActionTier::Tier0ReadTelemetry,
            ActionPacket::ScratchWrite { .. } => ActionTier::Tier1ScratchWrite,
            ActionPacket::GuiMotorAct { spec } => match spec.surface_mode {
                MotorSurfaceMode::VirtWayland => ActionTier::Tier1ScratchWrite,
                MotorSurfaceMode::SharedPrimary => ActionTier::Tier2SystemMutate,
            },
            ActionPacket::MutateFiles { .. } | ActionPacket::DbusCall { .. } => {
                ActionTier::Tier2SystemMutate
            }
            ActionPacket::ExternalSend { .. } => ActionTier::Tier3ExternalSensitive,
        }
    }

    /// Validates all text fields in the packet against control/Bidi/CFG/confinement rules.
    pub fn validate_syntax(&self) -> Result<(), GateError> {
        match self {
            ActionPacket::ReadTelemetry { .. } => Ok(()),
            ActionPacket::ScratchWrite { rel_path, .. } => validate_cfg_arg_token(rel_path),
            ActionPacket::MutateFiles { ops } => {
                if ops.is_empty() {
                    return Err(GateError::InvalidCfg(
                        "MutateFiles ops cannot be empty".into(),
                    ));
                }
                for op in ops {
                    match op {
                        FileMutationOp::WriteFile { rel_path, .. }
                        | FileMutationOp::DeleteFile { rel_path } => {
                            validate_cfg_arg_token(rel_path)?;
                        }
                    }
                }
                Ok(())
            }
            ActionPacket::ExecDirectSpec { spec } => match spec {
                SafeExecSpec::GitStatus { repo_rel_dir } => {
                    validate_cfg_arg_token(repo_rel_dir)?;
                    reject_scratch_exec_target(repo_rel_dir)
                }
                SafeExecSpec::GitDiff {
                    repo_rel_dir,
                    file_rel_path,
                } => {
                    validate_cfg_arg_token(repo_rel_dir)?;
                    reject_scratch_exec_target(repo_rel_dir)?;
                    if let Some(f) = file_rel_path {
                        validate_cfg_arg_token(f)?;
                    }
                    Ok(())
                }
                SafeExecSpec::DfLocal { target_rel_dir } => {
                    validate_cfg_arg_token(target_rel_dir)?;
                    reject_scratch_exec_target(target_rel_dir)
                }
                SafeExecSpec::UnameKernel => Ok(()),
            },
            ActionPacket::DbusCall { unit, .. } => validate_cfg_arg_token(unit),
            ActionPacket::AtSpiQuery {
                app_id,
                role_filter,
            } => {
                validate_safe_text(app_id)?;
                validate_safe_text(role_filter)
            }
            ActionPacket::ExternalSend { endpoint, .. } => {
                validate_safe_text(endpoint)?;
                if endpoint.is_empty() {
                    return Err(GateError::InvalidCfg("empty ExternalSend endpoint".into()));
                }
                Ok(())
            }
            ActionPacket::GuiMotorAct { spec } => spec.validate(),
        }
    }

    /// Canonical injective SHA-256 over the packet structure for HMAC approval binding
    /// (length-prefixed fields + explicit Option tags, `GATE-21`).
    #[must_use]
    pub fn action_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"saebyeok-action-v2|");
        match self {
            ActionPacket::ReadTelemetry { kind } => {
                h.update(&[1u8, *kind as u8]);
            }
            ActionPacket::ScratchWrite { rel_path, contents } => {
                h.update(&[2u8]);
                hash_lp_bytes(&mut h, rel_path.as_bytes());
                hash_lp_bytes(&mut h, contents);
            }
            ActionPacket::MutateFiles { ops } => {
                h.update(&[3u8]);
                h.update(&(ops.len() as u64).to_le_bytes());
                for op in ops {
                    match op {
                        FileMutationOp::WriteFile {
                            rel_path,
                            contents,
                            mode,
                        } => {
                            h.update(&[1u8]);
                            hash_lp_bytes(&mut h, rel_path.as_bytes());
                            hash_lp_bytes(&mut h, contents);
                            match mode {
                                Some(m) => {
                                    h.update(&[1u8]);
                                    h.update(&m.to_le_bytes());
                                }
                                None => h.update(&[0u8]),
                            }
                        }
                        FileMutationOp::DeleteFile { rel_path } => {
                            h.update(&[2u8]);
                            hash_lp_bytes(&mut h, rel_path.as_bytes());
                        }
                    }
                }
            }
            ActionPacket::ExecDirectSpec { spec } => {
                h.update(&[4u8]);
                spec.hash_into(&mut h);
            }
            ActionPacket::DbusCall {
                service,
                method,
                unit,
            } => {
                h.update(&[5u8, *service as u8, *method as u8]);
                hash_lp_bytes(&mut h, unit.as_bytes());
            }
            ActionPacket::AtSpiQuery {
                app_id,
                role_filter,
            } => {
                h.update(&[6u8]);
                hash_lp_bytes(&mut h, app_id.as_bytes());
                hash_lp_bytes(&mut h, role_filter.as_bytes());
            }
            ActionPacket::ExternalSend {
                endpoint,
                payload_sha256,
            } => {
                h.update(&[7u8]);
                hash_lp_bytes(&mut h, endpoint.as_bytes());
                h.update(payload_sha256);
            }
            ActionPacket::GuiMotorAct { spec } => {
                h.update(&[8u8]);
                spec.hash_into(&mut h);
            }
        }
        h.finalize()
    }
}
