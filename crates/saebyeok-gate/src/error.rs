// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified error hierarchy for `saebyeok-gate` (`saebyeok-gated`).

use std::fmt;
use std::io;

/// Unified error type for `saebyeok-gate` (`saebyeok-gated`).
#[derive(Debug)]
pub enum GateError {
    /// Fail-closed authorization denial (`EPERM`).
    PermissionDenied(String),
    /// Deterministic CFG parse or closed-variant violation.
    InvalidCfg(String),
    /// Disallowed control byte (`\0`/`\r`/`\n`) or Unicode Bidi override detected.
    BidiOrControlChar(String),
    /// Path confinement violation (`..`, `.git`, symlink escape, hardlink, special file, `/proc/self/fd`).
    ConfinementViolation(String),
    /// Disk free-byte or free-inode `< 10%` or cumulative snapshot byte cap exceeded (`ENOSPC`).
    NoSpace(String),
    /// Bounded snapshot ring or pending approval queue quota exceeded.
    QuotaExceeded(String),
    /// Explicit undo refused because live file hash/mode diverged from `post_sha256`/`post_mode`.
    PostTxModified(String),
    /// Transaction journal corruption, missing `(tx_id, snapshot_id)`, or phase violation.
    JournalError(String),
    /// Direct execution error (timeout, output cap exceeded, or child failure).
    ExecError(String),
    /// Optional capability disabled at compile time (fail-closed headless default).
    FeatureDisabled(&'static str),
    /// Underlying filesystem I/O failure.
    Io(io::Error),
}

impl fmt::Display for GateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GateError::PermissionDenied(msg) => write!(f, "EPERM: {msg}"),
            GateError::InvalidCfg(msg) => write!(f, "CFG_REJECT: {msg}"),
            GateError::BidiOrControlChar(msg) => write!(f, "BIDI_CTRL_REJECT: {msg}"),
            GateError::ConfinementViolation(msg) => write!(f, "CONFINEMENT_REJECT: {msg}"),
            GateError::NoSpace(msg) => write!(f, "ENOSPC: {msg}"),
            GateError::QuotaExceeded(msg) => write!(f, "QUOTA_EXCEEDED: {msg}"),
            GateError::PostTxModified(msg) => write!(f, "POST_TX_MODIFIED: {msg}"),
            GateError::JournalError(msg) => write!(f, "JOURNAL_ERROR: {msg}"),
            GateError::ExecError(msg) => write!(f, "EXEC_ERROR: {msg}"),
            GateError::FeatureDisabled(feat) => write!(f, "FEATURE_DISABLED: {feat}"),
            GateError::Io(err) => write!(f, "IO_ERROR: {err}"),
        }
    }
}

impl std::error::Error for GateError {}

impl From<io::Error> for GateError {
    fn from(value: io::Error) -> Self {
        GateError::Io(value)
    }
}
