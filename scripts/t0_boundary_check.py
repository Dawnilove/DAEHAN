#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""T0 structural boundary, 7-crate 4-layer DAG, dual unsafe quarantine, DHSLAB02 single-format,
zero-shell, and hygiene gate for SAEBYEOK (BlackBuddle/DAEHAN fork).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_UNSAFE_CRATES = [
    "saebyeok-contract",
    "saebyeok-core",
    "saebyeok-gate",
    "saebyeokd",
    "saebyeokctl",
]

ALLOWED_UNSAFE_FILES = {
    "crates/saebyeok-slab/src/aligned_arena.rs",
    "crates/saebyeok-slab/src/simd_avx2.rs",
    "crates/saebyeok-slab/src/simd_avx512.rs",
    "crates/saebyeok-slab/tests/zero_alloc_hotloop.rs",
    "crates/saebyeok-cortex-gpu/src/cuda_driver_ffi.rs",
}

EXPECTED_WORKSPACE_CRATES = [
    "saebyeok-contract",
    "saebyeok-core",
    "saebyeok-slab",
    "saebyeok-cortex-gpu",
    "saebyeok-gate",
    "saebyeokd",
    "saebyeokctl",
]

# Strict 4-Layer Unidirectional 7-Crate Port-Adapter DAG (docs/ARCHITECTURE.md Section 2)
ALLOWED_CRATE_DEPS: dict[str, set[str]] = {
    "saebyeok-contract": set(),
    "saebyeok-core": {"saebyeok-contract"},
    "saebyeok-slab": {"saebyeok-contract", "saebyeok-core"},
    "saebyeok-cortex-gpu": {"saebyeok-contract", "saebyeok-core"},
    "saebyeok-gate": {"saebyeok-contract", "saebyeok-core"},
    "saebyeokd": {
        "saebyeok-contract",
        "saebyeok-core",
        "saebyeok-slab",
        "saebyeok-cortex-gpu",
        "saebyeok-gate",
    },
    "saebyeokctl": {
        "saebyeok-contract",
        "saebyeok-core",
        "saebyeok-slab",
        "saebyeok-cortex-gpu",
        "saebyeok-gate",
        "saebyeokd",
    },
}

PURE_CORE_CRATES = ("saebyeok-contract", "saebyeok-core")
BANNED_CORE_IO_PATTERNS = [
    re.compile(r"\bstd::(?:fs|net|process)\b"),
    re.compile(r"\bstd::os::"),
    re.compile(r'\bextern\s+"C"'),
]

RETIRED_FORMAT_PATTERN = re.compile(r"DHSLAB01")

LEAK_PATTERNS = [
    re.compile(r"2015k", re.IGNORECASE),
    re.compile(r"6db86099", re.IGNORECASE),
    re.compile(r"AGPL", re.IGNORECASE),
    re.compile(r"C:\\Users\\[A-Za-z0-9_.-]+\\"),
    re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*\.ts\.net\b", re.IGNORECASE),
]

BANNED_SHELL_PATTERNS = [
    re.compile(r'Command::new\(\s*"(?:sh|bash|zsh|dash|cmd|powershell|pwsh)"'),
    re.compile(r"std::process::Command::new\(\s*\"/bin/sh\""),
    re.compile(r"libc::system\s*\("),
]

BANNED_SAEBYEOKD_NET_PATTERNS = [
    re.compile(r"\bstd::net\b"),
    re.compile(r"\bTcpStream\b"),
    re.compile(r"\bTcpListener\b"),
    re.compile(r"\bUdpSocket\b"),
    re.compile(r"\bToSocketAddrs\b"),
]

BANNED_PROD_HOST_LITERALS = [
    ("hardcoded /home/<user>/", re.compile(r"/home/[a-z0-9_-]{3,}/")),
    ("hardcoded /dev/nvme<N>n<M>p<P>", re.compile(r"/dev/nvme\d+n\d+p\d+")),
]


def _check_crate_deps() -> list[str]:
    errs: list[str] = []
    root_toml = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    for crate in EXPECTED_WORKSPACE_CRATES:
        if f'"crates/{crate}"' not in root_toml:
            errs.append(f"Workspace Cargo.toml missing member 'crates/{crate}'")

    for crate, allowed in ALLOWED_CRATE_DEPS.items():
        cargo_toml = ROOT / "crates" / crate / "Cargo.toml"
        if not cargo_toml.exists():
            errs.append(f"Missing Cargo.toml for crate '{crate}'")
            continue
        text = cargo_toml.read_text(encoding="utf-8")
        if re.search(r"-lcuda\b", text):
            errs.append(f"Hard -lcuda link flag forbidden in {crate}/Cargo.toml")
        in_deps = False
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("["):
                in_deps = line in ("[dependencies]", "[build-dependencies]")
                continue
            if in_deps and "=" in line and not line.startswith("#"):
                dep = line.split("=", 1)[0].strip()
                if dep not in allowed:
                    errs.append(f"DAG violation in {crate}: unexpected dependency '{dep}'")
    return errs


def _check_pure_core_and_single_format() -> list[str]:
    errs: list[str] = []
    for crate in PURE_CORE_CRATES:
        crate_dir = ROOT / "crates" / crate / "src"
        if not crate_dir.exists():
            continue
        for rs in crate_dir.rglob("*.rs"):
            rel = rs.relative_to(ROOT).as_posix()
            txt = rs.read_text(encoding="utf-8")
            for pat in BANNED_CORE_IO_PATTERNS:
                if pat.search(txt):
                    errs.append(f"OS/FFI import '{pat.pattern}' forbidden in pure core file {rel}")

    for rs in (ROOT / "crates").rglob("*.rs"):
        rel = rs.relative_to(ROOT).as_posix()
        non_comment = "\n".join(
            line for line in rs.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("//")
        )
        if RETIRED_FORMAT_PATTERN.search(non_comment):
            errs.append(f"Retired DHSLAB01 legacy format token found in {rel}")
    return errs


UNSAFE_TOKEN_PATTERN = re.compile(
    r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)|allow\s*\(\s*unsafe_code\s*\)"
)


def _strip_comments_and_strings(rust_src: str) -> str:
    lines = []
    for raw in rust_src.splitlines():
        if raw.lstrip().startswith("//"):
            continue
        no_line_comment = raw.split("//", 1)[0]
        no_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_line_comment)
        lines.append(no_strings)
    return "\n".join(lines)


def _check_unsafe_boundaries() -> list[str]:
    errs: list[str] = []
    for crate in FORBIDDEN_UNSAFE_CRATES:
        lib_rs = ROOT / "crates" / crate / "src" / "lib.rs"
        main_rs = ROOT / "crates" / crate / "src" / "main.rs"
        target = lib_rs if lib_rs.exists() else main_rs
        if not target.exists():
            errs.append(f"Missing crate root in {crate}")
            continue
        first_lines = "\n".join(target.read_text(encoding="utf-8").splitlines()[:5])
        if "#![forbid(unsafe_code)]" not in first_lines:
            errs.append(f"Missing #![forbid(unsafe_code)] at top of {target.relative_to(ROOT)}")

    for quarantine_crate in ("saebyeok-slab", "saebyeok-cortex-gpu"):
        lib_rs = ROOT / "crates" / quarantine_crate / "src" / "lib.rs"
        if not lib_rs.exists():
            errs.append(f"Missing crate root crates/{quarantine_crate}/src/lib.rs")
        else:
            first_lines = "\n".join(lib_rs.read_text(encoding="utf-8").splitlines()[:5])
            if "#![deny(unsafe_code)]" not in first_lines:
                errs.append(f"Missing #![deny(unsafe_code)] at top of crates/{quarantine_crate}/src/lib.rs")

    for rs in (ROOT / "crates").rglob("*.rs"):
        rel = rs.relative_to(ROOT).as_posix()
        sanitized = _strip_comments_and_strings(rs.read_text(encoding="utf-8"))
        if UNSAFE_TOKEN_PATTERN.search(sanitized):
            if rel not in ALLOWED_UNSAFE_FILES:
                errs.append(f"Unquarantined unsafe usage in {rel}")
    return errs


def _check_zero_shell_and_leaks() -> list[str]:
    errs: list[str] = []
    for rs in (ROOT / "crates").rglob("*.rs"):
        rel = rs.relative_to(ROOT).as_posix()
        if "/tests/" in rel:
            continue
        txt = rs.read_text(encoding="utf-8")
        for pat in BANNED_SHELL_PATTERNS:
            if pat.search(txt):
                errs.append(f"Banned shell execution pattern in {rel}: {pat.pattern}")

    res = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    )
    for rel in res.stdout.splitlines():
        p = ROOT / rel
        if not p.is_file() or p.suffix.lower() == ".pdf":
            continue
        if rel in ("scripts/t0_boundary_check.py", "scripts/check_architecture.py", "scripts/verify_release_hygiene.py"):
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in LEAK_PATTERNS:
            if pat.search(content):
                errs.append(f"Leak/license pattern '{pat.pattern}' matched in {rel}")
    return errs


def _check_saebyeokd_airgap_and_prod_hygiene() -> list[str]:
    errs: list[str] = []
    saebyeokd_dir = ROOT / "crates" / "saebyeokd"
    if saebyeokd_dir.exists():
        for rs in saebyeokd_dir.rglob("*.rs"):
            rel = rs.relative_to(ROOT).as_posix()
            sanitized = _strip_comments_and_strings(rs.read_text(encoding="utf-8"))
            for pat in BANNED_SAEBYEOKD_NET_PATTERNS:
                if pat.search(sanitized):
                    errs.append(f"Air-gap violation: '{pat.pattern}' forbidden in {rel}")

    for crate_src in (ROOT / "crates").glob("*/src"):
        for rs in crate_src.rglob("*.rs"):
            rel = rs.relative_to(ROOT).as_posix()
            if rs.name == "tests.rs":
                continue
            non_comment = "\n".join(
                line.split("//", 1)[0]
                for line in rs.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("//")
            )
            for label, pat in BANNED_PROD_HOST_LITERALS:
                if pat.search(non_comment):
                    errs.append(f"Banned production literal '{label}' found in {rel}")
    return errs


def _check_doc_drift() -> list[str]:
    errs: list[str] = []
    arch = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for crate in EXPECTED_WORKSPACE_CRATES:
        if crate not in arch:
            errs.append(f"doc-drift: crate '{crate}' missing from docs/ARCHITECTURE.md")
        if not (ROOT / "crates" / crate / "Cargo.toml").exists():
            errs.append(f"Missing crate Cargo.toml for '{crate}'")
    ethos_path = ROOT / "docs" / "ETHOS.md"
    if not ethos_path.exists():
        errs.append("Missing docs/ETHOS.md")
    else:
        ethos_lines = len(ethos_path.read_text(encoding="utf-8").splitlines())
        if ethos_lines > 80:
            errs.append(f"docs/ETHOS.md exceeds 80-line contract ceiling ({ethos_lines} > 80)")
    return errs


def main() -> int:
    errors: list[str] = []
    errors.extend(_check_crate_deps())
    errors.extend(_check_pure_core_and_single_format())
    errors.extend(_check_unsafe_boundaries())
    errors.extend(_check_zero_shell_and_leaks())
    errors.extend(_check_saebyeokd_airgap_and_prod_hygiene())
    errors.extend(_check_doc_drift())
    if errors:
        print("T0 BOUNDARY CHECK: FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        "T0 BOUNDARY CHECK: PASS "
        "(7-crate 4-layer DAG, 5/7 forbid unsafe + dual quarantine, 0 DHSLAB01, 0 shell, 0 saebyeokd std::net, 0 prod host literals, 0 leaks, 0 doc-drift)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
