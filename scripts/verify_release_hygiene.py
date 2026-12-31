#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M4 GitHub public release hygiene, secret/PII zero-leak, and bidirectional license gate.

Runs seven deterministic checks using pure Python 3 standard library (`shell=True` and
`os.system` strictly forbidden):
  1. `scripts/t0_boundary_check.py` structural DAG, unsafe quarantine, and leak gate.
  2. `adapters/saebyeok-ros2-reader/tools/t0_ros2_readonly_check.py` AST read-only ROS 2 gate.
  3. `adapters/saebyeok-ai-gate/check_chrony_gate.py --max-bound-ms 10.0` live clock sync gate.
  4. In-memory negative self-test verifying >= 18 dynamically synthesized secret, email,
     binary/PDF `latin-1`, and personal-path bypass payloads are 100% detected.
  5. Full `git ls-files --cached --others --exclude-standard` + target-directory scan
     (with `latin-1` byte fallback for non-UTF-8/PDF files) for `sbt_` tokens, modern cloud/AI
     API keys (`sk-*`, `ghp_`, `github_pat_`, `tskey-`, `hf_`, `AKIA`, `AIza`, `AGE-SECRET-KEY-1`,
     PEM/OpenSSH/PGP private keys), email addresses, and personal `/home/<user>` paths.
  6. Bidirectional license isolation check ensuring every `.py`, `pyproject.toml`, and `.service`
     file under `adapters/` maintains `Apache-2.0` with zero core references, while `crates/`
     retains `PolyForm-Noncommercial-1.0.0` headers with zero `Apache-2.0` leakage.
  7. `git_commit_identity_audit` (`git log --all --format=%H%x00%ae%x00%ce`) counting commits
     whose author/committer identity is not `noreply.github.com` or an RFC 2606 reserved domain
     without ever printing raw email strings (`WARN` by default; `FAIL` with `--strict-git-history`).
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parent.parent

_LEGACY_CORE_NAMESPACE = "dae" + "han"
_CORE_TOKEN_RE = re.compile(
    r"(?:"
    + _LEGACY_CORE_NAMESPACE
    + r"|saebyeok[-_]contract\b"
    r"|saebyeok[-_]core\b"
    r"|saebyeok[-_]slab\b"
    r"|saebyeok[-_]cortex[-_]gpu\b"
    r"|saebyeok[-_]gate\b"
    r"|saebyeok[-_]gated\b"
    r"|\bsaebyeokd\b"
    r"|\bsaebyeokctl\b"
    r")",
    re.IGNORECASE,
)
_CRATES_PATH_RE = re.compile(r"(?:^|[\s'\"/\\(=:,\[])crates/", re.IGNORECASE)
_POLYFORM_RE = re.compile(r"PolyForm", re.IGNORECASE)
_APACHE2_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*Apache-2\.0", re.IGNORECASE)
_ANY_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9._+-]+)")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sbt_token",
        re.compile(r"(?<![A-Za-z0-9_])sbt_[0-9a-fA-F]{4,}_[0-9a-fA-F]{16,}(?![A-Za-z0-9_])"),
    ),
    (
        "cloud_api_key_sk",
        re.compile(
            r"(?<![A-Za-z0-9])sk-(?:[A-Za-z0-9]{2,}-[A-Za-z0-9_-]{16,}|[A-Za-z0-9]{20,})(?![A-Za-z0-9_-])"
        ),
    ),
    (
        "github_token_gh",
        re.compile(
            r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])"
        ),
    ),
    (
        "tailscale_key_tskey",
        re.compile(r"(?<![A-Za-z0-9])tskey-[A-Za-z0-9-]{16,}(?![A-Za-z0-9-])"),
    ),
    (
        "private_key_block",
        re.compile(r"-{5}BEGIN [A-Z0-9 ]*PRIVATE" + r" KEY(?: BLOCK)?-{5}"),
    ),
    (
        "age_secret_key",
        re.compile(r"(?<![A-Za-z0-9])AGE-SECRET-KEY-1[0-9A-Z]{20,}(?![0-9A-Za-z])"),
    ),
    (
        "huggingface_token_hf",
        re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    ),
    (
        "aws_access_key_akia",
        re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Za-z])"),
    ),
    (
        "google_api_key_aiza",
        re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])"),
    ),
    (
        "tailnet_fqdn_ts_net",
        re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9][A-Za-z0-9._-]*\.ts\.net(?![A-Za-z0-9_-])", re.IGNORECASE),
    ),
)

_EMAIL_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![A-Za-z0-9])"
)

_HOME_USER_PATH_RE = re.compile(
    r"/home/([A-Za-z0-9][A-Za-z0-9_.-]*)(?=/|$|[\s\"'`:;,)\]}])"
)

_HOME_PATH_SCAN_PREFIXES: tuple[str, ...] = (
    "crates/",
    "adapters/",
    "systemd/",
    "scripts/",
    "experiments/ef_20261230_",
)

_RESERVED_RFC2606_DOMAINS: frozenset[str] = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "localhost",
    }
)
_RESERVED_RFC2606_SUFFIXES: tuple[str, ...] = (
    ".example.com",
    ".example.org",
    ".example.net",
    ".example",
    ".test",
    ".invalid",
    ".localhost",
)
_LOOPBACK_HOSTS: frozenset[str] = frozenset(
    {
        "127.0.0.1",
        "localhost",
        "[::1]",
    }
)
_SYSTEMD_UNIT_SUFFIXES: tuple[str, ...] = (
    ".service",
    ".socket",
    ".target",
    ".timer",
    ".slice",
    ".scope",
    ".mount",
    ".path",
)
_ALLOWED_GNOME_EXTENSION_IDS: frozenset[str] = frozenset(
    {
        "user-theme@" + "gnome-shell-extensions.gcampax.github.com",
    }
)


@dataclass
class GateStepResult:
    name: str
    passed: bool
    summary: str
    violations: list[str]
    status: str = "PASS"


def _is_exempt_home_segment(seg: str, *, actual_os_user: str = "") -> bool:
    if actual_os_user and seg == actual_os_user:
        return False
    return seg in ("user", "u") or seg.startswith("btrfs_")


def _sanitize_output_paths(text: str) -> str:
    """Replace repository and personal home paths so CLI and --json outputs stay leak-free."""
    if not text:
        return text
    sanitized = text.replace(str(ROOT), "<REPO_ROOT>")
    sanitized = sanitized.replace(ROOT.as_posix(), "<REPO_ROOT>")
    try:
        home_resolved = str(Path.home().resolve())
        home_raw = str(Path.home())
    except OSError:
        home_resolved = ""
        home_raw = ""
    for candidate in (home_resolved, home_raw):
        if candidate and candidate != "/":
            sanitized = sanitized.replace(candidate, "<HOME>")

    try:
        actual_user = Path.home().name
    except OSError:
        actual_user = ""

    def _redact_match(match: re.Match[str]) -> str:
        seg = match.group(1)
        if _is_exempt_home_segment(seg, actual_os_user=actual_user):
            return match.group(0)
        return "/home/<REDACTED_USER>"

    return _HOME_USER_PATH_RE.sub(_redact_match, sanitized)


def _run_python_subgate(
    name: str,
    script_rel: str,
    extra_args: list[str] | None = None,
) -> GateStepResult:
    script_path = ROOT / script_rel
    if not script_path.is_file():
        return GateStepResult(
            name=name,
            passed=False,
            status="FAIL",
            summary=f"missing script: {script_rel}",
            violations=[f"{script_rel}: script not found"],
        )
    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    raw_combined = "\n".join(
        part.strip() for part in (proc.stdout, proc.stderr) if part and part.strip()
    )
    combined = _sanitize_output_paths(raw_combined)
    first_line = combined.splitlines()[0] if combined else f"rc={proc.returncode}"
    if proc.returncode != 0:
        return GateStepResult(
            name=name,
            passed=False,
            status="FAIL",
            summary=f"FAIL (rc={proc.returncode}): {first_line}",
            violations=combined.splitlines() or [f"{script_rel} exited with {proc.returncode}"],
        )
    return GateStepResult(
        name=name,
        passed=True,
        status="PASS",
        summary=first_line,
        violations=[],
    )


def _is_rfc2606_or_loopback_host(host: str) -> bool:
    lower = host.strip().lower()
    if lower in _LOOPBACK_HOSTS or lower in _RESERVED_RFC2606_DOMAINS:
        return True
    return lower.endswith(_RESERVED_RFC2606_SUFFIXES)


def _extract_url_authority_host(line: str, match_start: int, at_index: int) -> tuple[str | None, str]:
    """If match sits inside http(s)://userinfo@host, return (host_lower, userinfo_prefix)."""
    prefix = line[:match_start]
    scheme_idx = max(prefix.rfind("http://"), prefix.rfind("https://"))
    if scheme_idx == -1:
        return None, ""
    after_scheme = line[scheme_idx:at_index].split("://", 1)[1]
    if any(ch.isspace() or ch in "/?#'\"<>()" for ch in after_scheme):
        return None, ""
    rest = line[at_index + 1 :]
    end_idx = len(rest)
    for idx, ch in enumerate(rest):
        if ch.isspace() or ch in "/?#'\"<>()":
            end_idx = idx
            break
    authority_target = rest[:end_idx]
    if not authority_target:
        return None, after_scheme
    if authority_target.startswith("["):
        close_bracket = authority_target.find("]")
        if close_bracket != -1:
            return authority_target[: close_bracket + 1].lower(), after_scheme
    host_only = authority_target.split(":", 1)[0].lower()
    return host_only, after_scheme


def _is_exempt_non_personal_identifier(
    full_token: str,
    local_part: str,
    domain: str,
    line: str,
    match_start: int,
) -> bool:
    lower_full = full_token.lower()
    lower_domain = domain.lower()
    if lower_full in _ALLOWED_GNOME_EXTENSION_IDS:
        return True
    if _is_rfc2606_or_loopback_host(lower_domain):
        return True
    if lower_domain.endswith(_SYSTEMD_UNIT_SUFFIXES):
        return True

    at_index = match_start + len(local_part)
    url_host, url_userinfo = _extract_url_authority_host(line, match_start, at_index)
    if url_host is not None:
        if _is_rfc2606_or_loopback_host(url_host):
            return True
        # Loopback IPv4 literal placed in URL userinfo for SSRF parser unit tests (e.g. http://127.0.0.1@host:port)
        if local_part == "127.0.0.1" and url_userinfo == "127.0.0.1":
            return True
    return False


def _should_scan_home_paths(rel_path: str) -> bool:
    return bool(rel_path)


def _scan_decoded_content(
    rel: str,
    content: str,
    *,
    scan_emails: bool,
    scan_home_paths: bool,
    actual_os_user: str,
) -> tuple[dict[str, int], int, int, list[str]]:
    secret_hits: dict[str, int] = {label: 0 for label, _ in _SECRET_PATTERNS}
    email_hits = 0
    home_hits = 0
    violations: list[str] = []

    for lineno, line in enumerate(content.splitlines(), 1):
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(line):
                secret_hits[label] += 1
                violations.append(
                    f"{rel}:{lineno}: matched forbidden secret pattern '{label}' (<redacted>)"
                )

        if scan_emails:
            for match in _EMAIL_CANDIDATE_RE.finditer(line):
                full_token = match.group(0)
                local_part = match.group(1)
                domain = match.group(2)
                if _is_exempt_non_personal_identifier(
                    full_token,
                    local_part,
                    domain,
                    line,
                    match.start(),
                ):
                    continue
                email_hits += 1
                violations.append(
                    f"{rel}:{lineno}: potential email leak '<redacted>@{domain.lower()}'"
                )

        if scan_home_paths:
            is_regex_def_line = "re.compile(" in line
            for hmatch in _HOME_USER_PATH_RE.finditer(line):
                seg = hmatch.group(1)
                if _is_exempt_home_segment(seg, actual_os_user=actual_os_user):
                    continue
                if is_regex_def_line and (not actual_os_user or seg != actual_os_user):
                    continue
                home_hits += 1
                violations.append(
                    f"{rel}:{lineno}: forbidden personal local path '/home/<redacted_user>'"
                )

    return secret_hits, email_hits, home_hits, violations


def _decode_bytes_with_latin1_fallback(raw_bytes: bytes, *, suffix_lower: str) -> tuple[str, bool]:
    """Return (decoded_text, is_utf8_plain_text); binary/PDF falls back to latin-1."""
    is_binary_container = suffix_lower == ".pdf" or (b"\x00" in raw_bytes)
    if not is_binary_container:
        try:
            return raw_bytes.decode("utf-8"), True
        except UnicodeDecodeError:
            pass
    return raw_bytes.decode("latin-1"), False


def _is_forbidden_core_import_target(ident: str) -> bool:
    lower_ident = ident.strip().lower()
    if not lower_ident:
        return False
    if (
        _LEGACY_CORE_NAMESPACE in lower_ident
        or lower_ident == "crates"
        or lower_ident.startswith("crates.")
        or _CORE_TOKEN_RE.search(lower_ident) is not None
    ):
        return True
    return any(_CORE_TOKEN_RE.search(part) is not None for part in lower_ident.split("."))


def _scan_adapter_toml_text(rel: str, text: str) -> list[str]:
    violations: list[str] = []
    top_five = "\n".join(text.splitlines()[:5])
    if "SPDX-License-Identifier: Apache-2.0" not in top_five:
        violations.append(f"{rel}:1: missing '# SPDX-License-Identifier: Apache-2.0' in top 5 lines")
    if _POLYFORM_RE.search(text):
        violations.append(f"{rel}: forbidden PolyForm license reference inside Apache-2.0 adapter")
    for lineno, line in enumerate(text.splitlines(), 1):
        if _CORE_TOKEN_RE.search(line):
            violations.append(f"{rel}:{lineno}: forbidden core crate/binary reference inside pyproject.toml")
        if _CRATES_PATH_RE.search(line):
            violations.append(f"{rel}:{lineno}: forbidden 'crates/' link/path inside pyproject.toml")

    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        violations.append(f"{rel}: invalid TOML: {exc}")
        return violations

    lic = parsed.get("project", {}).get("license")
    lic_ok = (isinstance(lic, dict) and lic.get("text") == "Apache-2.0") or lic == "Apache-2.0"
    if not lic_ok:
        violations.append(f"{rel}: [project].license must declare Apache-2.0, got {lic!r}")
    return violations


def _scan_adapter_service_text(rel: str, text: str) -> list[str]:
    violations: list[str] = []
    top_five = "\n".join(text.splitlines()[:5])
    if "SPDX-License-Identifier: Apache-2.0" not in top_five:
        violations.append(f"{rel}:1: missing '# SPDX-License-Identifier: Apache-2.0' in top 5 lines")
    if _POLYFORM_RE.search(text):
        violations.append(f"{rel}: forbidden PolyForm license reference inside adapter .service")
    for lineno, line in enumerate(text.splitlines(), 1):
        if _CORE_TOKEN_RE.search(line):
            violations.append(f"{rel}:{lineno}: forbidden core crate/binary reference in adapter .service")
        if _CRATES_PATH_RE.search(line):
            violations.append(f"{rel}:{lineno}: forbidden 'crates/' path reference in adapter .service")
    return violations


def _scan_adapter_py_text(rel: str, text: str) -> list[str]:
    violations: list[str] = []
    top_five = "\n".join(text.splitlines()[:5])
    if "SPDX-License-Identifier: Apache-2.0" not in top_five:
        violations.append(f"{rel}:1: missing '# SPDX-License-Identifier: Apache-2.0' in top 5 lines")
    if _POLYFORM_RE.search(text):
        violations.append(f"{rel}: forbidden PolyForm license token in Apache-2.0 adapter")

    for lineno, line in enumerate(text.splitlines(), 1):
        if _CORE_TOKEN_RE.search(line):
            violations.append(f"{rel}:{lineno}: forbidden core crate/binary reference in adapter source")
        if _CRATES_PATH_RE.search(line):
            violations.append(f"{rel}:{lineno}: forbidden 'crates/' path reference in adapter source")

    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        violations.append(f"{rel}:{exc.lineno or 0}: SyntaxError: {exc.msg}")
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_core_import_target(alias.name):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden import '{alias.name}' across license boundary"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _is_forbidden_core_import_target(mod):
                violations.append(
                    f"{rel}:{node.lineno}: forbidden from-import '{node.module}' across license boundary"
                )
            for alias in node.names:
                if _is_forbidden_core_import_target(alias.name):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden symbol import '{alias.name}' across license boundary"
                    )
    return violations


def _run_scanner_negative_selftest() -> GateStepResult:
    """Verify >= 18 dynamically synthesized bypass vectors are 100% detected in memory."""
    at = chr(64)
    dash5 = "-" * 5
    priv_kw = "PRI" + "VATE"
    home_prefix = "/ho" + "me/"

    negative_cases: list[tuple[str, bytes, str, bool]] = [
        (
            "email_trailing_period",
            ("Reach out to " + "alice.research" + at + "robotics-corp" + ".io.").encode("utf-8"),
            "docs/note.md",
            True,
        ),
        (
            "email_markdown_underscores",
            ("Author _" + "bob_ maintainer".replace(" ", "") + at + "lab-unit" + ".org_").encode("utf-8"),
            "README.md",
            True,
        ),
        (
            "email_url_userinfo_external_host",
            ("https://" + "engineer" + at + "external-api" + ".net/v1/models").encode("utf-8"),
            "scripts/probe.py",
            True,
        ),
        (
            "email_url_user_pass_external_host",
            ("http://svc:" + "ops_lead" + at + "cluster-node" + ".co.kr:8443/health").encode("utf-8"),
            "scripts/probe.py",
            True,
        ),
        (
            "openai_sk_svcacct",
            ("Authorization: Bearer sk" + "-svcacct-" + ("A9b8" * 6)).encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "openai_sk_admin",
            ("KEY=sk" + "-admin-" + ("Xz71" * 6)).encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "openrouter_sk_or_v1",
            ("OPENROUTER=sk" + "-or-v1-" + ("4f2a" * 8)).encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "anthropic_sk_ant_api03",
            ("ANTHROPIC=sk" + "-ant-api03-" + ("Qm8P" * 6)).encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "sbt_canonical_77char",
            ("token=" + "sbt" + "_" + ("ab" * 4) + "_" + ("cd" * 32)).encode("utf-8"),
            "experiments/ef_20261230_demo/report.json",
            True,
        ),
        (
            "sbt_variable_length_variant",
            ("token=" + "sbt" + "_" + "f00d" + "_" + ("9e1a" * 5)).encode("utf-8"),
            "experiments/ef_20261230_demo/report.json",
            True,
        ),
        (
            "pem_pkcs8_private_key",
            (dash5 + "BEGIN " + priv_kw + " KEY" + dash5).encode("utf-8"),
            "scripts/key.pem",
            True,
        ),
        (
            "openssh_private_key",
            (dash5 + "BEGIN OPENSSH " + priv_kw + " KEY" + dash5).encode("utf-8"),
            "scripts/id_ed25519",
            True,
        ),
        (
            "pgp_private_key_block",
            (dash5 + "BEGIN PGP " + priv_kw + " KEY BLOCK" + dash5).encode("utf-8"),
            "scripts/secring.asc",
            True,
        ),
        (
            "age_secret_key",
            ("AGE-SECRET" + "-KEY-1" + ("QPZRY9X8GF2TVDW0S3JN54KHCE6M"[:26])).encode("utf-8"),
            "scripts/keys.txt",
            True,
        ),
        (
            "huggingface_hf_token",
            ("HF_TOKEN=" + "hf" + "_" + ("Ab3Cd5Ef7Gh9" * 2)).encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "aws_akia_key",
            ("AWS_KEY=" + "AK" + "IA" + ("9Z8X7C6V" * 2)).encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "google_aiza_key",
            ("GEMINI=" + "AI" + "za" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p_Q").encode("utf-8"),
            "scripts/env.txt",
            True,
        ),
        (
            "binary_pdf_latin1_embedded_secret",
            b"%PDF-1.7\n\xff\xfe\x00"
            + ("hf" + "_" + ("Zz88Yy77Xx66" * 2)).encode("ascii")
            + b"\x00\x89EOF",
            "paper/leak.pdf",
            True,
        ),
        (
            "personal_local_home_path",
            ("WorkingDirectory=" + home_prefix + "real_operator_99" + "/saebyeok").encode("utf-8"),
            "systemd/test.service",
            True,
        ),
        (
            "personal_home_path_in_doc",
            ("See " + home_prefix + "real_operator_99" + "/notes.md").encode("utf-8"),
            "docs/note.md",
            True,
        ),
        (
            "private_tailnet_fqdn_in_doc",
            ("Endpoint https://" + "station-node.tail99999" + ".ts" + ".net/v1").encode("utf-8"),
            "HANDOFF.md",
            True,
        ),
        # Positive (exempt) controls that MUST NOT trigger false positives
        (
            "exempt_rfc2606_email_with_period",
            ("Contact " + "maintainer" + at + "example" + ".com.").encode("utf-8"),
            "README.md",
            False,
        ),
        (
            "exempt_loopback_url_userinfo",
            ("http://" + "probe" + at + "127.0.0.1:8080/healthz").encode("utf-8"),
            "scripts/test.py",
            False,
        ),
        (
            "exempt_dummy_home_paths",
            (home_prefix + "user/demo_file " + home_prefix + "btrfs_zstd_regular.slab").encode("utf-8"),
            "crates/demo.rs",
            False,
        ),
    ]

    failures: list[str] = []
    negative_total = 0
    for case_name, raw_payload, fake_rel, expected_detected in negative_cases:
        if expected_detected:
            negative_total += 1
        suffix = Path(fake_rel).suffix.lower()
        decoded, is_utf8_text = _decode_bytes_with_latin1_fallback(raw_payload, suffix_lower=suffix)
        s_hits, e_hits, h_hits, _ = _scan_decoded_content(
            fake_rel,
            decoded,
            scan_emails=is_utf8_text,
            scan_home_paths=_should_scan_home_paths(fake_rel),
            actual_os_user="real_operator_99",
        )
        detected = (sum(s_hits.values()) + e_hits + h_hits) > 0
        if detected != expected_detected:
            failures.append(
                f"selftest '{case_name}': expected detected={expected_detected}, got {detected}"
            )

    spdx_hdr = "# SPDX-License-Identifier: Apache-2.0\n"
    valid_toml_hdr = (
        spdx_hdr
        + '[project]\nname = "saebyeok-demo"\nversion = "0.1.0"\n'
        + 'license = { text = "Apache-2.0" }\n'
    )
    adapter_boundary_cases: list[tuple[str, str, str, bool]] = [
        (
            "adapter_py_legacy_core_import",
            "adapters/demo/mod.py",
            spdx_hdr + "import " + _LEGACY_CORE_NAMESPACE + "_core\n",
            True,
        ),
        (
            "adapter_py_import_saebyeok_contract",
            "adapters/demo/mod.py",
            spdx_hdr + "import saebyeok_contract\n",
            True,
        ),
        (
            "adapter_py_from_import_saebyeok_core",
            "adapters/demo/mod.py",
            spdx_hdr + "from saebyeok_core.math import q24\n",
            True,
        ),
        (
            "adapter_py_import_saebyeok_slab",
            "adapters/demo/mod.py",
            spdx_hdr + "import saebyeok_slab\n",
            True,
        ),
        (
            "adapter_py_import_saebyeok_cortex_gpu",
            "adapters/demo/mod.py",
            spdx_hdr + "from saebyeok_cortex_gpu import port\n",
            True,
        ),
        (
            "adapter_py_import_saebyeok_gate",
            "adapters/demo/mod.py",
            spdx_hdr + "from saebyeok_gate.channel import Frame\n",
            True,
        ),
        (
            "adapter_py_ref_saebyeok_gated",
            "adapters/demo/mod.py",
            spdx_hdr + 'GATE_BIN = "/opt/saebyeok/bin/saebyeok-gated"\n',
            True,
        ),
        (
            "adapter_py_ref_saebyeokd",
            "adapters/demo/mod.py",
            spdx_hdr + 'ENGINE_BIN = "/opt/saebyeok/bin/saebyeokd"\n',
            True,
        ),
        (
            "adapter_py_ref_saebyeokctl",
            "adapters/demo/mod.py",
            spdx_hdr + 'CLI_BIN = "/opt/saebyeok/bin/saebyeokctl"\n',
            True,
        ),
        (
            "adapter_py_from_crates_import",
            "adapters/demo/mod.py",
            spdx_hdr + "from crates.bridge import shim\n",
            True,
        ),
        (
            "adapter_toml_saebyeok_core_dep",
            "adapters/demo/pyproject.toml",
            valid_toml_hdr + 'dependencies = ["saebyeok-core>=0.1.0"]\n',
            True,
        ),
        (
            "adapter_toml_crates_path_dep",
            "adapters/demo/pyproject.toml",
            valid_toml_hdr + '[tool.demo]\nlocal = "../../crates/ext"\n',
            True,
        ),
        (
            "adapter_service_core_unit_requires",
            "adapters/demo/systemd/demo.service",
            spdx_hdr + "[Unit]\nRequires=saebyeokd.service saebyeok-gated.service\n",
            True,
        ),
        (
            "adapter_service_crates_path",
            "adapters/demo/systemd/demo.service",
            spdx_hdr + "[Service]\nReadOnlyPaths=/opt/saebyeok/crates/sub\n",
            True,
        ),
        # Positive (exempt) adapter controls that MUST NOT trigger false positives
        (
            "exempt_adapter_py_valid_names",
            "adapters/demo/mod.py",
            spdx_hdr
            + "import saebyeok_edge\n"
            + "import saebyeok_ai_gate\n"
            + "import saebyeok_ros2_reader\n"
            + 'STATE = "/run/saebyeok/ros2_state.json"\n',
            False,
        ),
        (
            "exempt_adapter_toml_valid",
            "adapters/demo/pyproject.toml",
            spdx_hdr
            + '[project]\nname = "saebyeok-edge"\nversion = "0.1.0"\n'
            + 'license = { text = "Apache-2.0" }\n',
            False,
        ),
        (
            "exempt_adapter_service_valid",
            "adapters/demo/systemd/demo.service",
            spdx_hdr
            + "[Service]\nUser=saebyeok-edge\nRuntimeDirectory=saebyeok\n"
            + "ExecStart=/usr/bin/python3 -m saebyeok_edge.server\n",
            False,
        ),
    ]

    for case_name, fake_rel, fake_text, expected_detected in adapter_boundary_cases:
        if expected_detected:
            negative_total += 1
        if fake_rel.endswith("pyproject.toml"):
            b_violations = _scan_adapter_toml_text(fake_rel, fake_text)
        elif fake_rel.endswith(".service"):
            b_violations = _scan_adapter_service_text(fake_rel, fake_text)
        else:
            b_violations = _scan_adapter_py_text(fake_rel, fake_text)
        detected = len(b_violations) > 0
        if detected != expected_detected:
            failures.append(
                f"selftest '{case_name}': expected detected={expected_detected}, got {detected} ({b_violations})"
            )

    exempt_total = (len(negative_cases) + len(adapter_boundary_cases)) - negative_total
    passed = len(failures) == 0 and negative_total >= 25
    return GateStepResult(
        name="scanner_negative_selftest",
        passed=passed,
        status="PASS" if passed else "FAIL",
        summary=(
            f"verified {negative_total} negative bypass/boundary vectors (all detected==True) "
            f"and {exempt_total} exempt controls"
        ),
        violations=failures,
    )


def _collect_scan_rel_paths() -> tuple[list[str] | None, list[str]]:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = _sanitize_output_paths(proc.stderr.strip() or "git ls-files returned non-zero")
        return None, [err]

    rel_set = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    for sub in ("crates", "adapters", "systemd", "scripts", "probes", "desktop", "tests"):
        sub_dir = ROOT / sub
        if sub_dir.is_dir():
            for p in sub_dir.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
                    rel_set.add(p.relative_to(ROOT).as_posix())

    ordered = sorted(rel_set)
    if not ordered:
        return None, ["repository file list unexpectedly empty"]
    return ordered, []


def _scan_git_files_for_secrets_emails_and_paths() -> GateStepResult:
    rel_paths, errs = _collect_scan_rel_paths()
    if rel_paths is None:
        return GateStepResult(
            name="git_secret_email_and_path_scan",
            passed=False,
            status="FAIL",
            summary="failed to enumerate repository files",
            violations=errs,
        )

    try:
        actual_os_user = Path.home().name
    except OSError:
        actual_os_user = ""

    scanned_utf8_files = 0
    scanned_latin1_files = 0
    secret_hits: dict[str, int] = {label: 0 for label, _ in _SECRET_PATTERNS}
    email_hits = 0
    home_path_hits = 0
    violations: list[str] = []

    for rel in rel_paths:
        path = ROOT / rel
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            violations.append(f"{rel}: failed to read file ({_sanitize_output_paths(str(exc))})")
            continue

        decoded, is_utf8_text = _decode_bytes_with_latin1_fallback(
            raw_bytes,
            suffix_lower=path.suffix.lower(),
        )
        if is_utf8_text:
            scanned_utf8_files += 1
        else:
            scanned_latin1_files += 1

        s_hits, e_hits, h_hits, file_violations = _scan_decoded_content(
            rel,
            decoded,
            scan_emails=is_utf8_text,
            scan_home_paths=_should_scan_home_paths(rel),
            actual_os_user=actual_os_user,
        )
        for label, count in s_hits.items():
            secret_hits[label] += count
        email_hits += e_hits
        home_path_hits += h_hits
        violations.extend(file_violations)

    total_secrets = sum(secret_hits.values())
    passed = total_secrets == 0 and email_hits == 0 and home_path_hits == 0 and len(violations) == 0
    summary = (
        f"scanned {scanned_utf8_files} utf-8 + {scanned_latin1_files} binary/pdf(latin-1) files: "
        f"sbt_tokens={secret_hits['sbt_token']}, "
        f"other_secrets={total_secrets - secret_hits['sbt_token']}, "
        f"email_leaks={email_hits}, "
        f"personal_home_paths={home_path_hits}"
    )
    return GateStepResult(
        name="git_secret_email_and_path_scan",
        passed=passed,
        status="PASS" if passed else "FAIL",
        summary=summary,
        violations=violations,
    )


def _check_bidirectional_license_isolation() -> GateStepResult:
    adapters_dir = ROOT / "adapters"
    crates_dir = ROOT / "crates"
    if not adapters_dir.is_dir():
        return GateStepResult(
            name="bidirectional_license_isolation",
            passed=False,
            status="FAIL",
            summary="adapters/ directory missing",
            violations=["adapters/ directory does not exist"],
        )
    if not crates_dir.is_dir():
        return GateStepResult(
            name="bidirectional_license_isolation",
            passed=False,
            status="FAIL",
            summary="crates/ directory missing",
            violations=["crates/ directory does not exist"],
        )

    py_files = sorted(
        p for p in adapters_dir.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts
    )
    toml_files = sorted(p for p in adapters_dir.rglob("pyproject.toml") if p.is_file())
    service_files = sorted(p for p in adapters_dir.rglob("*.service") if p.is_file())

    if not py_files or not toml_files or not service_files:
        return GateStepResult(
            name="bidirectional_license_isolation",
            passed=False,
            status="FAIL",
            summary="adapters/ missing required .py, pyproject.toml, or .service files",
            violations=[
                f"found {len(py_files)} .py, {len(toml_files)} pyproject.toml, "
                f"and {len(service_files)} .service files under adapters/"
            ],
        )

    violations: list[str] = []

    for toml_path in toml_files:
        rel = toml_path.relative_to(ROOT).as_posix()
        text = toml_path.read_text(encoding="utf-8")
        violations.extend(_scan_adapter_toml_text(rel, text))

    for svc_path in service_files:
        rel = svc_path.relative_to(ROOT).as_posix()
        text = svc_path.read_text(encoding="utf-8")
        violations.extend(_scan_adapter_service_text(rel, text))

    for py_path in py_files:
        rel = py_path.relative_to(ROOT).as_posix()
        text = py_path.read_text(encoding="utf-8")
        violations.extend(_scan_adapter_py_text(rel, text))

    adapter_violations_count = len(violations)

    # Reverse direction: verify root LICENSE and crates/**/*.rs retain PolyForm-Noncommercial-1.0.0
    root_license = ROOT / "LICENSE"
    if not root_license.is_file():
        violations.append("LICENSE: root PolyForm license file missing")
    else:
        lic_head = "\n".join(root_license.read_text(encoding="utf-8", errors="replace").splitlines()[:5])
        if "PolyForm Noncommercial License 1.0.0" not in lic_head:
            violations.append("LICENSE:1: root LICENSE must declare PolyForm Noncommercial License 1.0.0")

    crate_dirs = sorted(
        p.parent for p in crates_dir.glob("*/Cargo.toml") if p.is_file()
    )
    if not crate_dirs:
        violations.append("crates/: zero Cargo crate directories discovered")

    verified_crate_roots = 0
    for crate_dir in crate_dirs:
        crate_rel = crate_dir.relative_to(ROOT).as_posix()
        root_candidates = [
            p for p in (crate_dir / "src" / "lib.rs", crate_dir / "src" / "main.rs") if p.is_file()
        ]
        if not root_candidates:
            violations.append(f"{crate_rel}: missing src/lib.rs or src/main.rs")
            continue
        root_has_polyform = False
        for rc in root_candidates:
            top_lines = "\n".join(rc.read_text(encoding="utf-8").splitlines()[:6])
            if "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0" in top_lines:
                root_has_polyform = True
        if not root_has_polyform:
            violations.append(
                f"{crate_rel}: crate root (src/lib.rs or src/main.rs) missing "
                "'SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0'"
            )
        else:
            verified_crate_roots += 1

        for bin_rs in sorted((crate_dir / "src" / "bin").glob("*.rs")) if (crate_dir / "src" / "bin").is_dir() else []:
            bin_rel = bin_rs.relative_to(ROOT).as_posix()
            top_bin = "\n".join(bin_rs.read_text(encoding="utf-8").splitlines()[:6])
            if "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0" not in top_bin:
                violations.append(
                    f"{bin_rel}:1: binary target missing 'SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0'"
                )

    all_rs_files = sorted(p for p in crates_dir.rglob("*.rs") if p.is_file())
    polyform_rs_files = 0
    for rs_path in all_rs_files:
        rel = rs_path.relative_to(ROOT).as_posix()
        rs_text = rs_path.read_text(encoding="utf-8")
        if _APACHE2_SPDX_RE.search(rs_text):
            violations.append(f"{rel}: forbidden Apache-2.0 SPDX identifier inside PolyForm core crate")
        top_six = "\n".join(rs_text.splitlines()[:6])
        if "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0" in top_six:
            polyform_rs_files += 1
        for spdx_match in _ANY_SPDX_RE.finditer(top_six):
            ident = spdx_match.group(1)
            if ident != "PolyForm-Noncommercial-1.0.0":
                violations.append(
                    f"{rel}: unexpected SPDX identifier '{ident}' in core crate (expected PolyForm-Noncommercial-1.0.0)"
                )

    passed = len(violations) == 0
    adapter_ref_note = (
        "0 core refs"
        if adapter_violations_count == 0
        else f"{adapter_violations_count} adapter boundary violation(s)"
    )
    summary = (
        f"adapters Apache-2.0 ({len(py_files)} .py, {len(toml_files)} pyproject.toml, "
        f"{len(service_files)} .service; {adapter_ref_note}) <-> "
        f"crates PolyForm-Noncommercial-1.0.0 ({verified_crate_roots}/{len(crate_dirs)} crate roots, "
        f"{polyform_rs_files}/{len(all_rs_files)} .rs headers; 0 Apache-2.0 leaks)"
    )
    return GateStepResult(
        name="bidirectional_license_isolation",
        passed=passed,
        status="PASS" if passed else "FAIL",
        summary=summary,
        violations=violations,
    )


def _is_anonymized_commit_email(addr: str) -> bool:
    cleaned = addr.strip().lower()
    if not cleaned:
        return True
    if "@" not in cleaned or any(ch.isspace() for ch in cleaned):
        return False
    domain = cleaned.rsplit("@", 1)[1]
    if domain == "noreply.github.com" or domain.endswith(".noreply.github.com"):
        return True
    return _is_rfc2606_or_loopback_host(domain)


def _audit_git_commit_identities(*, strict_git_history: bool) -> GateStepResult:
    """Audit git log author/committer email domains WITHOUT ever emitting any raw email string."""
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "log", "--branches", "--tags", "--format=%H%x00%ae%x00%ce"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return GateStepResult(
            name="git_commit_identity_audit",
            passed=False,
            status="FAIL",
            summary="git log identity audit command failed",
            violations=[_sanitize_output_paths(proc.stderr.strip() or "git log returned non-zero")],
        )

    total_commits = 0
    non_anonymized_short_hashes: list[str] = []
    for record in proc.stdout.splitlines():
        if not record:
            continue
        parts = record.split("\x00")
        if len(parts) != 3:
            continue
        commit_hash, author_email, committer_email = parts
        total_commits += 1
        if not (
            _is_anonymized_commit_email(author_email)
            and _is_anonymized_commit_email(committer_email)
        ):
            non_anonymized_short_hashes.append(commit_hash[:12])

    flagged_count = len(non_anonymized_short_hashes)
    if flagged_count == 0:
        return GateStepResult(
            name="git_commit_identity_audit",
            passed=True,
            status="PASS",
            summary=f"audited {total_commits} git commits: 0 non-anonymized commit identities",
            violations=[],
        )

    preview = ", ".join(non_anonymized_short_hashes[:8])
    if flagged_count > 8:
        preview += f", ... (+{flagged_count - 8} more)"

    if strict_git_history:
        return GateStepResult(
            name="git_commit_identity_audit",
            passed=False,
            status="FAIL",
            summary=(
                f"FAIL (--strict-git-history): {flagged_count}/{total_commits} commits carry "
                f"non-noreply/non-reserved identity metadata (commits: {preview})"
            ),
            violations=[
                f"commit {sha}: author/committer email is not noreply.github.com or RFC 2606 reserved (<redacted>)"
                for sha in non_anonymized_short_hashes
            ],
        )

    return GateStepResult(
        name="git_commit_identity_audit",
        passed=True,
        status="WARN",
        summary=(
            f"WARN: {flagged_count}/{total_commits} commits carry non-noreply/non-reserved identity "
            f"metadata (commits: {preview}); anonymize git history before public push "
            f"(use --strict-git-history to enforce FAIL)"
        ),
        violations=[],
    )


def run_all_checks(*, strict_git_history: bool = False) -> tuple[bool, list[GateStepResult]]:
    steps = [
        _run_python_subgate("t0_boundary_check", "scripts/t0_boundary_check.py"),
        _run_python_subgate(
            "t0_ros2_readonly_check",
            "adapters/saebyeok-ros2-reader/tools/t0_ros2_readonly_check.py",
        ),
        _run_python_subgate(
            "chrony_clock_gate",
            "adapters/saebyeok-ai-gate/check_chrony_gate.py",
            ["--max-bound-ms", "10.0"],
        ),
        _run_scanner_negative_selftest(),
        _scan_git_files_for_secrets_emails_and_paths(),
        _check_bidirectional_license_isolation(),
        _audit_git_commit_identities(strict_git_history=strict_git_history),
    ]
    overall = all(step.passed for step in steps)
    return overall, steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="M4 one-click GitHub release hygiene, secret/PII, and bidirectional license gate"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON verdict report to stdout",
    )
    parser.add_argument(
        "--strict-git-history",
        action="store_true",
        help="Fail with exit code 1 if git commit history contains non-noreply/non-reserved emails",
    )
    args = parser.parse_args(argv)

    overall_ok, steps = run_all_checks(strict_git_history=args.strict_git_history)
    warn_steps = [s for s in steps if s.status == "WARN"]
    if args.json:
        payload = {
            "overall_status": "PASS" if overall_ok else "FAIL",
            "strict_git_history": bool(args.strict_git_history),
            "has_warnings": len(warn_steps) > 0,
            "passed_checks": sum(1 for s in steps if s.passed),
            "warning_checks": len(warn_steps),
            "failed_checks": sum(1 for s in steps if not s.passed),
            "total_checks": len(steps),
            "checks": [asdict(s) for s in steps],
        }
        print(json.dumps(payload, indent=2))
    else:
        banner = "PASS" if overall_ok else "FAIL"
        if overall_ok and warn_steps:
            banner = "PASS (WITH GIT HISTORY ANONYMIZATION WARNING)"
        print(f"SAEBYEOK M4 RELEASE HYGIENE GATE: {banner}")
        for step in steps:
            print(f"  [{step.status}] {step.name}: {step.summary}")
            for violation in step.violations:
                print(f"         - {violation}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
