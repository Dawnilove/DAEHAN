# SPDX-License-Identifier: Apache-2.0
"""Chrony (< 10.0 ms) clock synchronization guard and background runtime monitor.

Parses `chronyc -c tracking` 14-column CSV output without shell execution and
enforces:
  1. Leap status is synchronised (not "Not synchronised")
  2. Stratum in 1..10 (inclusive)
  3. (|offset_s| + root_dispersion_s) * 1000.0 < max_bound_ms (default 10.0 ms)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence

DEFAULT_MAX_CLOCK_BOUND_MS = 10.0
DEFAULT_CHRONY_MONITOR_INTERVAL_S = 60.0
DEFAULT_CHRONY_TIMEOUT_S = 1.5
MIN_VALID_STRATUM = 1
MAX_VALID_STRATUM = 10
EXPECTED_CSV_COLUMNS = 14
EXIT_CLOCK_UNSYNCED = 76


class ChronyGateError(RuntimeError):
    """Base error for chrony synchronization gate failures."""


class ChronyParseError(ChronyGateError):
    """Raised when `chronyc -c tracking` CSV output is malformed."""


@dataclass(frozen=True)
class ChronyTrackingRecord:
    """Parsed 14-column record from `chronyc -c tracking`."""

    ref_id: str
    ref_name: str
    stratum: int
    ref_time_utc: float
    system_time_offset_s: float
    last_offset_s: float
    rms_offset_s: float
    freq_error_ppm: float
    residual_freq_ppm: float
    skew_ppm: float
    root_delay_s: float
    root_dispersion_s: float
    update_interval_s: float
    leap_status: str

    @property
    def abs_offset_ms(self) -> float:
        return abs(self.system_time_offset_s) * 1000.0

    @property
    def signed_offset_ms(self) -> float:
        return self.system_time_offset_s * 1000.0

    @property
    def root_dispersion_ms(self) -> float:
        return self.root_dispersion_s * 1000.0

    @property
    def total_bound_ms(self) -> float:
        return (abs(self.system_time_offset_s) + self.root_dispersion_s) * 1000.0


@dataclass(frozen=True)
class ChronyCheckResult:
    """Deterministic verdict of a chrony clock gate evaluation."""

    passed: bool
    reason: str
    stratum: int
    signed_offset_ms: float
    abs_offset_ms: float
    root_dispersion_ms: float
    total_bound_ms: float
    max_bound_ms: float
    leap_status: str
    checked_mono_ns: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _parse_finite_float(raw: str, field_name: str) -> float:
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ChronyParseError(f"invalid float for {field_name}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ChronyParseError(f"non-finite float for {field_name}: {raw!r}")
    return value


def _parse_int(raw: str, field_name: str) -> int:
    stripped = raw.strip()
    if not stripped or stripped.startswith("+") or "." in stripped:
        try:
            # Reject floats masquerading as ints such as "2.5"
            if "." in stripped:
                raise ChronyParseError(f"non-integer value for {field_name}: {raw!r}")
            return int(stripped)
        except ValueError as exc:
            raise ChronyParseError(f"invalid integer for {field_name}: {raw!r}") from exc
    try:
        return int(stripped)
    except ValueError as exc:
        raise ChronyParseError(f"invalid integer for {field_name}: {raw!r}") from exc


def parse_chrony_tracking_csv(raw_csv: str) -> ChronyTrackingRecord:
    """Pure parser for `chronyc -c tracking` CSV output.

    Chrony CSV column layout (14 fields):
      [0] ref_id, [1] ref_name, [2] stratum, [3] ref_time_utc,
      [4] system_time_offset_s, [5] last_offset_s, [6] rms_offset_s,
      [7] freq_error_ppm, [8] residual_freq_ppm, [9] skew_ppm,
      [10] root_delay_s, [11] root_dispersion_s, [12] update_interval_s,
      [13] leap_status.
    """
    if not isinstance(raw_csv, str) or not raw_csv.strip():
        raise ChronyParseError("empty chronyc tracking CSV output")

    non_empty_lines = [line for line in raw_csv.splitlines() if line.strip()]
    if not non_empty_lines:
        raise ChronyParseError("empty chronyc tracking CSV lines")

    reader = csv.reader(io.StringIO(non_empty_lines[0]))
    try:
        row = next(reader)
    except StopIteration as exc:
        raise ChronyParseError("no CSV row found in chronyc tracking output") from exc

    if len(row) < EXPECTED_CSV_COLUMNS:
        raise ChronyParseError(
            f"expected at least {EXPECTED_CSV_COLUMNS} CSV columns from 'chronyc -c tracking', got {len(row)}"
        )

    stratum = _parse_int(row[2], "stratum")
    ref_time_utc = _parse_finite_float(row[3], "ref_time_utc")
    system_time_offset_s = _parse_finite_float(row[4], "system_time_offset_s")
    last_offset_s = _parse_finite_float(row[5], "last_offset_s")
    rms_offset_s = _parse_finite_float(row[6], "rms_offset_s")
    freq_error_ppm = _parse_finite_float(row[7], "freq_error_ppm")
    residual_freq_ppm = _parse_finite_float(row[8], "residual_freq_ppm")
    skew_ppm = _parse_finite_float(row[9], "skew_ppm")
    root_delay_s = _parse_finite_float(row[10], "root_delay_s")
    root_dispersion_s = _parse_finite_float(row[11], "root_dispersion_s")
    update_interval_s = _parse_finite_float(row[12], "update_interval_s")
    leap_status = row[13].strip()

    if root_delay_s < 0.0:
        raise ChronyParseError(f"negative root_delay_s: {root_delay_s}")
    if root_dispersion_s < 0.0:
        raise ChronyParseError(f"negative root_dispersion_s: {root_dispersion_s}")
    if rms_offset_s < 0.0:
        raise ChronyParseError(f"negative rms_offset_s: {rms_offset_s}")
    if not leap_status:
        raise ChronyParseError("empty leap_status column")

    return ChronyTrackingRecord(
        ref_id=row[0].strip(),
        ref_name=row[1].strip(),
        stratum=stratum,
        ref_time_utc=ref_time_utc,
        system_time_offset_s=system_time_offset_s,
        last_offset_s=last_offset_s,
        rms_offset_s=rms_offset_s,
        freq_error_ppm=freq_error_ppm,
        residual_freq_ppm=residual_freq_ppm,
        skew_ppm=skew_ppm,
        root_delay_s=root_delay_s,
        root_dispersion_s=root_dispersion_s,
        update_interval_s=update_interval_s,
        leap_status=leap_status,
    )


def evaluate_chrony_gate(
    raw_csv_or_record: str | ChronyTrackingRecord,
    *,
    max_bound_ms: float = DEFAULT_MAX_CLOCK_BOUND_MS,
    min_stratum: int = MIN_VALID_STRATUM,
    max_stratum: int = MAX_VALID_STRATUM,
    now_mono_ns: int | None = None,
) -> ChronyCheckResult:
    """Pure clock gate evaluator: Stratum in 1..10 AND (|offset| + root_dispersion)*1000 < max_bound_ms."""
    if not isinstance(max_bound_ms, (int, float)) or isinstance(max_bound_ms, bool) or not math.isfinite(max_bound_ms) or max_bound_ms <= 0.0:
        raise ValueError(f"max_bound_ms must be positive finite, got {max_bound_ms!r}")

    checked_ns = time.monotonic_ns() if now_mono_ns is None else int(now_mono_ns)
    record = (
        parse_chrony_tracking_csv(raw_csv_or_record)
        if isinstance(raw_csv_or_record, str)
        else raw_csv_or_record
    )

    leap_norm = record.leap_status.strip().lower()
    if leap_norm in {"not synchronised", "not synchronized"} or record.ref_id == "00000000":
        return ChronyCheckResult(
            passed=False,
            reason="unsynchronised_leap_status",
            stratum=record.stratum,
            signed_offset_ms=record.signed_offset_ms,
            abs_offset_ms=record.abs_offset_ms,
            root_dispersion_ms=record.root_dispersion_ms,
            total_bound_ms=record.total_bound_ms,
            max_bound_ms=float(max_bound_ms),
            leap_status=record.leap_status,
            checked_mono_ns=checked_ns,
        )

    if not (min_stratum <= record.stratum <= max_stratum):
        return ChronyCheckResult(
            passed=False,
            reason="invalid_stratum",
            stratum=record.stratum,
            signed_offset_ms=record.signed_offset_ms,
            abs_offset_ms=record.abs_offset_ms,
            root_dispersion_ms=record.root_dispersion_ms,
            total_bound_ms=record.total_bound_ms,
            max_bound_ms=float(max_bound_ms),
            leap_status=record.leap_status,
            checked_mono_ns=checked_ns,
        )

    total_ms = record.total_bound_ms
    if not (total_ms < float(max_bound_ms)):
        return ChronyCheckResult(
            passed=False,
            reason="bound_exceeded",
            stratum=record.stratum,
            signed_offset_ms=record.signed_offset_ms,
            abs_offset_ms=record.abs_offset_ms,
            root_dispersion_ms=record.root_dispersion_ms,
            total_bound_ms=total_ms,
            max_bound_ms=float(max_bound_ms),
            leap_status=record.leap_status,
            checked_mono_ns=checked_ns,
        )

    return ChronyCheckResult(
        passed=True,
        reason="ok",
        stratum=record.stratum,
        signed_offset_ms=record.signed_offset_ms,
        abs_offset_ms=record.abs_offset_ms,
        root_dispersion_ms=record.root_dispersion_ms,
        total_bound_ms=total_ms,
        max_bound_ms=float(max_bound_ms),
        leap_status=record.leap_status,
        checked_mono_ns=checked_ns,
    )


def run_chronyc_tracking_csv(
    *,
    chronyc_bin: str = "chronyc",
    timeout_s: float = DEFAULT_CHRONY_TIMEOUT_S,
) -> str:
    """Execute `chronyc -c tracking` directly without a shell and return stdout."""
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    try:
        completed = subprocess.run(
            [chronyc_bin, "-c", "tracking"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
    except FileNotFoundError as exc:
        raise ChronyGateError(f"chronyc binary not found: {chronyc_bin!r}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ChronyGateError(f"chronyc tracking timed out after {timeout_s:.2f}s") from exc
    except OSError as exc:
        raise ChronyGateError(f"failed to execute chronyc: {exc}") from exc

    if completed.returncode != 0:
        stderr_msg = (completed.stderr or "").strip()
        raise ChronyGateError(
            f"chronyc exited with code {completed.returncode}: {stderr_msg or 'unknown error'}"
        )
    return completed.stdout


def check_chrony_sync(
    *,
    max_bound_ms: float = DEFAULT_MAX_CLOCK_BOUND_MS,
    csv_fetcher: Callable[[], str] | None = None,
    timeout_s: float = DEFAULT_CHRONY_TIMEOUT_S,
) -> ChronyCheckResult:
    """Fetch `chronyc -c tracking` (or invoke injectable fetcher) and return a ChronyCheckResult."""
    fetcher = csv_fetcher or (lambda: run_chronyc_tracking_csv(timeout_s=timeout_s))
    try:
        raw_csv = fetcher()
        return evaluate_chrony_gate(raw_csv, max_bound_ms=max_bound_ms)
    except ChronyGateError as exc:
        return ChronyCheckResult(
            passed=False,
            reason=f"chrony_error:{exc}",
            stratum=0,
            signed_offset_ms=float("nan"),
            abs_offset_ms=float("nan"),
            root_dispersion_ms=float("nan"),
            total_bound_ms=float("nan"),
            max_bound_ms=float(max_bound_ms),
            leap_status="unavailable",
            checked_mono_ns=time.monotonic_ns(),
        )


class ChronyRuntimeMonitor:
    """Non-blocking background 60-second chrony clock monitor.

    Runs subprocess I/O on a dedicated daemon thread so the 10 Hz heartbeat
    loop never blocks on `chronyc` socket latency.
    """

    def __init__(
        self,
        *,
        interval_s: float = DEFAULT_CHRONY_MONITOR_INTERVAL_S,
        max_bound_ms: float = DEFAULT_MAX_CLOCK_BOUND_MS,
        csv_fetcher: Callable[[], str] | None = None,
        on_violation: Callable[[ChronyCheckResult], None] | None = None,
    ) -> None:
        if not isinstance(interval_s, (int, float)) or isinstance(interval_s, bool) or not math.isfinite(interval_s) or interval_s <= 0.0:
            raise ValueError(f"interval_s must be positive finite, got {interval_s!r}")
        self._interval_s = float(interval_s)
        self._max_bound_ms = float(max_bound_ms)
        self._csv_fetcher = csv_fetcher
        self._on_violation = on_violation
        self._lock = threading.Lock()
        self._latest: ChronyCheckResult | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def latest(self) -> ChronyCheckResult | None:
        with self._lock:
            return self._latest

    def poll_once(self) -> ChronyCheckResult:
        result = check_chrony_sync(
            max_bound_ms=self._max_bound_ms,
            csv_fetcher=self._csv_fetcher,
        )
        with self._lock:
            self._latest = result
        if not result.passed and self._on_violation is not None:
            try:
                self._on_violation(result)
            except Exception:  # noqa: BLE001
                pass
        return result

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.poll_once()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="saebyeok-chrony-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            self.poll_once()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify chrony clock synchronization (< 10.0 ms) for saebyeok-ai-gate."
    )
    parser.add_argument(
        "--max-bound-ms",
        type=float,
        default=DEFAULT_MAX_CLOCK_BOUND_MS,
        help="Maximum allowed (|offset| + root_dispersion) in milliseconds (default: 10.0).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_CHRONY_TIMEOUT_S,
        help="Subprocess timeout in seconds for `chronyc -c tracking` (default: 1.5).",
    )
    parser.add_argument(
        "--csv-input",
        type=str,
        default=None,
        help="Optional literal CSV row for offline verification instead of invoking chronyc.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout.",
    )
    parser.add_argument(
        "--fail-exit-code",
        type=int,
        default=EXIT_CLOCK_UNSYNCED,
        help=f"Exit code returned when clock gate fails (default: {EXIT_CLOCK_UNSYNCED}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    fetcher = (lambda: args.csv_input) if args.csv_input is not None else None
    result = check_chrony_sync(
        max_bound_ms=args.max_bound_ms,
        csv_fetcher=fetcher,
        timeout_s=args.timeout_s,
    )
    if args.json:
        print(json.dumps(result.to_dict(), sort_keys=True))
    elif result.passed:
        print(
            f"CHRONY_GATE_OK: stratum={result.stratum} "
            f"offset_ms={result.signed_offset_ms:.3f} "
            f"dispersion_ms={result.root_dispersion_ms:.3f} "
            f"bound_ms={result.total_bound_ms:.3f} (< {result.max_bound_ms:.3f} ms)"
        )
    else:
        print(
            f"E_CLOCK_UNSYNCED: reason={result.reason} stratum={result.stratum} "
            f"offset_ms={result.signed_offset_ms:.3f} "
            f"dispersion_ms={result.root_dispersion_ms:.3f} "
            f"bound_ms={result.total_bound_ms:.3f} (limit < {result.max_bound_ms:.3f} ms)",
            file=sys.stderr,
        )
    return 0 if result.passed else int(args.fail_exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
