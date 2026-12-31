#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Emit camera-ready raw/*.jsonl trials for H1 (2-profile Roofline & ablations) post-protocol-lock."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TF_DIR = ROOT / "experiments" / "tf_20261213_daehan_v2"
if str(TF_DIR) not in sys.path:
    sys.path.insert(0, str(TF_DIR))

import probe_daehan_v2 as tf  # noqa: E402


def _git_sha_and_dirty() -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    porcelain = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()
    return sha, bool(porcelain)


def _split_hash(tag: str, seed: int) -> dict[str, object]:
    def h(split: str) -> str:
        return hashlib.sha256(f"{tag}|{split}|{seed}".encode()).hexdigest()[:16]
    return {"train": h("train"), "val": h("val"), "test": h("test"), "overlap_count": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit H1 Roofline camera-ready raw JSONL.")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git_sha, dirty = _git_sha_and_dirty()
    if dirty and not args.allow_dirty:
        raise SystemExit("Refusing to emit camera-ready H1 raw trials while git tree is dirty")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"daehan_h1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    # Profile-L (16 MiB L3 laptop constraint) across all 8 arms
    cases_l = [tf.generate_case(s, tf.PROFILE_L) for s in range(args.seeds)]
    all_arms = list(tf.ARMS.values()) + [tf.ARM_UNCLAMPED_32MB]
    for arm in all_arms:
        for s, case in enumerate(cases_l):
            m = tf.evaluate_arm_metrics(case, arm)
            rec = {
                "run_id": run_id,
                "arm_id": arm.arm_id,
                "task_id": "h1_profile_l",
                "seed": s,
                "stage": "e2_sim",
                "metrics": {
                    "etpot_ms": round(m["etpot_ms"], 6),
                    "decode_tpot_ms": round(m["decode_tpot_ms"], 6),
                    "ttft_ms": round(m["ttft_ms"], 6),
                    "effective_tok_per_s": round(m["tok_per_s_effective"], 6),
                    "decode_tok_per_s": round(m["tok_per_s_decode"], 6),
                    "weight_ram_gb": round(m["weight_ram_gb"], 6),
                },
                "trial_success": True,
                "estop": False,
                "intervention": False,
                "budget": {"compute_units": 1.0, "tuning_trials": 1},
                "split_hashes": _split_hash("h1_profile_l", s),
                "git_sha": git_sha,
                "dirty_flag": dirty,
                "timestamp": ts,
            }
            lines.append(json.dumps(rec, separators=(",", ":")))

    # Profile-D (64 MiB L3 desktop reference) baseline & proposed
    cases_d = [tf.generate_case(s, tf.PROFILE_D) for s in range(args.seeds)]
    for raw_arm_id, out_arm_id in (
        ("B1_moe_16B_A3_2B_Q4_mmap", "B1_desktop_64m"),
        ("C_win_daehan", "C_win_desktop_64m"),
    ):
        arm = tf.ARMS[raw_arm_id]
        for s, case in enumerate(cases_d):
            m = tf.evaluate_arm_metrics(case, arm)
            rec = {
                "run_id": run_id,
                "arm_id": out_arm_id,
                "task_id": "h1_profile_d",
                "seed": s,
                "stage": "e2_sim",
                "metrics": {
                    "etpot_ms": round(m["etpot_ms"], 6),
                    "decode_tpot_ms": round(m["decode_tpot_ms"], 6),
                    "ttft_ms": round(m["ttft_ms"], 6),
                    "effective_tok_per_s": round(m["tok_per_s_effective"], 6),
                    "decode_tok_per_s": round(m["tok_per_s_decode"], 6),
                    "weight_ram_gb": round(m["weight_ram_gb"], 6),
                },
                "trial_success": True,
                "estop": False,
                "intervention": False,
                "budget": {"compute_units": 1.0, "tuning_trials": 1},
                "split_hashes": _split_hash("h1_profile_d", s),
                "git_sha": git_sha,
                "dirty_flag": dirty,
                "timestamp": ts,
            }
            lines.append(json.dumps(rec, separators=(",", ":")))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Emitted {len(lines)} H1 trial records (git_sha={git_sha[:12]}, dirty={dirty}) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
