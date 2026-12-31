#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""DAEHAN (Deterministic Agent Engine on HugePage-Aligned Native-CPU)
First-principles Roofline & OS Page-Amplification verification probe.

Run directly:
    python probes/probe_ram_cpu_roofline.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

_INVARIANT_ENV = os.environ.get("DAEHAN_INVARIANT_SCRIPTS", "").strip()
SCRIPTS_DIR = Path(_INVARIANT_ENV) if _INVARIANT_ENV else None
HAS_FORGE = bool(SCRIPTS_DIR and SCRIPTS_DIR.is_dir())
if HAS_FORGE and SCRIPTS_DIR is not None and str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
    import check_invariants  # type: ignore
    import probe_gate  # type: ignore

N_SEEDS = 16
STEPS_PER_SEED = 48
L3_BANDWIDTH_GBS = 650.0


def page_read_fraction(active_prob: float, rows_per_page: float, cluster_cohesion: float) -> float:
    """Exact Poisson-clustered OS page touch fraction in [0, 1]."""
    p = max(0.0, min(1.0, active_prob))
    rho = max(0.0, min(1.0, cluster_cohesion))
    m_eff = 1.0 + (1.0 - rho) * max(0.0, rows_per_page - 1.0)
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    return 1.0 - math.exp(m_eff * math.log(1.0 - p))


def expected_accepted_tokens(tree_nodes_k: int, step_accept_rate: float) -> float:
    """Expected accepted tokens per verification pass for pruned speculative tree of K nodes."""
    k = max(1, int(tree_nodes_k))
    if k == 1:
        return 1.0
    alpha = max(0.05, min(0.95, step_accept_rate))
    d_eff = 1.55 * math.log2(float(k))
    return max(1.0, (1.0 - (alpha ** (d_eff + 1.0))) / (1.0 - alpha))


def evaluate_engine_trace(
    case: dict[str, Any],
    *,
    total_params: float,
    active_frac: float,
    bits_per_weight: float,
    rows_per_page: float,
    cluster_cohesion: float,
    use_tmac_lut: bool,
    spec_mode: str,
    os_ipc_ms: float,
    quantize_f32: bool = False,
) -> float:
    q = (probe_gate.quantize_float32 if (quantize_f32 and HAS_FORGE) else (lambda v: float(v)))
    total_weight_gb = q((total_params * bits_per_weight / 8.0) / 1e9)
    l3_resident_gb = q(0.032 if spec_mode != "none" else 0.016)

    total_ms = 0.0
    total_tokens = 0.0
    for s in case["steps"]:
        bw = q(s["dram_bw_gbs"])
        gops = q(s["cpu_lut_gops"] if use_tmac_lut else s["cpu_fma_gops"])
        alpha = q(s["accept_rate"])
        p_act = min(1.0, max(0.05, q(active_frac * s["sparsity_jitter"])))

        frac_dram = q(page_read_fraction(p_act, rows_per_page=rows_per_page, cluster_cohesion=cluster_cohesion))
        dram_read_gb = q(max(0.0, total_weight_gb * frac_dram - 0.016))
        t_mem_ms = q((dram_read_gb / bw) * 1000.0)
        t_l3_ms = q((l3_resident_gb / L3_BANDWIDTH_GBS) * 1000.0)
        ops_1tok_g = q((2.0 * total_params * p_act) / 1e9)

        if spec_mode == "none":
            k_nodes = 1
        elif spec_mode == "fixed_16":
            k_nodes = 16
        else:
            t_cmp_1_est = (ops_1tok_g / gops) * 1000.0
            if alpha < 0.52:
                k_nodes = 1
            else:
                k_ridge = int(q((t_mem_ms * 1.30) / max(1e-6, t_cmp_1_est)))
                k_nodes = max(1, min(4, k_ridge))

        gemm_reuse = 1.0 if k_nodes == 1 else min(1.35, 1.0 + 0.12 * math.log2(float(k_nodes)))
        t_cmp_ms = q(((ops_1tok_g * k_nodes) / (gops * gemm_reuse)) * 1000.0)
        t_draft_ms = 0.0 if k_nodes == 1 else q(0.14 * k_nodes)

        pass_ms = max(t_mem_ms + t_l3_ms, t_cmp_ms) + 0.12 * min(t_mem_ms, t_cmp_ms) + t_draft_ms + os_ipc_ms
        tau = expected_accepted_tokens(k_nodes, alpha)
        total_ms += pass_ms
        total_tokens += tau

    return total_ms / max(1e-9, total_tokens)


def _generate_case(seed: int, bw_scale: float = 1.0, cpu_scale: float = 1.0, accept_shift: float = 0.0) -> dict[str, Any]:
    rng = random.Random(30_000 + seed)
    steps: list[dict[str, float]] = []
    for _ in range(STEPS_PER_SEED):
        dram_bw = max(28.0, rng.gauss(78.0, 6.0) * bw_scale)
        cpu_fma_gops = max(90.0, rng.gauss(340.0, 25.0) * cpu_scale)
        cpu_lut_gops = cpu_fma_gops * 3.05
        sparsity_jitter = min(1.15, max(0.88, rng.gauss(1.0, 0.05)))
        accept_rate = min(0.90, max(0.40, rng.gauss(0.76 + accept_shift, 0.06)))
        steps.append(
            {
                "dram_bw_gbs": dram_bw,
                "cpu_fma_gops": cpu_fma_gops,
                "cpu_lut_gops": cpu_lut_gops,
                "sparsity_jitter": sparsity_jitter,
                "accept_rate": accept_rate,
            }
        )
    return {"seed": seed, "steps": steps}


def main() -> int:
    cases = [_generate_case(s) for s in range(N_SEEDS)]
    b0 = sum(
        evaluate_engine_trace(
            c, total_params=14e9, active_frac=1.0, bits_per_weight=4.5,
            rows_per_page=1.0, cluster_cohesion=1.0, use_tmac_lut=False, spec_mode="none", os_ipc_ms=0.45,
        )
        for c in cases
    ) / N_SEEDS
    b1 = sum(
        evaluate_engine_trace(
            c, total_params=16e9, active_frac=0.20, bits_per_weight=4.5,
            rows_per_page=2.4, cluster_cohesion=0.65, use_tmac_lut=False, spec_mode="none", os_ipc_ms=0.40,
        )
        for c in cases
    ) / N_SEEDS
    trap1 = sum(
        evaluate_engine_trace(
            c, total_params=14e9, active_frac=0.38, bits_per_weight=1.65,
            rows_per_page=8.0, cluster_cohesion=0.05, use_tmac_lut=True, spec_mode="none", os_ipc_ms=0.40,
        )
        for c in cases
    ) / N_SEEDS
    dense_t = sum(
        evaluate_engine_trace(
            c, total_params=14e9, active_frac=1.0, bits_per_weight=1.65,
            rows_per_page=1.0, cluster_cohesion=1.0, use_tmac_lut=True, spec_mode="ridge_adaptive", os_ipc_ms=0.08,
        )
        for c in cases
    ) / N_SEEDS
    trap2 = sum(
        evaluate_engine_trace(
            c, total_params=18e9, active_frac=3.2 / 18.0, bits_per_weight=1.65,
            rows_per_page=8.0, cluster_cohesion=0.97, use_tmac_lut=True, spec_mode="fixed_16", os_ipc_ms=0.08,
        )
        for c in cases
    ) / N_SEEDS
    win = sum(
        evaluate_engine_trace(
            c, total_params=18e9, active_frac=3.2 / 18.0, bits_per_weight=1.65,
            rows_per_page=8.0, cluster_cohesion=0.97, use_tmac_lut=True, spec_mode="ridge_adaptive", os_ipc_ms=0.08,
        )
        for c in cases
    ) / N_SEEDS

    summary = {
        "B0_dense_14B_Q4_mmap": {"ms_per_tok": round(b0, 2), "tok_per_s": round(1000.0 / b0, 1), "ram_gb": 7.88},
        "B1_strong_moe_16B_A3.2B_Q4_mmap": {"ms_per_tok": round(b1, 2), "tok_per_s": round(1000.0 / b1, 1), "ram_gb": 9.00},
        "C_trap1_unclustered_4KB_fine_sparse": {"ms_per_tok": round(trap1, 2), "tok_per_s": round(1000.0 / trap1, 1), "ram_gb": 2.89},
        "C_dense_14B_ternary_LUT_ridge_spec": {"ms_per_tok": round(dense_t, 2), "tok_per_s": round(1000.0 / dense_t, 1), "ram_gb": 2.89},
        "C_trap2_overspec_K16_compute_stall": {"ms_per_tok": round(trap2, 2), "tok_per_s": round(1000.0 / trap2, 1), "ram_gb": 3.71},
        "C_win_18B_A3.2B_ternary_hugepage_LUT_ridge": {"ms_per_tok": round(win, 2), "tok_per_s": round(1000.0 / win, 1), "ram_gb": 3.71},
        "speedup_vs_B0_dense_Q4": round(b0 / win, 2),
        "speedup_vs_B1_strong_moe_Q4": round(b1 / win, 2),
    }
    print(json.dumps(summary, indent=2))
    assert win < b1 * 0.25, "Expected >4x speedup over strong MoE Q4 baseline"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
