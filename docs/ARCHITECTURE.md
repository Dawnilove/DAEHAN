<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# 대한-새벽 (DAEHAN-SAEBYEOK) Architecture Navigation (`Option E-A` Dual-Daemon + `7-Crate` DAG)

- **Official Edition Name**: **`대한-새벽 (DAEHAN-SAEBYEOK)`** — DAEHAN Engine Saebyeok Robotics & Security Edition (default API/UI model ID: `daehan-saebyeok`; workspace/binary slug: `saebyeok`)
- **Status**: Locked (`docs/ETHOS.md`, `2026-12-31`, `E-A` Seat-Isolated Spinal Gate + `T-A+` `DHSLEEP1` Multi-Extent Zero-Drift Sleep Bank)
- **Workspace**: `saebyeok` (`7-Crate` Cargo workspace + Linux/CUDA C11/PTX probes + independent `Apache-2.0` ROS 2 / Edge adapters)
- **Structural Simplicity vs. Technical Depth Rule**: Keep **structure** simple, orthogonal, and single-path (`4-Layer 7-Crate DAG`, immutable `DHHOT002`+`DHSLAB02`+`DHVIS001` base weights with `0` legacy `DHSLAB01` shims, orthogonal `DHSLEEP1` `Gen A/B` multi-extent sleep bank preserving `PleLookupPort` for `Qwen4 PLE`). **Never** confuse structural simplicity with technical simplification: preserve full hardware-sympathetic and algorithmic depth (`AVX-512 VBMI+VNNI`, CUDA PTX 7.0 & async Pinned-DMA, `10 ms` Lyapunov endocrine control, raw `PARTLABEL=saebyeok-hippocampus` `io_uring O_DIRECT` + `CacheBlend`, seat-isolated Wayland + `< 10 ms` `evdev` preemption + `< 0.24 s` atomic rollback, and `Post-Attn(40) MoE(40)` trust-region sleep distillation).

## 1. Execution Units (Option `E-A` Dual-Daemon)
1. **`saebyeokd`** (`crates/saebyeokd`, unprivileged Ring 3, `#![forbid(unsafe_code)]`): Orchestrates `HeterogeneousInferenceEngine` across `saebyeok-cortex-gpu` (`HotCortexPort`, `HotGpuModelRuntime`, `VisionGpuModelRuntime` `27L ViT`, PTX `P0` wake kick, `SimHotCortex` fallback), `saebyeok-slab` (read-only `DHSLAB02` `2 MiB` SuperSlab arena, `AVX-512 VBMI+VNNI` -> `AVX2` -> Scalar `1.65b` VQ-LUT, `SharedMemoryArena`, and `DHSLEEP1` `Gen A/B` double-buffered `Layer 39` micro-expert bank), `saebyeok-core` (`TokenizerCodec`, `M-RoPE [11,11,10]`, `10 ms` Lyapunov endocrine solver, single-layer conformal cosine-margin sleep distiller, and `Solace` desktop companion state/motion planner), universal orthogonal `LmHeadLoraAdapter` (`--lm-head-lora` / `SAEBYEOK_LM_HEAD_LORA`, `0 B` base mutation and `0.0` KV/`DeltaNet` drift), `/run/saebyeok/ipc.ring` (`SharedIpcRing`), volatile `/run/saebyeok/sensory.ring` (`L3` `1.58b` sentinel), and raw `PARTLABEL=saebyeok-hippocampus` hippocampus worker.
2. **`saebyeok-gated`** (`crates/saebyeok-gate`, isolated Ring 3 privileged spinal-reflex daemon & library, `#![forbid(unsafe_code)]`): Validates closed `SafeExecSpec` & seat-scoped GUI `ActionPacket`s (`0` shell execution), enforces `TaintTag` + `approve.sock` `HMAC-SHA256` operator challenges, isolates background GUI sessions in non-`seat0` headless Wayland (`VirtWayland`), preempts `SharedPrimary` (`seat0`) actuation in `< 10 ms` (`EV_KEY=0` release, filtering `BUS_VIRTUAL`/`0xDAE4` self-events) on human `evdev` input, and executes `< 0.24 s` atomic virtual-process teardown + 2-Phase WAL `TxJournal` rollback emitting `FailureEpisodeRecord`s for nightly `DHSLEEP1` sleep distillation.
3. **`saebyeokctl`** (`crates/saebyeokctl`, `#![forbid(unsafe_code)]`): Operator CLI, multi-protocol HTTP/SSE gateway (`serve-openai` exposing `/v1/chat/completions`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `sbt_` SHA-256 4-bit RBAC, and `/v1/solace/{status,plan,approve,cancel,rollback}`), zero-dep MCP JSON-RPC 2.0 stdio server (`mcp-serve`), idempotent agent-CLI configurator (`connect` for Antigravity, Claude Code, Codex CLI, and OpenCode 2), and operator controls (`status`, `doctor`, `token`, `sensory-off`, `tx-demo`, `eval-suite`, `e3-verify`, `convert-checkpoint`, `convert-vision`, `import`, `infer`, `chat`, `daemon-ping`, `daemon-stop`, `motor-act`, `gate-status`, `sleep-distill`).
4. **`SAEBYEOK Solace` Desktop Companion** (`desktop/saebyeok_solace/`, `scripts/install_saebyeok_solace.sh`): Optional GTK4/Libadwaita companion UI and click-through GTK3/Cairo overlay communicating exclusively over local `/v1/solace/*` HTTP APIs with `0` root privileges.

## 2. Four-Layer Unidirectional `7-Crate` DAG
Dependencies flow strictly downward (enforced by `scripts/t0_boundary_check.py`):

```text
Layer 1: saebyeok-contract     (DHHOT002, DHSLAB02, DHVIS001, DHSLEEP1, ActionPacket, IPC, CRC32C — 0 OS/FFI, forbid unsafe)
            ^
Layer 2: saebyeok-core         (10ms Lyapunov math, M-RoPE/ViT/MoE oracle, <10ms reflex & Layer-39 sleep distillation — 0 OS/FFI, forbid unsafe)
            ^
Layer 3: saebyeok-slab         (2 MiB MADV_HUGEPAGE arena, DHSLAB02 loader, DHSLEEP1 Gen A/B bank, AVX-512/AVX2 LUT — unsafe quarantined)
         saebyeok-cortex-gpu   (HotCortexPort, VisionGpuModelRuntime, SimHotCortex, runtime libcuda.so.1 DMA & PTX — unsafe quarantined)
         saebyeok-gate         (saebyeok-gated binary, VirtWayland/seat0 motor reflex, <10ms evdev yield, <0.24s WAL rollback — forbid unsafe)
            ^
Layer 4: saebyeokd             (Resident daemon, SharedIpcRing/SharedSensoryRing, L3 sentinel, closed-loop rollback->DHSLEEP1 — forbid unsafe)
         saebyeokctl           (Operator CLI, doctor checks, remote security gateway, motor/gate/sleep controls — forbid unsafe)
```

## 3. L0–L5 Coexistence & Simple Fallback Ladders
- **Unmodified Linux App & Seat Coexistence**: Human-launched Linux binaries run outside AI `Landlock` confinement (`0%` interference) and physical `seat0` cursor/keyboard sovereignty is never hijacked by `VirtWayland` background sessions.
- **Single-Binary Fallback Ladders**: GPU (`libcuda.so.1` Driver API -> `SimHotCortex`), ISA (`AVX-512 VBMI+VNNI` -> `AVX2` -> `Scalar`), Memory (`MADV_HUGEPAGE` `2 MiB` -> `64 B`-aligned `4 KB`), Hippocampus (`PARTLABEL=saebyeok-hippocampus` raw `O_DIRECT`; `saebyeokctl doctor` blocks silent Btrfs `zstd` fallback), Motor (`Wayland headless + uinput/evdev` -> deterministic `SimMotorBackend`), Sleep (`DHSLEEP1` sparse cosine-margin bank -> `0.0` Safe Baseline Fallback), Rollback (`Btrfs` -> `ZFS` -> `OverlayFS` -> `AtomicCowDir`).

## 4. `T0–T5` Verification Entrypoints & Watch Files
- **T0 (Boundary, Unsafe Quarantine & Hygiene, `< 5 s`)**: `python3 scripts/t0_boundary_check.py`
- **T1–T3 (Unit, Golden Equivalence, Kernel & Soak)**:
  - `cargo test --workspace --release`
  - `python3 scripts/verify_release_hygiene.py --strict-git-history`
- **T5 (Live Target `E3`)**: `probes/saebyeok_4070s_e3_microbench.c`, `probes/linux_sensory_stem_probe.c`, `probes/linux_motor_wayland_probe.c` (requires `STATUS: NEEDS_USER` for actuation/write tests).
- **Watch Files**: `Cargo.toml`, `crates/*/Cargo.toml`, `docs/ETHOS.md`.
