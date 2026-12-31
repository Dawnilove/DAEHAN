# 대한-새벽 (DAEHAN-SAEBYEOK)

**`DAEHAN` 이종 추론 코어 기반 `새벽(Saebyeok)` 로봇 공존 · 원격 보안 · 극한 가속 에디션**

> 단일 Linux 워크스테이션(`12 GB`급 GPU + 하이브리드 멀티코어 CPU + DDR5 + NVMe)에서 `Qwen4-35B-A3B` / `Qwen3.6-35B-A3B` (`40L×256E`, `20.5B PLE`, `3:1 Gated DeltaNet`, `HC4`/`QSA`/`1L MTP`, `27L ViT`, 온디바이스 GPU `lm_head` 한국어 교정 LoRA)와 **ROS 2 (자율주행 · 로봇 매니퓰레이터 VLM · `Orca` 네이티브 ACP 에이전트)** 및 원격 노트북(Tailscale HTTPS + `sbt_` SHA-256 4-bit RBAC)을 **포트·VRAM·코어 간섭 `0`건**으로 동시 구동하는 순수 Rust + 독립 `Apache-2.0` 어댑터 시스템입니다.

---

## 1. 정식 명칭 및 아키텍처 개요

- **정식 명칭**: **`대한-새벽 (DAEHAN-SAEBYEOK)`**
  - **화면 · API 기본 모델 ID**: **`daehan-saebyeok`** (`saebyeok-resident` · `daehan-resident` 하위 호환 별칭 자동 수용)
  - **시스템 패키지 · 명령어 슬러그**: `saebyeok` (`saebyeokd`, `saebyeokctl`, `saebyeok-gated`)
- **외부 크레이트 의존성 `0`개 4계층 단방향 7-Crate DAG** ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):
  1. **`crates/saebyeok-contract`** *(Layer 0, `#![forbid(unsafe_code)]`, `0` OS I/O)*: `DHHOT002`(v2/v3 W4)·`DHSLAB02`·`DHVIS001`·`DHPLE001`·`DHSLEEP1` 포맷, 순수 Rust `GGUF` v2/v3 파서, `Slicing-by-8` `CRC32C`, `4 MiB` 프레임 IPC(`cancel_epoch` 원자적 취소), `v35_telemetry` Zero-Spill 계약, 정본 네트워크 상수(`:18080`, `:8444`, 보호 포트 차단).
  2. **`crates/saebyeok-core`** *(Layer 1, `#![forbid(unsafe_code)]`, `0` OS I/O)*: 순수 Rust 무의존성 `PNG` + **`Baseline JPEG`** + `BMP` + `PPM` 멀티모달 이미지 코덱, 무할당 `TopPSamplerScratch` (`23.6x` 가속), `O(1)` 해시 `SAM`·`16K PromptLookupRing`·`OnlineCostRatioSpecGate`, Planar `RHT_INT8` 수리 코어, `<think>` 및 `<tool_call>` 스트리밍 분리기, `Tier 0` 보장 `VramLeaseTable`, `desktop-motor` 기본 `off` 피처 경량화.
  3. **`crates/saebyeok-slab`** *(Layer 2, `unsafe` 4파일 격리)*: `i7-13700K` 최고 클럭 P-코어(`cpu8`, `5.4 GHz`) 호출자 피닝 RAII 가드, `MemAvailable` 연동 `23 GiB` `DHSLAB02` DDR5 페이지 캐시 보존 및 8코어 병렬 CRC32C, `CachePadded` + `GateAndUpFused` `ColdExpertWorkerPool`, 통합 4-bit(`IQ4_XS`/`Q4_K`) **`AVX-VNNI` 전용 패스트패스**, `DHSENS02` 16슬롯 무잠금 감각 링, Linux 3단계 `FS_NOCOW_FL` + `16 GB/day` TBW 가드.
  4. **`crates/saebyeok-cortex-gpu`** *(Layer 2, `unsafe` 1파일 `cuda_driver_ffi.rs` 격리)*: 런타임 `dlopen("libcuda.so.1")` FFI, `cuFuncGetAttribute` Zero-Spill JIT 하드 게이트, 7종 배치 PTX `27L ViT` VRAM 상주 파이프라인, 통합 4-bit `IQ4_XS`(64MiB당 40 전문가)/`Q4_K` `dp4a`, Zero-Alloc GPU 병렬 샘플러(`4 B` DtoH), Planar `RHT_INT8` KV 캐시(VRAM `74.6%` 절감), 온디바이스 GPU `LmHead` LoRA + 무왕복 `1L MTP` 드래프팅, 2D 전문가 `128-bit ld.global.v4.u32` 벡터 로드.
  5. **`crates/saebyeok-gate`** *(Layer 2, `#![forbid(unsafe_code)]`)*: 채널별 비차단 프레임 리더(`500 ms` 데드라인) + 단일 우선순위 정책 액터(`preempt > approve > agent`, 무언 연결 16개 동시 부하 시에도 `approve.sock` `< 4 ms`), `.git`·`core.fsmonitor` RCE 원천 봉쇄, `daemon_taint` 단조 래치, 서버 단조 시계, 2단계 `TxJournal` WAL 자동 역순 롤백, Landlock ABI v4+ 파일·TCP 네트워크 에어갭(`probes/saebyeok_landlock_exec.c`).
  6. **`crates/saebyeokd`** *(Layer 3, `#![forbid(unsafe_code)]`, `0 std::net` 에어갭)*: 상주 이종 추론 데몬(`UnifiedComposableEngine` / `HeterogeneousInferenceEngine`, 영속 `PleOverlapWorker`, 압박 기반 유휴 메모리 정책으로 워밍 GPU VQ/PLE 캐시 보존, `SLOT_OFF_CANCEL_EPOCH` `< 50 ms` 프리필·디코드 즉시 취소, 진행도 기반 `sd_notify` 워치독).
  7. **`crates/saebyeokctl`** *(Layer 4, `#![forbid(unsafe_code)]`)*: Pre-Body 5단 보안 게이트웨이(`127.0.0.1:18080`, `TE 411` → `Host 421` → `Origin 403` → `sbt_` SHA-256 4-bit RBAC `401/403/429` → `Content-Length 413`, `models.toml` SHA-256 핀, `/healthz` HMAC, `/readyz`, `/v1/runtime/*`, `/v1/ros2/state`), **`Orca` 네이티브 ACP stdio 서버(`saebyeokctl acp`)**, 로봇 VLM JPEG/PNG 배열 멀티모달 브리지, 루프백 외부 백엔드 어댑터(`ExternalOpenAiBackend`), MCP stdio 서버(`mcp-serve`), 웹 `/ui` 대시보드.

### 독립 `Apache-2.0` 로봇 · 엣지 어댑터 3종 (`adapters/`, 코어 참조 `0`건 양방향 격리)

- **`adapters/saebyeok-ai-gate`**: `10 Hz` 결정론적 안전 하트비트 데몬(`/saebyeok/ai_gate/heartbeat` 기본 격리, 라이브 로봇 안전 토픽(`/robot/*`) Fail-Closed `exit 78`, 발행 성공 기반 워치독, 비결합 LLM 헬스 프로브).
- **`adapters/saebyeok-edge`**: `127.0.0.1:8444` Tier-0 실시간 비전 추론 게이트웨이(비차단 TLS `2.0s` 핸드셰이크 타임아웃, 본문 검증 후 `MAX_INFLIGHT=1` 슬롯 획득, 유효 Bearer 토큰 잠금 면역, 5모듈 단방향 계약 분리).
- **`adapters/saebyeok-ros2-reader`**: `Publishers == 0` AST 검증 읽기 전용 ROS 2 스냅샷 리더(`RuntimeDirectory=saebyeok-ros2` 물리 격리, `CompressedImage` 요약 + `200 ms` 데드라인 원자적 플러시로 쓰기 대역폭 `36x` 경량화).

---

## 2. 빠른 시작 및 주요 운영 명령

```bash
# 1. T0 아키텍처 경계 및 M4 공개 위생·비밀값·라이선스 격리 7단 게이트 검증
python3 scripts/t0_boundary_check.py
python3 scripts/verify_release_hygiene.py --strict-git-history

# 2. 전체 Rust 워크스페이스(헤드리스 기본 & --all-features) 및 어댑터 3종 테스트
cargo test --workspace --release
cargo test --workspace --release --all-features
(cd adapters/saebyeok-ai-gate && PYTHONPATH=. pytest -q)
(cd adapters/saebyeok-edge && PYTHONPATH=. pytest -q)
(cd adapters/saebyeok-ros2-reader && PYTHONPATH=. pytest -q)

# 3. Bearer 토큰 발급 (평문은 발급 시 1회만 출력 또는 0600 파일 저장, 디스크에는 SHA-256 해시만 저장)
./target/release/saebyeokctl token issue \
  --store ~/.local/state/saebyeok/tokens.json \
  --device local-workstation \
  --roles infer,read \
  --ttl-days 90

# 4. Orca 에이전트 슬롯(ACP) 및 로컬 에이전트 연동
./target/release/saebyeokctl --version
./target/release/saebyeokctl connect orca --dry-run
./target/release/saebyeokctl connect all --dry-run --endpoint http://127.0.0.1:18080 --model daehan-saebyeok

# 5. Tailscale HTTPS 원격 노트북 노출(Funnel OFF 강제) 및 10항목 원격 보안 진단
sudo ./scripts/setup_tailscale_serve.sh --port 18080
python3 scripts/saebyeok_doctor_remote.py --url http://127.0.0.1:18080 --check-rbac
```

---

## 3. 라이선스 및 필수 고지 (Dual-Boundary Licensing)

1. **`crates/`, `probes/`, `desktop/` (추론 · 보안 코어)**: **`PolyForm Noncommercial License 1.0.0`** ([LICENSE](LICENSE), [NOTICE](NOTICE) 참조 — 개인 학습·비영리 연구·교육 목적 허용, 상업적 사용 및 상업/기관 AI·ML 학습 투입 금지).
2. **`adapters/` (독립 ROS 2 · Edge 어댑터 3종)**: **`Apache License 2.0`** (`crates/` 코어 코드 및 심볼 참조 `0`건 양방향 격리, `scripts/verify_release_hygiene.py`로 상시 검증).

```text
Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
```
