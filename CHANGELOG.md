<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Changelog — HPE-BrainOS (DAEHAN)

## [3.6.0-saebyeok] - 2026-12-31

### Added
- **`대한-새벽 (DAEHAN-SAEBYEOK)` 5대 원칙 전수 개편 & 멀티모달/에이전트 확장**:
  - 순수 Safe Rust 무의존성 Baseline DCT JPEG(`SOF0`) 디코더(`crates/saebyeok-core/src/jpeg_codec.rs`) 및 Orca 네이티브 `ACP v1` stdio 에이전트(`saebyeokctl acp`) 내장.
  - 7-커널 GPU 상주 배치 `27L ViT` PTX(`I8RowScale` DP4A), 온디바이스 GPU `LmHead` LoRA + `HC4` 투기 디코딩, `0 B` 할당 `TopPSamplerScratch`, Slicing-by-8 `CRC32C`, 물리 P-코어 토폴로지 핀닝 및 `AVX-VNNI` 고속 경로 추가.
  - 독립 `Apache-2.0` ROS 2 · Edge 어댑터 3종(`adapters/saebyeok-ai-gate`, `adapters/saebyeok-edge`, `adapters/saebyeok-ros2-reader`) 및 6-유닛 `systemd` 물리 격리 구성 추가.

### Security & Hardening
- `saebyeokd` `0 std::net` 컴퓨트 에어갭 강제(`ExternalOpenAiBackend`를 Layer-4 `saebyeokctl`로 격리), `saebyeok-gate` 다중 무언 연결 시 비차단 액터 처리, `< 50 ms` 소켓 단절 추론 취소(`SLOT_OFF_CANCEL_EPOCH`), Pre-Body 5단 HTTP 보안 게이트, C11 `saebyeok_landlock_exec` 단계별 `openat(O_NOFOLLOW)` 및 서브트리 자격증명/심볼릭 링크 전수 차단 + TCP 에어갭(ABI v4+) 적용.

---

## [3.6.0] - 2026-12-30

### Added
- **5종 에이전트 플릿 하네스 & 3라우트 통합 제어 게이트웨이**:
  - `daehanctl connect`로 `OpenCode`, `Antigravity`, `Codex`, `Herdr`, `Orca` 5종 에이전트 커넥터를 일괄 구성(`Claude Code`는 개별 지정 지원)하고 `mcp-serve` JSON-RPC 2.0 서버 버전을 `CARGO_PKG_VERSION`과 동기화.
  - `/v1/chat/completions`, `/v1/messages`, `/v1/responses` 3개 HTTP/SSE 엔드포인트를 단일 `GatewayAdmissionControl` · `Drain` · `CascadeRouter` 파이프라인으로 통합하고 멀티턴 ChatML/JSON/Qwen-XML 도구 호출 코덱(`tool_call_codec.rs`) 및 `ToolChoicePolicy` 게이트 추가.
- **L4 `Solace`/`VLM` 앱 계층 분리 & 코어 중립화**:
  - `daehan-contract`/`daehan-core`에서 앱 종속 식별자를 제거하고 `DAEHAN Solace` 데스크톱 동반자와 VLM 공간 접지(`smart_resize_grid`, `[0..1000]` 좌표)를 L4 `crates/daehanctl/src/apps/{solace,vlm}`로 격리.
- **멀티모달 네이티브 파이프라인 & `32K` 기본 컨텍스트**:
  - `daehand` 기본 컨텍스트를 `32K`로 확장하고 순수 Rust `PNG`/`BMP`/Base64 코덱(`image_codec.rs`), 16슬롯 `DHSENS02` 다중 감각 링(`sensory_multi_ring.rs`, `sensory://<slot>`), OCP `F8_E4M3` `2D`/`3D` 스트리밍 역양자화(`fp8_stream.rs`) 추가.
  - GPU 상주 배치 `27L ViT`(`VisionGpuModelRuntime`) 및 `0-Spill` 단항 GELU·2D Bias PTX 커널, 배치 멀티모달 `1L MTP` 및 `0 B` VRAM 해제 구현.

### Security & Hardening
- 통합 3라우트 감사 결함 전량 해소 및 회귀 테스트 추가, 공개 배포용 문서·불변 계약([`docs/INVARIANTS.md`](docs/INVARIANTS.md)) 정화 및 스크립트 인터페이스 통일.

---

## [3.5.0] - 2026-12-30

### Added
- **Planar `RHT_INT8` KV 캐시 & 융합 트렁크 에필로그 (Invariants Clause 21)**:
  - 512비트 부호 Walsh-Hadamard 변환 기반 16B 정렬 평면 `int8[Slots][D]` + `f32[Slots]` KV 캐시 및 `PrefixStateSnapshot` 구현 (`F32` 대비 `-74.6%`, `2^119` 안전 프리스케일, 비유한/0 스케일 시 원자적 `F32` 폴백).
  - `Residual+RMSNorm+Q8_1` 및 `SwiGLU+Q8_1` 융합 PTX 커널, `cuFuncGetAttribute` 기반 `LOCAL_SIZE_BYTES == 0`·`NUM_REGS <= 128`·`SOL%` 게이트(`daehanctl self-verify`) 구축.
- **Zero-Alloc GPU 샘플러, 온라인 비용비 투기 디코딩 & 하드닝 OpenAI 와이어/Drain (Invariants Clause 22)**:
  - 사전 할당 GPU 병렬 `xorshift64*` 샘플러(`post_init_alloc_bytes == 0`, `T=0` greedy `100%` 동치) 구현.
  - `M in {1,2,4}` 온라인 `accepted_tokens/round_ms` EMA 게이트(`alpha -> 0` 비역전) 및 `16K` 링 `O(1)` `PromptLookup`(`n=2..6`) 추가.
  - `openai_wire.rs` 기반 `<think>` 분할, `cached_tokens`/`reasoning_tokens` 4필드 `usage`, `timings`, 정준 `OpenAiErrorCode`, `/v1/health` 용량 리포트, `--queue-timeout` 및 우아한 `Drain` 구현.

---

## [3.4.0] - 2026-12-20

### Added
- **에어갭 제어/연산 분리, 통합 `4-Bit` (`IQ4_XS`/`Q4_K`) `W4` 엔진 & `HostProfile` OOBE (Invariants Clauses 16–20)**:
  - `daehand` 네트워크 에어갭(`0 std::net`, `RestrictAddressFamilies=AF_UNIX`) 강제 및 `daehanctl` 전용 무의존성 `CurlSubprocessTransport` · 수동 `@cli` Landlock 격리 브리지 · `OutboundLeakGuard`/`CascadeRouter` 구현.
  - `GGUF` v2/v3 `mmap`, `DHHOT002` v3 `W4` 트렁크, `DHSLAB02`(`40`슬롯/`64 MiB`)를 단일 `UnifiedComposableEngine`으로 통합하고 비트-정확 `Q24.40` GPU/CPU 역양자화 달성 (`I8`+`IQ4_XS` `106.61 tok/s` SPEC / `54–63 tok/s` M1, `mixed_q4k`+`IQ4_XS` `88.99 tok/s` SPEC, `>= 12%` VRAM 여유).
  - `daehanctl init --auto` 자동 `HostProfile` 탐지, `models` 레지스트리, Fail-Closed `FS_NOCOW_FL` 해마 아레나 및 직교 `lm_head` GPU LoRA 구현.

---

## [3.2.0] - 2026-12-16

### Added
- **`DAEHAN Solace` 데스크톱 동반자 & `DAEHAN-Najeon` 테마 (Invariants Clause 15)**:
  - Ubuntu 24.04.5 LTS / GNOME Shell 46용 흑칠 청옥 자개(`DAEHAN-Najeon`) GTK4/GTK3/GNOME Shell/Plymouth/GDM3 테마 및 무권한 설치·롤백 스크립트 추가.
  - 격리 GTK4 메인 창 + GTK3/Cairo 클릭스루 오버레이, `GuideOnly`/`CoPilot` HMAC 승인, `< 10 ms` 인간 포인터 선점, CPU 전용 음성 처리 및 `REDACTED_INPUT_MASK` 비밀번호 보호 구현.

---

## [3.1.0] - 2026-12-15

### Added
- **커널 회수 가능 `DHSLAB02` & 백그라운드 자동 회수 (Invariants Clause 13)**:
  - 읽기 전용 `DHSLAB02` 콜드 전문가를 단일 경로 파일 기반 `ReadOnlyFileMmap` (`MAP_SHARED` + `MADV_HUGEPAGE`)으로 전환하고 `MADV_DONTNEED` 즉시 회수 지원.
  - `daehand` 내부 `500 ms` 주기 백그라운드 `PSI`/`MemAvailable`/VRAM/유휴 회수 루프 및 `daehanctl reclaim-memory` 추가 (레퍼런스 GPU 호스트 유휴 회수 후 `MemAvailable 27.65 GiB`, 가용 VRAM `8.98 GiB`, `0` OOM 기상 복귀).
  - `ModelArchSpec` + 실시간 가용 VRAM 기반 동적 청크 슬롯·핫 전문가 배분 정책 구현 (`--vram-headroom-pct >= 12`).
- **`4 MiB` 프레임 IPC, 진정한 토큰 SSE 스트리밍 & 상주 OpenAI 게이트웨이 (Invariants Clause 14)**:
  - 바운드 `<= 4 MiB` 프레임 IPC(`DHFR`) 및 토큰 단위 스트리밍(`DHST`) 프로토콜 도입.
  - 바운드 16-워커 `daehanctl serve-openai` 및 상주 `daehan-openai.service` (`http://127.0.0.1:8080/v1`) 구축 (`TTFT 776.98 ms < total 1553.94 ms`, 동시 `GET /v1/models` `3.04 ms`).
- **멀티턴 Prefix KV / `DeltaNet` 재사용 & 무재시작 라이브 핫스왑**:
  - 최장 일치 프리픽스 KV 및 `DeltaNet` 상태를 `0.0` 드리프트로 복원하는 `PrefixStateSnapshot` 구현 (`Qwen3.6` `4.13x`, `Qwen4` `3.65x` 프리필 가속).
  - `daehanctl model-swap` / `model-unload` 무재시작 라이브 35B 모델 핫스왑 및 `systemd WatchdogSec=15s` 유지 스레드 추가.
- **범용 `InferenceBackendPort`, `Qwen4-35B-A3B` (`20.5B PLE` + `HC4`/`QSA`/`1L MTP`) 및 `hot_kernels/` 모듈화 (Invariants Clauses 11–12)**:
  - `daehan-core::InferenceBackendPort`, `DHPLE001` `O_DIRECT` 바운드(`<= 2 GiB`) `W-TinyLFU` 캐시, GPU 융합 `HC4`/`QSA`/`1L MTP` 커널, `daehanctl import` 구현 (`Qwen3.6` **`124.86 tok/s`**, `Qwen4` **`124.60 tok/s`**, `100%` 무손실 greedy 동치).

### Verified (Reference GPU Host Live Closed-Loop)
- **종단 OS 폐루프 실증 (라이브 `Qwen4-35B-A3B` + `daehan-gated` + `DHSLEEP1`)**:
  - 지각(`SensoryRing`): 정적 `10/10` 프레임 `0` 토큰 억제(`P8LightSleep`, `0` 디스크 쓰기) 및 유의 변화 즉시 기상(`P0Active`, `435.7 MiB` ViT 지연 적재).
  - 척수 보안: 라이브 `<tool_call>` 실행, `Tainted` 쓰기 Fail-Closed(`APPROVAL_REQUIRED` `HMAC-SHA256`), `VirtWayland` `seat_daehan` 격리(`0.200 ms`), 물리 `evdev` `< 10 ms` 선점(`0.190 ms`, `0` stuck keys), `100/100` 레드팀 차단.
  - 원자 롤백: 명령 오류 `20.600 ms`, 파일 변이 오류 `25.908 ms` (SHA-256 `100%` 복원), 격리 `TxJournal` WAL + 가상 자식 프로세스 종료 `31.046 ms` (`terminated_children=1`, `orphan_tombstones=0`).
  - 수면 증류(`DHSLEEP1`, `Post-Attn(40) MoE(40)`): `generation_epoch 0 -> 4` (`GenB`, `3` 활성 슬롯, `104.69–167.96 ms`), `kv_drift = 0.0`, `anchor_interference = 0.000000`.

### Security & Hardening
- IPC/HTTP 보안 하드닝: `DHFR` 조립기/대기 응답 바운드 및 `30 s` TTL 만료 회수, HTTP 요청 라인/헤더/바디 DoS 상한(`8 KiB` / `64 KiB` / `8 MiB`), `PrefixStateSnapshot` 경계 검증, `scripts/check_architecture.py` 전 항목 통과.
