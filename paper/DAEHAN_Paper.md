---
style: ieee
masthead_left: "SYSTEMS ARCHITECTURE & AI-NATIVE OS PAPER · 2026"
masthead_right: "POLYFORM-NONCOMMERCIAL-1.0.0 · ARCHITECTURE REPORT"
running_left: "DAEHAN v3.6.0: HPE-BRAINOS ARCHITECTURE"
running_right: "3-PLANE AIR-GAPPED & BRAIN-ORGANELLE OS"
title: "HPE-BrainOS (DAEHAN v3.6.0): 3-평면 에어갭 분리와 두뇌 기관형 이종 GPU+CPU 공동 설계 기반 AI-Native 리눅스 아키텍처"
subtitle: "Co-Designing a Zero-Dependency 7-Crate Air-Gapped Compute Engine, 10 ms Endocrine Coexistence Control, Zero-Drift Layer-39 Sleep Consolidation, and Fail-Closed Spinal Rollback on Ubuntu 24.04.5+"
authors: "BlackBuddle Systems Architecture Group"
affiliations: "DAEHAN OS Research Project · Repository: github.com/BlackBuddle/DAEHAN · 2026-12-30"
abstract: "GPU 추론 서버와 사용자 공간 셸 래퍼는 AI-Native 운영체제가 아니다. 기존 스택을 개인 워크스테이션의 상시 자율 에이전트 기반으로 운용하면 (1) 정적 VRAM 점유(10.3–11.5 GiB)와 호스트 RSS 팽창(21.5–25.5 GiB)으로 인한 데스크톱 기아, (2) GPU/CPU 이종 계층 간 부동소수점 비결정론과 고정 깊이 투기 역전, (3) 네트워크 노출 추론 메모리와 자유 셸(sh -c)이 결합된 단일 폭발 반경, (4) ms–s 멀티모달 추론과 us–ms 커널 입출력·롤백 사이의 10^4–10^5배 시간 척도 단절 및 가중치 직접 변이에 따른 연속 망각이라는 네 가지 아키텍처 균열이 발생한다. 본 논문은 Ubuntu 24.04.5+ 위에서 외부 크레이트 0개의 4계층 7-Crate 단방향 Rust 워크스페이스와 3-평면 에어갭 토폴로지(Plane 1 daehanctl / Plane 2 0 std::net daehand / Plane 3 #![forbid(unsafe_code)] daehan-gated)로 이 균열을 해결하는 HPE-BrainOS(DAEHAN v3.6.0) 아키텍처를 제시한다. Plane 2의 두뇌 기관형 UnifiedComposableEngine은 GPU 상주 배치 27L ViT, 30L Gated DeltaNet + 10L GQA Planar RHT_INT8 32K KV(1.0156 B/dim, -74.6%), 결합법칙 Q24.40 0-ULP 교차 계층 누산, 0-Spill(<=128-reg) Fused PTX, 온라인 비용비 M ∈ {1,2,4} 투기 + 16K PromptLookup + 1L MTP, 10 ms 4-큐 Lyapunov 내분비 제어, 2단계 GPU 수면(P8 14.93 W / DeepSleep), 티어드 O_DIRECT 해마 및 Layer-39 영공간 DHSLEEP1 무드리프트 수면 통합을 단일 폐루프로 결합한다. Plane 3은 무셸 SafeExecSpec CFG, 단조 TaintLattice, 분리 소켓 일회용 HMAC-SHA256, Landlock + openat2, 비-seat0 VirtWayland 격리, 0.190 ms evdev 인간 선점 및 20.6–31.0 ms 2단계 TxJournal WAL 롤백을 집행한다. 10개 선행 추론·서빙·에이전트 OS 아키텍처와의 심층 비교 및 동등 하드웨어 워크스테이션(RTX 4070 SUPER 12 GiB, i7-11700K AVX-512, 31 GiB DDR4, 0 B swap) 검증에서 DAEHAN v3.6.0은 8배 확장된 32K 문맥으로 M=1 44.50 tok/s(최대 47.74), 무손실 SPEC 106.61–124.86 tok/s, 8.33배 빠른 웜 32K TTFT(682.4 ms), 유휴 여유 VRAM 66.4%(회수 후 8.98 GiB), 활성 여유 12.16%(>=12%), 피크 호스트 RSS 15,667.4 MiB(llama.cpp Fit 대비 -27.0%, Max 대비 -38.6%), Q24.40 0-ULP, DHSLEEP1 0.0 드리프트 및 100/100 무셸 적대 차단을 입증하였다."
keywords: ["AI-Native 리눅스 아키텍처", "3-평면 에어갭 분리", "두뇌 기관형 OS", "이종 GPU+CPU MoE", "Planar RHT_INT8 32K KV", "Q24.40 결정론 · DHSLEEP1"]
---

## I. 서 론 (Introduction)

대규모 멀티모달 언어 모델과 희소 Mixture-of-Experts(MoE) 에이전트가 질의응답을 넘어 저장소 편집, 데스크톱 GUI 제어, 다중 에이전트 협업을 상시 수행하면서 로컬 컴퓨팅 스택의 구조적 한계가 드러나고 있다 [1], [2]. 현재 널리 쓰이는 GPU 추론 서버(Inference Server)나 사용자 공간 셸 래퍼(Shell Wrapper)는 모델을 프로세스 하나로 띄우고 `sh -c`로 도구를 실행할 뿐, 메모리 주권·실시간 공존·결정론적 연산·원자적 복구를 운영체제 수준에서 보장하지 못한다. **추론 서버도, 셸 래퍼도 AI-Native 운영체제가 아니다.**

소비자급 워크스테이션(`0–48 GiB` VRAM, 대표적으로 `12 GiB` GPU + `31 GiB` RAM, `0 B` 스왑) 위에서 `Qwen/Qwen3.6-35B-A3B`(`40L×256E`, `30L Gated DeltaNet + 10L GQA`, `27L ViT`)급 모델을 기존 데스크톱 응용프로그램과 함께 상시 구동하려 할 때 네 가지 아키텍처 균열(Architectural Fractures)이 발생한다.

1. **단일 점유 메모리 모델과 데스크톱 공존 실패**: 기존 이종 오프로딩 엔진은 전담 GPU 서버를 가정하여 `10.3–11.5 GiB` VRAM을 정적으로 예약하고, 호스트 RAM 전체에 모델 파일을 매핑해 피크 RSS를 `21.5–25.5 GiB`까지 팽창시킨다 [3], [4]. 유휴 구간에도 VRAM을 반환하지 않으므로 Wayland 컴포지터, IDE, 브라우저, 게임 등 인간 사용자의 포그라운드 작업이 메모리 기아에 빠진다.
2. **이종 계층 간 비결정론과 투기 디코딩 역전**: GPU 상주 전문가와 CPU 스트리밍 전문가가 혼합 실행될 때 부동소수점(`f32`) 덧셈은 결합법칙이 성립하지 않으므로 캐시 적중 순열에 따라 출력이 분기한다. 아울러 고정 깊이 $M$ 투기 디코딩은 고엔트로피 문맥($\alpha \to 0$)에서 검증 비용이 단일 토큰 생성 비용을 역전시켜 처리량을 오히려 떨어뜨린다 [5].
3. **네트워크 노출 추론 엔진과 셸 래퍼 보안 붕괴**: HTTP/TLS 파서, 외부 소켓, 대형 텐서 추론 메모리, 그리고 `sh -c` 명령 실행기가 단일 신뢰 도메인에 혼재한다. 프롬프트 인젝션이나 스크린샷 내 악성 문자열 한 번이 곧바로 호스트 자격증명 유출과 임의 파일 파괴로 이어진다 [2], [6].
4. **$10^4\text{–}10^5\times$ 시간 척도 단절과 연속 망각**: 멀티모달 추론은 `ms–s` 단위로 진행되지만 인간의 키보드·포인터 입력(`evdev`), PCIe DMA, 커널 `PSI` 압력, 2단계 WAL 롤백은 `us–ms` 단위의 반사 응답을 요구한다. 동시에 장기 기억을 위해 기본 모델 가중치를 직접 덮어쓰면 파국적 망각과 `> 16 GB/day` SSD TBW 소진이 발생한다.

본 논문은 표준 Ubuntu 24.04.5+ 리눅스 커널(`MADV_HUGEPAGE`, `PSI`, `Landlock`, `openat2`, `evdev`, `O_DIRECT`) 위에 기존 리눅스 응용 생태계를 `0%` 정상 상태 오버헤드로 보존하면서 네 균열을 수직 공동 설계로 해결한 **HPE-BrainOS (DAEHAN v3.6.0)** 아키텍처를 제시한다. 본 논문의 핵심 아키텍처 기여는 네 가지다.

- **3-평면 에어갭 토폴로지와 무의존성 4계층 `7-Crate` DAG**: 네트워크·멀티방언 게이트웨이·L4 앱(`Plane 1: daehanctl`), `0 std::net` 이종 추론(`Plane 2: daehand`), `#![forbid(unsafe_code)]` 척수 보안·롤백 게이트(`Plane 3: daehan-gated`)를 외부 크레이트 `0`개와 `5/7` 무-`unsafe` 격리 구조로 분리하였다.
- **단일 통합 `W4` 이종 추론 엔진과 결정론적 데이터플로우**: `DHHOT002` v3 트렁크, `DHSLAB02` `2 MiB` SuperSlab(`ReadOnlyFileMmap` 웜 예산), `DHPLE001` 유계 `O_DIRECT`, `NativeCpuSimd`(`AVX-512 VBMI+VNNI`/`AVX2`/`Scalar`) 콜드 풀, `Planar RHT_INT8` `32K` KV, `Q24.40` `0`-ULP 누산, `0`-Spill(`<= 128`-reg) Fused PTX 및 온라인 비용비 `M ∈ {1,2,4}` 투기를 단일 `UnifiedComposableEngine`에 통합하였다.
- **두뇌 항상성·기억 기관 폐루프**: `10 ms` (`< 2 us`, `0` `exp()`) 4-큐 Lyapunov 내분비 제어기, 비례 탄력 VRAM 바닥($F_t \ge \mathrm{max}(0.12 V_{\mathrm{total}}, 768\text{ MiB})$), 2단계 GPU 수면 FSM(`P8` `14.93 W` vs `DeepSleep` + `P0` 킥), 티어드 `O_DIRECT` 해마 및 `DHSLEEP1` Layer-39 영공간 무드리프트 수면 통합을 설계하였다.
- **척수 반사 보안 게이트와 10대 선행 시스템 심층 비교**: 무셸 `SafeExecSpec` CFG, 단조 `TaintLattice`, 분리 소켓 `HMAC-SHA256`, 비-`seat0` `VirtWayland`, `0.190 ms` `evdev` 선점, `20.6–31.0 ms` 2단계 `TxJournal` WAL을 구현하고, `10`개 대표 추론·서빙·에이전트 OS 대비 구조적 차별점과 동등 하드웨어 실기 검증 결과를 제시한다.

---

## II. 아키텍처 설계 원칙, 4계층 `7-Crate` DAG 및 3-평면 에어갭 토폴로지

### A. 구조적 단순성, 타협 없는 기술 깊이

HPE-BrainOS는 **"구조적 단순성, 타협 없는 기술 깊이(Structural Simplicity, Uncompromised Technical Depth)"**를 최상위 설계 규칙으로 삼는다. 구조 측면에서는 중복 포맷·이중 심(Shim)·다중 추론기 파편화를 배제하고, 단일 통합 `4-bit`(`IQ4_XS`/`Q4_K`) `W4` 표현 아래 `DHHOT002` v3(GPU 핫 트렁크), `DHSLAB02`(`40`-슬롯/`64 MiB` 청크 및 `2 MiB` 정렬 읽기 전용 콜드 전문가 SuperSlab), `DHVIS001`(`27L ViT`), `DHPLE001`(유계 `O_DIRECT` PLE), 그리고 직교 `DHSLEEP1`(`Gen A/B` Layer-39 수면 뱅크)의 단일 경로 불변 바이너리 체계를 유지한다. 또한 L1/L2 핵심 크레이트는 L4 앱(`Solace`, `VLM`)에 대한 결합을 `0`건으로 유지하여 중립적 OS 코어 계약을 보존한다.

반면 기술 깊이에서는 하드웨어 친화성과 수리적 엄밀성을 일절 타협하지 않는다. 전체 워크스페이스는 **외부 `crates.io` 의존성 `0`개**(`0` `rustls`/`tokio`/`axum`/`llguidance`/`image`)로 공급망 공격 표면을 제거하고, `7`개 크레이트 중 `5`개에 컴파일러 수준의 `#![forbid(unsafe_code)]`를 강제한다. `unsafe` 코드는 오직 `daehan-slab`(SIMD/HugePage/mmap)과 `daehan-cortex-gpu`(CUDA Driver/PTX Pinned-DMA)의 화이트리스트 파일 내부에만 이중 격리(Dual Unsafe Quarantine)된다.

단일 바이너리 이식성과 무중단 안전성을 위해 다섯 개 축의 **Fail-Closed 폴백 사다리(Fallback Ladders)**를 아키텍처에 내장하였다.
- **Compute**: `NVIDIA CUDA Heterogeneous W4` $\to$ 비-NVIDIA 호스트의 검증된 비자기루프 `LocalCompanionBackend` $\to$ `NativeCpuSimd` (`AVX-512 VBMI+VNNI` / `AVX2` / `NEON` / `Scalar` 비트정확 `Q24.40` `4-bit`).
- **Memory**: `MADV_HUGEPAGE` `2 MiB` `MAP_SHARED` $\to$ `64 B`-정렬 `4 KB` 페이지.
- **Hippocampus**: `PARTLABEL=daehan-hippocampus` 원시 NVMe 파티션 $\to$ `FS_NOCOW_FL == true` 검증 완료 `O_DIRECT` `NocowFileArena` $\to$ `VolatileRamOnly` (미검증 버퍼링 Btrfs `pwrite` 금지).
- **Display**: `Wayland` $\to$ `X11` $\to$ `Headless []` (블라인드 포인터 조작 차단).
- **Routing**: `CloudProviderAdapter` $\to$ `< 5 ms` `ProviderCircuitBreaker` 로컬 `daehand` 폴백 (`UntrustedRead` 시 즉시 로컬 강제 고정).

### B. 4계층 `7-Crate` 단방향 의존성 DAG

표 I은 정적 아키텍처 검사로 강제되는 `4-Layer 7-Crate` 단방향 의존성 DAG와 각 크레이트의 신뢰·네트워크·`unsafe` 경계를 요약한다. 의존성은 오직 상위 계층에서 하위 계층(L4 $\to$ L3 $\to$ L2 $\to$ L1)으로만 흐르며, L1(`daehan-contract`)과 L2(`daehan-core`)는 OS 시스콜, 파일·소켓 I/O 및 C/CUDA FFI 임포트가 `0`건인 순수 기능 코어(Functional Core)로 격리된다.

<!-- table: HPE-BrainOS (DAEHAN v3.6.0) 4계층 7-Crate 단방향 의존성 DAG 및 신뢰·에어갭 경계 (외부 크레이트 0개, 5/7 forbid(unsafe_code)) | label=표 I. | span=all -->
| 계층 | 크레이트 (`Crate`) | 소속 평면 | `unsafe` 경계 | `std::net` | 주요 바이너리 포맷 및 핵심 아키텍처 불변 계약 |
|---|---|---|---|---|---|
| **L1** | `daehan-contract` | 공용 계약 | `No unsafe` | `0` | `DHHOT002` v3, `DHSLAB02`, `DHVIS001`, `DHPLE001`, `DHSENS02`, `DHSLEEP1`, `DHFR`/`DHST`, `HostProfile`, `TaintLevel`, `CRC32C`/`HMAC` (`0` OS/FFI) |
| **L2** | `daehan-core` | Plane 2 코어 | `No unsafe` | `0` | `rht_math`, `Q24.40`, `16K PromptLookup`, `M∈{1,2,4}` EMA, `10 ms` Lyapunov, `image_codec`(`PNG`/`BMP`), `tool_call_codec`, `OutboundLeakGuard` (`0` OS/FFI) |
| **L3** | `daehan-slab` | Plane 2 어댑터 | **격리 `unsafe`** | `0` | `ReadOnlyFileMmap`(`DHSLAB02` `2 MiB` + `posix_fadvise`), `fp8_stream`(`F8_E4M3`), `DHSENS02` 16-슬롯 링, `DHPLE001` `O_DIRECT`, `DHSLEEP1` `Gen A/B`, `NativeCpuSimd` `Q24.40` |
| **L3** | `daehan-cortex-gpu` | Plane 2 어댑터 | **격리 `unsafe`** | `0` | `HotCortexPort`, `W4` 트렁크 + `40`-슬롯/`64 MiB` `GpuVqExpertCache`, `hot_kernels::{rht_kv, fused_epilogue, gpu_sampler}` (`0`-Spill `<=128`-reg), `27L ViT`, `P0` 킥 |
| **L3** | `daehan-gate` | Plane 3 척수 | `No unsafe` | `0` | `daehan-gated` 바이너리/라이브러리, `SafeExecSpec` CFG, `TaintLattice`, `approve.sock` `HMAC-SHA256`, `Landlock`+`openat2`, `VirtWayland`/`evdev` `<10 ms`, 2단계 WAL |
| **L4** | `daehand` | Plane 2 데몬 | `No unsafe` | `0` | 비특권 에어갭 추론 데몬(`RestrictAddressFamilies=AF_UNIX`), `32K UnifiedComposableEngine`, `SharedIpcRing`, 티어드 `O_DIRECT` 해마, `DHSLEEP1` 오케스트레이션 |
| **L4** | `daehanctl` | Plane 1 컨트롤 | `No unsafe` | **유일 허용** | 3-경로 통합 HTTP/SSE·`MCP`, `GatewayAdmissionControl`/`Drain`, `CascadeRouter`, `CurlSubprocessTransport`, `@cli` 브리지, 5-Agent 커넥터, L4 `apps/{solace,vlm}` |

### C. 3-평면 에어갭 및 두뇌 기관형 폐루프 토폴로지

HPE-BrainOS의 주 분해 축은 **신뢰·장애·시간 척도 경계(Trust, Failure & Timing Boundary)**다. 외부 네트워크와 앱 프로토콜은 `Plane 1(daehanctl)`에 가두고, 모델 가중치와 KV·해마 상태를 보유한 `Plane 2(daehand)`는 `RestrictAddressFamilies=AF_UNIX`와 `0 std::net`으로 네트워크로부터 완전히 에어갭 분리한다. 물리 자원 변이와 좌석 제어는 `#![forbid(unsafe_code)]`로 작성된 `Plane 3(daehan-gated)`가 전담함으로써 추론기 손상 시에도 커널 안정성과 호스트 파일·자격증명을 보존한다.

설계 과정에서 별도의 제3 특권 GUI 데몬을 분리하는 대안은 기각하였다. 파일시스템 트랜잭션 롤백(`TxJournal`)과 GUI 자식 프로세스 강제 종료가 서로 다른 데몬으로 나뉘면 스플릿-브레인(Split-Brain) IPC 경합으로 인해 롤백 도중 잔여 프로세스가 파일 트리를 다시 오염시킬 수 있기 때문이다. 대신 Plane 1과 Plane 2 사이는 `CRC32C`로 보호되는 `<= 4 MiB` 프레이밍 링(`/run/daehan/ipc.ring`, `DHFR`/`DHST`)과 디스크 기록 `0 B`의 `16`-슬롯 volatile `tmpfs` 감각 링(`/run/daehan/sensory.ring`, `DHSENS02`)으로만 연결하고, Plane 3은 단일 무-`unsafe` 프로세스 안에서 권한 검증·좌석 선점·WAL 원복을 원자적으로 완결한다. 그림 1은 세 평면과 두뇌 기관형 제어 루프 사이의 전체 데이터플로우 및 제어플로우를 나타낸다.

```raw-svg
<!-- caption: HPE-BrainOS (DAEHAN v3.6.0) 3-평면 에어갭 분리 및 두뇌 기관형 폐루프 아키텍처(①–⑥). Plane 1(daehanctl)이 멀티방언 인그레스와 L4 앱(Solace/VLM)을 호스팅하고, 락프리 SHM 링(DHFR/DHST)과 tmpfs DHSENS02 경계(②) 너머의 0 std::net Plane 2(daehand)가 27L ViT·UnifiedComposableEngine W4·10 ms 내분비 제어·티어드 해마·DHSLEEP1(③–④)을 구동하며, #![forbid(unsafe_code)] Plane 3(daehan-gated)가 분리 소켓 HMAC·Landlock·VirtWayland/evdev 선점 및 2단계 WAL(⑤–⑥)을 집행한다. -->
<!-- span: all -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 326" width="100%" height="auto" style="display:block;font-family:'APR-Sans-KR','Malgun Gothic',sans-serif;">
  <defs>
    <marker id="f1-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#111111"/>
    </marker>
    <marker id="f1-arr-g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#444444"/>
    </marker>
  </defs>

  <!-- Plane 1: daehanctl -->
  <rect x="6" y="8" width="186" height="222" fill="#ffffff" stroke="#111111" stroke-width="1.15"/>
  <rect x="6" y="8" width="186" height="20" fill="#e6e6e6" stroke="#111111" stroke-width="1.15"/>
  <text x="99" y="21" font-size="7.3" font-weight="700" text-anchor="middle" fill="#000000">PLANE 1 · daehanctl (Control)</text>

  <rect x="13" y="34" width="172" height="78" fill="#ffffff" stroke="#333333" stroke-width="0.9"/>
  <text x="99" y="47" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">① Multi-Dialect &amp; 5-Agent Harness</text>
  <text x="99" y="61" font-size="6.4" text-anchor="middle" fill="#111111">/v1/{chat,messages,responses} · MCP</text>
  <text x="99" y="75" font-size="6.4" text-anchor="middle" fill="#111111">GatewayAdmissionControl (FIFO, Drain)</text>
  <text x="99" y="89" font-size="6.3" text-anchor="middle" fill="#222222">CascadeRouter + OutboundLeakGuard</text>
  <text x="99" y="103" font-size="6.2" text-anchor="middle" fill="#333333">Antigravity·OpenCode·Codex·Herdr·Orca</text>

  <rect x="13" y="118" width="172" height="54" fill="#f5f5f5" stroke="#444444" stroke-width="0.9"/>
  <text x="99" y="131" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">L4 Isolated Apps (Solace &amp; VLM)</text>
  <text x="99" y="145" font-size="6.4" text-anchor="middle" fill="#222222">Solace v3.6 (GTK4/GTK3 · 400 Pw-Deny)</text>
  <text x="99" y="159" font-size="6.4" text-anchor="middle" fill="#222222">Pure-Rust PNG/BMP · [0..1000] VLM</text>

  <rect x="13" y="178" width="172" height="45" fill="#ffffff" stroke="#555555" stroke-width="0.85" stroke-dasharray="3,2"/>
  <text x="99" y="191" font-size="6.7" font-weight="700" text-anchor="middle" fill="#000000">Zero-Crate Egress &amp; @cli Bridge</text>
  <text x="99" y="205" font-size="6.2" text-anchor="middle" fill="#333333">CurlSubprocess (--http1.1 -N) · CB &lt;5ms</text>
  <text x="99" y="217" font-size="6.1" text-anchor="middle" fill="#444444">Only Plane Permitted std::net Access</text>

  <!-- Air-Gap Wall & ② IPC / Sensory Boundary -->
  <line x1="224" y1="8" x2="224" y2="27" stroke="#111111" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>
  <rect x="199" y="28" width="50" height="28" fill="#ffffff" stroke="#111111" stroke-width="0.9" stroke-dasharray="2.5,1.5"/>
  <text x="224" y="40" font-size="6.3" font-weight="700" text-anchor="middle" fill="#000000">AIR-GAP</text>
  <text x="224" y="51" font-size="6.1" text-anchor="middle" fill="#222222">0 std::net</text>
  <line x1="224" y1="56" x2="224" y2="66" stroke="#111111" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>

  <rect x="198" y="67" width="52" height="66" fill="#1a1a1a" stroke="#000000" stroke-width="1.0"/>
  <text x="224" y="81" font-size="6.8" font-weight="700" text-anchor="middle" fill="#ffffff">② IPC Ring</text>
  <text x="224" y="95" font-size="6.2" text-anchor="middle" fill="#f0f0f0">DHFR/DHST</text>
  <text x="224" y="108" font-size="6.2" text-anchor="middle" fill="#dddddd">&lt;=4 MiB</text>
  <text x="224" y="121" font-size="6.1" text-anchor="middle" fill="#dddddd">CRC32C</text>

  <rect x="198" y="142" width="52" height="66" fill="#e8e8e8" stroke="#111111" stroke-width="0.95"/>
  <text x="224" y="156" font-size="6.7" font-weight="700" text-anchor="middle" fill="#000000">DHSENS02</text>
  <text x="224" y="170" font-size="6.1" text-anchor="middle" fill="#111111">16-Slot</text>
  <text x="224" y="183" font-size="6.1" text-anchor="middle" fill="#111111">sensory://</text>
  <text x="224" y="196" font-size="6.0" text-anchor="middle" fill="#333333">tmpfs 0-Disk</text>
  <line x1="224" y1="208" x2="224" y2="230" stroke="#111111" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>

  <!-- Arrows Plane 1 <-> ② <-> Plane 2 -->
  <line x1="185" y1="100" x2="197" y2="100" stroke="#111111" stroke-width="1.15" marker-end="url(#f1-arr)"/>
  <line x1="250" y1="100" x2="258" y2="100" stroke="#111111" stroke-width="1.15" marker-end="url(#f1-arr)"/>
  <line x1="185" y1="175" x2="197" y2="175" stroke="#111111" stroke-width="1.15" marker-end="url(#f1-arr)"/>
  <line x1="250" y1="175" x2="258" y2="175" stroke="#111111" stroke-width="1.15" marker-end="url(#f1-arr)"/>

  <!-- Plane 2: daehand -->
  <rect x="259" y="8" width="290" height="222" fill="#ffffff" stroke="#111111" stroke-width="1.25"/>
  <rect x="259" y="8" width="290" height="20" fill="#1a1a1a" stroke="#111111" stroke-width="1.25"/>
  <text x="404" y="21" font-size="7.3" font-weight="700" text-anchor="middle" fill="#ffffff">PLANE 2 · daehand (0 std::net Brain-Organelle Compute)</text>

  <rect x="267" y="34" width="274" height="86" fill="#ffffff" stroke="#111111" stroke-width="1.0"/>
  <text x="404" y="47" font-size="7.1" font-weight="700" text-anchor="middle" fill="#000000">③ UnifiedComposableEngine W4 (Cortex-GPU + Slab)</text>
  <text x="404" y="61" font-size="6.4" text-anchor="middle" fill="#111111">Batched 27L ViT (3D MRoPE)  -&gt;  30L Gated DeltaNet O(1)</text>
  <text x="404" y="75" font-size="6.4" text-anchor="middle" fill="#111111">10L GQA Planar RHT_INT8 32K KV (1.0156 B/dim, ~165 MiB)</text>
  <text x="404" y="89" font-size="6.4" text-anchor="middle" fill="#111111">Q24.40 0-ULP MoE  |  0-Spill (&lt;=128-Reg) PTX  |  GPU Sampler</text>
  <text x="404" y="103" font-size="6.3" text-anchor="middle" fill="#222222">Online M in {1,2,4} EMA + 16K Lookup + 1L MTP + NativeCpuSimd</text>
  <text x="404" y="115" font-size="6.2" text-anchor="middle" fill="#333333">DHSLAB02 ReadOnlyFileMmap + F8_E4M3 + DHPLE001 (&lt;=2 GiB)</text>

  <rect x="267" y="126" width="133" height="96" fill="#f5f5f5" stroke="#333333" stroke-width="0.9"/>
  <text x="333.5" y="140" font-size="6.8" font-weight="700" text-anchor="middle" fill="#000000">④ Endocrine &amp; Sleep</text>
  <text x="333.5" y="155" font-size="6.2" text-anchor="middle" fill="#111111">10 ms 4-Q Lyapunov (&lt;2 us)</text>
  <text x="333.5" y="169" font-size="6.2" text-anchor="middle" fill="#111111">Clamp (3, 1, 0.85, 0)</text>
  <text x="333.5" y="183" font-size="6.2" text-anchor="middle" fill="#111111">64 MiB Elastic (&gt;=12% Free)</text>
  <text x="333.5" y="197" font-size="6.2" text-anchor="middle" fill="#222222">P8 14.93W / DeepSleep</text>
  <text x="333.5" y="211" font-size="6.1" text-anchor="middle" fill="#333333">1-Block PTX P0 Wake Kick</text>

  <rect x="408" y="126" width="133" height="96" fill="#efefef" stroke="#333333" stroke-width="0.9"/>
  <text x="474.5" y="140" font-size="6.8" font-weight="700" text-anchor="middle" fill="#000000">Hippocampus &amp; DHSLEEP1</text>
  <text x="474.5" y="155" font-size="6.2" text-anchor="middle" fill="#111111">Raw NVMe -&gt; FS_NOCOW</text>
  <text x="474.5" y="169" font-size="6.2" text-anchor="middle" fill="#111111">-&gt; VolatileRamOnly</text>
  <text x="474.5" y="183" font-size="6.2" text-anchor="middle" fill="#111111">TBW &lt;=16 GB/d · 0 Untrusted</text>
  <text x="474.5" y="197" font-size="6.2" text-anchor="middle" fill="#222222">Layer-39 Null-Space Gen A/B</text>
  <text x="474.5" y="211" font-size="6.1" text-anchor="middle" fill="#333333">0.0 KV Drift · 0.0 Anchor Int.</text>

  <!-- Arrow Plane 2 -> Plane 3 -->
  <line x1="549" y1="100" x2="565" y2="100" stroke="#111111" stroke-width="1.2" marker-end="url(#f1-arr)"/>

  <!-- Plane 3: daehan-gated -->
  <rect x="566" y="8" width="188" height="222" fill="#ffffff" stroke="#111111" stroke-width="1.15"/>
  <rect x="566" y="8" width="188" height="20" fill="#e6e6e6" stroke="#111111" stroke-width="1.15"/>
  <text x="660" y="21" font-size="7.2" font-weight="700" text-anchor="middle" fill="#000000">PLANE 3 · daehan-gated (No unsafe)</text>

  <rect x="573" y="34" width="174" height="122" fill="#ffffff" stroke="#111111" stroke-width="1.0"/>
  <text x="660" y="47" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">⑤ Spinal Reflex &amp; Security Gate</text>
  <text x="660" y="61" font-size="6.3" text-anchor="middle" fill="#111111">agent.sock / approve.sock HMAC-SHA256</text>
  <text x="660" y="75" font-size="6.3" text-anchor="middle" fill="#111111">SafeExecSpec CFG (Pr[execve(sh)]=0)</text>
  <text x="660" y="89" font-size="6.3" text-anchor="middle" fill="#111111">Monotone TaintLattice Enforcement</text>
  <text x="660" y="103" font-size="6.3" text-anchor="middle" fill="#111111">Landlock v4-v7 + openat2(437)</text>
  <text x="660" y="117" font-size="6.3" text-anchor="middle" fill="#111111">VirtWayland / seat0 0.190 ms evdev</text>
  <text x="660" y="131" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">2-Phase TxJournal WAL (&lt;240 ms)</text>
  <text x="660" y="145" font-size="6.2" text-anchor="middle" fill="#333333">20.6-31.0 ms Rollback + Teardown</text>

  <rect x="573" y="162" width="174" height="60" fill="#f5f5f5" stroke="#444444" stroke-width="0.9" stroke-dasharray="3,2"/>
  <text x="660" y="177" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">Host Ubuntu 24.04.5+ Kernel</text>
  <text x="660" y="192" font-size="6.3" text-anchor="middle" fill="#222222">Human Legacy Apps Outside Landlock</text>
  <text x="660" y="207" font-size="6.3" text-anchor="middle" fill="#222222">0% Steady-State Interference</text>

  <!-- ⑥ Bottom Closed-Loop Telemetry & Feedback Bus -->
  <rect x="6" y="248" width="748" height="70" fill="#f7f7f7" stroke="#111111" stroke-width="1.0"/>
  <text x="380" y="263" font-size="7.3" font-weight="700" text-anchor="middle" fill="#000000">⑥ Closed-Loop Sensing, Preemption &amp; Consolidation Feedback Bus</text>
  <text x="380" y="279" font-size="6.5" text-anchor="middle" fill="#111111">[PSI / VRAM / Thermal 10 ms] -&gt; Endocrine Solver -&gt; Elastic 64 MiB Chunk Reclaim &amp; Speculation Depth M Clamp</text>
  <text x="380" y="294" font-size="6.5" text-anchor="middle" fill="#111111">[Physical evdev Interrupt] -&gt; seat0 EV_KEY=0 Release (0.190 ms)  |  [TxJournal Rollback] -&gt; FailureEpisodeRecord -&gt; Hippocampus</text>
  <text x="380" y="309" font-size="6.4" text-anchor="middle" fill="#333333">[Idle + Thermal Safe Window] -&gt; DHSLEEP1 Layer-39 Orthogonal Projection (Gen A/B Atomic Flip) -&gt; Zero-Drift Online Policy Update</text>

  <!-- Vertical Feedback Arrows -->
  <line x1="99" y1="230" x2="99" y2="247" stroke="#444444" stroke-width="1.0" stroke-dasharray="3,2" marker-end="url(#f1-arr-g)"/>
  <line x1="333" y1="248" x2="333" y2="231" stroke="#111111" stroke-width="1.2" marker-end="url(#f1-arr)"/>
  <line x1="474" y1="248" x2="474" y2="231" stroke="#111111" stroke-width="1.2" marker-end="url(#f1-arr)"/>
  <line x1="660" y1="230" x2="660" y2="247" stroke="#111111" stroke-width="1.15" marker-end="url(#f1-arr)"/>
</svg>
```

그림 1의 6단계 폐루프 데이터플로우 및 제어플로우는 다음과 같이 순환한다.

1. **단계 `①` (Plane 1 인그레스·정규화·감각 수집)**: 외부 에이전트, IDE, 로컬 앱(`Solace`, `VLM`)의 요청은 `daehanctl` 단일 HTTP/SSE/`MCP` 관문으로 유입되어 `GatewayAdmissionControl`의 FIFO 대기열과 `OutboundLeakGuard` 오염 검사를 통과한다. 화면·카메라 프레임은 순수 Rust 코덱으로 디코딩되어 `DHSENS02` 링 슬롯에 무복사 기록된다.
2. **단계 `②` (에어갭 SHM 경계 통과)**: 직렬화된 추론 프레임은 `<= 4 MiB` `DHFR`/`DHST` 프레이밍과 `CRC32C` 검증을 거쳐 `/run/daehan/ipc.ring`을 통해 `daehand`로 전달되며, 시각 입력은 디스크 기록 `0 B`의 volatile `tmpfs` `/run/daehan/sensory.ring`(`sensory://<slot>`) 핸들로 참조된다.
3. **단계 `③` (Plane 2 두뇌 기관 추론)**: 네트워크가 봉쇄된 `daehand`는 `27L ViT`, `30L Gated DeltaNet`, `10L GQA Planar RHT_INT8` `32K` KV, `Q24.40` `0`-ULP MoE 누산, 그리고 온라인 비용비 `M ∈ {1,2,4}` 투기를 `0 B` 핫루프 힙 할당으로 실행하여 진정한 토큰 단위 SSE 스트림과 `TurnTimingsReport`를 반환한다.
4. **단계 `④` (항상성 내분비·수면 제어)**: 매 `10 ms`마다 `PSI`, VRAM, 열 센서 텔레메트리가 4-큐 Lyapunov 솔버에 입력되어 투기 폭·워커 스레드·`64 MiB` VRAM 청크 예산을 동적으로 조절하고, 유휴 시 `P8` 또는 `DPMS-Off DeepSleep`으로 전이한다.
5. **단계 `⑤` (Plane 3 척수 반사 실행·롤백)**: 모델이 생성한 구조화 도구·GUI 명령은 `daehan-gated`의 `agent.sock`으로 전달되어 `SafeExecSpec` CFG, `TaintLattice`, 대역외 `approve.sock` `HMAC-SHA256`, `Landlock` + `openat2` 및 2단계 `TxJournal` WAL 보호 아래 집행된다.
6. **단계 `⑥` (폐루프 피드백 및 수면 통합)**: `evdev` 인간 입력은 `0.190 ms` 만에 `seat0` 제어권을 회수하고, 실패한 트랜잭션은 롤백 직후 `FailureEpisodeRecord`를 티어드 `O_DIRECT` 해마에 적재한다. 호스트가 유휴·열 안정 상태에 진입하면 `DHSLEEP1`이 이를 `Layer-39` 영공간에 원자적으로 증류해 다음 세션의 추론 품질을 무드리프트로 향상시킨다.

---

## III. Plane 1 (`daehanctl`): 멀티방언 컨트롤 플레인, 5-Agent 플릿 및 L4 멀티모달 앱 격리

### A. 단일 관문 3-경로 게이트웨이, 유출 가드 및 무크레이트 외부 전송

Plane 1(`daehanctl`)은 로컬호스트 HTTP/SSE 및 `MCP` 프로토콜을 종단하되, 아키텍처 파편화를 막기 위해 OpenAI 호환 `/v1/chat/completions` 및 `/v1/responses`, Anthropic 호환 `/v1/messages`, 그리고 `CARGO_PKG_VERSION`을 보고하는 JSON-RPC 2.0 `mcp-serve`를 단일 `openai_wire.rs` 코덱과 단일 `GatewayAdmissionControl` 뒤에 통합한다. 동시 다중 에이전트 요청이 몰려들 때 지연 폭주를 방지하기 위해 `--queue-timeout` 기반 FIFO 승인 큐와 무중단 `Drain` 상태를 집행하며, `/v1/health`, `/v1/harness/*`, `/v1/models/*` 엔드포인트와 정규화된 `OpenAiErrorCode`, 4-필드 `usage`(`cached_tokens`, `reasoning_tokens` 포함) 및 `TurnTimingsReport`를 노출한다.

외부 클라우드 모델이 보조적으로 구성된 경우에도 주권과 프라이버시는 `CascadeRouter`와 중립적 `OutboundLeakGuard`로 보호된다. 문맥에 `UntrustedRead` 오염이 표기되었거나 `sensitive_input_active`(`REDACTED_INPUT_MASK`) 상태가 감지되면 `OutboundLeakGuard`는 외부 유출을 전면 차단하고 요청을 로컬 `daehand`로 고정(Clamp)한다. 외부 제공자 장애 시 `ProviderCircuitBreaker`는 **`< 5 ms`** 내에 로컬 `daehand`로 자동 페일오버한다. 모든 `https://` 호출은 외부 TLS/HTTP 크레이트 없이 `CurlSubprocessTransport`로 실행되며, 제어 문자(`[\r\n"\\\0]`)를 사전 거부하고 `--http1.1 -N`과 최종 행 `data-binary = "@-"`를 강제해 `argv` 비밀 노출이나 `curl` 지시어 주입을 원천 봉쇄한다. 사용자가 명시적으로 `@cli`를 호출할 때만 작동하는 `SubscriptionCliBridge` 역시 자동 에스컬레이션을 금지하고, `stdin` 전용 입력·빈 `cwd`·격리된 `HOME`·`Landlock`·OAuth 토큰 마스킹 하에 실행된다. 아울러 `daehanctl init --auto`(`--dry-run` 기본값)가 `sudo` 없이 `HostProfile`과 비자기루프(`:8080`/`:8088` 자기참조 차단) `LocalCompanionBackend`를 자동 탐지하며, `ModelRegistry`(`list|scan|import|pin|verify|rm`)가 모델 무결성을 관리한다.

### B. `32K` 멀티턴 도구/XML 코덱, `<think>` 분리기 및 5-Agent 플릿

실전 코딩 에이전트 하네스는 긴 다중 턴 도구 호출과 추론 토큰 분리를 정확히 보존해야 한다. `daehan-core::tool_call_codec`은 `32K` 문맥 전반에서 ChatML(`<tool_response tool_call_id="...">`), JSON `<tool_call>` ID 보존, 그리고 Qwen3.6 XML(`<function=...><parameter=...>`) 구문을 무손실 변환하며, `ToolChoicePolicy` 게이트를 통해 모델이 임의로 존재하지 않는 `"daehan_exec"` 같은 가상 도구 호출을 위조하는 것을 차단한다. 동시에 `thinking_split`은 스트리밍 SSE 청크 경계에서도 `<think>` 추론 블록과 최종 응답 토큰을 실시간 분리해 `reasoning_tokens`로 집계한다. 이 표준화된 하네스 위에 `Antigravity v2`, `OpenCode`, `Codex CLI`, `Herdr`, `Orca`의 **5-Agent 멱등(Idempotent) 커넥터**가 단일 설정 명령으로 연동된다.

### C. L4 멀티모달 앱 격리 (`image_codec`, `apps/vlm`, `DAEHAN Solace v3.6.0`)

시각·데스크톱 동반자 기능은 핵심 OS 추론 계층(L1/L2)을 오염시키지 않도록 L4 형제 애플리케이션(`apps/solace`, `apps/vlm`)으로 엄격히 분리된다.

- **무의존성 이미지 코덱 및 `VLM` 공간 그라운딩**: `daehan-core::image_codec`은 외부 이미지 크레이트 없이 RFC 4648 Base64, RFC 1951(Stored/Fixed/Dynamic DEFLATE + zlib + Adler-32 + 5종 스캔라인 언필터 + 디컴프레션 폭탄 가드) 순수 Rust `PNG`, 그리고 24/32-bit `BI_BITFIELDS BMP` 인코더/디코더를 제공한다. `apps/vlm`은 종횡비를 보존하는 `32×32` 패치 정렬 `smart_resize_grid`와 `[0..1000]` 정규화 좌표의 역투영(Unprojection)으로 화면 요소 그라운딩을 수행한다.
- **`DAEHAN Solace v3.6.0` 데스크톱 컴패니언**: `DAEHAN-Najeon` 테마의 GTK4/Libadwaita HUD와 별도 프로세스로 격리된 GTK3/Cairo `60 Hz` 클릭-스루(Click-through) 오버레이(`SpringCursor`, 리플/SoM)로 구성된다(단일 프로세스 내 GTK3+GTK4 혼용 금지). `/v1/solace/status`는 위조 불가능한 실시간 `daehand`/`daehan-gated` 텔레메트리를 노출하고, 모든 추론 요청은 메인 `GatewayAdmissionControl`/`Drain` 경로로 단일화된다. 하이브리드 `AT-SPI2` + `27L ViT` 기반 `click_visual_point` 경로는 암호 입력 화면이나 `REDACTED_INPUT_MASK`가 감지되면 **즉시 HTTP `400` Fail-Closed 거부**로 시각 클릭 및 스크린샷 유출을 차단하며, 음성 파이프라인은 `0`-VRAM 정책을 준수한다.

---

## IV. Plane 2 (`daehand`, `0 std::net`): 이종 GPU+CPU `UnifiedComposableEngine` 및 결정론적 데이터플로우

Plane 2(`daehand`)는 모든 외부 소켓이 차단된 상태에서 시각 인코딩, 이종 가중치 스트리밍, 하이브리드 순환·회전 어텐션, 결정론적 MoE 누산, 그리고 온라인 투기 검증을 단일 `UnifiedComposableEngine`(`0 B` 핫루프 힙 할당, 기본 `32K` 문맥)으로 실행한다. 그림 2는 이종 메모리 계층과 연산 파이프라인의 정밀 데이터플로우를 도식화한다.

```raw-svg
<!-- caption: UnifiedComposableEngine 이종 메모리 계층, Planar RHT_INT8 32K KV 및 Q24.40 0-ULP 연산 데이터플로우. 감각 입력(DHSENS02)이 GPU 배치 27L ViT를 거쳐 하이브리드 백본(30L Gated DeltaNet + 10L GQA Planar RHT_INT8)으로 흘러가고, DHHOT002 v3 트렁크·40-슬롯 64 MiB 탄력 GPU 캐시(W-TinyLFU >>=1)·40개 2 MiB DHSLAB02 SuperSlab(ReadOnlyFileMmap 웜 예산)·F8_E4M3 스트리밍·DHPLE001(<=2 GiB O_DIRECT) 및 NativeCpuSimd 콜드 풀이 Q24.40 0-ULP 누산과 0-Spill Fused PTX 및 온라인 M∈{1,2,4} 검증으로 수렴한다. -->
<!-- span: all -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 298" width="100%" height="auto" style="display:block;font-family:'APR-Sans-KR','Malgun Gothic',sans-serif;">
  <defs>
    <marker id="f2-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#111111"/>
    </marker>
    <marker id="f2-arr-g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#555555"/>
    </marker>
  </defs>

  <!-- Column 1: Sensory & Storage Sources -->
  <rect x="6" y="8" width="154" height="58" fill="#f5f5f5" stroke="#111111" stroke-width="1.0"/>
  <text x="83" y="21" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">DHSENS02 &amp; Vision</text>
  <text x="83" y="35" font-size="6.3" text-anchor="middle" fill="#111111">16-Slot RGB24 Ring</text>
  <text x="83" y="49" font-size="6.3" text-anchor="middle" fill="#111111">GPU Batched 27L ViT</text>
  <text x="83" y="61" font-size="6.1" text-anchor="middle" fill="#333333">DHVIS001 + 3D MRoPE</text>

  <rect x="6" y="76" width="154" height="62" fill="#ffffff" stroke="#111111" stroke-width="1.0"/>
  <text x="83" y="89" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">DHHOT002 v3 + Elastic Cache</text>
  <text x="83" y="103" font-size="6.3" text-anchor="middle" fill="#111111">W4 Trunk (IQ4_XS / Q4_K)</text>
  <text x="83" y="117" font-size="6.3" text-anchor="middle" fill="#111111">40-Slot / 64 MiB VQ Cache</text>
  <text x="83" y="131" font-size="6.2" text-anchor="middle" fill="#333333">W-TinyLFU Decay (&gt;&gt;= 1)</text>

  <rect x="6" y="148" width="154" height="66" fill="#f5f5f5" stroke="#222222" stroke-width="0.95"/>
  <text x="83" y="161" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">DHSLAB02 &amp; F8_E4M3</text>
  <text x="83" y="175" font-size="6.3" text-anchor="middle" fill="#111111">40 x 2 MiB SuperSlabs</text>
  <text x="83" y="189" font-size="6.3" text-anchor="middle" fill="#111111">ReadOnlyFileMmap (fadvise)</text>
  <text x="83" y="203" font-size="6.2" text-anchor="middle" fill="#333333">OCP F8_E4M3 2D/3D Stream</text>

  <rect x="6" y="224" width="154" height="56" fill="#efefef" stroke="#333333" stroke-width="0.9"/>
  <text x="83" y="237" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">DHPLE001 &amp; NativeCpuSimd</text>
  <text x="83" y="251" font-size="6.2" text-anchor="middle" fill="#111111">PLE O_DIRECT (&lt;=2 GiB RAM)</text>
  <text x="83" y="265" font-size="6.2" text-anchor="middle" fill="#111111">AVX-512 VBMI+VNNI / AVX2</text>
  <text x="83" y="276" font-size="6.0" text-anchor="middle" fill="#333333">Bit-Exact Q24.40 Cold Pool</text>

  <!-- Arrows Col 1 -> Col 2 -->
  <line x1="160" y1="37" x2="180" y2="37" stroke="#111111" stroke-width="1.15" marker-end="url(#f2-arr)"/>
  <line x1="160" y1="107" x2="180" y2="107" stroke="#111111" stroke-width="1.15" marker-end="url(#f2-arr)"/>
  <line x1="160" y1="181" x2="180" y2="181" stroke="#111111" stroke-width="1.15" marker-end="url(#f2-arr)"/>
  <line x1="160" y1="252" x2="180" y2="252" stroke="#111111" stroke-width="1.15" marker-end="url(#f2-arr)"/>

  <!-- Column 2: Hybrid Attention + MoE Execution Core -->
  <rect x="181" y="8" width="224" height="272" fill="#ffffff" stroke="#111111" stroke-width="1.2"/>
  <rect x="181" y="8" width="224" height="19" fill="#1a1a1a" stroke="#111111" stroke-width="1.2"/>
  <text x="293" y="20.5" font-size="7.1" font-weight="700" text-anchor="middle" fill="#ffffff">Hybrid 40L Backbone &amp; PTX Kernels</text>

  <rect x="190" y="34" width="206" height="58" fill="#ffffff" stroke="#333333" stroke-width="0.9"/>
  <text x="293" y="47" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">30L Gated DeltaNet + 10L GQA</text>
  <text x="293" y="61" font-size="6.3" text-anchor="middle" fill="#111111">3:1 Composable Blocks (HC4 GPU PTX)</text>
  <text x="293" y="75" font-size="6.3" text-anchor="middle" fill="#111111">O(1) DeltaNet State + Prefix Snapshot</text>
  <text x="293" y="87" font-size="6.1" text-anchor="middle" fill="#333333">QSA Exact-Full (L &lt;= 2048) Parity</text>

  <rect x="190" y="100" width="206" height="60" fill="#f5f5f5" stroke="#111111" stroke-width="0.95"/>
  <text x="293" y="113" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">Planar RHT_INT8 32K KV Cache</text>
  <text x="293" y="127" font-size="6.3" text-anchor="middle" fill="#111111">R = D^(-1/2) H_D S  (512-b Sign Mask)</text>
  <text x="293" y="141" font-size="6.3" text-anchor="middle" fill="#111111">1.0156 B/dim (-74.6% vs F32, ~165 MiB)</text>
  <text x="293" y="154" font-size="6.1" text-anchor="middle" fill="#333333">2^-9 Prescale (|x|&gt;=2^119) · Atomic F32</text>

  <rect x="190" y="168" width="206" height="48" fill="#ffffff" stroke="#111111" stroke-width="0.95"/>
  <text x="293" y="181" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">Fused 0-Spill PTX Epilogues</text>
  <text x="293" y="195" font-size="6.3" text-anchor="middle" fill="#111111">Residual+RMSNorm+Q8_1 · SwiGLU+Q8_1</text>
  <text x="293" y="209" font-size="6.2" text-anchor="middle" fill="#222222">LOCAL_SIZE_BYTES=0 · REGS&lt;=128 · SOL%</text>

  <rect x="190" y="224" width="206" height="48" fill="#e8e8e8" stroke="#111111" stroke-width="1.0"/>
  <text x="293" y="237" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">2D Fused MoE + Cross-Tier DMA</text>
  <text x="293" y="251" font-size="6.3" text-anchor="middle" fill="#111111">GPU Hit (dp4a) + CPU Cold (Q24.40)</text>
  <text x="293" y="265" font-size="6.2" text-anchor="middle" fill="#222222">Pinned-DMA Async Overlap · 0 B Alloc</text>

  <!-- Arrow Col 2 -> Col 3 -->
  <line x1="405" y1="144" x2="425" y2="144" stroke="#111111" stroke-width="1.2" marker-end="url(#f2-arr)"/>

  <!-- Column 3: Q24.40 Reduction + Sampling & Speculation -->
  <rect x="426" y="8" width="166" height="128" fill="#ffffff" stroke="#111111" stroke-width="1.15"/>
  <rect x="426" y="8" width="166" height="19" fill="#e6e6e6" stroke="#111111" stroke-width="1.15"/>
  <text x="509" y="20.5" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">Q24.40 0-ULP Accumulator</text>
  <text x="509" y="42" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">Associative i64 Fixed-Point</text>
  <text x="509" y="57" font-size="6.3" text-anchor="middle" fill="#111111">Sum_e Q24.40(g_e * f_e(x))</text>
  <text x="509" y="72" font-size="6.3" text-anchor="middle" fill="#111111">Invariant to Hit Permutation pi</text>
  <text x="509" y="87" font-size="6.3" text-anchor="middle" fill="#111111">0-ULP Parity (0%..100% Hit)</text>
  <text x="509" y="102" font-size="6.2" text-anchor="middle" fill="#222222">GPU-Fused lm_head LoRA M=1..4</text>
  <text x="509" y="117" font-size="6.2" text-anchor="middle" fill="#333333">Script-Neutral 16K/32K Shortlist</text>
  <text x="509" y="130" font-size="6.1" text-anchor="middle" fill="#333333">Layer-39 DHSLEEP1 Residual Hook</text>

  <rect x="426" y="148" width="166" height="132" fill="#f5f5f5" stroke="#111111" stroke-width="1.05"/>
  <rect x="426" y="148" width="166" height="19" fill="#e6e6e6" stroke="#111111" stroke-width="1.05"/>
  <text x="509" y="160.5" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">Zero-Alloc GPU Sampler</text>
  <text x="509" y="182" font-size="6.4" text-anchor="middle" fill="#111111">Pre-Allocated xorshift64* Kernel</text>
  <text x="509" y="197" font-size="6.3" text-anchor="middle" fill="#111111">No Host Logit-Sort DtoH Stall</text>
  <text x="509" y="212" font-size="6.3" text-anchor="middle" fill="#111111">Exact T &gt;= 0 Leviathan-Chen</text>
  <text x="509" y="227" font-size="6.3" text-anchor="middle" fill="#111111">100% Lossless Greedy Parity</text>
  <text x="509" y="242" font-size="6.2" text-anchor="middle" fill="#222222">Streaming &lt;think&gt; Splitter</text>
  <text x="509" y="257" font-size="6.2" text-anchor="middle" fill="#333333">ChatML / JSON / Qwen-XML Codec</text>
  <text x="509" y="271" font-size="6.1" text-anchor="middle" fill="#333333">True Per-Token SSE Output</text>

  <!-- Arrow Col 3 top -> bottom -->
  <line x1="509" y1="136" x2="509" y2="147" stroke="#111111" stroke-width="1.15" marker-end="url(#f2-arr)"/>

  <!-- Arrow Col 3 -> Col 4 -->
  <line x1="592" y1="144" x2="611" y2="144" stroke="#111111" stroke-width="1.2" marker-end="url(#f2-arr)"/>

  <!-- Column 4: Online Speculation & Prefix Reuse -->
  <rect x="612" y="8" width="142" height="156" fill="#ffffff" stroke="#111111" stroke-width="1.1"/>
  <rect x="612" y="8" width="142" height="19" fill="#1a1a1a" stroke="#111111" stroke-width="1.1"/>
  <text x="683" y="20.5" font-size="6.9" font-weight="700" text-anchor="middle" fill="#ffffff">Online Cost-Ratio SPEC</text>
  <text x="683" y="42" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">Causal EMA M in {1,2,4}</text>
  <text x="683" y="57" font-size="6.2" text-anchor="middle" fill="#111111">0.8*old + 0.2*(acc/ms)</text>
  <text x="683" y="72" font-size="6.2" text-anchor="middle" fill="#111111">32-Round Probe Window</text>
  <text x="683" y="87" font-size="6.2" text-anchor="middle" fill="#111111">alpha -&gt; 0 Auto-Clamp M=1</text>
  <text x="683" y="103" font-size="6.3" font-weight="700" text-anchor="middle" fill="#000000">Multi-Source Drafter</text>
  <text x="683" y="118" font-size="6.2" text-anchor="middle" fill="#111111">16K-Ring O(1) PromptLookup</text>
  <text x="683" y="132" font-size="6.2" text-anchor="middle" fill="#111111">(n = 2..6, 0 Heap Alloc)</text>
  <text x="683" y="147" font-size="6.2" text-anchor="middle" fill="#111111">+ 1L MTP + SAM Fusion</text>

  <rect x="612" y="176" width="142" height="104" fill="#efefef" stroke="#333333" stroke-width="0.95"/>
  <text x="683" y="191" font-size="6.9" font-weight="700" text-anchor="middle" fill="#000000">Prefix &amp; Hot-Swap</text>
  <text x="683" y="206" font-size="6.2" text-anchor="middle" fill="#111111">Bit-Exact Prefix Snapshot</text>
  <text x="683" y="220" font-size="6.2" text-anchor="middle" fill="#111111">32K Warm TTFT 682.4 ms</text>
  <text x="683" y="234" font-size="6.2" text-anchor="middle" fill="#111111">(8.33x, 94.2% Hit Rate)</text>
  <text x="683" y="249" font-size="6.2" text-anchor="middle" fill="#222222">Live Model Hot-Swap</text>
  <text x="683" y="263" font-size="6.1" text-anchor="middle" fill="#333333">0 B 10-Swap VRAM Leak</text>

  <!-- Feedback arc routed cleanly along bottom gutter (y=290) to Backbone -->
  <path d="M 683 164 L 683 171 L 602 171 L 602 291 L 293 291 L 293 281" fill="none" stroke="#555555" stroke-width="0.95" stroke-dasharray="3,2" marker-end="url(#f2-arr-g)"/>
</svg>
```

### A. 통합 `W4` 가중치 계층, 웜 예산 `ReadOnlyFileMmap` 및 `NativeCpuSimd` 콜드 풀

`UnifiedComposableEngine`은 `GGUF` v2/v3 직접 매핑과 네이티브 바이너리(`DHHOT002` v3, `DHSLAB02`, `DHVIS001`, `DHPLE001`)를 단일 `4-bit`(`IQ4_XS`/`Q4_K`) 경로로 통합한다. GPU 상주 핫 트렁크와 `40`-슬롯/`64 MiB` 탄력 청크 `GpuVqExpertCache`는 매 $W$ 토큰마다 라우팅 카운터를 `>>= 1`로 감쇠하는 `W-TinyLFU` 입실 정책으로 주제 전환 시 구(舊) 전문가가 캐시를 영구 점유하는 현상을 막는다. 콜드 전문가는 `40`개의 `2 MiB`-정렬 읽기 전용 `DHSLAB02` SuperSlab(`MAP_SHARED + MADV_HUGEPAGE`, 패딩 `< 0.5%`)에 배치되며, `ReadOnlyFileMmap`은 `from_file_with_warm_budget`과 페이지 정렬 `reclaim_cold_pages_range`(`posix_fadvise`)로 운영체제 페이지 캐시 팽창을 제어해 피크 호스트 RSS를 `-27.0%`에서 `-38.6%`까지 절감한다.

OCP `F8_E4M3` 모델은 `daehan-slab::fp8_stream`이 `2D`/`3D` `weight_scale_inv`(`128×128` 블록)와 공유 PLE 스칼라 스케일을 `RwLock<Arc>` 캐시로 스트리밍 역양자화하며, 향후 `Qwen4 20.5B PLE`는 `DHPLE001`을 통해 $\mathrm{min}(2\text{ GiB}, 25\%\text{ free RAM})$ 한도의 `O_DIRECT` 캐시로 제공된다(`21 GB` RAM 고정 금지). GPU 캐시 미스 전문가와 외장 GPU가 없는 호스트의 전체 추론은 `NativeCpuSimd`(`AVX-512 VBMI+VNNI` / `AVX2` / `NEON` / `Scalar`) 콜드 워커 풀이 담당하며, CUDA PTX 7.0 `dp4a` 경로와 비트 단위로 일치하는 `Q24.40` 정수 역양자화를 수행한다.

### B. 컴포저블 블록, `Planar RHT_INT8` `32K` KV 및 3대 연산 불변 명제

엔진은 어텐션·순환(`Gqa`, `GatedDeltaNet` [7], `Qsa`, `Mla`), 잔차 연결(`Standard`, GPU PTX `HC4`), FFN(`Dense`, `MoE`)을 조합 가능한 블록으로 실행한다. `QSA`는 $L \le 2048$에서 완전 어텐션과 정확 일치하며, 어휘 투영은 언어 편향 리터럴이 `0`건인 스크립트 중립 `16K`/`32K` 쇼트리스트와 GPU 융합 `lm_head` LoRA(`M=1..4`)를 사용한다.

```proposition
title: 명제 1 (Planar RHT_INT8 직교 회전 KV 및 내적 불변성)
헤드 차원 D ∈ {64, 128, 256, 512}에 대해 512비트 결정론적 부호 마스크 S = diag(±1)와 Sylvester Walsh-Hadamard 행렬 H_D로 정의된 직교 회전 R = D^(-1/2) H_D S를 적용하면 어텐션 내적이 정확히 보존된다. Planar int8[Slots][D] + f32[Slots] 배치는 D=256에서 1.0156 B/dim(-74.6% 대역폭, 32K ~165 MiB)을 달성하며, |x_i| >= 2^119 입력 시 2^-9 사전 스케일링과 원자적 F32 폴백으로 오버플로우를 차단한다.
```

$$
y = D^{-1/2} H_D S x, \quad R^T R = I_D \implies ⟨Rq, Rk⟩ = ⟨q, k⟩, \quad B_{\mathrm{KV}}(256) = (256 + 4) / 256 = 1.0156\text{ B/dim} \tag{1}
$$

직교 회전 $R$은 채널 이상치 에너지를 전 차원으로 균등 분산시켜 INT8 양자화 오차를 억제한다 [8], [9]. Planar 배치로 정수 페이로드와 스케일을 분리하면 GPU 코얼레싱과 대역폭 효율이 극대화되어 `10L GQA` `32K` KV 전체가 `~165 MiB`에 수용된다.

```proposition
title: 명제 2 (Q24.40 결합법칙 0-ULP 교차 계층 결정론 및 0-Spill PTX 게이트)
이종 GPU(dp4a)와 CPU(AVX-512/AVX2/Scalar) MoE 전문가 부분합을 부호 있는 64비트 Q24.40 고정소수점 격자에서 누산하면 임의의 캐시 적중 순열 π에 대해 정확히 결합법칙이 성립하여 0-ULP 결정론을 보장한다. Fused PTX 에필로그(Residual+RMSNorm+Q8_1, SwiGLU+Q8_1)는 LOCAL_SIZE_BYTES == 0, NUM_REGS <= 128 및 SOL% 게이트로 검증된다.
```

$$
\sum_{e \in E} Q_{24.40}(g_e \cdot f_e(x)) = \sum_{e \in \pi(E)} Q_{24.40}(g_e \cdot f_e(x)), \quad S_{\mathrm{local}} = 0, \quad N_{\mathrm{regs}} \le 128 \tag{2}
$$

캐시 적중률이 `0%`에서 `100%` 사이 어디로 변하더라도 `Q24.40` 정수 누산은 `f32` 순서 의존 드리프트를 완전히 제거한다. 동반 PTX 커널은 `hot_kernels::{rht_kv, fused_epilogue, gpu_sampler}`로 모듈화되어 레지스터 스필 `0 B`와 사전 할당 GPU `xorshift64*` 샘플러(호스트 로짓 정렬 DtoH 스톨 제거)로 핫루프 동적 할당 `0 B`를 유지한다.

```proposition
title: 명제 3 (온라인 비용비 EMA M ∈ {1,2,4} 투기 제어 및 α → 0 비역전)
각 후보 투기 깊이 M ∈ {1, 2, 4}의 실측 유효 처리량을 0.8/0.2 인과적 EMA로 추적하고 32라운드 주기 탐색을 결합하면, 16K-링 O(1) PromptLookup(n=2..6)과 1L MTP + SAM 융합 초안의 수락률 α가 0으로 수렴할 때 즉시 M=1로 복귀하여 투기 역전을 원천 차단한다. 모든 T >= 0 샘플링은 Leviathan-Chen 정확 분포와 동치이다.
```

$$
\hat{r}_M \leftarrow 0.8\,\hat{r}_M + 0.2\,(N_{\mathrm{acc},t} / T_{\mathrm{round},t}), \quad M^* = \mathrm{argmax}_{M \in \{1,2,4\}}\,\hat{r}_M \tag{3}
$$

코드 편집·도구 호출처럼 반복 접두사가 풍부한 턴에서는 `16K` 고정 링 `PromptLookup`과 `1L MTP + SAM`이 높은 수락률로 $M=4$를 선택해 `106.61–124.86 tok/s`를 달성하며, 고엔트로피 자유 생성에서는 $M=1$로 자동 하강해 불필요한 검증 비용을 회피한다 [5].

---

## V. 두뇌 항상성 및 기억 기관: `10 ms` 내분비 제어, 2단계 GPU 수면, 티어드 해마 및 `DHSLEEP1` 무드리프트 수면 통합

### A. `10 ms` 4-큐 Lyapunov 내분비 제어기와 비례 탄력 VRAM 공존

두뇌의 내분비계가 신체 에너지와 각성 수준을 조절하듯, `daehand`의 내분비 제어기는 매 `10 ms` 주기마다 커널 `/proc/pressure/{cpu,memory}`의 `total=` 누적 카운터 차분, GPU VRAM 여유율, 열 센서, 대기열 압력을 입력받아 `4`개 가상 적자 큐(Virtual Deficit Queues)를 **`7`개의 볼록 임계값 비교**만으로 푼다. 이 제어기는 런타임 그리드 탐색이나 `exp()` 호출, 힙 할당을 일절 사용하지 않아 **`< 2 us`** 만에 수렴하며, `NaN` 센서값·`PSI >= 25%`·`VRAM >= 98%` 감지 시 즉시 안전 클램프 `(3, 1, 0.85, 0)`(보수적 워커 폭, 투기 깊이 $M=1$, 압력 감쇄, 신규 확장 중단)으로 전이한다.

VRAM 공존은 특정 `12 GiB` 모델에 맞춘 하드코딩 바이트 상수를 전면 금지하고 `0–48 GiB` 전 호스트에서 **비례 탄력 바닥(Proportional Elastic Floor)**을 강제한다.

$$
F_t \ge \mathrm{max}(0.12 V_{\mathrm{total}}, 768\text{ MiB}) \tag{4}
$$

외부 데스크톱 앱이나 컴포지터가 `+1.5 GiB`급 갑작스러운 VRAM 할당을 요구하면 `GpuVqExpertCache`는 `1`턴 이내에 `64 MiB` 단위 탄력 청크를 해제해 OOM 없이 바닥을 방어한다. 나아가 유휴·`PSI`·VRAM 압력을 감시하는 `500 ms` 백그라운드 회수기가 비필수 VQ 청크를 **`0`개까지 단계적으로 반납**하여 `12 GiB` GPU에서도 유휴 여유 VRAM `66.4%`(`8,150 MiB`, 완전 회수 후 `8.98 GiB`)를 운영체제에 돌려준다.

### B. 2단계 GPU 수면 FSM과 `P0 Gen4 x16` 웨이크 킥

데스크톱 외장 GPU에서 유휴 전력 절감과 즉각적인 응답성 사이에는 미묘한 하드웨어 함정이 존재한다. 디스플레이 출력이 활성화된 상태(`scanout_active == 1`)에서 `D3cold`를 강제하면 화면 깜빡임이나 커널 DRM 지연이 발생하며, 반대로 절전 상태에서 PCIe 복사(DMA Copy) 명령만 보내면 GPU가 저속 `P2 Gen2`(`7.51 GB/s`) 상태에 갇혀 가중치 재적재가 크게 지연된다.

HPE-BrainOS는 이를 **2단계 GPU 수면 FSM**으로 해결한다. `scanout_active == 1`인 동안에는 dGPU를 `D3cold`로 떨어뜨리지 않고 `P8` 상태(`14.93 W`, **`0.1155 ms` 웨이크**)에 유지하여 즉각 반응한다. 장기 부재(`DPMS-Off`) 시에만 `DeepSleep`으로 진입하며, 기상 직후 DMA 복원에 앞서 **1-블록 PTX 연산 커널(`P0` Wake Kick)**을 먼저 실행해 링크를 `P0 Gen4 x16` 최대 대역폭 상태로 끌어올린 뒤 캐시 청크를 스트리밍 복구한다.

### C. 티어드 `O_DIRECT` 해마 및 `DHSLEEP1` Layer-39 무드리프트 수면 통합

에피소드 기억과 롤백 실패 이력(`FailureEpisodeRecord`)은 파일시스템 CoW 쓰기 증폭과 SSD 수명 고갈을 피하기 위해 **티어드 Fail-Closed `O_DIRECT` 해마**에 저장된다. 최우선으로 `PARTLABEL=daehan-hippocampus` 원시 NVMe 파티션을 사용하며, 부재 시 `FS_NOCOW_FL == true`가 런타임 `ioctl`로 검증된 `O_DIRECT` `NocowFileArena`로, 이마저 검증되지 않으면 즉시 `VolatileRamOnly`로 Fail-Closed 폴백한다(미검증 버퍼링 Btrfs `pwrite` 금지). 일일 쓰기량은 **`<= 16 GB/day` TBW**로 하드 캡이 걸리며, 오염된 `ExternalUntrusted` 데이터는 해마에 단 `1 B`도 영구 기록되지 않는다.

유휴·열 안정 구간에서는 **`DHSLEEP1`**(`Gen A/B` 원자적 플립 뱅크)이 해마의 검증된 에피소드를 모델의 최종 계층(`l = num_layers - 1`, 즉 `Layer-39`의 `Post-Attn(40) MoE(40)`)에만 영공간(Null-Space) 신뢰 영역 투영으로 통합한다. 기본 불변 슬랩(`DHHOT002`, `DHSLAB02`)은 읽기 전용으로 동결되며, 다음 명제가 성립한다.

```proposition
title: 명제 4 (Layer-39 영공간 수면 통합 및 무드리프트 기억 불변성)
DHSLEEP1 업데이트 ΔW_39를 최종 계층(l = L - 1)의 Post-Attn(40) MoE(40) 잔차 경로에만 적용하고 앵커 활성 부분공간 H_anchor의 직교 영공간에 투영하면, 하위 L1..L40 어텐션 KV 캐시 및 30L Gated DeltaNet 순환 상태 드리프트는 정확히 0.0이며 앵커 간섭은 0.000000으로 보존된다.
```

$$
\Delta W_{39}\,H_{\mathrm{anchor}} = 0 \quad ∧ \quad \Delta W_{0..38} = 0 \implies \Delta_{\mathrm{KV,DeltaNet}} = 0.0, \quad I_{\mathrm{anchor}} = 0.000000 \tag{5}
$$

---

## VI. Plane 3 (`daehan-gated`, `#![forbid(unsafe_code)]`): 척수 보안 게이트, 좌석 주권, `< 10 ms` 인간 선점 및 `< 240 ms` 2단계 WAL 롤백

Plane 3(`daehan-gated`)은 멀티모달 추론의 `ms–s` 시간 척도로부터 커널·좌석·파일시스템의 `us–ms` 척수 반사(Spinal Reflex)를 물리적으로 분리한다. 전체 크레이트가 `#![forbid(unsafe_code)]`로 컴파일되며, 제3의 GUI 데몬을 따로 두지 않고 단일 `daehan-gated` 내부에서 프로세스 강제 종료와 `TxJournal` 파일 복구를 원자적으로 결합해 스플릿-브레인 IPC 경합을 원천 제거한다. 그림 3은 분리 소켓 검증, 인간 선점, 2단계 WAL 복구의 시퀀스 흐름을 보여준다.

```raw-svg
<!-- caption: Plane 3 (daehan-gated, #![forbid(unsafe_code)]) 척수 반사 보안 게이트 시퀀스. 에이전트 요청(agent.sock)은 SafeExecSpec CFG와 단조 TaintLattice를 통과하며, 오염되거나 고위험 변이인 경우 대역외 approve.sock의 일회용 HMAC-SHA256 승인을 요구한다. 실행 시 Landlock ABI v4-v7 + openat2(437) 격리와 비-seat0 VirtWayland 분리가 적용되며, 물리 evdev 입력은 0.190 ms 만에 seat0을 선점(EV_KEY=0)하고, 장애 시 2단계 TxJournal WAL이 20.6–31.0 ms 내 파일·자식 프로세스를 원복한 뒤 FailureEpisodeRecord를 해마로 회신한다. -->
<!-- span: all -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 264" width="100%" height="auto" style="display:block;font-family:'APR-Sans-KR','Malgun Gothic',sans-serif;">
  <defs>
    <marker id="f3-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#111111"/>
    </marker>
    <marker id="f3-arr-g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#555555"/>
    </marker>
  </defs>

  <!-- Step 1: Split Socket & Policy Validation -->
  <rect x="6" y="10" width="168" height="160" fill="#ffffff" stroke="#111111" stroke-width="1.1"/>
  <rect x="6" y="10" width="168" height="19" fill="#e6e6e6" stroke="#111111" stroke-width="1.1"/>
  <text x="90" y="22.5" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">1. Split-Socket Gate</text>
  <text x="90" y="42" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">agent.sock (Untrusted)</text>
  <text x="90" y="56" font-size="6.2" text-anchor="middle" fill="#111111">Closed SafeExecSpec CFG</text>
  <text x="90" y="70" font-size="6.2" text-anchor="middle" fill="#111111">Pr[execve(/bin/sh)] = 0</text>
  <text x="90" y="84" font-size="6.2" text-anchor="middle" fill="#111111">Monotone TaintLattice:</text>
  <text x="90" y="97" font-size="6.0" text-anchor="middle" fill="#222222">Clean -&gt; Untrusted -&gt; Blocked</text>
  <line x1="16" y1="108" x2="164" y2="108" stroke="#666666" stroke-width="0.7" stroke-dasharray="2,2"/>
  <text x="90" y="122" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">approve.sock (0600 OOB)</text>
  <text x="90" y="136" font-size="6.2" text-anchor="middle" fill="#111111">Single-Use HMAC-SHA256</text>
  <text x="90" y="150" font-size="6.1" text-anchor="middle" fill="#333333">Blocks Tainted Self-Approval</text>
  <text x="90" y="163" font-size="6.0" text-anchor="middle" fill="#333333">100/100 Redteam Blocked</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="174" y1="90" x2="193" y2="90" stroke="#111111" stroke-width="1.2" marker-end="url(#f3-arr)"/>

  <!-- Step 2: Kernel Confinement -->
  <rect x="194" y="10" width="168" height="160" fill="#f5f5f5" stroke="#111111" stroke-width="1.1"/>
  <rect x="194" y="10" width="168" height="19" fill="#1a1a1a" stroke="#111111" stroke-width="1.1"/>
  <text x="278" y="22.5" font-size="7.0" font-weight="700" text-anchor="middle" fill="#ffffff">2. Kernel Confinement</text>
  <text x="278" y="42" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">Landlock ABI v4-v7</text>
  <text x="278" y="56" font-size="6.2" text-anchor="middle" fill="#111111">Read-Only / Scoped Root</text>
  <text x="278" y="70" font-size="6.2" text-anchor="middle" fill="#111111">Denies ~/.ssh, .env*, keys</text>
  <line x1="204" y1="81" x2="352" y2="81" stroke="#666666" stroke-width="0.7" stroke-dasharray="2,2"/>
  <text x="278" y="95" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">openat2(437) Path Guard</text>
  <text x="278" y="109" font-size="6.0" text-anchor="middle" fill="#111111">RESOLVE_BENEATH</text>
  <text x="278" y="122" font-size="6.0" text-anchor="middle" fill="#111111">RESOLVE_NO_SYMLINKS</text>
  <text x="278" y="135" font-size="6.0" text-anchor="middle" fill="#111111">RESOLVE_NO_MAGICLINKS</text>
  <text x="278" y="150" font-size="6.1" text-anchor="middle" fill="#333333">TOCTOU &amp; /proc/self/fd Deny</text>
  <text x="278" y="163" font-size="6.0" text-anchor="middle" fill="#333333">Confined @cli Subprocesses</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="362" y1="90" x2="381" y2="90" stroke="#111111" stroke-width="1.2" marker-end="url(#f3-arr)"/>

  <!-- Step 3: Seat Sovereignty & Preemption -->
  <rect x="382" y="10" width="174" height="160" fill="#ffffff" stroke="#111111" stroke-width="1.1"/>
  <rect x="382" y="10" width="174" height="19" fill="#e6e6e6" stroke="#111111" stroke-width="1.1"/>
  <text x="469" y="22.5" font-size="7.0" font-weight="700" text-anchor="middle" fill="#000000">3. Seat &amp; evdev Reflex</text>
  <text x="469" y="42" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">Background: VirtWayland</text>
  <text x="469" y="56" font-size="6.2" text-anchor="middle" fill="#111111">Non-seat0 Headless Session</text>
  <text x="469" y="70" font-size="6.2" text-anchor="middle" fill="#111111">0 Human Cursor Hijack</text>
  <line x1="392" y1="81" x2="546" y2="81" stroke="#666666" stroke-width="0.7" stroke-dasharray="2,2"/>
  <text x="469" y="95" font-size="6.4" font-weight="700" text-anchor="middle" fill="#000000">CoPilot: SharedPrimary</text>
  <text x="469" y="109" font-size="6.2" text-anchor="middle" fill="#111111">Physical evdev Monitor</text>
  <text x="469" y="123" font-size="6.3" font-weight="700" text-anchor="middle" fill="#000000">Preempt &lt;10 ms (0.190 ms)</text>
  <text x="469" y="137" font-size="6.2" text-anchor="middle" fill="#111111">Immediate EV_KEY=0 Release</text>
  <text x="469" y="151" font-size="6.1" text-anchor="middle" fill="#333333">Password Screen: HTTP 400</text>
  <text x="469" y="163" font-size="6.0" text-anchor="middle" fill="#333333">Human Always Holds seat0</text>

  <!-- Arrow 3 -> 4 -->
  <line x1="556" y1="90" x2="575" y2="90" stroke="#111111" stroke-width="1.2" marker-end="url(#f3-arr)"/>

  <!-- Step 4: 2-Phase TxJournal WAL -->
  <rect x="576" y="10" width="178" height="160" fill="#efefef" stroke="#111111" stroke-width="1.15"/>
  <rect x="576" y="10" width="178" height="19" fill="#1a1a1a" stroke="#111111" stroke-width="1.15"/>
  <text x="665" y="22.5" font-size="7.0" font-weight="700" text-anchor="middle" fill="#ffffff">4. 2-Phase TxJournal WAL</text>
  <text x="665" y="42" font-size="6.3" font-weight="700" text-anchor="middle" fill="#000000">5-State Atomic Lifecycle</text>
  <text x="665" y="56" font-size="6.0" text-anchor="middle" fill="#111111">Prepared -&gt; Snapshotted</text>
  <text x="665" y="69" font-size="6.0" text-anchor="middle" fill="#111111">-&gt; DirFsynced -&gt; Mutating</text>
  <text x="665" y="82" font-size="6.0" text-anchor="middle" fill="#111111">-&gt; Committed / RolledBack</text>
  <line x1="586" y1="92" x2="744" y2="92" stroke="#666666" stroke-width="0.7" stroke-dasharray="2,2"/>
  <text x="665" y="106" font-size="6.3" font-weight="700" text-anchor="middle" fill="#000000">Atomic Teardown + Restore</text>
  <text x="665" y="120" font-size="6.2" text-anchor="middle" fill="#111111">Child Process Group Kill</text>
  <text x="665" y="134" font-size="6.2" text-anchor="middle" fill="#111111">AbsentCreated Tombstones</text>
  <text x="665" y="148" font-size="6.3" font-weight="700" text-anchor="middle" fill="#000000">20.6-31.0 ms (&lt;240 ms SLA)</text>
  <text x="665" y="162" font-size="6.0" text-anchor="middle" fill="#333333">statvfs &gt;=10% Space &amp; Inode</text>

  <!-- Bottom Return Path: Episode Feedback -->
  <rect x="6" y="194" width="748" height="62" fill="#f8f8f8" stroke="#111111" stroke-width="1.0" stroke-dasharray="4,2"/>
  <text x="380" y="210" font-size="7.1" font-weight="700" text-anchor="middle" fill="#000000">Fail-Closed Post-Rollback Audit &amp; Learning Loop</text>
  <text x="380" y="226" font-size="6.4" text-anchor="middle" fill="#111111">On Policy Violation / Human Preemption / Tool Crash: Terminate Child PIDs -&gt; Replay TxJournal -&gt; Restore Pre-Mutation Tree</text>
  <text x="380" y="242" font-size="6.4" text-anchor="middle" fill="#222222">Emit Signed FailureEpisodeRecord -&gt; daehand Tiered O_DIRECT Hippocampus -&gt; Future DHSLEEP1 Layer-39 Avoidance Distillation</text>

  <!-- Connectors to bottom bus -->
  <line x1="469" y1="170" x2="469" y2="193" stroke="#111111" stroke-width="1.15" marker-end="url(#f3-arr)"/>
  <line x1="665" y1="170" x2="665" y2="193" stroke="#111111" stroke-width="1.15" marker-end="url(#f3-arr)"/>
  <line x1="90" y1="194" x2="90" y2="171" stroke="#555555" stroke-width="1.0" stroke-dasharray="3,2" marker-end="url(#f3-arr-g)"/>
</svg>
```

### A. 무셸 CFG, 단조 `TaintLattice`, 분리 소켓 `HMAC-SHA256` 및 커널 격리

`daehan-gated`는 임의 문자열을 셸에 넘기는 모든 경로를 구조적으로 제거하고, 타입으로 닫힌 `SafeExecSpec` 열거형과 좌석 범위 GUI `ActionPacket`만 수락한다. 모든 입력 출처는 단조 격자 `TaintLattice`(`Clean` ⊑ `UntrustedRead` ⊑ `BlockedExternal`)로 추적되어, 외부 웹·문서·GUI 스크린샷에서 읽은 데이터는 단조 상승할 뿐 하위 단계로 세탁(`taint_sanitized` 탈출 금지)될 수 없다. 고위험 파일 변이나 외부 상태 변경은 에이전트 요청 소켓(`agent.sock`)과 물리적으로 분리된 `0600` 권한의 `approve.sock`에서 운영자의 일회용 `HMAC-SHA256` 챌린지 서명을 검증해야만 실행된다.

승인된 로컬 도구와 `@cli` 하위 프로세스(`IpcGateOp::SpawnConfinedReadOnlyCli`)는 실행 직전 커널 `Landlock` ABI v4–v7 규칙(`~/.ssh`, `~/.config/daehan`, `.env*` 전면 거부)으로 구속되며, 모든 파일 열기는 `openat2(437)`의 `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS` 플래그를 강제해 심볼릭 링크·`..`·`/proc/self/fd` TOCTOU 탈출을 차단한다.

### B. 좌석 주권, `< 10 ms` 인간 선점 및 `< 240 ms` 2단계 `TxJournal` WAL

백그라운드 자율 GUI 작업은 물리 좌석(`seat0`)을 가로채지 못하도록 비-`seat0` 헤드리스 `VirtWayland` 세션에 격리된다. 사용자가 명시적으로 승인한 `CoPilot`(`SharedPrimary`) 모드에서도 물리 `evdev` 입력 모니터가 키보드·마우스 신호를 감지하면 **`< 10 ms`(실측 `0.190 ms`)** 이내에 모든 가상 키를 `EV_KEY=0`으로 해제하고 제어권을 인간에게 즉시 양보한다.

파일시스템 변이는 `Prepared -> Snapshotted -> DirFsynced -> Mutating -> Committed`의 5단계 2단계 `TxJournal` WAL로 보호된다. 사전 단계에서 `statvfs` 잔여 용량·Inode `>= 10%`를 확인하고 신규 생성 파일에는 `AbsentCreated` 톰스톤을 기록한다. 실패·인간 선점·강제 종료 시 `daehan-gated`는 자식 프로세스 그룹을 즉시 정리하고 사전 스냅샷과 톰스톤을 재생해 **`< 240 ms`(실측 `20.6–31.0 ms`)** 만에 파일 트리를 원자적으로 복구하며, 구조화된 `FailureEpisodeRecord`를 `daehand` 해마로 송신한다.

```proposition
title: 명제 5 (무셸 CFG, 단조 TaintLattice, 좌석 주권 및 2단계 WAL 원자 복구)
폐쇄형 SafeExecSpec CFG와 단조 TaintLattice, 분리 소켓 approve.sock(0600 일회용 HMAC-SHA256), Landlock+openat2 커널 격리, 비-seat0 VirtWayland / evdev < 10 ms 선점, 그리고 2단계 TxJournal WAL의 결합은 자유 셸 실행 확률 0, 오염 자기승인 차단, 좌석 주권 보장 및 < 240 ms 크래시 일관 원복을 성립시킨다.
```

$$
\mathrm{Pr}[\mathrm{execve}(\mathrm{sh})] = 0, \quad \tau_{\mathrm{out}} = \tau_{\mathrm{in}} ⊔ \tau_{\mathrm{src}}, \quad t_{\mathrm{preempt}}^{\mathrm{evdev}} < 10\text{ ms}, \quad t_{\mathrm{rollback}}^{\mathrm{WAL}} < 240\text{ ms} \tag{6}
$$

---

## VII. 관련 논문 및 기존 아키텍처와의 심층 차이점 분석

본 절에서는 HPE-BrainOS(DAEHAN v3.6.0)가 기존 추론 엔진, 서빙 시스템, 에이전트 OS 연구와 어떻게 구조적으로 구별되는지 세 개 범주로 나누어 정밀 분석한다. 각 선행 시스템의 기여를 정당하게 인정하되, 개인 워크스테이션 AI-Native OS 관점에서 남는 아키텍처 공백과 DAEHAN의 해법을 대조한다.

### A. 이종 GPU+CPU MoE 및 엣지 추론 엔진

**KTransformers**(SOSP '25) [3]는 AMX/AVX-512 CPU 커널과 GPU 어텐션 오프로딩을 결합해 대형 MoE 모델의 로컬 추론 가능성을 열었으며, **PowerInfer**(SOSP '24) [10]와 **PowerInfer-2**(MobiCom '25) [11]는 뉴런 활성도의 멱법칙 편향을 활용해 소비자 GPU와 스마트폰 플래시 스토리지에서 희소 추론을 가속하였다. **llama.cpp / ik_llama.cpp** [4]는 폭넓은 GGUF 양자화 생태계와 하이브리드 레이어 오프로딩(`-ot`)의 사실상 표준을 구축하였고, **LLM in a flash**(ACL '24) [12]는 윈도잉과 행-열 번들링으로 플래시 읽기 증폭을 줄였으며, **T-MAC**(EuroSys '25) [13]은 CPU 레지스터 LUT 기반 저비트 연산의 우수성을 입증하였다.

그러나 이들 엔진은 공통적으로 **추론 프로세스 단독 최적화**에 머문다. 첫째, 정적 VRAM 오프로딩과 전체 파일 `mmap`은 유휴 상태에도 `10.3–11.5 GiB` VRAM과 `21.5–25.5 GiB` 호스트 RAM을 점유해 데스크톱 공존에 실패한다. 둘째, GPU/CPU 혼합 MoE 누산에서 `Q24.40` 같은 순열 불변 `0`-ULP 결정론이나 `0`-Spill PTX 게이트가 없다. 셋째, `10 ms` `PSI` 내분비 제어, 2단계 GPU 수면 FSM, `0 std::net` 에어갭, 무셸 WAL 격리 및 무드리프트 수면 통합 계층이 아키텍처 범위 밖에 있다. DAEHAN v3.6.0은 `W4` 이종 추론에 `64 MiB` 탄력 VRAM 반납, `ReadOnlyFileMmap` 웜 예산, `Q24.40` `0`-ULP 및 OS 제어 폐루프를 수직 결합한다는 점에서 근본적으로 다르다.

### B. 서빙 엔진 및 회전·페이지 KV 아키텍처

**vLLM**(SOSP '23) [14]의 `PagedAttention`과 **SGLang**(NeurIPS '24) [15]의 `RadixAttention`은 데이터센터 배치 서빙에서 KV 단편화 제거와 접두사 트리 재사용의 표준을 세웠다. **vAttention**(ASPLOS '25) [16]은 CUDA 가상 메모리 API를 활용해 페이지드 커널 재작성 없이 동적 물리 메모리를 매핑하였다. 양자화 측면에서는 **QuIP#**(ICML '24) [8]와 **SpinQuant**(ICLR '25) [9]가 랜덤·학습 직교 아다마르 회전으로 이상치를 억제해 초저비트 가중치·KV 압축의 이론적 토대를 마련하였다. **Ollama** [17]는 로컬 모델 배포와 API 패키징을 대중화하였다.

하지만 `vLLM`, `SGLang`, `vAttention`은 전담 GPU 클러스터를 전제하므로 단일 사용자 워크스테이션의 `>= 12%` 데스크톱 여유 VRAM 보전, `0.190 ms` 인간 입력 선점, `0 B` 스왑 호스트 RSS 상한을 설계 목표로 삼지 않는다. 또한 `QuIP#`/`SpinQuant`의 회전 기법은 대개 모델 양자화 패스로 분리 적용되는 반면, DAEHAN v3.6.0은 512비트 Sylvester Walsh-Hadamard `Planar RHT_INT8`을 `30L DeltaNet + 10L GQA` `32K` KV 커널에 직접 융합하고(`1.0156 B/dim`, `2^-9` 오버플로우 가드 및 원자적 `F32` 폴백 포함), `Ollama`와 달리 추론기에서 네트워크를 완전히 제거한 3-평면 에어갭과 외부 크레이트 `0`개 구현을 강제한다.

### C. AI 에이전트 OS, 권한 분리 및 트랜잭션 샌드박스

**AIOS**(COLM '25) [1]는 에이전트 스케줄링·컨텍스트 전환·도구 접근을 OS 추상화로 정립했고, **IsolateGPT**(NDSS '25) [2]는 Hub-and-Spoke 실행 격리로 프롬프트 인젝션의 횡적 확산을 억제하였다. 최근의 **Sandlock**(ASPLOS Workshop '26) [6]은 비특권 리눅스 `Landlock`으로 에이전트 코드를 격리하며, **Yan**('25) [18]은 코딩 에이전트용 트랜잭션 롤백 샌드박스를, **ActPlane**('26) [19]은 eBPF 기반 프로그래밍 가능 정책 집행을 제안하였다. 가장 급진적인 **AgentsOS**('26) [20]는 멀티에이전트를 위해 베어메탈 Rust OS 커널을 새로 작성하였다.

이들 시스템은 보안·스케줄링에 집중하는 대신 두 가지 구조적 공백을 남긴다. `AIOS`, `IsolateGPT`, `Sandlock`, `Yan`, `ActPlane`은 **이종 MoE 추론 엔진 및 GPU/VRAM 자원 관리와 수직 공동 설계되어 있지 않아**, 추론 메모리의 에어갭 분리, `10 ms` `PSI`/VRAM 내분비 양보, `evdev` `< 10 ms` 좌석 선점, 실패 에피소드의 해마·`Layer-39` 무드리프트 수면 증류를 구현할 수 없다. 반대로 `AgentsOS`는 베어메탈 커널을 택해 기존 리눅스 드라이버·Wayland·개발 도구 생태계와의 호환성이 단절된다. DAEHAN v3.6.0은 표준 Ubuntu 24.04.5+ 커널 위에서 기존 리눅스 앱을 `0%` 오버헤드로 유지하면서도 추론·항상성·기억·척수 보안 게이트를 단일 `7-Crate` 아키텍처로 통합한다. 표 II는 `10`개 대표 시스템과 DAEHAN v3.6.0을 `8`개 아키텍처 차원에서 종합 비교한다.

<!-- table: 10대 선행 추론·서빙·에이전트 OS 아키텍처 대비 HPE-BrainOS (DAEHAN v3.6.0) 8차원 심층 비교 | label=표 II. | span=all | note=기호: O(완전 내장), △(부분/외부 결합), X(미지원). 모든 비교는 2026년 기준 공개 논문·아키텍처 사양을 근거로 작성함. -->
| 시스템 (출처) | 이종 MoE + 탄력 VRAM | 회전 KV + `0`-ULP | 온라인 `SPEC` + Lookup | `10 ms PSI` + 2단 수면 | 무드리프트 수면 증류 | `0 std::net` + 0-크레이트 | 무셸 CFG + `Taint`/`evdev` | 2단계 WAL + 레거시 공존 |
|---|---|---|---|---|---|---|---|---|
| **KTransformers** (SOSP '25) [3] | △ (정적 오프로드) | X | △ (외부 결합) | X | X | X (Python/C++) | X | X / O |
| **PowerInfer / -2** (SOSP '24 / MobiCom '25) [10], [11] | △ (정적 핫 뉴런) | X | X | X | X | X | X | X / O |
| **llama.cpp / ik_llama.cpp** [4] | △ (정적 `-ot`) | X (`0`-ULP 없음) | △ (정적 드래프트) | X | X | X (단일 서버) | X | X / O |
| **LLM in a flash / T-MAC** [12], [13] | △ (엣지/LUT 특화) | X | X | X | X | X | X | X / O |
| **vLLM / SGLang** [14], [15] | X (전담 GPU) | X (`Paged` / `Radix`) | △ (서버 투기) | X | X | X | X | X / △ (서버) |
| **vAttention / QuIP#** [16], [8] | △ (GPU VMM) | △ (회전만, `0`-ULP X) | X | X | X | X | X | X / O |
| **Ollama** [17] | △ (타임아웃 언로드) | X | X | X | X | X (단일 데몬) | X | X / O |
| **AIOS / IsolateGPT** [1], [2] | X (추론 분리) | X | X | X | X | △ (유저 허브) | △ (허브 격리) | X / O |
| **Sandlock / Yan / ActPlane** [6], [18], [19] | X (추론 미포함) | X | X | X | X | X | △ (`Landlock`, eBPF) | △ (WAL) / O |
| **AgentsOS** ('26) [20] | X (추론 미포함) | X | X | X | X | △ (자체 커널) | △ (커널 정책) | X / **X (비호환)** |
| **DAEHAN v3.6.0 (제안)** | **O (`64 MiB` 탄력)** | **O (`RHT_INT8`, `Q24.40`)** | **O (`M∈{1,2,4}`, `16K`)** | **O (`P8` / `Sleep`)** | **O (`DHSLEEP1` L39)** | **O (3-평면·`0`크레이트)** | **O (무셸·`0.190 ms`)** | **O (`20.6 ms`·`0%`)** |

---

## VIII. 실기 아키텍처 불변식 및 데스크톱 공존 검증 요약 · 한계 · 결론

### A. 동등 하드웨어 실기 검증 환경 및 아키텍처 불변식 결과

아키텍처 불변식과 데스크톱 공존성은 단일 베어메탈 기준 워크스테이션인 **Ubuntu 24.04.5 LTS reference workstation (NVIDIA GeForce RTX 4070 SUPER 12 GiB VRAM, Intel Core i7-11700K AVX-512, 31 GiB DDR4, 0 B swap, Dedicated NVMe)**에서 동일 `35B-A3B` 하이브리드 MoE 워크로드(`40L×256E`, `30L Gated DeltaNet + 10L GQA`)를 대상으로 검증하였다. 비교 기준선으로 `llama.cpp b13356` (`CUDA 12.8`, `-ot Fit` 및 `Max`, `4K` 문맥)과 이전 세대 `DAEHAN v3.4`(`4K F32` KV)를 동일 하드웨어에 배치하고, 과장 해석을 배제하기 위해 단일 토큰 디코드(`M=1`)와 멀티턴 무손실 투기 디코드(`SPEC`), 콜드/웜 TTFT, 유휴·활성 VRAM, 피크 호스트 RSS, 커널·보안·수면 불변식을 분리 계측하였다. 표 III이 전체 검증 결과를 정리한다.

<!-- table: 동등 하드웨어(RTX 4070 SUPER 12 GiB, i7-11700K AVX-512, 31 GiB DDR4, 0 B swap) 아키텍처 불변식 및 데스크톱 공존 실기 검증 | label=표 III. | span=all | note=M=1 단일 토큰 디코드와 SPEC 멀티턴 코드·에이전트 투기 디코드(100% 무손실 그리디 등가)를 분리 표기함. -->
| 검증 지표 / 아키텍처 불변식 | `llama.cpp Fit` (`4K`) | `llama.cpp Max` (`4K`) | `DAEHAN v3.4` (`4K F32`) | **`DAEHAN v3.6.0` (`32K RHT_INT8`, `8x` ctx)** |
|---|---:|---:|---:|---:|
| **`M=1` 단일 토큰 디코드 (`tok/s`)** | `48.57` | `50.52` | `45.24` | **`44.50` mean (`47.74` max)** |
| **`SPEC` 멀티턴 무손실 투기 (`tok/s`)** | — | — | — | **`106.61–124.86`** (`100%` 그리디 등가) |
| **콜드 `TTFT` / 웜 `32K` `TTFT` (`ms`)** | `742.06` / — | `626.11` / — | `2,085.15` / — | **`1,058.66` / `682.4`** (`8.33x` 가속) |
| **유휴 VRAM 점유 / 여유 (`%`)** | `10,298 MiB` / `12.8%` | `11,432 MiB` / `3.55%` | `3,221 MiB` / `70.4%` | **`3,718 MiB` / `66.4%` (회수 후 `8.98 GiB`)** |
| **활성 피크 VRAM / 최소 여유 (`%`)** | `10,322 MiB` / `12.59%` | `11,456 MiB` / `3.35%` (기아) | `10,325 MiB` / `12.56%` | **`10,374 MiB` / `12.16%` (`>= 12%` 준수)** |
| **피크 호스트 RSS (`MiB`)** | `21,474.8` | `25,524.0` | `22,018.1` | **`15,667.4` (`Fit` `-27.0%`, `Max` `-38.6%`)** |
| **PTX 스필 / 레지스터 / `Q24.40` 결정론** | 미검증 / 비결정 `f32` | 미검증 / 비결정 `f32` | 부분 적용 | **`0 B` 스필 · `<= 128` reg · `0`-ULP (`0..100%`)** |
| **척수 보안 · `evdev` 선점 · 2단계 WAL** | 미지원 | 미지원 | 기본 게이트 | **`100/100` 무셸 차단 · `0.190 ms` · `20.6–31.0 ms`** |
| **수면 통합 (`DHSLEEP1` Layer-39)** | 미지원 | 미지원 | 미지원 | **`0.0` KV/`DeltaNet` 드리프트 · `0.000000` 간섭** |

표 III과 그림 4는 HPE-BrainOS 아키텍처의 네 가지 정량적 귀결을 명확히 보여준다. 첫째, `DAEHAN v3.6.0`은 `llama.cpp`(`4K`) 대비 **`8배` 확장된 `32K` `Planar RHT_INT8` 문맥**과 **`Q24.40` `0`-ULP 결정론**을 상시 유지하면서도 `M=1` 평균 `44.50 tok/s`(최대 `47.74 tok/s`)를 기록하며, 콜드 TTFT는 `v3.4`(`2,085.15 ms`) 대비 `1.97배` 단축된 `1,058.66 ms`로 개선되었다. 멀티턴 에이전트 작업에서는 온라인 `M ∈ {1,2,4}` 투기와 `16K PromptLookup` + `1L MTP`가 작동해 **`106.61–124.86 tok/s`**의 무손실 유효 처리량과 `682.4 ms`(`8.33x`)의 웜 `32K` TTFT를 달성한다.

둘째, **데스크톱 VRAM 공존성의 구조적 우위**다. `llama.cpp Max`는 활성 최소 여유 VRAM을 `412 MiB`(`3.35%`)까지 고갈시켜 그래픽 기아를 일으키고, `Fit` 역시 유휴 상태에 `10,298 MiB`를 고정 점유해 여유가 `12.8%`에 불과하다. 반면 `DAEHAN v3.6.0`은 활성 중 `min_free 1,494 MiB`(`12.16% >= 12%`) 바닥을 지키면서 유휴 시 `64 MiB` 탄력 청크 반납으로 **`66.4%` 여유(완전 회수 후 `8.98 GiB`)**를 OS에 반환한다.

셋째, `ReadOnlyFileMmap` 웜 예산과 페이지 정렬 `posix_fadvise` 덕분에 피크 호스트 RSS가 **`15,667.4 MiB`(`15.30 GiB`)**로 억제되어 `Fit` 대비 **`-27.0%`**, `Max` 대비 **`-38.6%`** 낮은 메모리 발자국으로 `0 B` 스왑 워크스테이션에서도 IDE·브라우저·컨테이너와 안전하게 공존한다. 넷째, `0 B` PTX 스필(`<= 128` reg), `0.190 ms` `evdev` 인간 선점, `20.6–31.0 ms` 2단계 WAL 롤백, `DHSLEEP1` `0.0` 드리프트 및 `100/100` 무셸 적대 차단이 모두 단일 `7-Crate` 바이너리 위에서 동시 충족된다.

```figure
label: "Fig. 4."
caption: "동등 하드웨어(RTX 4070 SUPER 12 GiB, i7-11700K AVX-512, 31 GiB DDR4, 0 B swap) 실기 공존 검증 비교. (a) M=1 단일 토큰 vs DAEHAN v3.6.0 SPEC 무손실 처리량(tok/s). (b) 유휴 여유 VRAM 및 활성 최소 여유 VRAM 비율(%). (c) 피크 호스트 RSS(GiB, 낮을수록 우수)."
span: all
height: 226
panels:
  - type: bar
    title: "디코드 처리량 (tok/s)"
    y_label: "tok/s"
    categories: ["Fit", "Max", "v3.4", "v3.6", "SPEC"]
    series:
      - name: "Decode"
        values: [48.6, 50.5, 45.2, 44.5, 124.9]
  - type: bar
    title: "유휴 / 활성 최소 여유 VRAM (%)"
    y_label: "Free (%)"
    categories: ["Max", "Fit", "v3.4", "v3.6"]
    series:
      - name: "Idle Free"
        values: [3.6, 12.8, 70.4, 66.4]
      - name: "Active Min"
        values: [3.4, 12.6, 12.6, 12.2]
  - type: bar
    title: "피크 호스트 RSS (GiB)"
    y_label: "RSS (GiB)"
    categories: ["Max", "v3.4", "Fit", "v3.6"]
    series:
      - name: "Peak RSS"
        values: [24.9, 21.5, 21.0, 15.3]
```

그림 4가 요약하듯 단일 토큰 속도(`M=1`)만을 극대화하기 위해 VRAM을 `96.65%`까지 소진하고 호스트 RAM을 `25 GiB` 가까이 점유하는 전략(`Max`)은 상시 OS 런타임으로 성립하지 않는다. HPE-BrainOS는 `20.5B PLE` `O_DIRECT <= 2 GiB` 경로(`124.60 tok/s` `SPEC`)를 포함한 컴포저블 확장성을 유지하면서도, `Planar RHT_INT8` `32K` KV와 `64 MiB` 탄력 청크·`ReadOnlyFileMmap` 웜 예산·`Q24.40` 결정론을 결합해 **성능·공존성·재현성·보안의 파레토 프런티어**를 동시에 달성한다. 나아가 단일 바이너리 폴백 사다리 덕분에 GPU가 없는 호스트에서도 `NativeCpuSimd`와 `VolatileRamOnly` 경로로 동일 계약이 유지된다.

### B. 운영 경계 및 타당도 한계 (Operational Boundaries)

```warning
title: 실측 해석 규약 (M=1 대 SPEC) 및 베어메탈 대 WSL2 운영 경계
1) DAEHAN v3.6.0의 M=1 단일 토큰 속도(평균 44.50 tok/s, 최대 47.74 tok/s)는 8배 확장된 32K Planar RHT_INT8 문맥과 Q24.40 0-ULP 결정론이 상시 활성화된 기준선이며, 106.61–124.86 tok/s는 온라인 비용비 투기(M ∈ {1,2,4}) + 16K PromptLookup + 1L MTP가 작동하는 멀티턴 에이전트 구간의 100% 무손실 그리디 등가 실측치다. 두 수치는 별도 디코드 경로이므로 항상 분리 해석해야 한다.
2) 티어드 O_DIRECT 해마의 원시 NVMe 파티션·Btrfs FS_NOCOW_FL 검증, 2단계 GPU 수면(P8/DeepSleep), 및 물리 evdev 0.190 ms 선점은 Ubuntu 24.04.5+ 베어메탈 커널에 의존한다. WSL2 등 가상화 커널에서는 물리 PMU·원시 파티션·FS_NOCOW_FL이 제한되므로, DAEHAN은 해마를 VolatileRamOnly로, 디스플레이를 Headless []로 Fail-Closed 폴백하여 데이터 손상과 블라인드 조작을 방지한다.
```

아울러 본 아키텍처는 단일 사용자 로컬 워크스테이션의 데스크톱 공존과 자율 에이전트 주권에 초점을 맞추었으므로, 수백 명 동시 접속을 처리하는 다중 노드 데이터센터 연속 배칭(Continuous Batching)은 명시적 비목표(Non-Goal)로 둔다. 또한 `DHSLEEP1` 수면 통합은 기존 KV/`DeltaNet` 드리프트 `0.0`을 지키기 위해 `Layer-39` 잔차 경로로 범위를 한정하므로, 기반 사전학습 지식 자체를 전면 재훈련하는 용도가 아닌 운영 에피소드·오류 회피 적응에 적합하다.

### C. 결 론 (Conclusion)

본 논문은 GPU 추론 서버와 자유 셸 래퍼의 네 가지 구조적 균열을 넘어, 표준 Ubuntu 24.04.5+ 리눅스 위에서 기존 응용 생태계와 `0%` 정상 상태 오버헤드로 공존하는 **HPE-BrainOS (DAEHAN v3.6.0)** 시스템 아키텍처를 제시하였다. 외부 크레이트 `0`개와 `5/7` `#![forbid(unsafe_code)]`로 구축한 4계층 `7-Crate` 단방향 DAG와 3-평면 에어갭 토폴로지는 네트워크 인그레스(`daehanctl`), `0 std::net` 이종 추론·항상성·기억(`daehand`), 그리고 무셸 척수 반사 게이트(`daehan-gated`)를 명확한 신뢰·시간 척도 경계로 분리한다.

단일 통합 `W4` `UnifiedComposableEngine`은 `Planar RHT_INT8` `32K` KV(`1.0156 B/dim`, `-74.6%`), `Q24.40` `0`-ULP 교차 계층 결정론, `0`-Spill(`<= 128`-reg) Fused PTX, 온라인 비용비 `M ∈ {1,2,4}` 투기, `10 ms` Lyapunov 내분비 제어, `64 MiB` 탄력 VRAM 반납, 2단계 GPU 수면, 티어드 `O_DIRECT` 해마, `DHSLEEP1` Layer-39 무드리프트 수면 통합, `0.190 ms` `evdev` 인간 선점 및 `20.6–31.0 ms` 2단계 `TxJournal` WAL을 하나의 폐루프로 통합하였다. 동등 하드웨어 실기 검증은 `8배` 긴 `32K` 문맥과 엄격한 보안·결정론 계약 하에서도 `106.61–124.86 tok/s` 무손실 투기, `682.4 ms`(`8.33x`) 웜 TTFT, `66.4%` 유휴 여유 VRAM(`8.98 GiB` 회수 후) 및 `-27.0%`에서 `-38.6%`에 달하는 피크 호스트 RSS 절감이 동시에 달성 가능함을 입증하였다.

## 참고문헌 (References)

[1] K. Mei et al., "AIOS: LLM Agent Operating System," in *Proc. Conf. on Language Modeling (COLM)*, 2025. (arXiv:2403.16971)

[2] Y. Wu, F. Roesner, T. Kohno, N. Zhang, and U. Iqbal, "IsolateGPT: An Execution Isolation Architecture for LLM-Based Agentic Systems," in *Proc. Network and Distributed System Security Symp. (NDSS)*, 2025. (arXiv:2403.04960)

[3] H. Chen et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," in *Proc. ACM SOSP*, 2025. doi:10.1145/3731569.3764843

[4] G. Gerganov et al., "llama.cpp & ik_llama.cpp: LLM Inference in C/C++ with Hybrid CPU/GPU Offloading," 2023–2026. [Online]. Available: https://github.com/ggml-org/llama.cpp

[5] Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," in *Proc. ICML*, pp. 19274–19286, 2023. (arXiv:2211.17192)

[6] C. Wang and Y. Zheng, "Sandlock: Confining AI Agent Code with Unprivileged Linux Primitives," *ASPLOS Agentic OS Workshop*, 2026. (arXiv:2605.26298)

[7] S. Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule," in *Proc. ICLR*, 2025. (arXiv:2412.06464)

[8] A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa, "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks," in *Proc. ICML*, 2024. (arXiv:2402.04396)

[9] Z. Liu et al., "SpinQuant: LLM Quantization with Learned Rotations," in *Proc. ICLR*, 2025. (arXiv:2405.16406)

[10] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," in *Proc. ACM SOSP*, 2024. (arXiv:2312.12456)

[11] Z. Xue et al., "PowerInfer-2: Fast Large Language Model Inference on a Smartphone," in *Proc. ACM MobiCom*, 2025. (arXiv:2406.06282)

[12] K. Alizadeh et al., "LLM in a flash: Efficient Large Language Model Inference with Limited Memory," in *Proc. ACL*, 2024. (arXiv:2312.11514)

[13] J. Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," in *Proc. ACM EuroSys*, 2025. (arXiv:2407.00088)

[14] W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)," in *Proc. ACM SOSP*, 2023. (arXiv:2309.06180)

[15] L. Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," in *Proc. NeurIPS*, 2024. (arXiv:2312.07104)

[16] R. Prabhu, A. Nayak, J. Mohan, R. Ramjee, and A. Panwar, "vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention," in *Proc. ACM ASPLOS*, 2025. (arXiv:2405.04437)

[17] Ollama Authors, "Ollama: Local Large Language Model Runtime and Model Packaging," 2023–2026. [Online]. Available: https://github.com/ollama/ollama

[18] B. Yan, "Fault-Tolerant Sandboxing for AI Coding Agents: A Transactional Approach to Safe Autonomous Execution," arXiv:2512.12806, 2025.

[19] Y. Zheng et al., "ActPlane: Programmable OS-Level Policy Enforcement for Agent Harnesses," arXiv:2606.25189, 2026.

[20] H. Qu, W. Zhang, Y. Zhou, L. Li, and S. Ma, "AgentsOS: A Bare-Metal Rust OS Kernel for Multi-Agent Systems," arXiv:2612.15688, 2026.
