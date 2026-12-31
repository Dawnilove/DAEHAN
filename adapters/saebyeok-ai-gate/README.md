<!-- SPDX-License-Identifier: Apache-2.0 -->
# `saebyeok-ai-gate`

순수 CPU 전용 `10.0 Hz` (`100.0 ms`) `/saebyeok/ai_gate/heartbeat` 독립 데몬(라이브 `/robot/*` 안전 토픽은 명시적 `--allow-live-safety-topic` 플래그가 없으면 종료 코드 `78`로 Fail-Closed 거부) 및 `chrony` (`< 10.0 ms`) 시계 동기화 가드 패키지다. 본 패키지는 코어 추론 런타임과 정적·동적 링크나 소스 공유가 전혀 없는 독립 `Apache-2.0` 프로세스로 동작한다.

## 핵심 불변식

1. **GPU/ML 무의존성**: 외부 의존성 `0`개(Python 표준 라이브러리 전용, ROS 2 환경에서는 런타임 `rclpy` 및 설정된 하트비트 메시지 패키지 선택적 바인딩). 기동 시 `/proc/self/maps` 및 로드된 모듈을 자가 검증하여 GPU 드라이버/런타임 매핑이 1줄이라도 존재하면 즉시 기동을 거부한다.
2. **`10.0 Hz` 단조 하트비트**: `time.monotonic_ns()` 절대 데드라인 기반으로 `100.0 ms` 주기마다 단조 증가 `seq`(`uint32`)와 `source_id="ai_gate"` 하트비트를 발행한다.
3. **LLM 장애 격리**: `AtomicBool(gate_core_healthy)`와 `AtomicBool(llm_engine_healthy)`를 물리적으로 분리하여 상주 LLM 추론 엔진 OOM·재시작·타임아웃 중에도 10 Hz 하트비트를 중단 없이 유지한다.
4. **시계 동기화 하드 게이트 (`< 10.0 ms`)**: `chronyc -c tracking` CSV에서 `Stratum in 1..10`, `Leap status != Not synchronised`, `(|offset| + root_dispersion) * 1000 < 10.0 ms`를 `ExecStartPre` 및 60초 백그라운드 감시 스레드에서 비차단으로 검증한다.

## 실행 및 검증

```bash
# 단위 시험 실행
pytest -v adapters/saebyeok-ai-gate/tests/test_ai_gate.py

# 시계 동기화 하드 게이트 단독 점검
python3 adapters/saebyeok-ai-gate/check_chrony_gate.py --max-bound-ms 10.0

# 비-ROS 환경 20틱 드라이런
python3 -m saebyeok_ai_gate.heartbeat_daemon --transport null --max-ticks 20
```
