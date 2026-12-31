# 12. 원격 노트북 보안 연결 가이드 (SAEBYEOK M2)

> **결론**: 데스크톱 `새벽` 게이트웨이는 오직 `127.0.0.1:18080`에만 바인딩하고, 원격 노트북은 **Tailscale Serve HTTPS (`:443`)**와 **기기별 `sbt_` Bearer 토큰(4비트 RBAC + SHA-256 해시 저장)**으로만 접속한다. 외부 포트 개방과 Tailscale Funnel은 영구 금지한다.

---

## 1. 데스크톱(`새벽`) 초기 보안 설정

> [!WARNING]
> 발급된 `sbt_` 평문 토큰과 `health_hmac.key`는 커밋·메모·채팅 로그에 절대 기록하지 않는다. 환경변수 또는 `0600` 로컬 파일로만 보관한다.

1. **기기별 토큰 발급 (최소 권한 분리)**:
   - 노트북 코딩 에이전트에는 `infer`(`ROLE_INFER | ROLE_READ`, `0x03`)만 발급한다.
   - 관리 작업(모델 로드/언로드, 토큰 폐기)은 별도의 `admin`(`ROLE_ADMIN | ROLE_READ`, `0x06`) 토큰으로 분리한다.
   ```bash
   # 1) 노트북 추론 전용 토큰 (평문은 1회만 출력됨)
   cargo run --release -p saebyeokctl -- token issue \
     --store ~/.local/state/saebyeok/tokens.json \
     --device win-laptop-orca \
     --roles infer \
     --ttl-days 90

   # 2) 데스크톱 관리 전용 토큰
   cargo run --release -p saebyeokctl -- token issue \
     --store ~/.local/state/saebyeok/tokens.json \
     --device desktop-admin \
     --roles admin
   ```

2. **`models.toml` SHA-256 핀 작성 (`POST /v1/models/load` 화이트리스트)**:
   ```bash
   sha256sum /models/qwen4-35b-a3b/model.dhslab
   ```
   ```toml
   # ~/.config/saebyeok/models.toml
   [[models]]
   id = "qwen4-35b-a3b"
   path = "/models/qwen4-35b-a3b"
   manifest_file = "model.dhslab"
   sha256 = "<64자리_소문자_SHA256_해시>"
   ```

3. **게이트웨이 기동 (`127.0.0.1:18080` 단독 바인딩 + 5중 원격 보안 활성화)**:
   ```bash
   TAILNET_FQDN="$(tailscale status --self --json | python3 -c "import sys,json; print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))")"

   cargo run --release -p saebyeokctl -- serve-openai \
     --bind 127.0.0.1:18080 \
     --allowed-host "${TAILNET_FQDN}" \
     --allowed-host "${TAILNET_FQDN}:443" \
     --token-store ~/.local/state/saebyeok/tokens.json \
     --models-toml ~/.config/saebyeok/models.toml \
     --health-hmac-key ~/.local/state/saebyeok/health_hmac.key \
     --model-dir /models/qwen4-35b-a3b
   ```

4. **Tailscale Serve HTTPS 활성화 및 Funnel OFF 검증**:
   ```bash
   # 사전 확인 (드라이런)
   ./scripts/setup_tailscale_serve.sh --dry-run

   # 적용 (HTTPS :443 -> http://127.0.0.1:18080, Funnel OFF 자동 검사)
   sudo ./scripts/setup_tailscale_serve.sh --port 18080

   # 상태 점검
   ./scripts/setup_tailscale_serve.sh --status
   ```

---

## 2. 노트북(Windows / macOS / Linux) 원격 진단

1. **환경변수 설정 (평문 토큰 하드코딩 금지)**:
   - PowerShell (Windows):
     ```powershell
     $env:SAEBYEOK_TOKEN = "sbt_<8hex>_<64hex>"
     $env:SAEBYEOK_HEALTH_HMAC_KEY = "<64hex_from_health_hmac.key>"
     ```
   - bash / zsh (Linux / macOS):
     ```bash
     export SAEBYEOK_TOKEN="sbt_<8hex>_<64hex>"
     export SAEBYEOK_HEALTH_HMAC_KEY="<64hex_from_health_hmac.key>"
     ```

2. **10항목 원격 보안·생존·준비 진단 실행**:
   ```bash
   python3 scripts/saebyeok_doctor_remote.py \
     --url "https://<TAILNET_FQDN>" \
     --check-rbac
   ```
   - 모든 항목이 `PASS`인지 확인한다:
     - `healthz_alive`: 무인증 `< 5 ms` 생존 응답
     - `healthz_hmac`: 도메인 분리 `HMAC-SHA256` 정체 증명 일치
     - `unauth_readyz_blocked`: 무인증 `401` Fail-Closed 차단
     - `readyz_authenticated`: 인증 `200 OK` 및 모델 준비 상태 확인
     - `origin_header_guard` / `host_header_guard`: 교차 출처(`403`) 및 변조 Host(`421`) 차단
     - `shutdown_removed`: `POST /v1/shutdown` `404` 확인
     - `rbac_separation`: `INFER` 토큰의 `POST /v1/models/unload` `403` 차단 확인

---

## 3. 비상용(Break-Glass) OpenSSH `-L` 터널

Tailscale 컨트롤 플레인 점검 시에만 로컬 루프백 포워딩을 사용한다.

```powershell
ssh -N -T `
  -o BatchMode=yes `
  -o ExitOnForwardFailure=yes `
  -o ForwardAgent=no `
  -o ForwardX11=no `
  -o ServerAliveInterval=15 `
  -L 127.0.0.1:18080:127.0.0.1:18080 `
  saebyeok-lan
```

터널 연결 후 동일 진단 명령으로 확인한다:
```bash
python3 scripts/saebyeok_doctor_remote.py --url http://127.0.0.1:18080 --check-rbac
```

---

## 4. 토큰 목록 조회 및 긴급 즉시 폐기

노트북 분실 또는 토큰 유출 의심 시 즉시 해당 `token_id`(8자리 hex)를 폐기한다.

1. **로컬 CLI 폐기**:
   ```bash
   cargo run --release -p saebyeokctl -- token list --store ~/.local/state/saebyeok/tokens.json
   cargo run --release -p saebyeokctl -- token revoke --store ~/.local/state/saebyeok/tokens.json --id <8hex>
   ```
2. **원격 `ADMIN` 토큰으로 즉시 폐기**:
   ```bash
   curl -sS -X POST "https://<TAILNET_FQDN>/v1/admin/tokens/<8hex>/revoke" \
     -H "Authorization: Bearer ${SAEBYEOK_ADMIN_TOKEN}"
   ```

---

## 5. 오류 코드 대응표

| HTTP 코드 | `error.code` | 원인 및 조치 |
| :---: | :--- | :--- |
| `400` | `query_token_forbidden` / `invalid_nonce` | URL 쿼리에 토큰을 넣었거나 `/healthz?n=` nonce 형식(32~64 hex) 오류 |
| `401` | `auth_missing` / `auth_invalid` / `token_revoked` | 토큰 누락·불일치·폐기됨 → `Authorization: Bearer sbt_...` 재확인 |
| `403` | `insufficient_scope` / `origin_not_allowed` / `model_not_allowlisted` / `model_sha256_mismatch` | 4비트 RBAC 권한 부족, 허용 외 출처, 또는 `models.toml` 핀 불일치 |
| `411` | `transfer_encoding_rejected` | `Transfer-Encoding: chunked` 금지 → 명시적 `Content-Length` 사용 |
| `421` | `misdirected_host` | `Host` 헤더가 `--allowed-host` 목록에 없음 |
| `429` | `auth_rate_limited` | 무효 인증 반복으로 쓰로틀됨 (`Retry-After` 대기; 정상 유효 토큰은 Self-DoS 없이 즉시 통과) |
| `503` | `backend_unhealthy` / `model_unloaded` | 백엔드 또는 모델 미준비 상태 (`/readyz` `reason` 필드 확인) |
