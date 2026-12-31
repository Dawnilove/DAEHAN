// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-CDN, zero-bundler embedded `/ui` dashboard (`대한-새벽 (DAEHAN-SAEBYEOK)`) for
//! `saebyeokctl serve-openai` (`#![forbid(unsafe_code)]`, `0` external crates, strict CSP,
//! JS volatile-memory-only Bearer token input, `AbortController` cancel, live VRAM/ROS2 badges).

use std::io::Write;
use std::net::TcpStream;

/// Strict Content-Security-Policy disallowing all external origins, inline scripts, and framing.
pub const STRICT_WEBUI_CSP: &str =
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// Embedded semantic HTML shell (`crates/saebyeokctl/assets/ui.html`).
pub const UI_HTML: &str = include_str!("../assets/ui.html");

/// Embedded self-hosted stylesheet (`/ui/app.css`, zero external fonts or CDNs).
pub const UI_CSS: &str = r#":root {
  color-scheme: dark;
  --bg: #0d1117;
  --panel: #161b22;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #2f81f7;
  --ok: #238636;
  --warn: #9e6a03;
  --err: #da3633;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 20px;
  background: var(--bg);
  color: var(--text);
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.5;
}
.topbar, .auth-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 14px 18px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  margin-bottom: 14px;
}
.auth-bar { justify-content: flex-start; }
.auth-bar input[type="password"] { flex: 1 1 260px; max-width: 420px; }
.brand { display: flex; align-items: center; gap: 10px; }
.brand h1 { font-size: 1.1rem; margin: 0; }
.brand-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); }
.port-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8rem;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--border);
  color: var(--muted);
}
.status-group { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.badge {
  font-size: 0.78rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
}
.badge-pending { background: #30363d; color: var(--text); }
.badge-ok { background: var(--ok); color: #ffffff; }
.badge-warn { background: var(--warn); color: #ffffff; }
.badge-err { background: var(--err); color: #ffffff; }
.meta-text { font-size: 0.85rem; color: var(--muted); }
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 16px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
}
.card-wide { grid-column: 1 / -1; }
.card h2 { font-size: 0.98rem; margin: 0 0 12px 0; }
.card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.card-head h2 { margin: 0; }
.kv-list {
  display: grid;
  grid-template-columns: 115px 1fr;
  gap: 8px 12px;
  margin: 0;
  font-size: 0.9rem;
}
.kv-list dt { color: var(--muted); }
.kv-list dd { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-word; }
.model-list { list-style: none; padding: 0; margin: 8px 0 0 0; }
.model-list li {
  padding: 6px 10px;
  border: 1px solid var(--border);
  border-radius: 6px;
  margin-bottom: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.85rem;
}
.form-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.form-stack { display: flex; flex-direction: column; gap: 8px; margin-bottom: 12px; }
input[type="text"], input[type="password"], input[type="number"], select, textarea {
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 7px 10px;
  font-size: 0.9rem;
}
input[type="number"] { width: 92px; }
textarea { resize: vertical; font-family: inherit; }
.checkbox-label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
.actions-row { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
.btn {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 14px;
  font-size: 0.88rem;
  cursor: pointer;
  color: var(--text);
  background: #21262d;
}
.btn-primary { background: var(--accent); border-color: var(--accent); color: #ffffff; font-weight: 600; }
.btn-danger { background: var(--err); border-color: var(--err); color: #ffffff; font-weight: 600; }
.btn:disabled { opacity: 0.55; cursor: not-allowed; }
.output-box {
  margin: 0;
  padding: 12px;
  min-height: 120px;
  max-height: 360px;
  overflow: auto;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.88rem;
}
"#;

/// Embedded self-hosted controller script (`/ui/app.js`, strict DOM `textContent` updates only,
/// volatile JS closure token storage with zero WebStorage/URL usage, and `AbortController` cancel).
pub const UI_JS: &str = r#"(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  let volatileBearerToken = "";
  let activeAbortController = null;

  function buildAuthHeaders(extra) {
    const hdrs = Object.assign({}, extra || {});
    if (volatileBearerToken.length > 0) {
      hdrs["Authorization"] = "Bearer " + volatileBearerToken;
    }
    return hdrs;
  }

  function applyTokenFromInput() {
    const inputEl = byId("token-input");
    const statusEl = byId("token-status");
    const raw = (inputEl.value || "").trim();
    volatileBearerToken = raw;
    inputEl.value = "";
    if (volatileBearerToken.length > 0) {
      statusEl.textContent = "메모리 활성 (" + volatileBearerToken.length + "자 · 디스크 미저장)";
    } else {
      statusEl.textContent = "토큰 미설정";
    }
    refreshAll();
  }

  function clearVolatileToken() {
    volatileBearerToken = "";
    byId("token-input").value = "";
    byId("token-status").textContent = "메모리에서 삭제됨";
    refreshAll();
  }

  async function refreshHealth() {
    const badge = byId("health-badge");
    const latencyEl = byId("health-latency");
    const detailEl = byId("health-detail");
    const t0 = performance.now();
    try {
      const target = volatileBearerToken.length > 0 ? "/v1/health" : "/healthz";
      const res = await fetch(target, {
        method: "GET",
        headers: buildAuthHeaders(),
        cache: "no-store"
      });
      const elapsed = (performance.now() - t0).toFixed(1);
      const body = await res.text();
      latencyEl.textContent = elapsed + " ms";
      detailEl.textContent = "HTTP " + res.status + " " + body;
      if (res.ok) {
        badge.textContent = "게이트웨이 정상";
        badge.className = "badge badge-ok";
      } else if (res.status === 401 || res.status === 403) {
        badge.textContent = "인증 필요 (" + res.status + ")";
        badge.className = "badge badge-warn";
      } else {
        badge.textContent = "비정상 (" + res.status + ")";
        badge.className = "badge badge-err";
      }
    } catch (err) {
      badge.textContent = "연결 실패";
      badge.className = "badge badge-err";
      detailEl.textContent = String(err);
    }
  }

  async function refreshRuntimeStatus() {
    const badge = byId("vram-badge");
    const detailEl = byId("runtime-detail");
    try {
      const res = await fetch("/v1/runtime/status", {
        method: "GET",
        headers: buildAuthHeaders(),
        cache: "no-store"
      });
      if (res.status === 401 || res.status === 403) {
        badge.textContent = "VRAM 인증 필요";
        badge.className = "badge badge-warn";
        detailEl.textContent = "Bearer 토큰 입력 후 조회 가능 (HTTP " + res.status + ")";
        return;
      }
      if (!res.ok) {
        badge.textContent = "VRAM 사용 불가";
        badge.className = "badge badge-pending";
        detailEl.textContent = "사용 불가 (HTTP " + res.status + ")";
        return;
      }
      const data = await res.json();
      const state = String(data.runtime_state || "UNKNOWN");
      const freeMib = typeof data.vram_free_mib === "number" ? data.vram_free_mib.toFixed(0) : "--";
      const totMib = typeof data.vram_total_mib === "number" ? data.vram_total_mib.toFixed(0) : "--";
      const leases = Number(data.active_leases_count || 0);
      badge.textContent = "VRAM " + freeMib + "/" + totMib + " MiB (Lease " + leases + ")";
      badge.className = leases > 0 ? "badge badge-warn" : "badge badge-ok";
      detailEl.textContent =
        "state=" + state + " free=" + freeMib + "MiB total=" + totMib +
        "MiB vq_chunks=" + String(data.vq_active_chunks ?? 0) +
        " leases=" + leases + " (" + String(data.leased_mib ?? 0) + "MiB)";
    } catch (err) {
      badge.textContent = "VRAM 오류";
      badge.className = "badge badge-err";
      detailEl.textContent = "조회 실패: " + String(err);
    }
  }

  async function refreshRos2State() {
    const badge = byId("ros2-badge");
    const detailEl = byId("ros2-detail");
    try {
      const res = await fetch("/v1/ros2/state", {
        method: "GET",
        headers: buildAuthHeaders(),
        cache: "no-store"
      });
      if (res.status === 401 || res.status === 403) {
        badge.textContent = "ROS2 인증 필요";
        badge.className = "badge badge-warn";
        detailEl.textContent = "Bearer 토큰 입력 후 조회 가능 (HTTP " + res.status + ")";
        return;
      }
      if (res.status === 503) {
        badge.textContent = "ROS2 미기동";
        badge.className = "badge badge-pending";
        detailEl.textContent = "리더 미기동 (503 ros2_reader_unavailable)";
        return;
      }
      if (!res.ok) {
        badge.textContent = "ROS2 오류 (" + res.status + ")";
        badge.className = "badge badge-err";
        detailEl.textContent = "HTTP " + res.status;
        return;
      }
      const data = await res.json();
      const dom = data.domain_id !== undefined ? "domain=" + String(data.domain_id) : "활성";
      badge.textContent = "ROS2 정상 (" + dom + ")";
      badge.className = "badge badge-ok";
      detailEl.textContent = JSON.stringify(data).slice(0, 240);
    } catch (err) {
      badge.textContent = "ROS2 연결 실패";
      badge.className = "badge badge-err";
      detailEl.textContent = String(err);
    }
  }

  async function refreshModels() {
    const listEl = byId("models-list");
    const emptyEl = byId("models-empty");
    const selectEl = byId("model-select");
    try {
      const res = await fetch("/v1/models", {
        method: "GET",
        headers: buildAuthHeaders(),
        cache: "no-store"
      });
      if (res.status === 401 || res.status === 403) {
        emptyEl.textContent = "모델 조회에 READ 권한 Bearer 토큰이 필요합니다.";
        return;
      }
      const data = await res.json();
      const models = Array.isArray(data.data) ? data.data : [];
      listEl.replaceChildren();
      selectEl.replaceChildren();
      if (models.length === 0) {
        emptyEl.textContent = "적재된 모델이 없습니다.";
        const opt = document.createElement("option");
        opt.value = "daehan-saebyeok";
        opt.textContent = "daehan-saebyeok";
        selectEl.appendChild(opt);
        return;
      }
      emptyEl.textContent = "총 " + models.length + "개 모델 활성";
      for (const m of models) {
        const id = String(m.id || "daehan-saebyeok");
        const quant = m.quantization ? " [" + String(m.quantization) + "]" : "";
        const li = document.createElement("li");
        li.textContent = id + quant;
        listEl.appendChild(li);

        const opt = document.createElement("option");
        opt.value = id;
        opt.textContent = id;
        selectEl.appendChild(opt);
      }
    } catch (err) {
      emptyEl.textContent = "모델 조회 오류: " + String(err);
    }
  }

  function refreshAll() {
    refreshHealth();
    refreshRuntimeStatus();
    refreshRos2State();
    refreshModels();
  }

  function abortActiveChat() {
    if (activeAbortController) {
      activeAbortController.abort();
    }
  }

  async function runChatTest() {
    const sendBtn = byId("btn-send-chat");
    const stopBtn = byId("btn-stop-chat");
    const outEl = byId("chat-output");
    const metricsEl = byId("chat-metrics");
    const model = byId("model-select").value || "daehan-saebyeok";
    const sys = byId("system-input").value.trim();
    const prompt = byId("prompt-input").value;
    const maxTokens = Number.parseInt(byId("max-tokens-input").value, 10) || 128;
    const temperature = Number.parseFloat(byId("temp-input").value) || 0.0;
    const stream = Boolean(byId("stream-toggle").checked);

    if (!prompt.trim()) {
      outEl.textContent = "프롬프트를 입력하세요.";
      return;
    }

    const messages = [];
    if (sys) {
      messages.push({ role: "system", content: sys });
    }
    messages.push({ role: "user", content: prompt });

    activeAbortController = new AbortController();
    sendBtn.disabled = true;
    stopBtn.disabled = false;
    outEl.textContent = "";
    metricsEl.textContent = "요청 전송 중...";
    const t0 = performance.now();

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: buildAuthHeaders({ "Content-Type": "application/json" }),
        signal: activeAbortController.signal,
        body: JSON.stringify({
          model,
          messages,
          max_tokens: maxTokens,
          temperature,
          stream
        })
      });

      if (!res.ok) {
        const errText = await res.text();
        outEl.textContent = "HTTP " + res.status + ": " + errText;
        metricsEl.textContent = "오류 (" + res.status + ")";
        return;
      }

      if (!stream || !res.body) {
        const json = await res.json();
        const msg = (((json.choices || [])[0] || {}).message || {}).content || "";
        outEl.textContent = msg;
        const ms = (performance.now() - t0).toFixed(1);
        metricsEl.textContent = "완료 (" + ms + " ms)";
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let events = 0;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const parsed = JSON.parse(payload);
            if (parsed.error) {
              const emsg = parsed.error.message || JSON.stringify(parsed.error);
              outEl.textContent += "\n[스트림 오류] " + String(emsg);
              metricsEl.textContent = "스트림 오류";
              continue;
            }
            const deltaObj = ((parsed.choices || [])[0] || {}).delta || {};
            const delta = deltaObj.content;
            if (typeof delta === "string" && delta.length > 0) {
              outEl.textContent += delta;
              events += 1;
            }
          } catch (_) {}
        }
      }
      const elapsedSec = Math.max((performance.now() - t0) / 1000, 0.001);
      metricsEl.textContent =
        "완료 (" + (elapsedSec * 1000).toFixed(0) + " ms, " + events + " SSE events)";
    } catch (err) {
      if (err && err.name === "AbortError") {
        metricsEl.textContent = "사용자 중단됨 (<50ms 서버 취소 전파)";
      } else {
        outEl.textContent = "요청 실패: " + String(err);
        metricsEl.textContent = "실패";
      }
    } finally {
      activeAbortController = null;
      sendBtn.disabled = false;
      stopBtn.disabled = true;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const hostEl = byId("host-pill");
    if (hostEl && window.location && window.location.host) {
      hostEl.textContent = window.location.host;
    }
    byId("btn-refresh-status").addEventListener("click", refreshAll);
    byId("btn-refresh-models").addEventListener("click", refreshModels);
    byId("btn-apply-token").addEventListener("click", applyTokenFromInput);
    byId("btn-clear-token").addEventListener("click", clearVolatileToken);
    byId("btn-send-chat").addEventListener("click", runChatTest);
    byId("btn-stop-chat").addEventListener("click", abortActiveChat);
    byId("btn-clear-chat").addEventListener("click", () => {
      byId("chat-output").textContent = "";
      byId("chat-metrics").textContent = "대기 중";
    });
    refreshAll();
  });
})();
"#;

fn write_webui_response(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let bytes = body.as_bytes();
    let header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Security-Policy: {STRICT_WEBUI_CSP}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         X-Frame-Options: DENY\r\n\
         Referrer-Policy: no-referrer\r\n\
         Cache-Control: no-store\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

/// Serves `/ui`, `/ui/`, `/ui/app.css`, and `/ui/app.js` with strict CSP and zero external assets.
pub fn try_handle_webui_route(
    stream: &mut TcpStream,
    method: &str,
    path: &str,
) -> std::io::Result<bool> {
    match path {
        "/ui" | "/ui/" => {
            if method != "GET" {
                write_webui_response(
                    stream,
                    405,
                    "Method Not Allowed",
                    "application/json; charset=utf-8",
                    "{\"error\":{\"message\":\"method not allowed for /ui\"}}",
                )?;
                return Ok(true);
            }
            write_webui_response(stream, 200, "OK", "text/html; charset=utf-8", UI_HTML)?;
            Ok(true)
        }
        "/ui/app.css" => {
            if method != "GET" {
                write_webui_response(
                    stream,
                    405,
                    "Method Not Allowed",
                    "application/json; charset=utf-8",
                    "{\"error\":{\"message\":\"method not allowed\"}}",
                )?;
                return Ok(true);
            }
            write_webui_response(stream, 200, "OK", "text/css; charset=utf-8", UI_CSS)?;
            Ok(true)
        }
        "/ui/app.js" => {
            if method != "GET" {
                write_webui_response(
                    stream,
                    405,
                    "Method Not Allowed",
                    "application/json; charset=utf-8",
                    "{\"error\":{\"message\":\"method not allowed\"}}",
                )?;
                return Ok(true);
            }
            write_webui_response(
                stream,
                200,
                "OK",
                "application/javascript; charset=utf-8",
                UI_JS,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webui_assets_enforce_brand_csp_abort_controller_and_zero_persistent_token_storage() {
        for (name, asset) in [("ui.html", UI_HTML), ("app.css", UI_CSS), ("app.js", UI_JS)] {
            assert!(
                !asset.contains("http://")
                    && !asset.contains("https://")
                    && !asset.contains("//cdn"),
                "{name} must not reference any external URL or CDN"
            );
        }
        assert!(UI_HTML.contains("대한-새벽 (DAEHAN-SAEBYEOK)"));
        assert!(STRICT_WEBUI_CSP.contains("default-src 'none'"));
        assert!(STRICT_WEBUI_CSP.contains("script-src 'self'"));
        assert!(STRICT_WEBUI_CSP.contains("style-src 'self'"));
        assert!(STRICT_WEBUI_CSP.contains("connect-src 'self'"));
        assert!(STRICT_WEBUI_CSP.contains("frame-ancestors 'none'"));

        assert!(UI_HTML.contains(r#"<link rel="stylesheet" href="/ui/app.css">"#));
        assert!(UI_HTML.contains(r#"<script src="/ui/app.js" defer></script>"#));
        assert!(!UI_HTML.contains("onclick="));

        // Token must live strictly in JS closure memory (0 WebStorage / cookie persistence)
        assert!(!UI_JS.contains("localStorage"));
        assert!(!UI_JS.contains("sessionStorage"));
        assert!(!UI_JS.contains("document.cookie"));
        assert!(UI_JS.contains("AbortController"));
        assert!(UI_JS.contains("/v1/runtime/status"));
        assert!(UI_JS.contains("/v1/ros2/state"));
        assert!(UI_JS.contains("/v1/health"));
        assert!(UI_JS.contains("/v1/models"));
        assert!(UI_JS.contains("/v1/chat/completions"));
    }
}
