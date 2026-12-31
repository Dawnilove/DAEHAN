// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O secret, OAuth, PEM private-key, and HTTP auth-header scrubber (`redact_secrets`)
//! for local diagnostic logs and telemetry (`#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates).

/// Domain-neutral redaction mask (`"••••"`) marking sensitive masked fields.
pub const REDACTED_INPUT_MASK: &str = "\u{2022}\u{2022}\u{2022}\u{2022}";
/// Replacement token substituted by [`redact_secrets`].
pub const SECRET_REDACTION_MARKER: &str = "[REDACTED]";

#[inline]
fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/')
}

#[inline]
fn is_word_boundary_prev(bytes: &[u8], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = bytes[idx - 1];
    !prev.is_ascii_alphanumeric() && !matches!(prev, b'_' | b'-' | b':')
}

fn match_secret_token_at(text: &str, idx: usize) -> Option<(usize, &'static str)> {
    let bytes = text.as_bytes();
    if !is_word_boundary_prev(bytes, idx) {
        return None;
    }
    let tail = &text[idx..];
    let tail_bytes = tail.as_bytes();

    let prefix_rules: &[(&str, usize, &'static str)] = &[
        ("sbt_", 12, "sbt_*"),
        ("github_pat_", 20, "github_pat_*"),
        ("sk-ant-", 14, "sk-ant-*"),
        ("sk-", 12, "sk-*"),
        ("ya29.", 12, "ya29.*"),
        ("ghp_", 16, "ghp_*"),
        ("AKIA", 16, "AKIA*"),
        ("AIza", 20, "AIza*"),
    ];
    for &(prefix, min_total_len, label) in prefix_rules {
        if tail.starts_with(prefix) {
            let mut end = prefix.len();
            while end < tail_bytes.len()
                && is_token_char(tail_bytes[end])
                && tail_bytes[end] != b'/'
            {
                end += 1;
            }
            if end >= min_total_len {
                return Some((end, label));
            }
        }
    }

    if tail.starts_with("1//") {
        let mut end = 3usize;
        while end < tail_bytes.len()
            && (tail_bytes[end].is_ascii_alphanumeric() || matches!(tail_bytes[end], b'_' | b'-'))
        {
            end += 1;
        }
        if end >= 11 {
            return Some((end, "1//*"));
        }
    }

    if tail.starts_with("eyJ") {
        let mut end = 3usize;
        let mut dots = 0usize;
        while end < tail_bytes.len()
            && (tail_bytes[end].is_ascii_alphanumeric()
                || matches!(tail_bytes[end], b'_' | b'-' | b'.'))
        {
            if tail_bytes[end] == b'.' {
                dots += 1;
            }
            end += 1;
        }
        if end >= 20 && dots >= 1 {
            return Some((end, "eyJ*"));
        }
    }

    None
}

fn match_header_or_bearer_at(text: &str, idx: usize) -> Option<(usize, usize, &'static str)> {
    let bytes = text.as_bytes();
    if !is_word_boundary_prev(bytes, idx) {
        return None;
    }
    let tail = &text[idx..];
    let tail_bytes = tail.as_bytes();

    let header_rules: &[(&str, &'static str)] = &[
        ("authorization:", "Authorization:"),
        ("x-api-key:", "x-api-key:"),
        ("x-goog-api-key:", "x-goog-api-key:"),
    ];
    for &(hdr_low, label) in header_rules {
        if tail.len() > hdr_low.len()
            && tail
                .get(..hdr_low.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(hdr_low))
        {
            let mut ws_end = hdr_low.len();
            while ws_end < tail_bytes.len() && matches!(tail_bytes[ws_end], b' ' | b'\t') {
                ws_end += 1;
            }
            let mut val_end = ws_end;
            while val_end < tail_bytes.len()
                && !matches!(
                    tail_bytes[val_end],
                    b'\r' | b'\n' | b'"' | b'\'' | b',' | b';' | b'}'
                )
            {
                val_end += 1;
            }
            if val_end > ws_end {
                let candidate_val = tail[ws_end..val_end].trim();
                if candidate_val != SECRET_REDACTION_MARKER && !candidate_val.is_empty() {
                    return Some((ws_end, val_end - ws_end, label));
                }
            }
        }
    }

    if tail.len() > 7 && tail.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("bearer ")) {
        let mut ws_end = 7usize;
        while ws_end < tail_bytes.len() && tail_bytes[ws_end] == b' ' {
            ws_end += 1;
        }
        let mut tok_end = ws_end;
        while tok_end < tail_bytes.len()
            && !tail_bytes[tok_end].is_ascii_whitespace()
            && !matches!(tail_bytes[tok_end], b'"' | b'\'' | b',' | b';' | b'}')
        {
            tok_end += 1;
        }
        if tok_end >= ws_end + 6 && &tail[ws_end..tok_end] != SECRET_REDACTION_MARKER {
            return Some((ws_end, tok_end - ws_end, "Bearer "));
        }
    }

    None
}

/// Scrub API tokens (`sbt_*`, `sk-*`, `ghp_*`, `github_pat_*`, `ya29.*`, `AKIA*`, `AIza*`, JWTs),
/// `Bearer ` headers, and PEM `PRIVATE KEY` blocks into `[REDACTED]`.
#[must_use]
pub fn redact_secrets(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;

    while idx < input.len() {
        let tail = &input[idx..];

        if tail.starts_with("-----BEGIN ") {
            let header_probe = &tail[..tail.len().min(64)];
            if header_probe.contains("PRIVATE KEY-----") {
                out.push_str(SECRET_REDACTION_MARKER);
                if let Some(end_pos) = tail.find("-----END ") {
                    let after_end = &tail[end_pos + 9..];
                    if let Some(close_dashes) = after_end.find("-----") {
                        idx += end_pos + 9 + close_dashes + 5;
                        continue;
                    }
                }
                break;
            }
        }

        if let Some((keep_len, redact_len, _)) = match_header_or_bearer_at(input, idx) {
            out.push_str(&input[idx..idx + keep_len]);
            out.push_str(SECRET_REDACTION_MARKER);
            idx += keep_len + redact_len;
            continue;
        }

        if let Some((tok_len, _)) = match_secret_token_at(input, idx) {
            out.push_str(SECRET_REDACTION_MARKER);
            idx += tok_len;
            continue;
        }

        let ch = tail.chars().next().expect("idx < input.len()");
        out.push(ch);
        idx += ch.len_utf8();
    }
    out
}

/// Detect the first secret, password mask, `.env`, SSH key, or `gate_hmac.key` pattern inside `text`.
#[must_use]
pub fn detect_secret_or_credential_pattern(text: &str) -> Option<&'static str> {
    if text.is_empty() {
        return None;
    }
    if text.contains(REDACTED_INPUT_MASK) {
        return Some("REDACTED_INPUT_MASK");
    }
    let lower = text.to_ascii_lowercase();
    for &(needle, label) in &[
        ("private key-----", "PRIVATE_KEY"),
        ("gate_hmac.key", "gate_hmac.key"),
        (".ssh/id_rsa", "ssh_private_key_path"),
        (".ssh/id_ed25519", "ssh_private_key_path"),
        ("openssh private key", "OPENSSH_PRIVATE_KEY"),
    ] {
        if lower.contains(needle) {
            return Some(label);
        }
    }

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        let line = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        if let Some((lhs, rhs)) = line.split_once('=') {
            let key = lhs.trim();
            let val = rhs.trim().trim_matches(['"', '\'']);
            if !key.is_empty()
                && val.len() >= 6
                && key
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                && (key.ends_with("_API_KEY")
                    || key.ends_with("_SECRET")
                    || key.ends_with("_TOKEN")
                    || key == "PASSWORD")
            {
                return Some("ENV_SECRET_ASSIGNMENT");
            }
        }
    }

    let mut idx = 0usize;
    while idx < text.len() {
        if let Some((_, _, label)) = match_header_or_bearer_at(text, idx) {
            return Some(label);
        }
        if let Some((_, label)) = match_secret_token_at(text, idx) {
            return Some(label);
        }
        let ch = text[idx..].chars().next().expect("idx < text.len()");
        idx += ch.len_utf8();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_redact_secrets_scrubs_tokens_headers_and_pem_without_touching_urls() {
        // Assemble synthetic dummy prefixes dynamically so no static secret-like literal exists.
        let tok_a = format!("{}{}", "sk", "-proj_dummy_alpha_0123456789");
        let tok_b = format!("{}{}", "sbt", "_dummy_beta_0123456789");
        let msg = format!(
            "url=http://127.0.0.1:18080/v1 key={tok_a} local={tok_b}\nAuthorization: Bearer {tok_b}"
        );
        assert!(detect_secret_or_credential_pattern(&msg).is_some());
        let scrubbed = redact_secrets(&msg);
        assert!(scrubbed.contains("http://127.0.0.1:18080/v1"));
        assert!(!scrubbed.contains("dummy_alpha"));
        assert!(!scrubbed.contains("dummy_beta"));
        assert!(scrubbed.contains("Authorization: [REDACTED]"));
    }
}
