// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Minimal zero-dependency JSON parser, zero-allocation syntax validator, and in-place string
//! escaper (`json_escape_into`) preserving exact signed (`i64`) and unsigned (`u64`) 64-bit integers.

use core::fmt;
use std::collections::BTreeMap;

/// Exact IEEE-754 `f64` integer mantissa ceiling (`2^53 = 9,007,199,254,740,992`).
const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;

/// Parsed JSON value preserving exact 64-bit signed (`i64`) and unsigned (`u64`) integers.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Uint(u) => Some(*u as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Uint(u) => i64::try_from(*u).ok(),
            Self::Float(f)
                if f.is_finite()
                    && f.fract() == 0.0
                    && (-MAX_EXACT_F64_INT..=MAX_EXACT_F64_INT).contains(f) =>
            {
                Some(*f as i64)
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            Self::Uint(u) => Some(*u),
            Self::Float(f)
                if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 && *f <= MAX_EXACT_F64_INT =>
            {
                Some(*f as u64)
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }

    /// Deterministic canonical JSON serializer (`BTreeMap` key order, escaped strings via
    /// [`json_escape_into`] with zero intermediate `String` allocations, non-finite `f64` -> `null`).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json_into(&mut out);
        out
    }

    /// Append canonical JSON serialization of `self` directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        use core::fmt::Write as _;
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::Uint(u) => {
                let _ = write!(out, "{u}");
            }
            Self::Float(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else if *f == 0.0 {
                    out.push('0');
                } else {
                    let _ = write!(out, "{f}");
                }
            }
            Self::String(s) => {
                json_escape_into(s, out);
            }
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json_into(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_escape_into(k, out);
                    out.push(':');
                    v.write_json_into(out);
                }
                out.push('}');
            }
        }
    }
}

/// JSON parsing error with byte position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub pos: usize,
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON parse error at byte {}: {}", self.pos, self.message)
    }
}

impl std::error::Error for JsonError {}

/// Escape `s` as a double-quoted JSON string literal directly into `out` (`0` intermediate allocations).
pub fn json_escape_into(s: &str, out: &mut String) {
    use core::fmt::Write as _;
    out.reserve(s.len() + 2);
    out.push('"');
    let bytes = s.as_bytes();
    let mut safe_start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => None,
            _ => continue,
        };
        if safe_start < idx {
            out.push_str(&s[safe_start..idx]);
        }
        if let Some(lit) = esc {
            out.push_str(lit);
        } else {
            let _ = write!(out, "\\u{:04x}", u32::from(b));
        }
        safe_start = idx + 1;
    }
    if safe_start < s.len() {
        out.push_str(&s[safe_start..]);
    }
    out.push('"');
}

/// Escape a string as a double-quoted JSON literal.
#[must_use]
pub fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    json_escape_into(s, &mut out);
    out
}

/// Parse a complete JSON document into a [`JsonValue`].
pub fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    parse_json_with_mode(input, false)
}

/// Parse a complete JSON document into a [`JsonValue`], rejecting any duplicate keys in objects.
pub fn parse_json_strict_unique(input: &str) -> Result<JsonValue, JsonError> {
    parse_json_with_mode(input, true)
}

/// Validate complete RFC 8259 JSON syntax (`0` `BTreeMap`/`Vec`/`String` tree allocations).
pub fn validate_json_syntax(input: &str) -> Result<(), JsonError> {
    let mut parser = Parser {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
        strict_unique: false,
    };
    parser.validate_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing characters after JSON value"));
    }
    Ok(())
}

fn parse_json_with_mode(input: &str, strict_unique: bool) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
        strict_unique,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing characters after JSON value"));
    }
    Ok(val)
}

const MAX_JSON_DEPTH: usize = 64;

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    strict_unique: bool,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: impl Into<String>) -> JsonError {
        JsonError {
            pos: self.pos,
            message: msg.into(),
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(format!("unexpected byte 0x{b:02x}"))),
        }
    }

    fn validate_value(&mut self) -> Result<(), JsonError> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'n' => self.validate_literal(b"null"),
            b't' => self.validate_literal(b"true"),
            b'f' => self.validate_literal(b"false"),
            b'"' => self.validate_string(),
            b'[' => {
                if self.depth >= MAX_JSON_DEPTH {
                    return Err(self.err("maximum nesting depth exceeded"));
                }
                self.depth += 1;
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    self.validate_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or ']' in array")),
                    }
                }
            }
            b'{' => {
                if self.depth >= MAX_JSON_DEPTH {
                    return Err(self.err("maximum nesting depth exceeded"));
                }
                self.depth += 1;
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    if self.peek() != Some(b'"') {
                        return Err(self.err("expected string key in object"));
                    }
                    self.validate_string()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err(self.err("expected ':' after object key"));
                    }
                    self.pos += 1;
                    self.validate_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or '}' in object")),
                    }
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number().map(|_| ()),
            _ => Err(self.err(format!("unexpected byte 0x{b:02x}"))),
        }
    }

    fn validate_literal(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        self.validate_literal(lit)?;
        Ok(val)
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("maximum nesting depth exceeded"));
        }
        self.depth += 1;
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("maximum nesting depth exceeded"));
        }
        self.depth += 1;
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if self.strict_unique && map.contains_key(&key) {
                return Err(self.err(format!("duplicate JSON object key '{key}'")));
            }
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("truncated \\uXXXX escape"));
        }
        let s = core::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| self.err("invalid UTF-8 in \\u escape"))?;
        let val = u16::from_str_radix(s, 16).map_err(|_| self.err("invalid hex in \\u escape"))?;
        self.pos += 4;
        Ok(val)
    }

    fn validate_string(&mut self) -> Result<(), JsonError> {
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(());
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("truncated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err(self.err("missing low surrogate"));
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(self.err("invalid low surrogate"));
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(self.err("unpaired low surrogate"));
                            }
                        }
                        _ => return Err(self.err("unknown escape sequence")),
                    }
                }
                0x00..=0x1F => return Err(self.err("unescaped control character in string")),
                _ => {
                    let ch = self.input[self.pos..]
                        .chars()
                        .next()
                        .ok_or_else(|| self.err("unexpected EOF in string"))?;
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // '"'
        let str_start = self.pos;

        // Fast unescaped slice scan (ASCII + valid UTF-8 multi-byte chars without `"` or `\` or C0 controls)
        let mut scan = str_start;
        while scan < self.bytes.len() {
            let b = self.bytes[scan];
            if b == b'"' {
                let s = self.input[str_start..scan].to_owned();
                self.pos = scan + 1;
                return Ok(s);
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            scan += 1;
        }

        let mut out = String::from(&self.input[str_start..scan]);
        self.pos = scan;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("truncated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err(self.err("missing low surrogate"));
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(self.err("invalid low surrogate"));
                                }
                                let combined = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(lo) - 0xDC00);
                                let ch = char::from_u32(combined)
                                    .ok_or_else(|| self.err("invalid unicode scalar"))?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| self.err("invalid unicode scalar"))?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(self.err("unknown escape sequence")),
                    }
                }
                0x00..=0x1F => return Err(self.err("unescaped control character in string")),
                _ => {
                    let run_start = self.pos;
                    while self.pos < self.bytes.len() {
                        let nb = self.bytes[self.pos];
                        if nb >= 0x20 && nb != b'"' && nb != b'\\' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    out.push_str(&self.input[run_start..self.pos]);
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        let is_neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut is_float = false;
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.input[start..self.pos];
        if !is_float {
            if let Ok(iv) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(iv));
            }
            if !is_neg {
                if let Ok(uv) = slice.parse::<u64>() {
                    return Ok(JsonValue::Uint(uv));
                }
            }
        }
        let fv = slice
            .parse::<f64>()
            .map_err(|_| self.err("failed to parse f64"))?;
        if !fv.is_finite() {
            return Err(self.err("non-finite JSON number"));
        }
        Ok(JsonValue::Float(fv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_golden_style_object_and_uint64_lossless() {
        let line = r#"{"id": "ternary_dot_i32_02", "u64_seed": 18446744073709551615, "input": {"fn": "ternary_dot_i32", "weights_trit": [-1, 0, 1], "activations_i8": [-128, 127, -1]}, "eta": 0.35}"#;
        validate_json_syntax(line).expect("syntax valid");
        let val = parse_json(line).expect("valid json");
        assert_eq!(
            val.get("id").and_then(JsonValue::as_str),
            Some("ternary_dot_i32_02")
        );
        assert_eq!(
            val.get("u64_seed"),
            Some(&JsonValue::Uint(u64::MAX))
        );
        assert_eq!(val.get("u64_seed").and_then(JsonValue::as_u64), Some(u64::MAX));
        assert_eq!(val.get("u64_seed").and_then(JsonValue::as_i64), None);

        // Float -> integer range guard (±2^53)
        assert_eq!(JsonValue::Float(9_007_199_254_740_992.0).as_i64(), Some(9_007_199_254_740_992));
        assert_eq!(JsonValue::Float(1e30).as_i64(), None);
        assert_eq!(JsonValue::Float(1e30).as_u64(), None);

        let dup = r#"{"a": 1, "a": 2}"#;
        assert!(parse_json(dup).is_ok());
        assert!(parse_json_strict_unique(dup).is_err());
        assert!(validate_json_syntax(r#"{"a": [1, 2, ]}"#).is_err());
    }

    #[test]
    fn test_to_json_string_canonical_and_non_finite_fail_closed() {
        let mut map = BTreeMap::new();
        map.insert("z_nan".to_owned(), JsonValue::Float(f64::NAN));
        map.insert("y_inf".to_owned(), JsonValue::Float(f64::INFINITY));
        map.insert("u_max".to_owned(), JsonValue::Uint(u64::MAX));
        map.insert(
            "a_str".to_owned(),
            JsonValue::String("안녕 \"quote\"\n".to_owned()),
        );
        map.insert(
            "b_arr".to_owned(),
            JsonValue::Array(vec![
                JsonValue::Null,
                JsonValue::Bool(true),
                JsonValue::Int(-7),
                JsonValue::Float(1.25),
            ]),
        );
        let val = JsonValue::Object(map);
        let serialized = val.to_json_string();
        assert_eq!(
            serialized,
            r#"{"a_str":"안녕 \"quote\"\n","b_arr":[null,true,-7,1.25],"u_max":18446744073709551615,"y_inf":null,"z_nan":null}"#
        );
        let reparsed = parse_json(&serialized).expect("reparse serialized json");
        assert_eq!(
            reparsed.get("a_str").and_then(JsonValue::as_str),
            Some("안녕 \"quote\"\n")
        );
        assert_eq!(reparsed.get("u_max").and_then(JsonValue::as_u64), Some(u64::MAX));
        assert_eq!(reparsed.get("z_nan"), Some(&JsonValue::Null));
        assert_eq!(reparsed.get("y_inf"), Some(&JsonValue::Null));
    }
}
