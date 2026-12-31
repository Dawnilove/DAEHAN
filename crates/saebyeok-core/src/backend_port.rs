// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O `InferenceBackendPort` decoupling OS cognitive/spinal orchestration
//! (`saebyeokd`/`saebyeok-gated`) from native (`DHHOT002`+`DHSLAB02`+`DHVIS001`+`DHPLE001`)
//! and universal external (`Ollama`/`llama-server`/OpenAI-compatible) inference backends
//! (`docs/ETHOS.md` Clause 11; `#![forbid(unsafe_code)]`, `0` OS/socket/FS imports).

use core::fmt;

use saebyeok_contract::{ModelArchSpec, IPC_MAX_STOP_SEQUENCES};

/// Execution backend category implementing [`InferenceBackendPort`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Local composable SAEBYEOK heterogeneous GPU+CPU native engine.
    NativeSaebyeok = 1,
    /// External OpenAI-compatible HTTP/IPC inference endpoint (`Ollama`, `llama-server`, `vLLM`).
    ExternalOpenAi = 2,
}

impl BackendKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeSaebyeok => "NativeSaebyeok",
            Self::ExternalOpenAi => "ExternalOpenAi",
        }
    }
}

/// Static capability flags advertised by a backend or model descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendCapabilities {
    pub supports_streaming: bool,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub supports_speculative: bool,
    pub supports_ple: bool,
    pub max_context_tokens: u32,
}

/// Model identity, architecture metadata, and runtime capabilities exposed by a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub display_name: String,
    pub backend: BackendKind,
    pub arch_spec: Option<ModelArchSpec>,
    pub capabilities: BackendCapabilities,
    pub quantization_label: String,
}

/// Message role in a backend-agnostic chat completion conversation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BackendChatRole {
    System = 1,
    #[default]
    User = 2,
    Assistant = 3,
    Tool = 4,
}

impl BackendChatRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Single chat turn passed across [`InferenceBackendPort`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BackendChatMessage {
    pub role: BackendChatRole,
    pub content: String,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub images: Vec<crate::vision::RgbImage>,
}

impl BackendChatMessage {
    #[must_use]
    pub fn new(role: BackendChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            name: None,
            tool_call_id: None,
            images: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_images(
        role: BackendChatRole,
        content: impl Into<String>,
        images: Vec<crate::vision::RgbImage>,
    ) -> Self {
        Self {
            role,
            content: content.into(),
            name: None,
            tool_call_id: None,
            images,
        }
    }
}

/// Incremental token delta emitted during [`InferenceBackendPort::infer_stream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamTokenChunk {
    pub token_id: Option<u32>,
    pub text_delta: String,
    pub is_final: bool,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// Tool schema definition passed in [`BackendInferRequest::tools`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendToolDef {
    pub name: String,
    pub description: String,
    /// JSON Schema object string (`{"type":"object",...}`) or empty string `{}` default.
    pub parameters_json: String,
}

/// Structured tool invocation parsed into [`BackendInferResponse::tool_calls`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Tool selection policy forwarded with [`BackendInferRequest`] (`v3.6`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoicePolicy {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// Pure, transport-agnostic inference request passed to [`InferenceBackendPort::infer`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackendInferRequest {
    pub model_id: String,
    pub messages: Vec<BackendChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<BackendToolDef>,
    pub tool_choice: ToolChoicePolicy,
    pub seed: Option<u64>,
    pub enable_thinking: bool,
}

impl Default for BackendInferRequest {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            messages: Vec::new(),
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
        }
    }
}

impl BackendInferRequest {
    /// Fail-closed validation of sampling parameters and message structure prior to dispatch.
    pub fn validate(&self) -> Result<(), BackendError> {
        if self.model_id.trim().is_empty() {
            return Err(BackendError::InvalidRequest(
                "model_id must be non-empty".to_string(),
            ));
        }
        if self.messages.is_empty() {
            return Err(BackendError::InvalidRequest(
                "messages must be non-empty".to_string(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(BackendError::InvalidRequest(
                "max_tokens must be >= 1".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(BackendError::InvalidRequest(
                "temperature must be finite and >= 0.0".to_string(),
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(BackendError::InvalidRequest(
                "top_p must be finite and in (0.0, 1.0]".to_string(),
            ));
        }
        if self.stop_sequences.len() > IPC_MAX_STOP_SEQUENCES {
            return Err(BackendError::InvalidRequest(format!(
                "stop_sequences cannot exceed {IPC_MAX_STOP_SEQUENCES} entries"
            )));
        }
        if self.stop_sequences.iter().any(String::is_empty) {
            return Err(BackendError::InvalidRequest(
                "stop_sequences entries must be non-empty".to_string(),
            ));
        }
        for tool in &self.tools {
            if tool.name.trim().is_empty() {
                return Err(BackendError::InvalidRequest(
                    "tool definition name must be non-empty".to_string(),
                ));
            }
            if !tool.parameters_json.trim().is_empty() {
                match crate::json_mini::parse_json(&tool.parameters_json) {
                    Ok(crate::json_mini::JsonValue::Object(_)) => {}
                    Ok(_) => {
                        return Err(BackendError::InvalidRequest(format!(
                            "tool '{}' parameters_json must be a JSON object",
                            tool.name
                        )));
                    }
                    Err(err) => {
                        return Err(BackendError::InvalidRequest(format!(
                            "tool '{}' has invalid parameters_json: {err}",
                            tool.name
                        )));
                    }
                }
            }
        }
        if let ToolChoicePolicy::Named(ref target) = self.tool_choice {
            if target.trim().is_empty() {
                return Err(BackendError::InvalidRequest(
                    "tool_choice Named target must be non-empty".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Reason an inference generation terminated.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendFinishReason {
    Stop = 1,
    Length = 2,
    ToolCalls = 3,
    Cancelled = 4,
}

impl BackendFinishReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Pure inference completion payload returned by [`InferenceBackendPort::infer`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackendInferResponse {
    pub model_id: String,
    pub content: String,
    pub tool_calls: Vec<BackendToolCall>,
    pub finish_reason: BackendFinishReason,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
}

/// Fail-closed error surface shared across native and external backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    InvalidRequest(String),
    ModelNotFound(String),
    BackendUnavailable(String),
    RateLimited { retry_after_ms: u64 },
    InferenceFailed(String),
    Timeout { elapsed_ms: u64 },
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(msg) => write!(f, "invalid inference request: {msg}"),
            Self::ModelNotFound(id) => write!(f, "model not found: {id}"),
            Self::BackendUnavailable(msg) => write!(f, "backend unavailable: {msg}"),
            Self::RateLimited { retry_after_ms } => {
                write!(f, "backend rate-limited (retry after {retry_after_ms} ms)")
            }
            Self::InferenceFailed(msg) => write!(f, "inference failed: {msg}"),
            Self::Timeout { elapsed_ms } => write!(f, "inference timed out after {elapsed_ms} ms"),
        }
    }
}

impl std::error::Error for BackendError {}

/// Pure hexagonal port (`docs/ETHOS.md` Clause 11) implemented by both native SAEBYEOK runtimes
/// and external OpenAI-compatible adapters in outer crates (`saebyeokd`).
pub trait InferenceBackendPort: Send + Sync {
    /// Identify whether this adapter runs native SAEBYEOK or an external OpenAI-compatible server.
    fn backend_kind(&self) -> BackendKind;

    /// Enumerate available models and their declared capabilities.
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError>;

    /// Return aggregate capabilities of the backend instance.
    fn capabilities(&self) -> BackendCapabilities;

    /// Execute a single validated chat completion request.
    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError>;

    /// Perform a lightweight readiness check (fail-closed if backend is unreachable or unhealthy).
    fn health_check(&self) -> Result<(), BackendError>;

    /// Execute true per-token streaming inference, invoking `on_chunk` as each token decodes.
    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        let mut resp = self.infer(req)?;
        let chunk = StreamTokenChunk {
            token_id: None,
            text_delta: resp.content.clone(),
            is_final: true,
            finish_reason: Some(resp.finish_reason.as_str().to_owned()),
            prompt_tokens: resp.prompt_tokens,
            completion_tokens: resp.completion_tokens,
        };
        if !on_chunk(&chunk) {
            resp.finish_reason = BackendFinishReason::Cancelled;
        }
        Ok(resp)
    }

    /// Live hot-swap the active model directory without restarting `saebyeokd`.
    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let _ = model_dir;
        Err(BackendError::BackendUnavailable(
            "hot_swap_model is not supported by this backend".to_owned(),
        ))
    }

    /// Unload the active model and release GPU VRAM + host mmap/PLE resources to zero.
    fn unload_model(&self) -> Result<(), BackendError> {
        Err(BackendError::BackendUnavailable(
            "unload_model is not supported by this backend".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        model: ModelDescriptor,
    }

    impl InferenceBackendPort for MockBackend {
        fn backend_kind(&self) -> BackendKind {
            self.model.backend
        }

        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![self.model.clone()])
        }

        fn capabilities(&self) -> BackendCapabilities {
            self.model.capabilities
        }

        fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            req.validate()?;
            if req.model_id != self.model.id {
                return Err(BackendError::ModelNotFound(req.model_id.clone()));
            }
            Ok(BackendInferResponse {
                model_id: req.model_id.clone(),
                content: format!("echo:{}", req.messages[0].content),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 4,
                completion_tokens: 2,
                elapsed_ms: 10.0,
                tokens_per_sec: 200.0,
            })
        }

        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    #[test]
    fn test_backend_port_object_safety_and_validation() {
        let backend: Box<dyn InferenceBackendPort> = Box::new(MockBackend {
            model: ModelDescriptor {
                id: "qwen4-35b-a3b".to_string(),
                display_name: "Qwen4-35B-A3B Native".to_string(),
                backend: BackendKind::NativeSaebyeok,
                arch_spec: Some(ModelArchSpec::qwen4_35b_a3b()),
                capabilities: BackendCapabilities {
                    supports_streaming: true,
                    supports_tools: true,
                    supports_vision: true,
                    supports_speculative: true,
                    supports_ple: true,
                    max_context_tokens: 1_048_576,
                },
                quantization_label: "VQ1.65b+NF4_G32".to_string(),
            },
        });

        assert_eq!(backend.backend_kind(), BackendKind::NativeSaebyeok);
        assert_eq!(backend.backend_kind().as_str(), "NativeSaebyeok");
        backend.health_check().expect("healthy");
        assert_eq!(backend.list_models().expect("models").len(), 1);

        let valid_req = BackendInferRequest {
            model_id: "qwen4-35b-a3b".to_string(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "hello")],
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: vec![BackendToolDef {
                name: "read_file".to_string(),
                description: "Read file".to_string(),
                parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#
                    .to_string(),
            }],
            tool_choice: ToolChoicePolicy::Auto,
            seed: Some(42),
            enable_thinking: false,
        };
        let resp = backend.infer(&valid_req).expect("valid infer");
        assert_eq!(resp.content, "echo:hello");
        assert_eq!(resp.finish_reason, BackendFinishReason::Stop);

        let mut seen = Vec::new();
        let stream_resp = backend
            .infer_stream(&valid_req, &mut |chunk| {
                seen.push(chunk.clone());
                true
            })
            .expect("stream infer");
        assert_eq!(seen.len(), 1);
        assert!(seen[0].is_final);
        assert_eq!(stream_resp.finish_reason, BackendFinishReason::Stop);

        let cancelled = backend
            .infer_stream(&valid_req, &mut |_| false)
            .expect("cancelled stream");
        assert_eq!(cancelled.finish_reason, BackendFinishReason::Cancelled);

        for bad_schema in ["[]", "123", "null", "\"str\"", "{bad"] {
            let mut bad_tool_req = valid_req.clone();
            bad_tool_req.tools[0].parameters_json = bad_schema.to_string();
            assert!(matches!(
                backend.infer(&bad_tool_req),
                Err(BackendError::InvalidRequest(_))
            ));
        }

        // 32 stop sequences allowed (`IPC_MAX_STOP_SEQUENCES = 32`); 33 rejected!
        let mut ok_32 = valid_req.clone();
        ok_32.stop_sequences = (0..IPC_MAX_STOP_SEQUENCES).map(|i| format!("s{i}")).collect();
        assert!(backend.infer(&ok_32).is_ok());

        let mut bad_stop = valid_req.clone();
        bad_stop.stop_sequences = vec![String::new()];
        assert!(matches!(
            backend.infer(&bad_stop),
            Err(BackendError::InvalidRequest(_))
        ));
        bad_stop.stop_sequences = (0..=IPC_MAX_STOP_SEQUENCES)
            .map(|i| format!("s{i}"))
            .collect();
        assert!(matches!(
            backend.infer(&bad_stop),
            Err(BackendError::InvalidRequest(_))
        ));

        let mut bad_choice = valid_req.clone();
        bad_choice.tool_choice = ToolChoicePolicy::Named("   ".to_owned());
        assert!(matches!(
            backend.infer(&bad_choice),
            Err(BackendError::InvalidRequest(_))
        ));

        let mut nan_req = valid_req.clone();
        nan_req.temperature = f32::NAN;
        assert!(matches!(
            backend.infer(&nan_req),
            Err(BackendError::InvalidRequest(_))
        ));

        let mut unknown_req = valid_req;
        unknown_req.model_id = "missing-model".to_string();
        assert!(matches!(
            backend.infer(&unknown_req),
            Err(BackendError::ModelNotFound(_))
        ));
    }
}
