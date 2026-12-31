#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Library modules for `saebyeokctl` (`대한-새벽 (DAEHAN-SAEBYEOK)`) operator CLI, native Orca
//! `ACP v1` stdio agent, hardened loopback OpenAI/Anthropic/Responses VLM gateway, embedded `/ui`
//! dashboard, MCP JSON-RPC 2.0 server, and coding-agent connector.

pub mod acp_cmd;
pub mod agent_compat;
pub mod agent_compat_responses;
pub mod agent_connect;
pub mod connect_targets;
pub mod e3_verify;
pub mod eval;
pub mod external_openai;
pub mod http_gateway_util;
pub mod mcp_server;
pub mod model_pin;
pub mod openai_server;
pub mod openai_wire;
pub mod openai_wire_tools;
pub mod ros2_state;
#[cfg(feature = "desktop-motor")]
pub mod solace_bridge;
pub mod token_store;
pub mod vlm;
pub mod webui;
