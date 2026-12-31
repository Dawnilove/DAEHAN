// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use super::*;
use crate::crypto::crc32c;
use crate::v35_telemetry::TurnTimingsReport;
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::Ordering;

#[test]
fn test_ipc_slot_header_layout_cancel_epoch_and_packing() {
    assert_eq!(size_of::<IpcSlotHeader>(), IPC_SLOT_HEADER_SIZE);
    assert_eq!(align_of::<IpcSlotHeader>(), 64);
    assert_eq!(
        offset_of!(IpcSlotHeader, cancel_epoch),
        SLOT_OFF_CANCEL_EPOCH
    );

    let packed = IpcSlotHeader::pack_state_epoch(0x0000_ABCD_1234_5678, IPC_SLOT_READY, 0x5A);
    assert_eq!(
        IpcSlotHeader::unpack_state_epoch(packed),
        (0x0000_ABCD_1234_5678, IPC_SLOT_READY, 0x5A)
    );

    let hdr = IpcSlotHeader::new();
    assert_eq!(hdr.load_state_epoch(Ordering::Acquire), (0, IPC_SLOT_FREE, 0));
    assert_eq!(hdr.cancel_epoch.load(Ordering::Acquire), 0);
    hdr.cancel_epoch.store(0xCAFE_BABE_1234, Ordering::Release);
    assert_eq!(hdr.cancel_epoch.load(Ordering::Acquire), 0xCAFE_BABE_1234);

    assert!(hdr
        .try_transition(0, IPC_SLOT_FREE, 0, 1, IPC_SLOT_WRITING, 0x01)
        .is_ok());
    assert_eq!(
        hdr.load_state_epoch(Ordering::Acquire),
        (1, IPC_SLOT_WRITING, 0x01)
    );
    assert!(hdr
        .try_transition(0, IPC_SLOT_WRITING, 0x01, 2, IPC_SLOT_READY, 0x01)
        .is_err());
}

#[test]
fn test_ipc_prompt_packet_roundtrip_and_guards() {
    let pkt = IpcPromptPacket {
        request_id: 42,
        max_new_tokens: 128,
        temperature_milli: 700,
        tainted: true,
        prompt_utf8: "안녕하세요 SAEBYEOK".to_owned(),
    };
    let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
    let written = pkt.encode_into(&mut buf).expect("encode prompt");
    let decoded = IpcPromptPacket::decode_from(&buf[..written]).expect("decode prompt");
    assert_eq!(decoded, pkt);

    let oversized = IpcPromptPacket {
        request_id: 99,
        max_new_tokens: 16,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: "a".repeat(IPC_PACKET_MAX_BYTES),
    };
    assert!(matches!(
        oversized.encode_into(&mut buf),
        Err(IpcPacketError::PayloadTooLarge { .. })
    ));

    assert!(matches!(
        IpcPromptPacket::decode_from(&buf[..written - 1]),
        Err(IpcPacketError::Truncated { .. })
    ));

    let mut bad_magic = buf[..written].to_vec();
    bad_magic[0] = b'X';
    assert_eq!(
        IpcPromptPacket::decode_from(&bad_magic),
        Err(IpcPacketError::InvalidMagic)
    );

    let mut bad_crc = buf[..written].to_vec();
    bad_crc[PROMPT_HEADER_BYTES] ^= 0x01;
    assert!(matches!(
        IpcPromptPacket::decode_from(&bad_crc),
        Err(IpcPacketError::CrcMismatch { .. })
    ));
}

#[test]
fn test_ipc_response_packet_roundtrip_and_guards() {
    let resp_with_tool = IpcResponsePacket {
        request_id: 1001,
        tokens_generated: 64,
        reflection_turns: 2,
        tainted: false,
        text_utf8: "결과를 확인합니다.".to_owned(),
        tool_call_cmd: Some("status --json".to_owned()),
    };
    let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
    let n = resp_with_tool.encode_into(&mut buf).expect("encode resp");
    assert_ne!(buf[5] & RESPONSE_FLAG_HAS_TOOL_CALL, 0);
    let dec = IpcResponsePacket::decode_from(&buf[..n]).expect("decode resp");
    assert_eq!(dec, resp_with_tool);

    let resp_no_tool = IpcResponsePacket {
        request_id: 1002,
        tokens_generated: 12,
        reflection_turns: 0,
        tainted: true,
        text_utf8: "done".to_owned(),
        tool_call_cmd: None,
    };
    let n2 = resp_no_tool.encode_into(&mut buf).expect("encode resp 2");
    let dec2 = IpcResponsePacket::decode_from(&buf[..n2]).expect("decode resp 2");
    assert_eq!(dec2, resp_no_tool);

    let oversized = IpcResponsePacket {
        request_id: 1003,
        tokens_generated: 1,
        reflection_turns: 0,
        tainted: false,
        text_utf8: "x".repeat(4000),
        tool_call_cmd: Some("y".repeat(200)),
    };
    assert!(matches!(
        oversized.encode_into(&mut buf),
        Err(IpcPacketError::PayloadTooLarge { .. })
    ));

    let mut bad_magic = buf[..n2].to_vec();
    bad_magic[3] = b'Z';
    assert_eq!(
        IpcResponsePacket::decode_from(&bad_magic),
        Err(IpcPacketError::InvalidMagic)
    );
    assert!(matches!(
        IpcResponsePacket::decode_from(&buf[..10]),
        Err(IpcPacketError::Truncated { .. })
    ));
}

#[test]
fn test_ipc_control_ops_7_to_13_roundtrip() {
    assert_eq!(SLOT_OFF_CANCEL_EPOCH, 32);
    assert!(SLOT_OFF_CANCEL_EPOCH + 8 <= IPC_SLOT_HEADER_SIZE);
    for (raw, expected) in [
        (7u8, IpcControlOp::HotSwapModel),
        (8u8, IpcControlOp::UnloadModel),
        (9u8, IpcControlOp::ReclaimMemoryNow),
        (10u8, IpcControlOp::StreamCancel),
        (11u8, IpcControlOp::RuntimeStatus),
        (12u8, IpcControlOp::RuntimeVramLease),
        (13u8, IpcControlOp::RuntimeVramRelease),
    ] {
        assert_eq!(IpcControlOp::from_u8(raw), Some(expected));
        assert_eq!(expected.as_u8(), raw);
        let pkt = IpcControlPacket {
            op: expected,
            request_id: 700 + u64::from(raw),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: raw == 7,
            prompt_utf8: if expected == IpcControlOp::HotSwapModel {
                "/models/qwen4".to_owned()
            } else {
                String::new()
            },
            image_path_utf8: String::new(),
        };
        let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
        let n = pkt.encode_into(&mut buf).expect("encode control");
        if raw == 7 {
            assert_ne!(buf[6] & PROMPT_FLAG_USE_SENSORY_RING, 0);
        }
        assert_eq!(peek_ipc_magic(&buf[..n]), Ok(IPC_CONTROL_MAGIC));
        let dec = IpcControlPacket::decode_from(&buf[..n]).expect("decode control");
        assert_eq!(dec, pkt);
    }
    assert_eq!(IpcControlOp::from_u8(0), None);
    assert_eq!(IpcControlOp::from_u8(14), None);
}

#[test]
fn test_framed_ipc_12kib_and_4mib_roundtrip_zero_alloc_raw_slot_and_adversarial_guards() {
    // 1. > 12 KiB prompt envelope segmented across DHFR frames and reassembled out-of-order via push_raw_slot_bytes
    let large_prompt = IpcLargePromptPayload {
        request_id: 9001,
        max_new_tokens: 2048,
        temperature_milli: 600,
        top_p_milli: 950,
        tainted: true,
        stream: true,
        enable_thinking: true,
        seed: Some(123_456_789),
        model_id: "qwen4-35b-a3b".to_owned(),
        prompt_utf8: "한글 멀티바이트 시스템 프롬프트 ".repeat(512),
        stop_sequences: vec!["<|im_end|>".to_owned(), "\nUser:".to_owned()],
        tools_json: r#"[{"name":"read_file","parameters":{"type":"object"}}]"#.to_owned(),
        sensory_slots: vec!["cam0".to_owned(), "screen_main".to_owned()],
        system_utf8: "한국어 전용 시스템".to_owned(),
        tool_choice_utf8: "required".to_owned(),
    };
    let encoded_prompt = large_prompt.encode_bytes().expect("encode large prompt");
    assert!(encoded_prompt.len() > 12 * 1024);

    let frames = encode_message_frames(
        9001,
        IpcFrameKind::Prompt,
        IPC_FRAME_FLAG_TAINTED | IPC_FRAME_FLAG_STREAM_DELTA,
        &encoded_prompt,
    )
    .expect("segment frames");
    assert!(frames.len() >= 4);

    // Wire round-trip every frame in reverse order via zero-alloc push_raw_slot_bytes
    let mut assembler = IpcFrameAssembler::new(9001, IpcFrameKind::Prompt);
    let mut slot = [0u8; IPC_PACKET_MAX_BYTES];
    for (step, frame) in frames.iter().rev().enumerate() {
        let n = frame.encode_into(&mut slot).expect("encode frame");
        assert_eq!(peek_ipc_magic(&slot[..n]), Ok(IPC_FRAME_MAGIC));
        let done = assembler
            .push_raw_slot_bytes(&slot[..n])
            .expect("push_raw_slot_bytes");
        assert_eq!(done, step + 1 == frames.len());
    }
    assert!(assembler.is_complete());
    let (flags, reassembled) = assembler.finish().expect("finish reassembly");
    assert_eq!(flags, IPC_FRAME_FLAG_TAINTED | IPC_FRAME_FLAG_STREAM_DELTA);
    assert_eq!(reassembled, encoded_prompt);
    let decoded_prompt =
        IpcLargePromptPayload::decode_bytes(&reassembled).expect("decode large prompt");
    assert_eq!(decoded_prompt, large_prompt);

    // Legacy v3.4 DHLP backward compatibility (empty sensory_slots/system_utf8/tool_choice_utf8)
    let legacy_prompt = IpcLargePromptPayload {
        request_id: 9002,
        max_new_tokens: 64,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: false,
        enable_thinking: false,
        seed: None,
        model_id: "qwen4".to_owned(),
        prompt_utf8: "hello".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        ..Default::default()
    };
    let legacy_bytes = legacy_prompt.encode_bytes().expect("encode legacy");
    assert_eq!(legacy_bytes[5], 0); // zero v3.6 extension flags set
    assert_eq!(
        IpcLargePromptPayload::decode_bytes(&legacy_bytes).expect("decode legacy"),
        legacy_prompt
    );

    // Non-uniform intermediate frame payload compaction check (out-of-order)
    let mut f0 = IpcFrameHeader {
        magic: IPC_FRAME_MAGIC,
        version: IPC_PACKET_VERSION,
        kind: IpcFrameKind::Control,
        flags: 0,
        msg_id: 77,
        frame_idx: 0,
        total_frames: 2,
        payload_len: 3,
        reserved: 0,
        payload_crc32c: 0,
    };
    f0.payload_crc32c = f0.compute_crc32c_for_payload(b"abc");
    let mut f1 = IpcFrameHeader {
        frame_idx: 1,
        payload_len: 2,
        ..f0
    };
    f1.payload_crc32c = f1.compute_crc32c_for_payload(b"de");
    let mut non_uniform_asm = IpcFrameAssembler::new(77, IpcFrameKind::Control);
    assert_eq!(
        non_uniform_asm.push_frame(&IpcFramePacket {
            header: f1,
            payload: b"de".to_vec()
        }),
        Ok(false)
    );
    assert_eq!(
        non_uniform_asm.push_frame(&IpcFramePacket {
            header: f0,
            payload: b"abc".to_vec()
        }),
        Ok(true)
    );
    assert_eq!(non_uniform_asm.finish().unwrap().1, b"abcde");

    // 2. Full 4 MiB boundary round-trip (1032 frames) + 4 MiB + 1 rejection
    let max_body = vec![0xA5u8; IPC_MAX_MESSAGE_BYTES];
    let max_frames =
        encode_message_frames(42, IpcFrameKind::Response, 0, &max_body).expect("4 MiB frames");
    assert_eq!(max_frames.len(), usize::from(IPC_MAX_FRAMES_PER_MESSAGE));
    let mut asm_4m = IpcFrameAssembler::new(42, IpcFrameKind::Response);
    for f in &max_frames {
        let n = f.encode_into(&mut slot).expect("encode 4 MiB frame");
        let _ = asm_4m
            .push_raw_slot_bytes(&slot[..n])
            .expect("push 4 MiB raw frame");
    }
    let (_, assembled_4m) = asm_4m.finish().expect("finish 4 MiB");
    assert_eq!(assembled_4m.len(), IPC_MAX_MESSAGE_BYTES);
    assert_eq!(assembled_4m, max_body);

    let oversized_body = vec![0u8; IPC_MAX_MESSAGE_BYTES + 1];
    assert!(matches!(
        encode_message_frames(43, IpcFrameKind::Prompt, 0, &oversized_body),
        Err(IpcPacketError::PayloadTooLarge { .. })
    ));

    // 3. Adversarial frame rejections
    let mut adv_asm = IpcFrameAssembler::new(9001, IpcFrameKind::Prompt);
    assert_eq!(adv_asm.push_frame(&frames[0]), Ok(false));
    assert_eq!(
        adv_asm.push_frame(&frames[0]),
        Err(IpcPacketError::DuplicateFrame { frame_idx: 0 })
    );
    let mut wrong_id = frames[1].clone();
    wrong_id.header.msg_id = 9999;
    wrong_id.header.payload_crc32c = wrong_id.header.compute_crc32c_for_payload(&wrong_id.payload);
    assert!(matches!(
        adv_asm.push_frame(&wrong_id),
        Err(IpcPacketError::FrameMismatch { .. })
    ));
    let mut corrupt_crc = frames[1].clone();
    corrupt_crc.payload[0] ^= 0xFF;
    assert!(matches!(
        adv_asm.push_frame(&corrupt_crc),
        Err(IpcPacketError::CrcMismatch { .. })
    ));
    assert!(matches!(
        adv_asm.finish(),
        Err(IpcPacketError::IncompleteFrameSet { received: 1, .. })
    ));

    let n0 = frames[0].encode_into(&mut slot).expect("encode frame 0");
    let mut bad_flags = slot[..n0].to_vec();
    bad_flags[6] = 0x80; // bit 7 outside IPC_FRAME_VALID_FLAGS_MASK (0x007F)
    assert!(matches!(
        IpcFramePacket::decode_from(&bad_flags),
        Err(IpcPacketError::InvalidFrameFlags(_))
    ));
    let mut bad_seq = slot[..n0].to_vec();
    bad_seq[18..20].copy_from_slice(&0u16.to_le_bytes());
    assert!(matches!(
        IpcFramePacket::decode_from(&bad_seq),
        Err(IpcPacketError::InvalidFrameSequence { .. })
    ));

    // Large response envelope round-trip with v3.5 TurnTimingsReport + error helper
    let large_resp = IpcLargeResponsePayload {
        request_id: 9001,
        prompt_tokens: 1500,
        completion_tokens: 320,
        finish_reason_code: 3,
        reflection_turns: 1,
        tainted: false,
        text_utf8: "완료 결과 ".repeat(2000),
        tool_calls_json: r#"[{"id":"call_1","name":"status","arguments":"{}"}]"#.to_owned(),
        timings: Some(TurnTimingsReport {
            ttft_ms: 14.5,
            prefill_tok_s: 2450.0,
            decode_tok_s: 112.5,
            spec_proposed: 96,
            spec_accepted: 80,
            gpu_hit_pct: 94.2,
            sol_pct: 78.6,
            cached_prompt_tokens: 1024,
            reasoning_tokens: 64,
        }),
        kv_free_pct: 82.5,
    };
    let resp_bytes = large_resp.encode_bytes().expect("encode large resp");
    let dec_resp = IpcLargeResponsePayload::decode_bytes(&resp_bytes).expect("decode large resp");
    assert_eq!(dec_resp, large_resp);

    let err_resp = IpcLargeResponsePayload::new_error(9001, true, "backend overloaded");
    assert!(err_resp.is_error());
    let err_bytes = err_resp.encode_bytes().expect("encode err resp");
    let dec_err = IpcLargeResponsePayload::decode_bytes(&err_bytes).expect("decode err resp");
    assert!(dec_err.is_error());
    assert_eq!(dec_err, err_resp);
}

#[test]
fn test_stream_delta_dhst_exclusive_magic_error_flag_and_guards() {
    let delta = IpcStreamDeltaPacket {
        request_id: 555,
        chunk_seq: 12,
        token_id: Some(151_645),
        is_final: false,
        finish_reason_code: 0,
        prompt_tokens: 128,
        completion_tokens: 13,
        text_delta: "안녕".to_owned(),
    };
    let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
    let n = delta.encode_into(&mut buf).expect("encode DHST");
    assert_eq!(peek_ipc_magic(&buf[..n]), Ok(IPC_STREAM_CHUNK_MAGIC));

    assert_eq!(
        IpcFramePacket::decode_from(&buf[..n]),
        Err(IpcPacketError::InvalidMagic)
    );
    let decoded = IpcStreamDeltaPacket::decode_from(&buf[..n]).expect("decode DHST");
    assert_eq!(decoded, delta);

    let final_delta = IpcStreamDeltaPacket {
        request_id: 555,
        chunk_seq: 13,
        token_id: None,
        is_final: true,
        finish_reason_code: 1,
        prompt_tokens: 128,
        completion_tokens: 13,
        text_delta: String::new(),
    };
    let nf = final_delta.encode_into(&mut buf).expect("encode final DHST");
    assert_eq!(
        IpcStreamDeltaPacket::decode_from(&buf[..nf]).expect("decode final DHST"),
        final_delta
    );

    let err_delta = IpcStreamDeltaPacket::new_error(555, 14, "timeout");
    assert!(err_delta.is_error());
    let ne = err_delta.encode_into(&mut buf).expect("encode error DHST");
    let dec_err = IpcStreamDeltaPacket::decode_from(&buf[..ne]).expect("decode error DHST");
    assert!(dec_err.is_error());
    assert_eq!(dec_err, err_delta);

    let mut bad_resv1 = buf[..nf].to_vec();
    bad_resv1[34] = 1;
    assert_eq!(
        IpcStreamDeltaPacket::decode_from(&bad_resv1),
        Err(IpcPacketError::InvalidFlags(0xFF))
    );

    let mut bad_tok = buf[..nf].to_vec();
    bad_tok[20] = 7;
    assert!(matches!(
        IpcStreamDeltaPacket::decode_from(&bad_tok),
        Err(IpcPacketError::InvalidFlags(_))
    ));

    let big_delta = IpcStreamDeltaPacket {
        text_delta: "a".repeat(IPC_STREAM_DELTA_MAX_BYTES + 1),
        ..delta
    };
    assert!(matches!(
        big_delta.encode_into(&mut buf),
        Err(IpcPacketError::PayloadTooLarge { .. })
    ));
}

#[test]
fn large_prompt_decoder_caps_stop_count_and_stream_delta_validates_finish_reason() {
    let mut too_many = IpcLargePromptPayload {
        request_id: 77,
        max_new_tokens: 16,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: false,
        enable_thinking: false,
        seed: None,
        model_id: "m".to_owned(),
        prompt_utf8: "hi".to_owned(),
        stop_sequences: (0..=IPC_MAX_STOP_SEQUENCES)
            .map(|i| format!("s{i}"))
            .collect(),
        tools_json: String::new(),
        ..Default::default()
    };
    assert!(matches!(
        too_many.encode_bytes(),
        Err(IpcPacketError::PayloadTooLarge {
            max_bytes: IPC_MAX_STOP_SEQUENCES,
            ..
        })
    ));

    too_many.stop_sequences.clear();
    let mut raw = too_many.encode_bytes().expect("encode valid base");
    let stop_count_off = 32 + 5 + 6;
    raw[stop_count_off..stop_count_off + 4]
        .copy_from_slice(&((IPC_MAX_STOP_SEQUENCES + 1) as u32).to_le_bytes());
    let body_end = raw.len() - PACKET_CRC_BYTES;
    let new_crc = crc32c(&raw[..body_end]);
    raw[body_end..].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        IpcLargePromptPayload::decode_bytes(&raw),
        Err(IpcPacketError::PayloadTooLarge {
            max_bytes: IPC_MAX_STOP_SEQUENCES,
            ..
        })
    ));

    let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
    let bad_non_final = IpcStreamDeltaPacket {
        request_id: 1,
        chunk_seq: 0,
        token_id: Some(1),
        is_final: false,
        finish_reason_code: 1,
        prompt_tokens: 1,
        completion_tokens: 1,
        text_delta: "x".to_owned(),
    };
    assert!(matches!(
        bad_non_final.encode_into(&mut buf),
        Err(IpcPacketError::InvalidFlags(1))
    ));

    let bad_final_zero = IpcStreamDeltaPacket {
        request_id: 1,
        chunk_seq: 1,
        token_id: None,
        is_final: true,
        finish_reason_code: 0,
        prompt_tokens: 1,
        completion_tokens: 1,
        text_delta: String::new(),
    };
    assert!(matches!(
        bad_final_zero.encode_into(&mut buf),
        Err(IpcPacketError::InvalidFlags(0))
    ));

    let bad_final_high = IpcStreamDeltaPacket {
        finish_reason_code: 5,
        ..bad_final_zero
    };
    assert!(matches!(
        bad_final_high.encode_into(&mut buf),
        Err(IpcPacketError::InvalidFlags(5))
    ));

    let valid_non_final = IpcStreamDeltaPacket {
        request_id: 2,
        chunk_seq: 0,
        token_id: Some(9),
        is_final: false,
        finish_reason_code: 0,
        prompt_tokens: 4,
        completion_tokens: 1,
        text_delta: "ok".to_owned(),
    };
    let n = valid_non_final.encode_into(&mut buf).expect("encode valid");
    buf[6] = 2;
    let crc = crc32c(&buf[..n - PACKET_CRC_BYTES]);
    buf[n - PACKET_CRC_BYTES..n].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        IpcStreamDeltaPacket::decode_from(&buf[..n]),
        Err(IpcPacketError::InvalidFlags(2))
    ));

    let valid_final = IpcStreamDeltaPacket {
        request_id: 2,
        chunk_seq: 1,
        token_id: None,
        is_final: true,
        finish_reason_code: 3,
        prompt_tokens: 4,
        completion_tokens: 1,
        text_delta: String::new(),
    };
    let nf = valid_final.encode_into(&mut buf).expect("encode valid final");
    buf[6] = 0;
    let crc_f = crc32c(&buf[..nf - PACKET_CRC_BYTES]);
    buf[nf - PACKET_CRC_BYTES..nf].copy_from_slice(&crc_f.to_le_bytes());
    assert!(matches!(
        IpcStreamDeltaPacket::decode_from(&buf[..nf]),
        Err(IpcPacketError::InvalidFlags(0))
    ));
}
