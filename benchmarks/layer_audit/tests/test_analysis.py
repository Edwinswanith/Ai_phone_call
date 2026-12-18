import asyncio

import pytest
from pipecat.audio.g711 import ulaw_to_pcm

from app.voice.history import HISTORY_PREFIX, LATEST_REQUEST
from benchmarks.layer_audit.analysis import (
    caption_alignment,
    inbound_comparison,
    introduction_review,
    sequence_alignment,
    simulated_playout_comparison,
    speech_text_relation,
)
from benchmarks.voice_baseline.simulator.fixtures import write_wav


@pytest.mark.parametrize(("question", "response", "expected"), [
    ("What can you do?", "Hello! I am Aira, an AI assistant.", "review_possible_reintroduction"),
    ("What can you do?", "வணக்கம், நான் AiraLexo நிறுவனத்தின் Aira.", "review_possible_reintroduction"),
    ("Please introduce yourself again.", "Hi. I'm Aira, an AI assistant.", "review_requested_identity"),
    ("Why did you call?", "I'm calling to introduce myself.", "no_opening_pattern"),
    ("What could we talk about?", "I'm calling to introduce myself. We could discuss travel.",
     "review_possible_reintroduction"),
    ("Can you help with my business?", "Yes. Which part is taking the most time?", "no_opening_pattern"),
])
def test_introduction_flags_identity_and_purpose_separately(question, response, expected):
    assert introduction_review(question, response) == expected


def test_caption_alignment_needs_one_nearby_matching_final_and_current_model_input():
    missing = {"stt": "", "timing": {"stt_final": 1450, "user_finalized": 1500}}
    request = {"messages": [{"role": "user", "parts": [{"text": "Hi. What can you do?"}]}]}
    final = {"event": "stt.raw", "seq": 8, "ms": 1460, "final": True,
             "content": {"alternatives": [{"transcript": "Hi, what can you do?"}]}}
    assert caption_alignment(missing, request, [final])["stt_event_seq"] == 8
    assert caption_alignment(missing, request, [final, {**final, "seq": 9}])["source"] == "ambiguous"
    assert caption_alignment(missing, request, [{**final, "ms": 20}])["source"] == "missing"
    assert caption_alignment(missing, request, [{**final, "final": False}])["source"] == "missing"


def test_caption_alignment_excludes_the_transcript_evidence_from_the_current_utterance():
    line = {"timing": {"stt_final": 1450, "user_finalized": 1470}}
    request = {"messages": [{"role": "user", "parts": [
        {"text": HISTORY_PREFIX + '[{"speaker":"caller","text":"Why did you call?"}]' + LATEST_REQUEST + "What can you do?"},
    ]}]}
    event = {"event": "stt.raw", "seq": 7, "ms": 1445, "final": True,
             "content": {"alternatives": [{"transcript": "What can you do?"}]}}
    assert caption_alignment(line, request, [event])["text"] == "What can you do?"


def test_compares_exact_tts_normalization_and_marks_missing_or_extra_semantics():
    assert asyncio.run(speech_text_relation("I can discuss **CRM**.", ["I can discuss C R M."])) == (
        "matches_after_documented_normalization"
    )
    assert asyncio.run(speech_text_relation("First. Second.", ["First."])) == "ordered_prefix_only"
    assert asyncio.run(speech_text_relation("First.", ["Hello again. First."])) == "different_or_unaligned"
    assert asyncio.run(speech_text_relation("First.", [])) == "comparison_unavailable"


def test_inbound_codec_and_sdk_bytes_and_ordered_output_compare(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    ulaw = b"\x60\xb0" * 80
    pcm = ulaw_to_pcm(ulaw)
    for file, data in (("inbound.ulaw", ulaw), ("decoded.pcm16", pcm), ("stt.pcm16", pcm)):
        (raw / file).write_bytes(data)

    def media(event, file, length, **fields):
        return {"event": event, "audio": {"file": file, "offset": 0, "length": length}, **fields}

    events = [media("input.wire", "inbound.ulaw", len(ulaw), frame_id=10, accepted=True),
              media("input.decoded", "decoded.pcm16", len(pcm), frame_id=10),
              media("stt.audio_sent", "stt.pcm16", len(pcm))]
    match = inbound_comparison(tmp_path, events)
    assert match["exact_input_decodes"] == 1 and match["decoded_pcm_matches_sdk_audio"]
    (raw / "stt.pcm16").write_bytes(pcm[::-1])
    assert inbound_comparison(tmp_path, events)["decoded_pcm_matches_sdk_audio"] is False
    assert sequence_alignment([ulaw, ulaw, b"\xff" * 160], pcm) == {
        "ordered_matching_packets": 1, "unmatched_packets": 1, "silence_packets": 1,
    }


def test_lossless_playout_verification_allows_known_clear_and_reports_unmatched_signal(tmp_path):
    sent = [b"\x60\xb0" * 80, b"\x42\x81" * 80, b"\x55\xbe" * 80]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "transmitted.ulaw").write_bytes(b"".join(sent))
    trace = [{"event": "output.wire", "audio": {"offset": index * 160, "length": 160}}
             for index in range(len(sent))]
    track = tmp_path / "played.wav"
    played = ulaw_to_pcm(sent[0]) + bytes(640) + ulaw_to_pcm(sent[2])
    write_wav(track, played)
    check = simulated_playout_comparison(tmp_path, trace, track.name)
    assert check == {"matching_played_packets": 2, "unmatched_transmitted_packets": 1,
                     "nonzero_played_samples": 320, "unmatched_nonzero_played_samples": 0}
    write_wav(track, played + ulaw_to_pcm(b"\xca" * 160))
    assert simulated_playout_comparison(tmp_path, trace, track.name)["unmatched_nonzero_played_samples"] == 160
