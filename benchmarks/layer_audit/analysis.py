"""Join exact observed boundaries without guessing caller intent or partial playback."""

from __future__ import annotations

import json
import re
import wave
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from pipecat.utils.text.transforms import strip_markdown

from app.voice.deepgram_speech import render_speech
from app.voice.history import caller_text_from_parts
from benchmarks.voice_baseline.simulator.fixtures import write_wav
from benchmarks.voice_baseline.simulator.scoring import normalize, recognition, statistics_ms

CLIP_TRACKS = {"flux-provider.pcm16", "tts-accepted.pcm16", "transmitted.ulaw", "inbound.ulaw",
               "inbound-decoded.pcm16", "stt.pcm16"}
INTRO = re.compile(
    r"^(?:(?:hello|hi|hey|வணக்கம்)[\s,!.:-]+)?"
    r"(?:i\s*(?:['’]m|am)|this is|my name is|நான்|naan)\s+"
    r"(?:aira(?:lexo)?\b|ஐரா(?:\b|(?=\s|$))|(?:(?:an?|your)\s+)?(?:ai|a\.i\.)\s+(?:voice\s+)?assistant\b)",
    re.IGNORECASE,
)
ON_REQUEST = re.compile(
    r"\b(?:what(?:'s| is) your name|who (?:are you|developed you|built you)|"
    r"are you (?:a real person|human|an ai)|introduce yourself|can i call you)\b", re.I,
)
CALL_PURPOSE = re.compile(r"\b(?:why (?:did you call|are you calling)|purpose|reason for (?:this |your )?call)\b", re.I)
PURPOSE_PREFACE = re.compile(r"^i\s*(?:['’]m|am) calling (?:today )?to introduce myself\b", re.I)


def introduction_review(caller_text: str, generated: str, *, case: str | None = None) -> str:
    generated = generated.strip()
    if not generated:
        return "no_generated_text"
    opening = INTRO.match(generated)
    unrelated_purpose_preface = (case != "purpose" and not CALL_PURPOSE.search(caller_text)
                                 and PURPOSE_PREFACE.match(generated))
    if not (opening or unrelated_purpose_preface):
        return "no_opening_pattern"
    if case in {"identity", "explicit_repeat"} or ON_REQUEST.search(caller_text):
        return "review_requested_identity"
    return "review_possible_reintroduction"


def latest_model_caller_text(request: dict) -> str:
    parts = next((row["parts"] for row in reversed(request.get("messages", [])) if row["role"] == "user"), [])
    return caller_text_from_parts([part["text"] for part in parts])


def caption_alignment(line: dict, request: dict, events: list[dict]) -> dict:
    """Recover an early timestamp match only with corroborating content and order."""
    if line.get("stt"):
        return {"source": "fixture_window", "text": line["stt"]}
    latest = latest_model_caller_text(request)
    if not normalize(latest):
        return {"source": "missing", "text": ""}
    commit = line.get("timing", {}).get("user_finalized")
    finalized = line.get("timing", {}).get("stt_final")
    if commit is None or finalized is None:
        return {"source": "missing", "text": ""}
    candidates = []
    for row in events:
        if row["event"] != "stt.raw" or not row.get("final") or not finalized - 450 <= row["ms"] <= commit + 20:
            continue
        alternatives = row.get("content", {}).get("alternatives", [])
        if alternatives and normalize(alternatives[0].get("transcript", "")) == normalize(latest):
            candidates.append(row)
    if len(candidates) != 1:
        return {"source": "ambiguous" if candidates else "missing", "text": ""}
    return {"source": "corroborated_gateway_final_and_exact_model_input", "text": latest,
            "stt_event_seq": candidates[0]["seq"], "stt_receive_ms": candidates[0]["ms"]}


async def speech_text_relation(raw: str, submitted: list[str]) -> str:
    if not raw or not submitted:
        return "comparison_unavailable"
    normalized = normalize(render_speech((await strip_markdown(raw, "sentence")).strip()))
    spoken = normalize(" ".join(submitted))
    if normalized == spoken:
        return "matches_after_documented_normalization"
    if spoken and normalized.startswith(spoken):
        return "ordered_prefix_only"
    return "different_or_unaligned"


def sequence_alignment(output: list[bytes], accepted: bytes) -> dict:
    ref = pcm_to_ulaw(accepted) if accepted else b""
    cursor = 0
    matched = unmatched = quiet = 0
    for packet in output:
        if not packet.strip(b"\xff\x7f"):
            quiet += 1
            continue
        index = ref.find(packet, cursor)
        if index < 0:
            unmatched += 1
        else:
            matched += 1
            cursor = index + len(packet)
    return {"ordered_matching_packets": matched, "unmatched_packets": unmatched, "silence_packets": quiet}


def stats(values: list[float]) -> dict:
    numbers = statistics_ms(values)
    return {"n": numbers["n"], "median_ms": numbers["median"], "p95_ms": numbers["p95"], "max_ms": numbers["max"]}


def trace_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def layer_metrics(events, detail):
    by_label = defaultdict(list)
    for event in events:
        by_label[event["event"]].append(event)
    incoming = by_label["input.wire"]
    sequence = [row["media_sequence"] for row in incoming if type(row["media_sequence"]) is int]
    skipped = sum(max(0, b - a - 1) for a, b in zip(sequence, sequence[1:]))
    return {
        "input_frames": len(incoming), "sequence_gaps": skipped,
        "out_of_order_or_duplicate": sum(b <= a for a, b in zip(sequence, sequence[1:])),
        "decoded_frames": len(by_label["input.decoded"]), "stt_sdk_audio_writes": len(by_label["stt.audio_sent"]),
        "known_admission_queue_age": stats([row["age_ms"] for row in by_label["input.queue_release"]]),
        "provider_interim_events": sum(row.get("final") is False for row in by_label["stt.raw"]),
        "provider_final_events": sum(row.get("final") is True for row in by_label["stt.raw"]),
        "model_requests": len(by_label["gemini.request"]), "wire_audio_frames": len(by_label["output.wire"]),
        "stale_simulator_playback": detail.get("stale_playback_count"),
        "tts_speak_requests": sum(row.get("message_type") == "Speak" for row in by_label["tts.wire_send"]),
        "tts_connections_opened": len(by_label["tts.socket_open"]),
        "clears_written": len(by_label["output.clearAudio"]),
        "playback_checkpoints_received": sum(row.get("message_type") == "playedStream" for row in by_label["output.provider_ack"]),
    }


def inbound_comparison(folder: Path, events: list[dict]) -> dict:
    """Compare retained, admitted media only, after the agreed μ-law conversion."""
    files = {}

    def read_slice(row: dict) -> bytes:
        audio = row.get("audio")
        if not audio:
            return b""
        name = audio["file"]
        if name not in files:
            files[name] = (folder / "raw" / name).read_bytes()
        return files[name][audio["offset"]:audio["offset"] + audio["length"]]

    wire = {row["frame_id"]: read_slice(row) for row in events
            if row["event"] == "input.wire" and row.get("accepted") and row.get("audio")}
    frames = [row for row in events if row["event"] == "input.decoded" and row.get("audio")]
    matches = differences = 0
    decoded = bytearray()
    for row in frames:
        frame = read_slice(row)
        decoded.extend(frame)
        payload = wire.get(row["frame_id"])
        if payload is not None:
            if ulaw_to_pcm(payload) == frame:
                matches += 1
            else:
                differences += 1
    stt = b"".join(read_slice(row) for row in events if row["event"] == "stt.audio_sent")
    return {"retained_decoded_frames": len(frames), "exact_input_decodes": matches,
            "different_input_decodes": differences, "decoded_without_wire_sample": len(frames) - matches - differences,
            "decoded_bytes": len(decoded), "sdk_bytes": len(stt),
            "decoded_pcm_matches_sdk_audio": decoded == stt if decoded and stt else None,
            "decoded_pcm_sha256": sha256(decoded).hexdigest() if decoded else None,
            "sdk_audio_sha256": sha256(stt).hexdigest() if stt else None}


def simulated_playout_comparison(folder: Path, events: list[dict], recording: str | None) -> dict | None:
    """Match non-silent post-consent wire packets against the lossless simulated speaker track."""
    if not recording or not (folder / "raw" / "transmitted.ulaw").is_file():
        return None
    with wave.open(str(folder / recording)) as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 8000):
            raise ValueError("Unexpected simulated playback WAV format.")
        pcm = source.readframes(source.getnframes())
    encoded = (folder / "raw" / "transmitted.ulaw").read_bytes()
    nonzero = np.frombuffer(pcm, dtype="<i2") != 0
    covered = np.zeros(len(nonzero), dtype=bool)
    cursor = matched = not_played = 0
    for row in events:
        item = row.get("audio")
        if row["event"] != "output.wire" or not item:
            continue
        packet = encoded[item["offset"]:item["offset"] + item["length"]]
        if not packet.strip(b"\xff\x7f"):
            continue
        audio = ulaw_to_pcm(packet)
        index = pcm.find(audio, cursor)
        while index >= 0 and index % 2:
            index = pcm.find(audio, index + 1)
        if index < 0:
            not_played += 1
            continue
        cursor = index + len(audio)
        covered[index // 2:cursor // 2] = True
        matched += 1
    return {"matching_played_packets": matched, "unmatched_transmitted_packets": not_played,
            "nonzero_played_samples": int(nonzero.sum()),
            "unmatched_nonzero_played_samples": int((nonzero & ~covered).sum())}


async def derive_turns(folder: Path, events: list[dict], detail: dict) -> list[dict]:
    tracks = {}

    def blob(row: dict) -> bytes:
        asset = row.get("audio")
        if not asset or asset.get("file") not in CLIP_TRACKS:
            return b""
        name = asset["file"]
        if name not in tracks:
            tracks[name] = (folder / "raw" / name).read_bytes()
        return tracks[name][asset["offset"]:asset["offset"] + asset["length"]]

    grouped = defaultdict(list)
    for event in events:
        if type(event.get("turn_id")) is int and event["event"] in {
            "gemini.request", "gemini.delta", "gemini.stream_end", "text.adapter_in", "text.tts_aggregated",
            "tts.wire_send", "tts.raw_pcm", "tts.admitted_pcm", "output.wire",
        }:
            grouped[event["turn_id"]].append(event)
    turn_metrics = {row["id"]: row for row in detail.get("performance", {}).get("turns", [])}
    fixture_rows = {row.get("turn"): row for row in detail.get("turns", []) if row.get("turn") is not None}
    result = []
    for turn_id, rows in sorted(grouped.items()):
        request = next((row.get("content", {}) for row in rows if row["event"] == "gemini.request"), {})
        latest = latest_model_caller_text(request)
        delta = [row for row in rows if row["event"] == "gemini.delta"]
        text = "".join(part for row in delta for candidate in row.get("content", {}).get("candidates", [])
                       for part in candidate["parts"])
        speech = [row["content"].get("text", "") for row in rows if row["event"] == "tts.wire_send"
                  and row.get("message_type") == "Speak" and "content" in row]
        audio = {kind: [blob(row) for row in rows if row["event"] == kind]
                 for kind in ("tts.raw_pcm", "tts.admitted_pcm", "output.wire")}
        raw = b"".join(audio["tts.raw_pcm"])
        admitted = b"".join(audio["tts.admitted_pcm"])
        wire = b"".join(audio["output.wire"])
        synth = defaultdict(lambda: {"provider": bytearray(), "admitted": bytearray()})
        for row in rows:
            if row["event"] in {"tts.raw_pcm", "tts.admitted_pcm"} and row.get("synthesis_id") is not None:
                key = "provider" if row["event"] == "tts.raw_pcm" else "admitted"
                synth[row["synthesis_id"]][key].extend(blob(row))
        boundaries = [{"synthesis_id": sid, "provider_bytes": len(item["provider"]),
                       "admitted_bytes": len(item["admitted"]),
                       "admitted_matches_provider_prefix": item["provider"].startswith(item["admitted"])
                       if item["provider"] and item["admitted"] else None} for sid, item in synth.items()]
        clips = {}
        for key, pcm in (("synthesized", raw[:len(raw) & ~1]), ("transmitted", ulaw_to_pcm(wire))):
            if pcm:
                filename = f"turn-{turn_id:02}-{key}.wav"
                write_wav(folder / filename, pcm)
                clips[key] = filename
        measured = turn_metrics.get(turn_id, {})
        fixture = fixture_rows.get(turn_id)
        recovered = caption_alignment(fixture, request, events) if fixture else None
        row = {"turn_id": turn_id, "outcome": measured.get("outcome"), "generation": measured.get("generation"),
               "served_model": next((r["served_model"] for r in reversed(delta) if r.get("served_model")), None),
               "picked_up_at_output": measured.get("response", {}).get("playback_confirmed"),
               "caller_input": latest, "request": request, "gemini": text,
               "gemini_complete": next((r["consumed_to_end"] for r in rows if r["event"] == "gemini.stream_end"), None),
               "adapter_input": [r.get("content", {}).get("delta") for r in rows if r["event"] == "text.adapter_in"],
               "tts_aggregated": [r.get("content", {}).get("text") for r in rows if r["event"] == "text.tts_aggregated"],
               "tts_sent": speech, "text_comparison": await speech_text_relation(text, speech),
               "opening_review": introduction_review(latest, text),
               "raw_pcm_bytes": len(raw), "admitted_pcm_bytes": len(admitted), "wire_bytes": len(wire), "clips": clips,
               "raw_to_admitted": boundaries,
               "ordered_audio_comparison": sequence_alignment(audio["output.wire"], admitted),
               "marks_ms": measured.get("marks_ms", {}), "recognition_alignment": recovered,
               "fixture": fixture.get("fixture") if fixture else None,
               "reference": fixture.get("reference") if fixture else None}
        if fixture and recovered and recovered["text"]:
            row["fixture_recognition"] = recognition(fixture["reference"], recovered["text"])
            row["latest_model_input_recognition"] = recognition(fixture["reference"], latest)
        result.append(row)
    return result
