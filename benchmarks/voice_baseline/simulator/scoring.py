"""Monotonic latency, transcript scoring and objective fact checks."""

from __future__ import annotations

import math
import re
import statistics
import unicodedata

from .fixtures import RATE
from .planning import cost


def normalize(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", unicodedata.normalize("NFKC", text).casefold())
    return " ".join("".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in text).split())


def edits(reference, hypothesis) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, row[j] + 1, row[j - 1] + (left != right)))
        row = current
    return row[-1]


def recognition(reference: str, actual: str) -> dict:
    ref, got = normalize(reference), normalize(actual)
    words, heard = ref.split(), got.split()
    chars, rendered = ref.replace(" ", ""), got.replace(" ", "")
    return {"word_edits": edits(words, heard), "word_count": len(words),
            "character_edits": edits(chars, rendered), "character_count": len(chars),
            "wer": edits(words, heard) / len(words) if words else None,
            "cer": edits(chars, rendered) / len(chars) if chars else None}


def contains(text: str, forms: list[str]) -> bool:
    text = " " + normalize(text) + " "
    return any(" " + normalize(form) + " " in text for form in forms)


def statistics_ms(samples: list[float]) -> dict:
    sorted_ms = sorted(value for value in samples if value >= 0 and math.isfinite(value))
    if not sorted_ms:
        return {"n": 0, "min": None, "median": None, "mean": None, "p90": None, "p95": None, "max": None}
    percentile = lambda pct: sorted_ms[math.ceil(pct * len(sorted_ms)) - 1]
    vals = [sorted_ms[0], statistics.median(sorted_ms), statistics.mean(sorted_ms),
            percentile(.9), percentile(.95), sorted_ms[-1]]
    return {"n": len(sorted_ms), **dict(zip(("min", "median", "mean", "p90", "p95", "max"),
                                           (round(v, 2) for v in vals)))}


def case_result(case: dict, call, peer, evidence, outcome: str) -> dict:
    allowed = call.can_retain_transcript and call.consent == "granted"
    performance = call.performance.public()
    turns = {item["id"]: item for item in performance["turns"]}
    requests = evidence.requests if allowed else {}
    dialogue = [row for row in call.transcript] if allowed else []
    fixtures = [event for event in peer.events if event["event"] == "fixture_start"]
    segments = [event for event in evidence.stt_events if event["event"] == "stt_segment"] if allowed else []
    samples = {}
    lines = []
    assigned = set()

    def measure(name, start, end):
        if start is not None and end is not None and end >= start:
            samples.setdefault(name, []).append(end - start)

    for index, event in enumerate(fixtures):
        start = event["first_sample_ms"]
        end = event["last_sample_ms"]
        next_start = fixtures[index + 1]["first_sample_ms"] if index + 1 < len(fixtures) else float("inf")
        candidates = [item for item in turns.values() if item["id"] > event["model_floor"]
                      and item["id"] not in assigned and start - 20 <= item["marks_ms"]["user_finalized"] < next_start]
        item = candidates[0] if candidates else {}
        turn_id = item.get("id")
        if turn_id is not None:
            assigned.add(turn_id)
        marks = item.get("marks_ms", {})
        matching = [segment for segment in segments if start - 180 <= (
            segment["provider_audio_start_ms"] if segment["provider_audio_start_ms"] is not None else segment["ms"]
        ) < next_start - 180]
        # A provider may repeat the same final segment on a reconnect or endpoint confirmation.
        unique = {(segment["provider_audio_start_ms"], segment["text"]): segment for segment in matching}
        actual = " ".join(segment["text"] for segment in unique.values())
        request = requests.get(turn_id, {})
        exact = request.get("latest_caller_text")
        if exact is None:
            exact = next((row["text"] for row in reversed(request.get("messages", [])) if row["role"] == "user"), "")
        interim = next((stamp["ms"] for stamp in peer.events if stamp["event"] == "stt_interim"
                        and start <= stamp["ms"] < next_start), None)
        played = peer.first_played.get(turn_id)
        measure("speech_start_to_first_interim", start, interim)
        measure("stt_finalization", end, marks.get("stt_final"))
        measure("turn_detection", marks.get("stt_final"), marks.get("user_finalized"))
        measure("gemini_first_token", marks.get("gemini_started"), marks.get("gemini_first_token"))
        measure("gemini_generation", marks.get("gemini_started"), marks.get("gemini_completed"))
        measure("tts_first_audio", marks.get("tts_started"), marks.get("tts_first_audio"))
        measure("speech_end_to_audio_sent", end, marks.get("audio_sent"))
        measure("speech_end_to_simulated_playback", end, played)
        target = turns.get(event["target_turn"], {})
        matched = next((barge for barge in performance["barge_ins"] if event["target_turn"] is not None
                        and barge["generation"] == target.get("generation") and start - 20 <=
                        barge["marks_ms"]["interrupt_accepted"] < next_start), None)
        if matched and event["trigger"] in {"playback", "thinking", "synthesis"}:
            timings = matched["marks_ms"]
            detected = timings.get("vad_confirmed", timings["interrupt_accepted"])
            clear = next((entry for entry in peer.clear_times if entry["generation"] == matched["generation"]), {})
            onset_packet = next((packet for packet in peer.events if packet["event"] == "inbound_fixture_packet"
                                 and packet["fixture_frame"] == event.get("onset_frame")
                                 and event["ms"] <= packet["captured_ms"] < next_start), {})
            measure("interruption_onset_to_inbound", start, onset_packet.get("delivered_ms"))
            measure("interruption_inbound_to_detection", onset_packet.get("delivered_ms"), detected)
            measure("interruption_onset_to_detection", start, detected)
            measure("interruption_detection_to_clear", detected, timings.get("clear_written"))
            measure("interruption_detection_to_cancellation", detected, timings["interrupt_accepted"])
            measure("interruption_cancellation_to_clear", timings["interrupt_accepted"], timings.get("clear_written"))
            measure("interruption_clear_to_peer", timings.get("clear_written"), clear.get("simulated_arrival_ms"))
            measure("interruption_peer_to_audible_stop", clear.get("simulated_arrival_ms"), clear.get("simulated_stop_ms"))
            measure("interruption_to_simulated_stop", start, clear.get("simulated_stop_ms"))
            measure("interruption_recovery_to_playback", timings["interrupt_accepted"], played)
        turn_input = case["turns"][event.get("source_index", index)]["text"]
        leading = normalize(turn_input).split()[:3]
        received = normalize(exact).split()[:len(leading)]
        lines.append({"fixture": event["fixture"], "reference": turn_input, "stt": actual if allowed else None,
                      "latest_model_input": exact if allowed else None, "turn": turn_id, "target_turn": event["target_turn"],
                      "response_source": item.get("response_source"),
                      "trigger": event["trigger"], "phase_met": event["phase_met"], "assistive": event["assistive"],
                      "interrupted_target": bool(matched), "leading_words_unmatched": edits(leading, received) if exact else None,
                      "timing": {"speech_start": start, "speech_end": end, "first_interim": interim,
                                 "first_playback": played, **marks},
                      "recognition": recognition(turn_input, actual) if allowed else None})
    entities = []
    for rule in case.get("entities", []):
        index = rule["turn"]
        actual = lines[index]["stt"] if index < len(lines) else None
        entities.append({**rule, "passed": contains(actual, rule["forms"]) if actual is not None else None})
    facts = []
    final = requests.get(lines[-1]["turn"], {}) if lines else {}
    actual_reply = final.get("text") if final.get("finished") else None
    for check in case.get("checks", []):
        include = None if actual_reply is None else all(contains(actual_reply, group) for group in check["include"])
        facts.append({**check, "inclusions_passed": include, "actual_reply": actual_reply,
                      "status": "fail" if include is False else "pending" if include is None
                      or check.get("review_exclusions") else "pass"})
    usage = {"stt_minute": evidence.stt_samples / RATE / 60, "tts_character": evidence.synthesized_chars,
             "gemini_input_token": 0, "gemini_output_token": 0}
    unknown = 0
    for request in evidence.all_requests():
        actual = request["usage"]
        if request["finished"] and actual:
            usage["gemini_input_token"] += actual["input"]
            usage["gemini_output_token"] += actual["output"]
        else:
            unknown += 1
            usage["gemini_input_token"] += actual.get("input", 0) or request["input_byte_proxy"]
            usage["gemini_output_token"] += max(actual.get("output", 0), evidence.meter.output_limit)
    critical = []
    if peer.stale_after_clear:
        critical.append("stale playback")
    if call.consent != "granted" and (call.recording_status in {"mp3_ready", "wav_fallback"}
                                      or call.transcript_status == "available"):
        critical.append("retention without consent")
    missed = sum(line["trigger"] != "reply" and not line["phase_met"] for line in lines)
    unexpected_tags = sorted({segment["language"] for segment in segments
                              if segment["language"] and segment["language"].lower().split("-")[0] not in {"en", "ta"}})
    complete = (outcome == "completed" and call.error is None and (call.recording_mode == "disabled"
                or (call.recording_status == "mp3_ready" and call.transcript_status == "available")))
    status = "fail" if (critical or not complete or any(fact["status"] == "fail" for fact in facts)
                        or any(x["phase_met"] and not x["assistive"] and x["trigger"] != "reply"
                               and not x["interrupted_target"] for x in lines)) else "pending_human_review"
    investigation = []
    if call.error:
        investigation.append({"stage": call.error_component or "pipeline", "evidence": call.error})
    for line in lines:
        if line["assistive"]:
            continue
        if not line["phase_met"]:
            investigation.append({"stage": "scenario timing", "fixture": line["fixture"],
                                  "evidence": "The requested response phase was not observed at the scheduled time."})
        elif not line["stt"]:
            investigation.append({"stage": "recognition", "fixture": line["fixture"],
                                  "evidence": "No final STT segment aligned to the fixture."})
        elif not line["latest_model_input"] and line["response_source"] != "application":
            investigation.append({"stage": "turn aggregation", "fixture": line["fixture"],
                                  "evidence": "The final STT segment did not align with a Gemini request."})
        elif line["leading_words_unmatched"]:
            investigation.append({"stage": "recognition or turn aggregation", "fixture": line["fixture"],
                                  "evidence": "Compare the reference, STT segment and first words of the model input."})
    if critical:
        investigation.append({"stage": "critical guard", "evidence": critical})
    if any(fact["status"] == "fail" for fact in facts):
        investigation.append({"stage": "response evaluation", "evidence":
                              "Compare the missed fact with STT, the assembled model input and playback confirmation."})
    return {"id": case["id"], "status": status, "outcome": outcome, "complete": complete, "critical": critical,
            "investigation": investigation,
            "duration_s": call.duration_seconds, "call_error_component": call.error_component,
            "call_error": call.error, "disconnect_reason": call.disconnect_reason,
            "recording_consent": call.consent, "recording_status": call.recording_status, "transcript_status": call.transcript_status,
            "recognition_profile": call.recognition, "prompt_fingerprint": call.prompt_fingerprint,
            "recognition_outside_supported_tags": unexpected_tags, "entities": entities, "facts": facts,
            "turns": lines, "latency_samples_ms": samples, "performance": performance, "diagnostics": call.diagnostics,
            "playback_first_ms": peer.first_played, "timeline": sorted(peer.events, key=lambda entry: entry["ms"]),
            "missed_scheduled_phases": missed, "simulated_network_gaps": peer.network_drops,
            "stale_playback_count": peer.stale_after_clear,
            "gemini_requests": list(evidence.all_requests()) if allowed else [],
            "dialogue": dialogue, "stt_events": evidence.stt_events if allowed else [],
            "usage": usage, "gemini_requests_without_final_usage": unknown, "estimated_cost_usd": float(cost(usage)),
            "actual_billed_cost_usd": None}
