"""Drive the simulated applicant from Sana's actual playback and interview state."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter

from app.voice.interview import has_topic
from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, fixture_key, read_wav
from benchmarks.voice_lab.simulator import wait_progress


def select_reply(case: dict, question: str, used: Counter, elapsed: float) -> tuple[str, str]:
    """Choose a caller fixture from the question actually played."""
    if used["project"] and (probe := case.get("post_project_probe")) and not used[probe]:
        return probe, "focused_probe"
    if used["project"] and (probe := case.get("additional_project_probe")) and not used[probe]:
        return probe, "mixed_process_probe"
    if used[case["correction_after"]] and not used["correction"]:
        return "correction", "correct_prior_statement"
    if re.search(r"questions? (?:for (?:me|us)|about the role)|anything (?:else )?you.d like to ask", question, re.I):
        return ("job-question", "candidate_questions") if not used["job-question"] else ("candidate-close", "candidate_questions")
    if elapsed >= 170 and not used["job-question"]:
        return "job-question", "candidate_initiated_topic"
    if sum(used.values()) >= 7 and not used["repeat"]:
        return "repeat", "request_repeat"
    if sum(used.values()) >= 10 and not used["pause"]:
        return "pause", "hesitation_and_clarification"
    candidates = [
        (len(set(re.findall(item["match"], question.lower()))), item["label"])
        for item in case["turns"] if "match" in item and not used[item["label"]]
    ]
    if not used["project"] and re.search(r"project|experience|recent|background|built|work", question, re.I):
        return "project", "project_explanation"
    if candidates and (best := max(candidates, key=lambda item: item[0]))[0] > 0:
        return best[1], "question_topic"
    fallback = min(("clarify", "unknown"), key=lambda label: used[label])
    return fallback, "clarification_without_invented_experience"


async def schedule_adaptive_interview(case, peer, call, directory, manifest, seconds) -> str:
    state = call.interview
    assert state is not None
    hard = time.monotonic() + seconds - .4
    indices = {item["label"]: index for index, item in enumerate(case["turns"])}
    used: Counter = Counter()

    def progress():
        return peer.delivered, peer.play_progress, len(peer.checkpoints), state.phase

    async def wait(check, idle=28):
        return await wait_progress(check, progress, call.stop, hard, idle)

    async def deliver(label, reason, *, target=None):
        index = indices[label]
        key = fixture_key(case["id"], index)
        clip = manifest["entries"][key]
        floor, delivered = max(call.performance.turns, default=0), peer.delivered
        start = peer.enqueue_speech(read_wav(directory / clip["file"]))
        frames = (clip["samples"] + FRAME - 1) // FRAME
        if case.get("first_question_only"):
            peer.log("opening_gate_fixture", reply_label=label, phase=state.phase, consent=call.consent,
                     recording_status=call.recording_status, retained_audio_chunks=len(call.audio),
                     retained_transcript_entries=len(call.transcript))
        peer.log("fixture_start", fixture=key, index=sum(used.values()), source_index=index, choice=reason,
                 reply_label=label, trigger="playback" if target is not None else "reply", phase_met=True,
                 assistive=bool(case["turns"][index].get("gate")), target_turn=target, model_floor=floor,
                 onset_frame=clip["speech_start_sample"] // FRAME,
                 first_sample_ms=start + clip["speech_start_sample"] * 1000 / RATE,
                 last_sample_ms=start + clip["speech_end_sample"] * 1000 / RATE)
        complete = await wait(lambda: peer.delivered >= delivered + frames, idle=3)
        peer.log("fixture_delivery", fixture=key, sent_frames=peer.delivered - delivered, planned_frames=frames)
        used[label] += 1
        return floor if complete else None

    for label in ("identity", "availability"):
        acknowledged = None
        answered_clarification = False
        answered_missed_reply = False
        if not await wait(lambda: state.phase == label and state.gate_played_at is not None, idle=40):
            peer.log("fixture_not_sent", reply_label=label, reason="interview_gate_unobserved")
            return "pipeline_stopped" if call.stop.is_set() else "trigger_unobserved"
        while state.phase == label and not call.stop.is_set():
            if not await wait(lambda: state.phase != label or (
                state.gate_played_at is not None and state.gate_played_at != acknowledged
            ), idle=38):
                return "pipeline_stopped" if call.stop.is_set() else "gate_reply_unresolved"
            if state.phase != label:
                break
            acknowledged = state.gate_played_at
            clarification = state.gate_clarified
            reply = label
            reason = "interview_gate"
            if label == "availability" and state.gate_repeated_after_empty:
                if answered_missed_reply or "availability-recovery" not in indices:
                    return "participation_recovery_fixture_missing"
                reply, reason = "availability-recovery", "confirmed_empty_reply_reprompt"
                answered_missed_reply = True
            elif clarification:
                if answered_clarification:
                    return "duplicate_gate_clarification"
                distinct = label + "-clarification"
                if label == "availability":
                    initial = "unclear-participation" if case.get("unclear_participation") else label
                    first = manifest["entries"][fixture_key(case["id"], indices[initial])]
                    followup = (manifest["entries"][fixture_key(case["id"], indices[distinct])]
                                if distinct in indices else None)
                    if (not followup or followup["file"] == first["file"] or
                            (first.get("sha256") and followup.get("sha256") == first["sha256"])):
                        peer.log("fixture_not_sent", reply_label=distinct, reason="distinct_participation_reply_missing")
                        return "participation_clarification_fixture_missing"
                reply = distinct if distinct in indices else label
                reason = "confirmed_gate_clarification"
            elif label == "availability" and case.get("unclear_participation"):
                reply = "unclear-participation"
                reason = "require_participation_clarification"
            await asyncio.sleep(.45)
            if call.stop.is_set() or state.phase != label or state.gate_played_at != acknowledged:
                continue
            answered_clarification |= clarification
            if await deliver(reply, reason) is None:
                return "fixture_incomplete"
        if state.phase == "closing" or call.stop.is_set():
            return "pipeline_stopped"

    if not await wait(lambda: state.phase == "recording" and call.consent_prompt_played):
        return "recording_prompt_unconfirmed"
    await asyncio.sleep(.45)
    if state.phase != "recording" or call.stop.is_set():
        return "pipeline_stopped"
    if await deliver("recording", "interview_gate") is None:
        return "fixture_incomplete"
    if case.get("first_question_only"):
        played = await wait(lambda: state.last_question and call.diagnostics.get("sana_question_playback_confirmed"))
        if not played:
            return "opening_question_unconfirmed"
        peer.log("first_interview_question_played", phase=state.phase, questions_asked=state.questions_asked)
        return "completed" if call.consent == "granted" else "recording_consent_unconfirmed"
    if not await wait(lambda: state.last_question and call.consent == "granted"):
        return "opening_question_unconfirmed"

    while not call.stop.is_set() and time.monotonic() < hard:
        elapsed = state.elapsed(time.monotonic(), call.started_monotonic)
        if state.phase == "closing" or elapsed >= state.target_seconds - 13:
            break
        played = next((row["text"] for row in reversed(call.transcript)
                       if row["speaker"] == "assistant" and row["state"] == "played"), state.last_question)
        label, reason = select_reply(case, played, used, elapsed)
        # The thinking pause runs on the same monotonic clock as the interview.
        await asyncio.sleep(3.5 + (sum(used.values()) % 5) * 1.2)
        if call.stop.is_set() or state.phase == "closing":
            break
        recovered_before = call.diagnostics.get("recovery_playback_confirmed", 0)
        floor = await deliver(label, reason)
        if floor is None:
            return "fixture_incomplete"
        if (case["interruptions"] and (used["project"] or case.get("opening_validation"))
                and not used["interrupt"] and not state.gating):
            # Exercise two consecutive barge-ins only while numbered turns are playing.
            for interruption in ("interrupt", "redirect-again"):
                target = await wait(lambda: peer.last_turn_played
                                    if peer.last_turn_played is not None and peer.last_turn_played > floor
                                    and peer.active_play_until >= peer.ms() else None, idle=12)
                if target is None:
                    peer.log("fixture_not_sent", reply_label=interruption, reason="playback_window_unobserved")
                    if case.get("opening_validation"):
                        return "buffered_interruption_unobserved"
                    break
                if (next_floor := await deliver(interruption, "observed_playback_interrupt", target=target)) is None:
                    return "fixture_incomplete"
                floor = next_floor
        def settled():
            if state.phase == "closing" or any(item.outcome == "completed" for turn, item in call.performance.turns.items()
                                              if turn > floor):
                return "complete"
            if call.diagnostics.get("recovery_playback_confirmed", 0) > recovered_before and any(
                item.reason in {"gemini_timeout", "gemini_no_reply"} for turn, item in call.performance.turns.items() if turn > floor
            ):
                return "reprompted"

        outcome = await wait(settled)
        if outcome == "reprompted" and state.phase != "closing":
            floor = await deliver(label, "replied_to_confirmed_model_recovery")
            if floor is None or not await wait(lambda: settled() == "complete"):
                return "recovery_response_unconfirmed"
        elif not outcome:
            break
        if case.get("opening_validation"):
            return "completed" if state.phase != "closing" else "pipeline_stopped"

    if not call.stop.is_set():
        try:
            await asyncio.wait_for(call.stop.wait(), max(0, hard - time.monotonic()))
        except TimeoutError:
            return "close_unconfirmed"
    return ("completed" if call.disconnect_reason in {"interview_target_reached", "interview_candidate_finished"}
            else "pipeline_stopped")


def review_first_question(case, call, peer, trace_events) -> dict:
    state = call.interview
    deliveries = [row for row in peer.events if row["event"] == "fixture_delivery"]
    replies = [row for row in peer.events if row["event"] == "fixture_start"]
    expected = ["identity", "availability", "recording"]
    expected_unclear = int(case["unclear_participation"])
    missed_reply = call.diagnostics.get("sana_availability_empty_reply_reprompt", 0)
    if case["unclear_participation"]:
        expected[1:2] = ["unclear-participation", "availability-clarification"]
    elif case.get("original_docx_opening"):
        expected_unclear = call.diagnostics.get("sana_availability_unclear", 0)
        if expected_unclear or call.diagnostics.get("sana_availability_reprompt_on_timeout", 0):
            expected.insert(-1, "availability-clarification")
        if missed_reply:
            expected.insert(-1, "availability-recovery")
    snapshots = [row for row in peer.events if row["event"] == "opening_gate_fixture"]
    recording_starts = [row for row in trace_events if row["event"] == "sana.recording_started"]
    acknowledgements = [row["source"] for row in trace_events if row["event"] == "sana.playback_ack_received"]
    expected_acks = ["sana_identity", *["sana_permission"] * (len(expected) - 2), "recording_consent", "sana_question"]
    introductions = [row for row in trace_events if row["event"] == "text.tts_aggregated" and row.get("introduces_self")]
    syntheses = [row["source"] for row in trace_events if row["event"] == "text.tts_aggregated"]
    identity_prompts = [row for row in trace_events if row["event"] == "text.tts_aggregated" and row["source"] == "sana_identity"]
    played = [row["text"] for row in call.transcript if row["speaker"] == "assistant" and row["state"] == "played"]
    stops = [row for row in peer.events if row["event"] == "first_interview_question_played"]
    checks = {
        "identity_confirmed": (state.identity == "confirmed_by_caller" and len(identity_prompts) == 1
                               and identity_prompts[0].get("uses_verified_candidate_name", False)),
        "expected_participation_replies": ([row["reply_label"] for row in replies] == expected
                                           and len(deliveries) == len(expected)
                                           and all(row["sent_frames"] == row["planned_frames"] for row in deliveries)),
        "participation_agreed": state.agreement == "agreed",
        "expected_clarification": (
            call.diagnostics.get("sana_availability_unclear", 0) == expected_unclear <= 1
            and call.diagnostics.get("sana_availability_yes", 0) == 1
            and missed_reply <= 1
            and (not missed_reply or any(row["reply_label"] == "availability-recovery"
                                         and row["choice"] == "confirmed_empty_reply_reprompt" for row in replies))
        ),
        "separate_recording_consent": (call.consent == "granted" and len(recording_starts) == 1
                                       and recording_starts[0]["consent"] == "granted"
                                       and recording_starts[0]["notice_played"]),
        "pre_consent_retention_empty": (
            len(snapshots) == len(expected) and all(
                row["consent"] == "pending" and row["recording_status"] != "recording"
                and not row["retained_audio_chunks"] and not row["retained_transcript_entries"] for row in snapshots
            ) and len(recording_starts) == 1 and not recording_starts[0]["retained_audio_chunks"]
            and not recording_starts[0]["retained_transcript_entries"]
            and not any(("content" in row or "audio" in row) and row["seq"] < recording_starts[0]["seq"]
                        for row in trace_events)
        ),
        "first_question_played": (len(stops) == 1
                                  and stops[0]["phase"] in {"background", "skills", "requirements", "candidate_questions"}
                                  and stops[0]["questions_asked"] == 1 and len(played) == 1
                                  and has_topic(case["opening_topic"], played[0])),
        "no_repeated_introduction_or_response": (len(introductions) == 1 and introductions[0]["source"] == "sana_permission"
                                                 and acknowledgements == syntheses == expected_acks and not peer.stale_after_clear
                                                 and not call.performance.turns),
    }
    return {"checks": checks, "expected_topic": case["opening_topic"], "played_questions": played,
            "acknowledged_sources": acknowledgements, "recording_start_events": len(recording_starts)}
