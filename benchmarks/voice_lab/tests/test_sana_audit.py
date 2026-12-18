"""Check Sana's adaptive experiments without provider requests."""

import asyncio
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from app.config import Settings
from benchmarks.layer_audit.plan import check_approval
from benchmarks.voice_baseline.simulator.fixtures import FRAME, fixture_key
from benchmarks.voice_baseline.simulator.media import Network
from benchmarks.voice_baseline.simulator.runner import local_call
from benchmarks.voice_lab import sana_adaptive
from benchmarks.voice_lab.sana_adaptive import review_first_question, schedule_adaptive_interview, select_reply
from benchmarks.voice_lab.sana_audit import focused_cases, gate_cases, proposal
from benchmarks.voice_lab.sana_audit_report import render
from benchmarks.voice_lab.sana_corpus import PARTICIPATION_CLARIFICATION, cases
from benchmarks.voice_lab.simulator import LabPeer


def test_opening_review_checks_consent_across_the_approved_empty_reply_recovery():
    labels = ["identity", "availability", "availability-clarification", "availability-recovery", "recording"]
    events = []
    for label in labels:
        events.extend([
            {"event": "fixture_start", "reply_label": label, "choice": "confirmed_empty_reply_reprompt"
             if label == "availability-recovery" else "interview_gate"},
            {"event": "fixture_delivery", "sent_frames": 13, "planned_frames": 13},
            {"event": "opening_gate_fixture", "consent": "pending", "recording_status": "off",
             "retained_audio_chunks": 0, "retained_transcript_entries": 0},
        ])
    events.append({"event": "first_interview_question_played", "phase": "background", "questions_asked": 1})
    peer = SimpleNamespace(events=events, stale_after_clear=0)
    call = SimpleNamespace(
        interview=SimpleNamespace(identity="confirmed_by_caller", agreement="agreed"), consent="granted",
        diagnostics={"sana_availability_unclear": 1, "sana_availability_empty_reply_reprompt": 1, "sana_availability_yes": 1},
        transcript=[{"speaker": "assistant", "state": "played", "text": "What frontend project did you build?"}],
        performance=SimpleNamespace(turns={}),
    )
    trace = [{"event": "sana.recording_started", "consent": "granted", "notice_played": True,
              "retained_audio_chunks": 0, "retained_transcript_entries": 0, "seq": 20}]
    for index, source in enumerate(("sana_identity", "sana_permission", "sana_permission", "sana_permission",
                                    "recording_consent", "sana_question")):
        trace.extend([
            {"event": "text.tts_aggregated", "source": source, "introduces_self": index == 1,
             "uses_verified_candidate_name": index == 0, "seq": index * 2},
            {"event": "sana.playback_ack_received", "source": source, "seq": index * 2 + 1},
        ])
    case = {"original_docx_opening": True, "unclear_participation": False, "opening_topic": "frontend"}
    assert all(review_first_question(case, call, peer, trace)["checks"].values())
    events[2]["retained_audio_chunks"] = 1
    assert not review_first_question(case, call, peer, trace)["checks"]["pre_consent_retention_empty"]


def test_buffered_peer_captures_before_delivery_even_when_the_candidate_reply_is_enqueued_later():
    first_capture = asyncio.Event()
    release = asyncio.Event()

    class CaptureOnlyPeer(LabPeer):
        async def _deliver_caller_packets(self, pending):
            self.first = await pending.get()
            first_capture.set()
            await release.wait()
            while (packet := await pending.get()) is not None:
                if packet[2] == 0:
                    self.first_speech = packet
                    self.closed.set()
                    return

    async def run():
        peer = CaptureOnlyPeer("stream", time.perf_counter_ns(), Network(55, 25, 180), 1, lambda: False)
        peer.opened.set()
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            tasks.create_task(peer.caller())
            await first_capture.wait()
            enqueued = peer.ms()
            peer.enqueue_speech(b"\x00\x20" * FRAME)
            release.set()
        assert peer.first[1:] == (b"\xff" * FRAME, None)
        assert peer.first_speech[0] >= enqueued
        assert peer.first_speech[1] != peer.first[1]

    asyncio.run(run())


def test_adaptive_candidate_targets_played_question_and_only_corrects_a_delivered_fact():
    case = cases()[0]
    used = Counter({"project": 1})
    assert select_reply(case, "Why did you choose FAISS?", used, 60) == ("topic-1", "question_topic")
    assert select_reply(case, "How did you use LangGraph?", used, 60) == ("topic-2", "question_topic")
    assert select_reply(case, "What would you monitor in production?", used, 60)[0] != "correction"
    used[case["correction_after"]] = 1
    assert select_reply(case, "What would you monitor in production?", used, 60) == (
        "correction", "correct_prior_statement")


def test_backend_profile_is_local_and_uses_the_real_duration_and_a_distinct_context(tmp_path):
    catalog = cases()
    settings = Settings(_env_file=None, max_call_duration_seconds=180, recording_enabled=True)
    contexts = []
    for case in catalog:
        scratch = tmp_path / case["id"]
        scratch.mkdir()
        manager, call = local_call(settings, scratch, case)
        assert call.max_seconds == 630 and call.interview.target_seconds == 600
        assert not manager.settings.live_calls_enabled and manager.settings.plivo_auth_id is None
        assert call.recognition["profile"] == "indian_english"
        contexts.append(call.interview.context(373))
    assert '"remaining_seconds":227' in contexts[0]
    assert "Banyan Labs" in contexts[0] and "Banyan Labs" not in contexts[1] and "Banyan Labs" not in contexts[2]
    assert "Cedar Desk" in contexts[2] and "Cedar Desk" not in contexts[0]


def test_opening_only_driver_answers_played_clarifications_and_targets_buffered_playback(monkeypatch, tmp_path):
    case = gate_cases()[1]
    case["turns"].append(PARTICIPATION_CLARIFICATION.copy())
    _, call = local_call(Settings(_env_file=None, recording_enabled=True), tmp_path, case)
    state = call.interview
    events = []
    entries = {fixture_key(case["id"], index): {"file": turn["label"], "samples": FRAME,
                "speech_start_sample": 0, "speech_end_sample": FRAME}
               for index, turn in enumerate(case["turns"])}
    monkeypatch.setattr(sana_adaptive, "read_wav", lambda path: path.name)

    async def no_thinking_delay(_seconds):
        await asyncio.sleep(0)

    monkeypatch.setattr(sana_adaptive, "asyncio", SimpleNamespace(sleep=no_thinking_delay))

    class BufferedPeer:
        delivered = play_progress = last_turn_played = 0
        active_play_until = 0
        checkpoints = []

        def ms(self):
            return self.play_progress

        def log(self, event, **fields):
            events.append((event, fields))

        def acknowledge(self, timestamp):
            state.gate_played_at = timestamp
            self.checkpoints.append(timestamp)

        def prompt(self, timestamp, *, clarify=False):
            state.gate_played_at = None
            state.gate_clarified = clarify
            asyncio.get_running_loop().call_later(.02, self.acknowledge, timestamp)

        def next_buffered_turn(self, *, finished=False):
            if self.last_turn_played:
                call.performance.turns[self.last_turn_played].outcome = "cancelled"
            self.last_turn_played += 1
            call.performance.turns[self.last_turn_played] = SimpleNamespace(outcome="completed" if finished else "active")
            self.play_progress += 40
            self.active_play_until = self.ms() + 400

        def enqueue_speech(self, label):
            self.delivered += 1
            if label == "identity":
                assert state.phase == "identity" and state.gate_played_at == 1
                self.prompt(2, clarify=True)
            elif label == "identity-clarification":
                assert state.phase == "identity" and state.gate_played_at == 2
                state.phase = "availability"
                self.prompt(3)
            elif label == "unclear-participation":
                assert state.phase == "availability" and state.gate_played_at == 3
                self.prompt(4, clarify=True)
            elif label == "availability-clarification":
                assert state.phase == "availability" and state.gate_played_at == 4
                state.phase = "recording"
                call.consent_prompt_played = True
            elif label == "recording":
                assert call.consent_prompt_played and state.phase == "recording"
                call.consent = "granted"
                state.phase = "background"
                state.last_question = "What did you do with Docker?"
                call.transcript.append({"speaker": "assistant", "state": "played", "text": "Walk me through your ticket API"})
            elif label in {"project", "interrupt", "redirect-again"}:
                assert call.consent == "granted"
                self.next_buffered_turn(finished=label == "redirect-again")
            else:
                pytest.fail(f"Unexpected caller fixture {label}")
            return self.ms()

    peer = BufferedPeer()
    peer.acknowledge(1)
    outcome = asyncio.run(schedule_adaptive_interview(case, peer, call, tmp_path, {"entries": entries}, 4))
    assert outcome == "completed"
    deliveries = [fields for event, fields in events if event == "fixture_start"]
    assert [row["reply_label"] for row in deliveries] == [
        "identity", "identity-clarification", "unclear-participation", "availability-clarification", "recording",
        "project", "interrupt", "redirect-again",
    ]
    assert [row["reply_label"] for row in deliveries if row["choice"] == "confirmed_gate_clarification"] == [
        "identity-clarification", "availability-clarification",
    ]
    assert [row["target_turn"] for row in deliveries if row["trigger"] == "playback"] == [1, 2]


def test_frozen_plan_requires_matching_approval_and_shows_unverified_metrics(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, deepgram_api_key="synthetic", gemini_api_key="synthetic",
                        gemini_model="gemini-3.5-flash", gemini_thinking_level="minimal", recording_enabled=True)
    fake = {"source": "locally synthesized speech",
            "entries": {case["id"] + "-04": {"samples": 8_000 * 50, "sha256": "synthetic"} for case in cases()}}
    monkeypatch.setattr("benchmarks.voice_lab.sana_audit.verify", lambda *_: fake)
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    plan = proposal(settings, tmp_path)
    with pytest.raises(ValueError):
        check_approval(plan, "wrong-plan", "100", historical=False)
    assert len(plan["phases"]) == 3 and plan["automatic_retries"] == 0 and plan["pstn_calls"] == 0
    assert check_approval(plan, plan["id"], plan["estimated_upper_usd"], historical=False) > 0
    generated = render(tmp_path, plan)
    assert "No provider requests" in generated.read_text(encoding="utf-8")
    assert "Unverified" in generated.read_text(encoding="utf-8")
    focused = proposal(settings, tmp_path, focused=True)
    assert focused["id"] != plan["id"] and focused["compares_to"] == "58af8846263cc781"
    assert all(leg["seconds"] == 215 and leg["request_limit"] == 12 for leg in focused["phases"])
    ml, full_stack, backend = focused_cases()
    assert ml["post_project_probe"] == "recruitment-next-steps"
    assert full_stack["interview"]["candidate_name"] == "Meera Iyer"
    assert full_stack["interview"]["resume_text"].startswith("Name: Riya Shah")
    assert backend["network"] == "buffered" and backend["unclear_participation"] and backend["interruptions"]
    gates = proposal(settings, tmp_path, gates=True)
    assert gates["compares_to"] == "11eafbefb69a4db8" and gates["pstn_calls"] == gates["automatic_retries"] == 0
    assert len(gates["phases"]) == 2 and gates["maximum_runtime_seconds"] < 300
    assert [leg["request_limit"] for leg in gates["phases"]] == [3, 6]
    assert "Opening and recovery probe" in render(tmp_path, gates).read_text(encoding="utf-8")
    openings = proposal(settings, tmp_path, openings=True)
    assert openings["compares_to"] == "4cf9e71ecbafa821"
    assert [case["opening_topic"] for case in openings["cases"]] == ["frontend", "PostgreSQL"]
    assert len(openings["phases"]) == 2 and all(leg["request_limit"] == 0 for leg in openings["phases"])
    assert "first interview question plays" in render(tmp_path, openings).read_text(encoding="utf-8")
