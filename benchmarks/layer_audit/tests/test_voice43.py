import asyncio
import json
import socket
from decimal import Decimal

import pytest

from app.config import Settings
from app.voice.deepgram_speech import DeepgramSpeechError
from benchmarks.layer_audit import voice43
from benchmarks.layer_audit.execute import record_usage, synthetic_session
from benchmarks.layer_audit.voice43_connectivity import mark_infrastructure, provider_error
from benchmarks.layer_audit.voice43_report import build_report, summarize
from benchmarks.layer_audit.voice43_resume import recover_scope
from benchmarks.voice_baseline.simulator.planning import Budget, Meter
from benchmarks.voice_baseline.simulator.probe import Evidence
from benchmarks.voice_baseline.simulator.scoring import recognition


def test_voice43_summary_pools_recognition_and_keeps_unobserved_trials_visible():
    row = {"complete": False, "status": "fail", "stale_playback_count": 0,
           "fixture_deliveries": [{"sent_frames": 50, "planned_frames": 50}],
           "turns": [{"recognition": recognition("one two", "one")}],
           "latency_samples_ms": {"speech_end_to_simulated_playback": [400]}, "usage": {}}
    result = summarize([row], scheduled_cases=2, scheduled_turns=4)
    assert result["legs_observed"] == result["delivered_turns"] == 1
    assert result["scheduled_cases"] == 2 and result["scheduled_turns"] == 4
    assert result["word_error_rate"] == .5
    assert result["latency_ms"]["speech_end_to_simulated_playback"]["p95"] == 400
    assert result["listening_status"] == "pending"


def test_voice43_critical_media_result_stops_before_another_arm(monkeypatch, tmp_path):
    invoked = []

    async def critical(settings, phase, *_args, fixture_pack):
        invoked.append((settings.cascade_opening_context_enabled, settings.gemini_model, phase["scenario"]["id"], fixture_pack))
        return {"status": "fail", "outcome": "completed", "critical": ["stale playback"], "stale_playback_count": 1}

    case = {"id": "fixture", "turns": [{"text": "Could you explain that?"}], "review": []}
    leg = {"id": "fixture--original", "case": "fixture", "arm": "original", "request_limit": 2, "limits": {}, "seconds": 20}
    phases = [leg, {**leg, "id": "fixture--optimized", "arm": "optimized"}]
    plan = {"id": "offline-check", "stage": "4.3", "cases": [case], "arms": voice43.ARMS, "phases": phases,
            "maximum_runtime_seconds": 30, "seed": 1, "output_limit_per_request": 1024, "review_gate": voice43.REVIEW_GATE}
    settings = Settings(_env_file=None)
    monkeypatch.setattr(voice43, "e2e", critical)
    status = asyncio.run(voice43.execute_plan(settings, plan, Decimal("1"), tmp_path, tmp_path))
    assert invoked == [(False, "gemini-3.5-flash", "fixture", tmp_path)]
    assert status["status"] == "stopped" and status["reason"] == ["stale playback"]
    assert not (tmp_path / "fixture--optimized").exists()
    report = build_report(tmp_path)
    assert "Listening review pending" in report.read_text(encoding="utf-8")
    assert (tmp_path / "VOICE43_LISTENING.html").is_file()


def test_voice_preflight_uses_verified_tls_and_blocks_before_any_spend(monkeypatch, tmp_path):
    endpoints = []

    class ProbeWriter:
        closed = False

        def close(self):
            self.closed = True

        async def wait_closed(self):
            assert self.closed

    async def connection(host, port, *, ssl):
        endpoints.append(host)
        assert port == 443 and ssl.check_hostname
        if host == "api.in.deepgram.com":
            raise socket.gaierror(11001, "not public evidence")
        return None, ProbeWriter()

    async def must_not_run(*args, **kwargs):
        pytest.fail("An infrastructure failure must stop before the first provider request.")

    monkeypatch.setattr(asyncio, "open_connection", connection)
    monkeypatch.setattr(voice43, "e2e", must_not_run)
    case = {"id": "greeting", "turns": [{"text": "Hi. What can you do?"}], "review": []}
    leg = {"id": "greeting--optimized", "case": "greeting", "arm": "optimized", "limits": {"stt_minute": 1}}
    plan = {"id": "focused-test", "stage": "4.3A", "cases": [case], "arms": voice43.ARMS, "phases": [leg],
            "maximum_runtime_seconds": 20, "connectivity_preflight": True, "review_gate": []}
    settings = Settings(_env_file=None)
    state = asyncio.run(voice43.execute_plan(settings, plan, Decimal("1"), tmp_path, tmp_path))
    assert endpoints == ["api.in.deepgram.com", "generativelanguage.googleapis.com"]
    assert state["status"] == "infrastructure_blocked" and state["active"] is None and state["reserved_usd"] == "0"
    assert state["preflight"][0]["endpoints"][0]["kind"] == "dns"
    assert not (tmp_path / leg["id"]).exists()
    report = build_report(tmp_path).read_text(encoding="utf-8")
    assert "Provider preflight blocked further sessions" in report and "not public evidence" not in report


def test_timeout_has_a_durable_budget_checkpoint_and_infrastructure_result(monkeypatch, tmp_path):
    leg = {"id": "greeting--optimized", "case": "greeting", "arm": "optimized", "limits": {"stt_minute": 1},
           "request_limit": 1, "seconds": 1}
    plan = {"id": "focused-test", "stage": "4.3A", "cases": [{"id": "greeting", "turns": [], "review": []}],
            "arms": voice43.ARMS, "phases": [leg], "seed": 1, "output_limit_per_request": 1024,
            "maximum_runtime_seconds": .5, "review_gate": []}
    invoked = []

    async def time_out(_settings, _phase, directory, trace, meter, _baseline, *, fixture_pack):
        state = json.loads((tmp_path / "status.json").read_text())
        assert state["active"] == leg["id"] and Decimal(state["active_upper_usd"]) == Decimal("0.0092")
        invoked.append(directory)
        meter.charge(stt_minute=1)
        trace.bind(synthetic_session())
        trace.event("gemini.request", content={"text": "local consented fixture"})
        trace.checkpoint("provider.attempt", provider="gemini", turn_id=1)
        assert "local consented fixture" not in (directory / "trace-progress.jsonl").read_text()
        await asyncio.sleep(5)

    monkeypatch.setattr(voice43, "e2e", time_out)
    state = asyncio.run(voice43.execute_plan(Settings(_env_file=None), plan, Decimal("1"), tmp_path, tmp_path))
    assert invoked == [tmp_path / leg["id"]] and state["active"] is None
    assert Decimal(state["reserved_usd"]) == Decimal("0.0092")
    metrics = json.loads((invoked[0] / "metrics.json").read_text())
    assert metrics["status"] == "inconclusive_infrastructure" and metrics["outcome"] == "runner_timeout"
    assert [json.loads(row)["event"] for row in (invoked[0] / "trace-progress.jsonl").read_text().splitlines()] == [
        "audit.start", "provider.attempt", "audit.finish",
    ]


@pytest.mark.parametrize("active", [None, "second"])
def test_partial_recovery_only_uses_untouched_sessions_and_original_reservations(tmp_path, active):
    legs = [{"id": name, "limits": {"stt_minute": 5}} for name in ("first", "second", "third")]
    plan = {"id": "focused-test", "phases": legs, "maximum_runtime_seconds": 100}
    state = {"plan": plan["id"], "status": "running" if active else "infrastructure_blocked",
             "active": active, "completed_legs": ["first"], "reserved_usd": "0.03",
             "deadline_epoch": 1000, "active_upper_usd": "0.046" if active else None}
    if active:
        partial = tmp_path / active
        partial.mkdir()
        (partial / "trace-progress.jsonl").write_text('{"event":"provider.attempt"}\n{"eve', encoding="utf-8")
    untouched, receipt = recover_scope(plan, state, tmp_path, Decimal("1"), 950)
    assert [leg["id"] for leg in untouched] == (["third"] if active else ["second", "third"])
    assert receipt["remaining_wall_seconds"] == 50
    assert Decimal(receipt["remaining_cap_usd"]) == Decimal("0.924" if active else "0.97")
    assert receipt["last_durable_event"] == ("provider.attempt" if active else None)
    with pytest.raises(ValueError, match="expired"):
        recover_scope(plan, state, tmp_path, Decimal("1"), 1000)
    (tmp_path / "third").mkdir()
    with pytest.raises(ValueError, match="untouched"):
        recover_scope(plan, state, tmp_path, Decimal("1"), 950)


def test_usage_without_complete_provider_totals_keeps_the_upper_estimate():
    meter = Meter(Budget(Decimal("1")), {}, 3, 1024)
    evidence = Evidence(synthetic_session(), None, meter, requests={
        1: {"finished": True, "usage": {"input": 100, "output": 200}, "input_byte_proxy": 300},
        2: {"finished": False, "usage": {"input": 10, "output": 20}, "input_byte_proxy": 400},
        3: {"finished": True, "usage": {}, "input_byte_proxy": 500},
    })
    assert record_usage(evidence)["gemini_input_token"] == 1000
    assert record_usage(evidence)["gemini_output_token"] == 2248


def test_infrastructure_marks_an_acknowledged_retry_as_recovered():
    result = {"status": "pending_human_review", "performance": {"turns": [
        {"id": 4, "outcome": "completed", "marks_ms": {"gemini_retry_started": 10000}},
    ]}}
    timed_out = {"provider": "gemini", "stage": "request", "kind": "timeout", "turn_id": 4, "attempt": 1}
    mark_infrastructure(result, [timed_out])
    assert result["provider_failures"][0]["recovered"]
    assert "infrastructure_failure" not in result
    failed_retry = {**timed_out, "attempt": 2, "recovered": False}
    mark_infrastructure(result, [timed_out, failed_retry])
    assert result["infrastructure_failure"] == failed_retry


def test_flux_timeout_reports_the_deadline_instead_of_its_internal_cancellation():
    async def synthesis():
        try:
            async with asyncio.timeout(0):
                await asyncio.sleep(1)
        except TimeoutError as error:
            raise DeepgramSpeechError("No first audio", unreachable=True) from error

    with pytest.raises(DeepgramSpeechError) as caught:
        asyncio.run(synthesis())
    assert provider_error(caught.value) == {"kind": "timeout", "error_type": "TimeoutError"}
