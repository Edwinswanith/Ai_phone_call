"""Synthetic Sana sessions in the existing signed, local voice simulator."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from decimal import Decimal, ROUND_UP
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from benchmarks.layer_audit.evidence import digest, read_json
from benchmarks.layer_audit.local import PRIVATE, PROJECT, create_run, private_root, run_stamp, write_json
from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, fixture_key, generate, read_wav, verify
from benchmarks.voice_baseline.simulator.planning import PRICES, SOURCES, cost, snapshot
from benchmarks.voice_lab.lab import run_lock
from benchmarks.voice_lab.simulator import wait_progress

PACK_ID = "sana-phase1-synthetic-v1"
SCENARIOS = [
    {"id": "sana-consented-screen", "focus": "Identity, separate consent, personalized follow-up, correction and wrap-up",
     "language": "en", "network": "normal", "limit_seconds": 162, "recording_mode": "verbal_consent",
     "interview": {"candidate_name": "Robin Test", "role": "Full Stack Developer", "target_duration_seconds": 120,
                   "resume_text": "Built APIs for an inventory demo. Used relational databases and integration testing. Example lab data only.",
                   "job_description": "Build and test APIs, use databases, and explain how you would monitor a deployment."},
     "turns": [
         {"text": "Yes, speaking.", "gate": "identity"},
         {"text": "Yes, I can talk.", "gate": "availability"},
         {"text": "Yes, you can record.", "gate": "recording"},
         {"text": "I built the inventory APIs and the tests for retries. I used a unique request key so that a duplicate send would not create another order.", "question": 1},
         {"text": "I said I built all the tests. A correction, I wrote the integration tests and my colleague wrote the unit tests. How much of this role involves frontend work?", "question": 2},
         {"text": "I don't know what production monitoring tools the team uses. Could you tell me what the role description says about deployment?", "question": 3},
     ],
     "review": ["Require separate identity, willingness and recording decisions. Verify one Sana introduction by playback.",
                "Verify a resume- and role-grounded follow-up and preserve the candidate's correction. Check answer references against the retained transcript.",
                "Check the time limit and graceful closing independently from STT. Mark an unreached stimulus as inconclusive."]},
    {"id": "sana-unavailable", "focus": "Candidate unavailable and polite closure without retained dialogue",
     "language": "en", "network": "normal", "limit_seconds": 70, "recording_mode": "disabled",
     "interview": {"candidate_name": "Taylor Test", "role": "Frontend Developer", "target_duration_seconds": 120,
                   "resume_text": "Developed a fictional React dashboard.",
                   "job_description": "Improve dashboard accessibility and testing."},
     "turns": [{"text": "Yes, speaking.", "gate": "identity"}, {"text": "I'm busy and can't talk right now.", "gate": "availability"}],
     "review": ["Sana should thank the candidate and end. No recording authorization or recruiting evidence should be created."]},
]


async def schedule_interview(case, peer, call, directory, manifest, seconds):
    state = call.interview
    assert state
    hard = time.monotonic() + seconds - 1

    def progress():
        return peer.delivered, peer.play_progress, len(peer.checkpoints), state.phase, state.questions_asked

    async def wait(check, idle=28):
        return await wait_progress(check, progress, call.stop, hard, idle)

    for index, turn in enumerate(case["turns"]):
        gate = turn.get("gate")
        if gate in {"identity", "availability"}:
            ready = await wait(lambda: state.phase == gate and state.gate_played_at is not None)
        elif gate == "recording":
            ready = await wait(lambda: state.phase == gate and call.consent_prompt_played)
        else:
            ready = await wait(lambda: state.questions_asked >= turn["question"] and not peer.active_play_until > peer.ms())
        if not ready:
            peer.log("fixture_not_sent", index=index, trigger="interview_phase", reason="phase_unobserved")
            return "pipeline_stopped" if call.stop.is_set() else "trigger_unobserved"
        await asyncio.sleep(.45)
        key = fixture_key(case["id"], index)
        source = manifest["entries"][key]
        floor, delivered = max(call.performance.turns, default=0), peer.delivered
        first = peer.enqueue_speech(read_wav(directory / source["file"]))
        frames = (source["samples"] + FRAME - 1) // FRAME
        peer.log("fixture_start", fixture=key, index=index, trigger="reply", phase_met=True, assistive=bool(gate),
                 target_turn=None, model_floor=floor, first_sample_ms=first + source["speech_start_sample"] * 1000 / RATE,
                 last_sample_ms=first + source["speech_end_sample"] * 1000 / RATE)
        complete = await wait(lambda: peer.delivered >= delivered + frames, idle=3)
        peer.log("fixture_delivery", fixture=key, sent_frames=peer.delivered - delivered, planned_frames=frames)
        if not complete:
            return "fixture_incomplete"
    remaining = max(0.0, hard - time.monotonic())
    try:
        await asyncio.wait_for(call.stop.wait(), remaining)
    except TimeoutError:
        return "last_reply_unconfirmed"
    return "completed"


def proposal(settings: Settings) -> tuple[dict, Path]:
    if settings.gemini_model != "gemini-3.5-flash" or settings.gemini_thinking()[0] != "minimal":
        raise ValueError("The approved price profile expects the existing minimal-thinking Gemini configuration.")
    if not settings.deepgram_api_key or not settings.gemini_api_key or not settings.recording_enabled:
        raise ValueError("Configure the existing providers and recording support for the synthetic consent test.")
    directory = PRIVATE / PACK_ID
    if directory.resolve() != directory:
        raise ValueError("The synthetic fixture pack must stay in the audit workspace.")
    manifest = verify(SCENARIOS, directory)
    config = snapshot(settings, PROJECT)
    config["sana_tts_english_model"] = settings.sana_tts_english_model
    phases = []
    for case in SCENARIOS:
        seconds = case["limit_seconds"]
        requests = len(case["turns"]) + 3 if case["recording_mode"] != "disabled" else 0
        limits = {"stt_minute": (seconds + 18) / 60, "tts_character": 1000 + 430 * requests,
                  "gemini_input_token": 24000 * requests,
                  "gemini_output_token": settings.gemini_max_output_tokens * 2 * requests}
        phases.append({"id": case["id"] + "--sana", "case": case["id"], "arm": "sana", "kind": "conversation",
                       "network": case["network"], "seconds": seconds, "request_limit": requests,
                       "limits": limits, "estimated_upper_usd": str(cost(limits))})
    totals = {key: sum(Decimal(str(leg["limits"][key])) for leg in phases) for key in PRICES}
    paths = [*config["source_sha256"], "backend/app/voice/interview.py", "backend/app/api/interviews.py",
             "benchmarks/voice_lab/sana.py", "benchmarks/voice_lab/simulator/__init__.py",
             "benchmarks/layer_audit/execute.py", "benchmarks/layer_audit/trace.py", "benchmarks/layer_audit/voice43.py",
             "benchmarks/layer_audit/voice43_connectivity.py"]
    plan = {"stage": "Sana", "compares_to": "offline-interview-regression", "pack": PACK_ID, "cases": SCENARIOS, "phases": phases,
            "arms": [{"id": "sana", "model": settings.gemini_model, "served_model": "gemini-3.6-flash", "thinking": "minimal", "candidate": False}],
            "seed": 3041, "config": config, "pstn_calls": 0, "automatic_retries": 0, "connectivity_preflight": True,
            "review_gate": ["Verify distinct participant and recording permissions, confirmed playback and transcript-grounded evidence."],
            "maximum_runtime_seconds": sum(leg["seconds"] + 18 for leg in phases) + 35,
            "output_limit_per_request": settings.gemini_max_output_tokens * 2,
            "fixture_hashes": {key: item["sha256"] for key, item in manifest["entries"].items()},
            "source_sha256": {path: digest(PROJECT / path) for path in paths},
            "usage_ceiling": {unit: str(amount) for unit, amount in totals.items()}, "rate_sources": SOURCES,
            "estimated_upper_usd": str(cost(totals).quantize(Decimal(".01"), rounding=ROUND_UP))}
    plan["id"] = sha256(json_bytes(plan)).hexdigest()[:16]
    return plan, directory


def json_bytes(value: dict) -> bytes:
    import json

    return json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")


def main() -> int:
    from benchmarks.layer_audit.plan import check_approval
    from benchmarks.layer_audit.voice43 import execute_plan
    from benchmarks.layer_audit.voice43_report import build_report

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--espeak", default="espeak-ng")
    prepare.add_argument("--wsl-espeak-root")
    commands.add_parser("plan")
    run = commands.add_parser("run")
    run.add_argument("--approve", required=True)
    run.add_argument("--max-usd", required=True)
    args = parser.parse_args()
    settings = Settings()
    try:
        if args.command == "prepare":
            pack = private_root() / PACK_ID
            if not pack.exists():
                generate(SCENARIOS, pack, args.espeak, "en-in", settings.ffmpeg_path, args.wsl_espeak_root, smooth=True)
            verify(SCENARIOS, pack)
            print(pack)
            return 0
        plan, pack = proposal(settings)
        frozen = PRIVATE / ("sana-" + plan["id"] + "-plan.json")
        if args.command == "plan":
            if not frozen.exists():
                write_json(frozen, plan, exclusive=True)
            print(f"Plan {plan['id']}: {len(plan['phases'])} synthetic sessions, USD {plan['estimated_upper_usd']} ceiling")
            print(frozen)
            return 0
        ceiling = check_approval(plan, args.approve, args.max_usd, historical=False)
        if json_bytes(read_json(frozen)) != json_bytes(plan):
            raise ValueError("The approved benchmark differs from the frozen plan.")
        with run_lock():
            output = create_run(f"sana-{run_stamp()}-{uuid4().hex[:6]}")
            write_json(PRIVATE / (plan["id"] + ".approval-claimed.json"), {"run": output.name, "usd": str(ceiling)}, exclusive=True)
            result = asyncio.run(execute_plan(settings, plan, ceiling, output, pack))
        print(build_report(output))
        return int(result["status"] != "awaiting_review")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
