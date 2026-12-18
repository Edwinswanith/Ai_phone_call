"""Freeze and run one matched, signed local Sana Backend interview."""

from __future__ import annotations

import argparse
import asyncio
import sys
from decimal import ROUND_UP, Decimal
from pathlib import Path
from shutil import which
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from app.voice.interview import SANA_SYSTEM_PROMPT
from app.voice.recognition import Recognition
from benchmarks.layer_audit import execute as audit_execute
from benchmarks.layer_audit.evidence import digest, read_json
from benchmarks.layer_audit.execute import text_request_digest
from benchmarks.layer_audit.local import PROJECT, create_run, private_root, run_stamp, write_json
from benchmarks.layer_audit.plan import check_approval
from benchmarks.layer_audit.trace import capture
from benchmarks.layer_audit.voice43 import execute_plan
from benchmarks.voice_baseline.simulator.fixtures import verify
from benchmarks.voice_baseline.simulator.planning import PRICES, cost, snapshot
from benchmarks.voice_lab.lab import run_lock
from benchmarks.voice_lab.sana_audit_report import render

BASELINE_RUN = "sana-local-audit-20261216/provider-executed"
STAGE = "Sana final integrated Backend verification"


def freeze(settings: Settings, root: Path) -> tuple[dict, Path]:
    if settings.sana_live_enabled or settings.sana_personal_test_number or settings.cascade_opening_context_enabled:
        raise ValueError("Sana applicant and personal calling and the experimental Aira context must be disabled.")
    if not settings.sana_fast_playback_interruption or settings.sana_technical_keyterms:
        raise ValueError("This run requires the faster validated playback profile and keyterms disabled.")
    if not settings.recording_enabled or not which(settings.ffmpeg_path):
        raise ValueError("The existing consented recording path and ffmpeg are required.")

    archive = root / BASELINE_RUN
    baseline = read_json(archive / "plan.json")
    metrics_path = archive / baseline["phases"][0]["id"] / "metrics.json"
    before = read_json(metrics_path)
    pack = root / baseline["pack"]
    cases = baseline["cases"]
    if (len(cases) != 1 or cases[0]["id"] != "sana-backend"
            or cases[0]["target_duration_seconds"] != 600 or cases[0]["network"] != "buffered"
            or not cases[0]["interruptions"] or not cases[0]["adaptive_interview"]
            or cases[0]["recording_mode"] != "verbal_consent" or len(baseline["phases"]) != 1):
        raise ValueError("The archived ten-minute Backend workload is unavailable.")
    wave_hashes = {key: row["sha256"] for key, row in verify(cases, pack)["entries"].items()}
    if wave_hashes != baseline["fixture_hashes"] or digest(pack / "manifest.json") != baseline["fixture_manifest_sha256"]:
        raise ValueError("The archived fixture files differ from the original approved session.")

    runtime = snapshot(settings, PROJECT)
    previous = baseline["config"]
    stt = Recognition("indian_english", "none").public(settings)
    if ("keyterm" in Recognition("indian_english", "none").provider_options(settings)
            or stt != previous["stt"]
            or runtime["stt_endpoint"] != previous["stt_endpoint"]
            or runtime["gemini"] != previous["gemini"]
            or settings.sana_tts_english_model != previous["tts"]["en"]
            or settings.sana_organization != previous["sana_organization"]
            or not all(runtime["credentials_present"].values())
            or runtime["dependencies"] != previous["dependencies"]):
        raise ValueError("A baseline provider, model, STT parameter, or dependency differs.")
    if baseline["pricing_usd"] != PRICES:
        raise ValueError("The metered benchmark rates differ from the baseline.")
    leg = baseline["phases"][0]
    ceiling = cost(leg["limits"]).quantize(Decimal(".01"), rounding=ROUND_UP)
    typical = cost(before["usage"]).quantize(Decimal(".01"), rounding=ROUND_UP)
    source_names = set(baseline["source_sha256"]) | {
        Path(__file__).relative_to(PROJECT).as_posix(), "benchmarks/layer_audit/evidence.py",
    }
    plan = {
        **baseline,
        "stage": STAGE,
        "compares_to": baseline["id"],
        "baseline": {"path": BASELINE_RUN, "plan_sha256": digest(archive / "plan.json"),
                     "metrics_sha256": digest(metrics_path)},
        "config": {
            **runtime, "stt": stt, "tts": {**previous["tts"], "en": settings.sana_tts_english_model},
            "default_system_instructions": {"sana": SANA_SYSTEM_PROMPT},
            "sana_live_enabled": False, "sana_personal_destination_configured": False,
            "sana_fast_playback_interruption": True, "sana_playback_packet_ms": 20,
            "sana_technical_keyterms": False, "sana_organization": settings.sana_organization,
            "local_simulator_telephony": "signed local media, outbound calling disabled",
        },
        "arms": [baseline["arms"][0] | {"sana_fast_playback_interruption": True}],
        "estimated_upper_usd": str(ceiling),
        "estimated_typical_usd": str(typical),
        "typical_usage_assumptions": before["usage"],
        "source_sha256": {name: digest(PROJECT / name) for name in sorted(source_names)},
        "review_gate": [
            "Require audible playback confirmation for identity, participation, the separate recording notice, "
            "the first résumé and JD question, and closing. Verify the recording starts after consent.",
            "Use the original long project answer, seven priorities, correction, cross-question and two "
            "buffered playback interruption clips. Compare the same received fixtures and report unreached stimuli.",
            "Verify runtime diagnostics for the faster detector, 20 ms playback packets and zero interview keyterms.",
            "Require stable cancellation with zero stale playback and recovery on both intended interruptions.",
            "Review raw Gemini, actual Flux text, acknowledged playback, and all structured report citations.",
            "Require zero unsupported recruitment commitments and separate functional failure from latency targets.",
            "Report actual word error, JD evidence, median and P95 latency, stops and recovery, and metered provider usage.",
        ],
        "additional_observation": "Trace redacted opening acknowledgements and recording-start state throughout the interview.",
    }
    del plan["id"]
    plan["id"] = text_request_digest(plan)[:16]
    return plan, pack


def capture_with_opening(trace, evidence, *, use_provider_meter: bool, interview_opening: bool):
    return capture(trace, evidence, use_provider_meter=use_provider_meter, interview_opening=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve")
    parser.add_argument("--max-usd")
    args = parser.parse_args()
    settings = Settings()
    root = private_root()
    plan, pack = freeze(settings, root)
    frozen = root / f"sana-final-integrated-{plan['id']}-plan.json"
    if not args.approve:
        if not frozen.exists():
            write_json(frozen, plan, exclusive=True)
        print(f"{frozen} | US${plan['estimated_typical_usd']} typical | US${plan['estimated_upper_usd']} ceiling "
              f"| {plan['maximum_runtime_seconds']}s", flush=True)
        return 0

    ceiling = check_approval(plan, args.approve, args.max_usd or "", historical=False)
    if read_json(frozen) != plan:
        raise ValueError("The approved sources, configuration, budget, or fixtures changed.")
    with run_lock():
        receipt = root / f"{plan['id']}.approval-claimed.json"
        if receipt.exists():
            raise ValueError("This one-session approval was already claimed.")
        run = create_run(f"sana-final-integrated-{run_stamp()}-{plan['id'][:6]}")
        write_json(receipt, {"run": run.name, "estimated_ceiling_usd": str(ceiling)}, exclusive=True)
        print(run, flush=True)
        with patch.object(audit_execute, "capture", capture_with_opening):
            status = asyncio.run(execute_plan(settings, plan, ceiling, run, pack))
    render(run, plan)
    leg = run / plan["phases"][0]["id"]
    if (leg / "metrics.json").is_file():
        result = read_json(leg / "metrics.json")
        if result.get("interview_report"):
            write_json(leg / "interview-report.json", result["interview_report"], exclusive=True)
    print(status["status"], flush=True)
    return int(status["status"] != "awaiting_review")


if __name__ == "__main__":
    raise SystemExit(main())
