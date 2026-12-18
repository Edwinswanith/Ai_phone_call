"""Prepare and execute the approved Phase 4.3 signed local voice comparison."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from decimal import Decimal, ROUND_UP
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from benchmarks.voice_baseline.simulator.planning import PRICES, Budget, LimitReached, Meter, cost, snapshot
from benchmarks.voice_lab.lab import run_lock, save_json
from .evidence import digest, read_json
from .execute import e2e, text_request_digest
from .local import PRIVATE, PROJECT, create_run, private_root, read_run, run_stamp, write_json
from .plan import check_approval
from .trace import Trace
from .voice43_connectivity import connectivity_preflight, mark_infrastructure, provider_error
from .voice43_pack import load_pack, prepare_pack

VALIDATED_RUN = "final-validation-20261211-154849-ee039f"
FOCUSED_APP_CHANGES = {f"backend/app/voice/{name}.py" for name in ("opening_guard", "history", "performance", "pipeline")}
ARMS = (
    {"id": "original", "model": "gemini-3.5-flash", "served_model": "gemini-3.6-flash", "thinking": "minimal", "candidate": False},
    {"id": "optimized", "model": "gemini-3.5-flash", "served_model": "gemini-3.6-flash", "thinking": "minimal", "candidate": True},
    {"id": "challenger", "model": "gemini-3.8-flash", "served_model": "gemini-3.8-flash", "thinking": "low", "candidate": True},
)
REVIEW_GATE = (
    "Listen to every final simulated playback, including the app opening and both interruption windows where reached.",
    "Require one app-owned introduction and zero unsolicited introductions in audible candidate speech. Requested identity answers are allowed.",
    "Require complete artifacts, observed interruption stops, and zero stale playback or unauthorized retention. Report timing samples that were unobserved.",
    "Retain raw and guarded text grades separately. A recovery prompt does not count as an answered request.",
    "Grade verified meaning, individual requirements, ambiguity, and naturalness against the scenario checks. Mark missing audio or evidence inconclusive.",
    "Preserve the existing production gate. This diagnostic does not supersede the Phase 4.2D text acceptance results or authorize a rollout.",
)


def arm_settings(settings: Settings, arm: dict) -> Settings:
    return settings.model_copy(update={"cascade_opening_context_enabled": arm["candidate"],
                                       "sana_fast_playback_interruption": arm.get("sana_fast_playback_interruption", False),
                                       "gemini_model": arm["model"], "gemini_thinking_level": arm["thinking"]})


def estimate(settings: Settings, pack: Path, cases: list[dict], manifest: dict, *, focused: bool = False) -> dict:
    validated = read_json(read_run(VALIDATED_RUN) / "plan.json")
    allowed_changes = FOCUSED_APP_CHANGES if focused else set()
    if any(digest(PROJECT / path) != checksum for path, checksum in validated["source_sha256"].items()
           if path.startswith("backend/app/") and path not in allowed_changes):
        raise ValueError("The app sources differ from the Phase 4.2D validated candidate.")
    if (settings.cascade_opening_context_enabled or not settings.gemini_api_key or not settings.deepgram_api_key
            or not settings.recording_enabled or settings.gemini_model != ARMS[0]["model"]
            or settings.gemini_thinking()[0] != ARMS[0]["thinking"]
            or settings.gemini_temperature != validated["temperature"]
            or settings.gemini_max_output_tokens != validated["max_output_tokens_per_request"]):
        raise ValueError("The existing provider configuration and disabled normal-call candidate are required.")
    config = snapshot(settings, PROJECT)
    arms = (ARMS[1],) if focused else ARMS
    phases = []
    for index, case in enumerate(cases):
        seconds = case["limit_seconds"]
        if seconds > settings.max_call_duration_seconds:
            raise ValueError(f"The planned {case['id']} timeout exceeds the production call cap.")
        request_cap = len(case["turns"]) + 2
        limits = {"stt_minute": (seconds + 18) / 60, "tts_character": 550 + 450 * request_cap,
                  "gemini_input_token": 12000 * request_cap,
                  "gemini_output_token": validated["reserved_output_and_thinking_tokens_per_request"] * request_cap}
        for arm in arms[index % len(arms):] + arms[:index % len(arms)]:
            phases.append({"id": f"{case['id']}--{arm['id']}", "case": case["id"], "arm": arm["id"], "kind": "conversation",
                           "network": case["network"], "seconds": seconds, "request_limit": request_cap,
                           "limits": limits, "estimated_upper_usd": str(cost(limits))})
    totals = {key: sum(Decimal(str(leg["limits"][key])) for leg in phases) for key in PRICES}
    sources = ["analysis.py", "evidence.py", "execute.py", "local.py", "report.py", "trace.py", "voice43.py",
               "voice43_connectivity.py", "voice43_pack.py", "voice43_report.py", "voice43_resume.py",
               "voice43_intro_cases.json" if focused else "voice43_cases.json"]
    source_sha256 = {**config["source_sha256"], **{f"benchmarks/layer_audit/{name}": digest(Path(__file__).with_name(name))
                                                 for name in sources}}
    source_sha256.update({path: digest(PROJECT / path) for path in (
        "backend/app/voice/opening_guard.py", "benchmarks/voice_lab/lab.py", "benchmarks/voice_lab/engines.py",
        "benchmarks/voice_lab/simulator/__init__.py", "benchmarks/voice_baseline/simulator/runner.py",
        "benchmarks/voice_baseline/simulator/probe.py", "benchmarks/voice_baseline/simulator/planning.py",
        "benchmarks/voice_baseline/simulator/scoring.py", "benchmarks/voice_baseline/simulator/media.py",
        "benchmarks/voice_baseline/simulator/fixtures.py",
    )})
    proposal = {"compares_to": "7088d82469d585ac" if focused else validated["id"], "stage": "4.3A" if focused else "4.3",
                "pack": pack.name, "cases": cases, "arms": arms,
                "phases": phases, "seed": 4307, "fixture_manifest_sha256": digest(pack / "manifest.json"),
                "wave_sha256": {key: item["sha256"] for key, item in manifest["entries"].items()},
                "source_sha256": source_sha256, "config": config, "review_gate": REVIEW_GATE,
                "automatic_retries": 0, "connectivity_preflight": True, "pstn_calls": 0, "historical_audio": False,
                "maximum_runtime_seconds": sum(leg["seconds"] + 18 for leg in phases) + (45 if focused else 120),
                "request_limit": sum(leg["request_limit"] for leg in phases),
                "output_limit_per_request": validated["reserved_output_and_thinking_tokens_per_request"],
                "rate_sources": {"deepgram": "https://deepgram.com/pricing", "gemini": "https://ai.google.dev/gemini-api/docs/pricing"},
                "pricing": {unit: {"limit": str(amount), "rate_usd": PRICES[unit],
                                   "estimated_upper_usd": str(cost({unit: amount}))}
                            for unit, amount in totals.items()},
                "estimated_upper_usd": str(cost(totals).quantize(Decimal(".01"), rounding=ROUND_UP))}
    proposal["id"] = text_request_digest(proposal)[:16]
    return proposal


async def execute_plan(settings: Settings, plan: dict, ceiling: Decimal, directory: Path, pack: Path) -> dict:
    cases = {case["id"]: case for case in plan["cases"]}
    arms = {arm["id"]: arm for arm in plan["arms"]}
    budget = Budget(ceiling)
    began = time.monotonic()
    status_path = directory / "status.json"
    wall_seconds = plan["maximum_runtime_seconds"]
    deadline = min(time.time() + wall_seconds, plan.get("recovery", {}).get("deadline_epoch", float("inf")))
    wall_seconds = min(wall_seconds, deadline - time.time())
    status = {"plan": plan["id"], "status": "running", "active": None, "completed_legs": [], "reserved_usd": "0",
              "active_upper_usd": None, "deadline_epoch": deadline, "estimated_cap_usd": str(ceiling), "preflight": []}
    write_json(directory / "plan.json", plan, exclusive=True)
    save_json(status_path, status)
    for leg in plan["phases"]:
        remaining = wall_seconds - (time.monotonic() - began)
        if (directory / "stop").exists() or remaining <= 0:
            status.update(status="stopped", reason="requested stop or wall limit")
            break
        if plan.get("connectivity_preflight"):
            preflight = await connectivity_preflight(settings, min(5, remaining))
            status["preflight"].append({"leg": leg["id"], "endpoints": preflight})
            remaining = wall_seconds - (time.monotonic() - began)
            if not all(item["reachable"] for item in preflight):
                status.update(status="infrastructure_blocked", reason="provider connectivity preflight failed")
                break
            if (directory / "stop").exists() or remaining <= 0:
                status.update(status="stopped", reason="requested stop or wall limit")
                break
        upper = cost(leg["limits"])
        if upper > budget.cap - budget.reserved:
            status.update(status="stopped", reason="remaining budget cannot cover the next session")
            break
        status.update(active=leg["id"], active_upper_usd=str(upper))
        save_json(status_path, status)
        out = directory / leg["id"]
        out.mkdir()
        trace = Trace(out / "trace-progress.jsonl")
        trace.checkpoint("audit.start", leg=leg["id"], reserved_upper_usd=str(upper))
        meter = Meter(budget, leg["limits"], leg["request_limit"], plan["output_limit_per_request"])
        arm = arms[leg["arm"]]
        phase = {**leg, "scenario": cases[leg["case"]], "seed": plan["seed"]}
        print("Voice validation", leg["id"], flush=True)
        try:
            async with asyncio.timeout(min(remaining, leg["seconds"] + 18)):
                result = await e2e(arm_settings(settings, arm), phase, out, trace, meter, directory,
                                   fixture_pack=pack)
        except LimitReached as exc:
            result = {"status": "failed", "outcome": "budget_stop", "budget_stop": str(exc)}
        except TimeoutError as exc:
            result = {"status": "inconclusive_infrastructure", "outcome": "runner_timeout",
                      "runner_error": provider_error(exc)}
        except Exception as exc:
            result = {"status": "inconclusive_infrastructure", "outcome": "runner_error",
                      "runner_error": provider_error(exc)}
        finally:
            trace.write(out)
        mark_infrastructure(result, trace.provider_failures)
        served = sorted({request["returned_model"] for request in result.get("gemini_requests", []) if request["returned_model"]})
        result.update(arm=arm["id"], case=leg["case"], served_models=served, trace_truncated=trace.truncated,
                      reserved_usage=meter.reservations)
        save_json(out / "metrics.json", result)
        status["completed_legs"].append(leg["id"])
        status.update(active=None, active_upper_usd=None, reserved_usd=str(budget.reserved))
        if result.get("critical") or result.get("budget_stop") or budget.stopped or trace.truncated:
            status.update(status="stopped", reason=result.get("critical") or result.get("budget_stop") or "budget or trace limit")
        elif any(model != arm["served_model"] for model in served):
            status.update(status="stopped", reason="unexpected Gemini served model")
        save_json(status_path, status)
        if status["status"] == "stopped":
            break
    if status["status"] == "running":
        status["status"] = "awaiting_review"
    status["active"] = None
    save_json(status_path, status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--espeak", default="espeak-ng")
    prepare.add_argument("--wsl-espeak-root")
    prepare.add_argument("--english", default="en-in")
    prepare.add_argument("--focused", action="store_true")
    commands.add_parser("plan").add_argument("--focused", action="store_true")
    approved = commands.add_parser("run")
    approved.add_argument("--focused", action="store_true")
    approved.add_argument("--approve", required=True)
    approved.add_argument("--max-usd", required=True)
    report = commands.add_parser("report")
    report.add_argument("run_id")
    args = parser.parse_args()
    try:
        if args.command == "report":
            from .voice43_report import build_report

            print(build_report(read_run(args.run_id)))
            return 0
        settings = Settings()
        if args.command == "prepare":
            print(prepare_pack(espeak=args.espeak, wsl_root=args.wsl_espeak_root, english=args.english,
                               ffmpeg=settings.ffmpeg_path, focused=args.focused))
            return 0
        pack, cases, manifest = load_pack(focused=args.focused)
        proposal = estimate(settings, pack, cases, manifest, focused=args.focused)
        frozen = PRIVATE / f"voice43-{proposal['id']}-plan.json"
        if args.command == "plan":
            if not frozen.exists():
                write_json(frozen, proposal, exclusive=True)
            print(f"Plan {proposal['id']}: {len(proposal['phases'])} simulated sessions, USD {proposal['estimated_upper_usd']} ceiling")
            print(frozen)
            return 0
        ceiling = check_approval(proposal, args.approve, args.max_usd, historical=False)
        if text_request_digest(read_json(frozen)) != text_request_digest(proposal):
            raise ValueError("The frozen proposal no longer matches the exact planned run.")
        from .voice43_report import build_report

        with run_lock():
            receipt = private_root() / f"{proposal['id']}.approval-claimed.json"
            if receipt.exists():
                raise ValueError("This approval has already been claimed. Inspect the recorded run before continuing untouched sessions.")
            folder = create_run(f"voice43-{run_stamp()}-{uuid4().hex[:6]}")
            write_json(receipt, {"run": folder.name, "usd": str(ceiling)}, exclusive=True)
            print("Voice validation run", folder.name, flush=True)
            result = asyncio.run(execute_plan(settings, proposal, ceiling, folder, pack))
        print(build_report(folder))
        return int(result["status"] != "awaiting_review")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
