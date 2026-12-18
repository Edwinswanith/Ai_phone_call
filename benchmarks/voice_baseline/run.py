"""Phase 3D commands. Only the explicitly approved 'run' command contacts providers."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / "backend"))

from simulator.fixtures import dump, generate, load, verify
from simulator.planning import Budget, LimitReached, Meter, plan, select, snapshot
from simulator.reports import write_reports

STAGES = ("smoke", "core", "extended", "repeat")


def validate_approval(args, proposal):
    if args.approve != proposal["id"]:
        raise ValueError(f"Explicit approval for plan {proposal['id']} is required.")
    cap = Decimal(args.max_usd)
    if not cap.is_finite() or cap <= 0:
        raise ValueError("The maximum estimated budget must be a positive finite number.")
    if cap < Decimal(proposal["estimated_upper_cost_usd"]):
        raise ValueError("The maximum estimated budget is below the approved stage's conservative estimate.")
    if not 1 <= args.max_minutes <= 240:
        raise ValueError("The execution limit must be between 1 and 240 minutes.")
    return cap


async def run_live(settings, config: dict, scenarios: list[dict], manifest: dict, rubric: dict,
                   proposal: dict, cap: Decimal, minutes: int) -> dict:
    from simulator.runner import execute, save_media
    from simulator.scoring import case_result

    now = datetime.now(timezone(timedelta(hours=5, minutes=30), name="IST"))
    identifier = f"{now:%Y%m%d-%H%M%S}-IST-{proposal['stage']}-{uuid4().hex[:6]}"
    budget = Budget(cap)
    result = {"status": "real_provider_running", "stage": proposal["stage"], "run_id": identifier,
              "started_at": now.isoformat(), "configuration": config, "scenarios": scenarios,
              "plans": [proposal], "rows": [], "aborted": None, "max_estimated_usd": str(cap),
              "max_minutes": minutes, "simulated_playback_only": True}
    rows = result["rows"]
    started = time.monotonic()
    for index, ((case, network), caps) in enumerate(zip(select(scenarios, proposal["stage"]), proposal["cases"]), 1):
        seconds = caps["max_seconds"]
        if budget.stopped or time.monotonic() - started + seconds + 18 > minutes * 60:
            result["aborted"] = "Estimated budget or stage time limit reached before the next scenario."
            break
        run_id = f"{index:02d}-{case['id']}-{network}"
        meter = Meter(budget, caps["limits"], caps["request_limit"], 2 * config["gemini"]["max_output_tokens"])
        try:
            meter.charge(stt_minute=caps["limits"]["stt_minute"])
        except LimitReached as exc:
            result["aborted"] = str(exc)
            break
        with tempfile.TemporaryDirectory(prefix="scenario-", dir=ROOT / "results") as directory:
            call, peer, evidence, manager, outcome = await execute(
                settings, case, network, 20261211 + index, seconds, Path(directory),
                ROOT / "audio_fixtures", manifest, meter,
            )
            row = case_result(case, call, peer, evidence, outcome)
            artifacts = save_media(manager, call, peer, ROOT / "recordings" / identifier / run_id,
                                   ROOT / "transcripts" / identifier / (run_id + ".json"))
        row.update(run_id=run_id, language=case["language"], network=network,
                   artifacts={key: Path(path).relative_to(ROOT).as_posix() for key, path in artifacts.items()},
                   estimated_reserved_usd=str(meter.budget.reserved))
        rows.append(row)
        print(f"{run_id} {row['status']} ({outcome})", flush=True)
        if evidence.stop_reason or row["critical"]:
            result["aborted"] = evidence.stop_reason or "Critical benchmark failure."
        dump(ROOT / "results" / (identifier + ".json"), result)
        if result["aborted"]:
            break
    result["status"] = "real_provider_partial" if result["aborted"] else "real_provider_executed"
    dump(ROOT / "results" / (identifier + ".json"), result)
    write_reports(ROOT, result, rubric)
    return result


def main() -> int:
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    fixtures = command.add_parser("fixtures")
    fixtures.add_argument("--espeak", default="espeak-ng")
    fixtures.add_argument("--wsl-espeak-root")
    fixtures.add_argument("--english", default="windows-en-IN" if sys.platform == "win32" else "en-gb")
    command.add_parser("prepare", help="Save the snapshot, cost plans and pending reports offline")
    quote = command.add_parser("plan")
    quote.add_argument("--stage", choices=STAGES, required=True)
    execute = command.add_parser("run")
    execute.add_argument("--stage", choices=STAGES, required=True)
    execute.add_argument("--approve", required=True)
    execute.add_argument("--max-usd", required=True)
    execute.add_argument("--max-minutes", type=int, default=60)
    render = command.add_parser("report")
    render.add_argument("--result", type=Path, required=True)
    render.add_argument("--human-review", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    scenarios = load(ROOT / "scenarios.json")["scenarios"]
    rubric = load(ROOT / "scoring_rubric.json")
    settings = Settings()
    try:
        if args.command == "fixtures":
            manifest = generate(scenarios, ROOT / "audio_fixtures", args.espeak, args.english,
                                settings.ffmpeg_path, args.wsl_espeak_root)
            print(f"Prepared {len(manifest['entries'])} local speech fixtures.")
            return 0
        if args.command == "report":
            result = load(args.result)
            write_reports(ROOT, result, rubric, load(args.human_review) if args.human_review else None)
            return 0
        manifest = verify(scenarios, ROOT / "audio_fixtures")
        config = snapshot(settings, PROJECT)
        if args.command == "prepare":
            proposals = [plan(config, select(scenarios, stage), manifest, rubric, stage) for stage in STAGES]
            dump(ROOT / "configuration_snapshot.json", config)
            dump(ROOT / "reports" / "VOICE_BASELINE_COST_PLANS.json", proposals)
            write_reports(ROOT, {"status": "awaiting_real_provider_approval", "rows": [], "scenarios": scenarios,
                                 "configuration": config, "plans": proposals}, rubric)
            for proposal in proposals:
                print(f"{proposal['stage']}: {len(proposal['cases'])} runs, USD {proposal['estimated_upper_cost_usd']}, plan {proposal['id']}")
            return 0
        proposal = plan(config, select(scenarios, args.stage), manifest, rubric, args.stage)
        if args.command == "plan":
            for line in proposal["cases"]:
                print(f"{line['id']} {line['network']} USD {float(line['cost_usd']):.4f}")
            print(f"Plan {proposal['id']}, estimated cap USD {proposal['estimated_upper_cost_usd']}")
            return 0
        cap = validate_approval(args, proposal)
        if settings.conversation_blockers():
            raise ValueError("The existing voice configuration has unresolved conversation readiness blockers.")
        output = asyncio.run(run_live(settings, config, scenarios, manifest, rubric, proposal, cap, args.max_minutes))
    except (ValueError, InvalidOperation, LimitReached) as error:
        parser.exit(2, f"Benchmark stopped: {error}\n")
    return 1 if output["aborted"] or len(output["rows"]) != len(proposal["cases"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
