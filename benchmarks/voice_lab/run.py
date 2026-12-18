"""Plan, approve, execute and report isolated, synthetic Voice AI Lab runs."""

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "backend"))

from app.config import Settings
from benchmarks.voice_baseline.simulator.fixtures import load
from benchmarks.voice_lab.corpus import import_human
from benchmarks.voice_lab.diagnostics import RUN_ID
from benchmarks.voice_lab.lab import approve, make_plan, run_plan, save_json, timestamp
from benchmarks.voice_lab.reports import write_reports


def run_worker(settings, run_id):
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid run identifier.")
    folder = ROOT / "results" / run_id
    approval = load(folder / "approval.json")
    status = folder / "status.json"
    try:
        # Exclusive receipt prevents accidental repeats of the same approval.
        with (folder / "started").open("x", encoding="ascii") as receipt:
            receipt.write(timestamp())
    except FileExistsError:
        return 2
    try:
        plan = make_plan(settings, **approval["inputs"])
        maximum = approve(plan, approval["plan"], approval["maximum"])
        run = asyncio.run(run_plan(settings, plan, maximum, run_id))
        return int(run["status"] != "complete")
    except Exception as exc:
        state = load(status)
        reason = str(exc) if isinstance(exc, ValueError) and str(exc) in {
            "The plan changed. Review a new quote before approval.", "A lab worker is already running."
        } else f"Worker stopped with {type(exc).__name__}."
        save_json(status, {**state, "status": "partial", "current": None, "finished_at": timestamp(), "reason": reason})
        return 2


def queue_run(run_id, inputs, plan, maximum):
    folder = ROOT / "results" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "approval.json", {"inputs": inputs, "plan": plan["id"], "maximum": str(maximum)})
    state = {"id": run_id, "plan": plan["id"], "status": "queued", "started_at": timestamp(), "current": None,
             "diagnostic": plan["inputs"]["diagnostic"], "total": len(plan["cases"]), "rows": [], "reason": None,
             "maximum_usd": str(maximum), "estimated_upper_cost_usd": plan["estimated_upper_cost_usd"],
             "reserved_usd": "0", "simulated_only": True}
    save_json(folder / "status.json", state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "plan", "run"):
        command = sub.add_parser(name)
        command.add_argument("--engine", choices=("compare", "cascade", "native"), default="compare")
        command.add_argument("--stage", choices=("smoke", "standard", "full"), default="smoke")
        command.add_argument("--language", choices=("all", "en", "ta", "mixed"), default="all")
        command.add_argument("--model")
        command.add_argument("--case", dest="scenarios", action="append", default=[])
        command.add_argument("--network", choices=("scenario", "normal", "jitter", "buffered"), default="scenario")
        command.add_argument("--diagnostic", choices=("conversation", "stt", "llm", "tts"), default="conversation")
        command.add_argument("--reference-run")
        command.add_argument("--fixture", default="synthetic-v1")
        if name == "run":
            command.add_argument("--approve", required=True)
            command.add_argument("--max-usd", required=True)
    sub.add_parser("worker").add_argument("run_id")
    fixtures = sub.add_parser("import-fixtures")
    fixtures.add_argument("identifier")
    fixtures.add_argument("source", type=Path)
    fixtures.add_argument("--case", action="append", required=True)
    fixtures.add_argument("--consent-reference", required=True)
    fixtures.add_argument("--confirm-authorized-public-scripts", action="store_true", required=True)
    report = sub.add_parser("report")
    report.add_argument("run_id")
    report.add_argument("--human-review", type=Path)
    args = parser.parse_args()
    settings = Settings()
    if args.command == "worker":
        return run_worker(settings, args.run_id)
    if args.command == "import-fixtures":
        try:
            count = import_human(args.identifier, args.source, args.consent_reference, args.case)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"Imported and pinned {count} clips including the local notices.")
        return 0
    if args.command == "report":
        if not RUN_ID.fullmatch(args.run_id):
            parser.error("Choose an existing run identifier.")
        state = load(ROOT / "results" / args.run_id / "status.json")
        plan = load(ROOT / "configuration_snapshots" / (args.run_id + ".json"))
        reviews = load(args.human_review) if args.human_review else None
        write_reports(ROOT / "reports" / args.run_id, state, plan, reviews)
        return 0
    inputs = vars(args).copy()
    command = inputs.pop("command")
    signature, cap = inputs.pop("approve", None), inputs.pop("max_usd", None)
    try:
        plan = make_plan(settings, **inputs)
        for engine, amount in plan["by_engine_usd"].items():
            print(f"{engine} estimated upper cost USD {amount}")
        print(f"{len(plan['cases'])} scenario runs, USD {plan['estimated_upper_cost_usd']}, plan {plan['id']}")
        if command == "prepare":
            save_json(ROOT / "configuration_snapshots" / "pending-smoke.json", plan)
            write_reports(ROOT / "reports", {"status": "awaiting_approval", "rows": []}, plan)
        if command == "run":
            maximum = approve(plan, signature, cap)
            run_id = uuid4().hex
            queue_run(run_id, plan["inputs"], plan, maximum)
            print(f"Run {run_id}", flush=True)
            return run_worker(settings, run_id)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
