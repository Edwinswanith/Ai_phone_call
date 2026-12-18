"""Local voice audit entry point. Only approved run commands perform inference."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from .evidence import baseline, read_json
from .local import PRIVATE, create_run, delete_run, expired_runs, private_root, read_run, run_stamp, write_json
from .plan import candidate_estimate, check_approval, estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("snapshot")
    commands.add_parser("plan")
    commands.add_parser("expired")
    approved = commands.add_parser("run-baseline")
    approved.add_argument("--approve", required=True)
    approved.add_argument("--max-usd", required=True)
    approved.add_argument("--include-authorized-caller-replay", action="store_true")
    comparison_plan = commands.add_parser("plan-candidate")
    comparison_plan.add_argument("--before", required=True)
    comparison = commands.add_parser("run-candidate")
    comparison.add_argument("--before", required=True)
    comparison.add_argument("--approve", required=True)
    comparison.add_argument("--max-usd", required=True)
    text_phases = {"focused-text": "4.2", "refinement-text": "4.2B", "controls-text": "4.2C"}
    for scope in text_phases:
        commands.add_parser(f"plan-{scope}")
        text_run = commands.add_parser(f"run-{scope}")
        text_run.add_argument("--approve", required=True)
        text_run.add_argument("--max-usd", required=True)
    report = commands.add_parser("report")
    report.add_argument("--run")
    remove = commands.add_parser("delete")
    remove.add_argument("run")
    remove.add_argument("--confirm-delete", required=True)
    arguments = parser.parse_args()
    try:
        if arguments.command == "expired":
            for name in expired_runs():
                print(name)
            return 0
        if arguments.command == "delete":
            if arguments.run != arguments.confirm_delete:
                raise ValueError("Pass the exact run name to --confirm-delete.")
            delete_run(arguments.run)
            return 0
        if arguments.command == "report":
            from .report import build_report
            snapshot_name = read_json(private_root() / "BASELINE.json")["run"]
            target = read_run(arguments.run) if arguments.run else None
            print(build_report(read_run(snapshot_name), target))
            return 0
        settings = Settings()
        if arguments.command == "snapshot":
            if (PRIVATE / "BASELINE.json").exists():
                raise ValueError("An unchanged baseline is already pinned. Preserve it.")
            folder = create_run("baseline-" + run_stamp())
            baseline(settings, folder)
            write_json(folder.parent / "BASELINE.json", {"run": folder.name}, exclusive=True)
            print(folder.name)
            return 0
        candidate = arguments.command in {"plan-candidate", "run-candidate"}
        text_phase = text_phases.get(arguments.command.partition("-")[2])
        if text_phase:
            from .context_eval import focused_estimate, run_focused

            proposal = asyncio.run(focused_estimate(settings, phase=text_phase))
        else:
            proposal = candidate_estimate(settings, read_run(arguments.before)) if candidate else estimate(settings)
        if arguments.command == "plan" or arguments.command.startswith("plan-"):
            print(f"Plan {proposal['id']} estimated upper spend USD {proposal['estimated_upper_usd']}")
            for item in proposal["pricing"]:
                print(f"{item['usage']} {item['maximum']:.2f} units at USD {item['rate_usd']}, "
                      f"capped estimate USD {float(item['estimate_usd']):.4f}")
            if text_phase:
                print(f"{proposal['request_limit']} Gemini text requests only. Wall limit {proposal['max_runtime_seconds']} seconds.")
            else:
                print(f"Wall limit {proposal['maximum_runtime_seconds']} seconds. No PSTN calls or automatic retries.")
            return 0
        maximum = check_approval(proposal, arguments.approve, arguments.max_usd,
                                 historical=getattr(arguments, "include_authorized_caller_replay", False))
        from .execute import run
        prefix = arguments.command.removeprefix("run-") + "-" if text_phase else (
            "after-" if candidate else "before-"
        )
        folder = create_run(prefix + run_stamp() + "-" + uuid4().hex[:6])
        try:
            write_json(folder.parent / (proposal["id"] + ".approval-claimed.json"),
                       {"run": folder.name, "usd": str(maximum)}, exclusive=True)
        except FileExistsError as exc:
            raise ValueError("This approved plan already has an execution receipt. There is no automatic retry.") from exc
        print("Audit run", folder.name, flush=True)
        if text_phase:
            result = asyncio.run(run_focused(settings, proposal, maximum, folder))
            print("Focused text status", result["status"], "reserved USD", result["reserved_usd"])
            return int(result["status"] != "awaiting_review")
        result = asyncio.run(run(settings, proposal, maximum, folder, read_run(proposal["baseline"])))
        print("Audit status", result["status"], "reserved USD", result["reserved_usd"])
        return int(result["status"] != "finished")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
