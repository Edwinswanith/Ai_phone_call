"""Continue untouched legs after an interrupted Phase 4.3 worker."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from benchmarks.voice_baseline.simulator.planning import cost
from benchmarks.voice_lab.lab import run_lock
from .evidence import read_json
from .execute import text_request_digest
from .local import IST, PRIVATE, create_run, read_run, run_stamp, write_json
from .plan import check_approval
from .voice43 import estimate, execute_plan
from .voice43_pack import load_pack


def recover_scope(plan: dict, checkpoint: dict, original: Path, cap: Decimal, now: float) -> tuple[list[dict], dict]:
    schedule = plan["phases"]
    completed = checkpoint["completed_legs"]
    active = checkpoint["active"]
    count = len(completed)
    if (checkpoint["plan"] != plan["id"] or checkpoint["status"] not in {"running", "infrastructure_blocked"}
            or (original / "stop").exists() or count >= len(schedule)
            or completed != [leg["id"] for leg in schedule[:count]]
            or (active is not None and (checkpoint["status"] != "running" or active != schedule[count]["id"]))):
        raise ValueError("The checkpoint does not show a recoverable interruption.")
    untouched = schedule[count + int(active is not None):]
    if not untouched or any((original / leg["id"]).exists() for leg in untouched):
        raise ValueError("No provably untouched sessions remain.")
    deadline = checkpoint.get("deadline_epoch")
    if deadline is None:
        match = re.fullmatch(r"voice43-(\d{8}-\d{6})-[0-9a-f]{6}", original.name)
        if not match:
            raise ValueError("The original start time cannot be verified.")
        started = datetime.strptime(match[1], "%Y%m%d-%H%M%S").replace(tzinfo=IST)
        deadline = started.timestamp() + plan["maximum_runtime_seconds"]
    seconds_left = int(deadline - now)
    confirmed = Decimal(checkpoint["reserved_usd"])
    uncertain = cost(schedule[count]["limits"]) if active else Decimal(0)
    if not confirmed.is_finite() or confirmed < 0 or (active and checkpoint.get("active_upper_usd") is not None
                                                       and Decimal(checkpoint["active_upper_usd"]) != uncertain):
        raise ValueError("The recovery reservation is inconsistent with the approved plan.")
    remaining = cap - confirmed - uncertain
    if seconds_left <= 0 or remaining <= 0:
        raise ValueError("The approved wall time or estimated budget has expired.")
    last_checkpoint = None
    if active and (journal := original / active / "trace-progress.jsonl").is_file():
        with journal.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    last_checkpoint = json.loads(line)["event"]
                except (ValueError, KeyError):
                    # A killed worker may leave the final line incomplete.
                    break
    return untouched, {"approved_plan": plan["id"], "original_run": original.name,
                       "completed_before_recovery": completed, "partial_unverified_leg": active,
                       "last_durable_event": last_checkpoint, "reserved_completed_usd": str(confirmed),
                       "reserved_partial_usd": str(uncertain), "remaining_cap_usd": str(remaining),
                       "remaining_wall_seconds": seconds_left, "deadline_epoch": deadline}


def resume(approval: str, maximum: str, *, focused: bool = False) -> int:
    settings = Settings()
    pack, cases, manifest = load_pack(focused=focused)
    plan = estimate(settings, pack, cases, manifest, focused=focused)
    cap = check_approval(plan, approval, maximum, historical=False)
    with run_lock():
        receipt = read_json(PRIVATE / f"{approval}.approval-claimed.json")
        original = read_run(receipt["run"])
        if receipt["usd"] != str(cap) or text_request_digest(read_json(original / "plan.json")) != text_request_digest(plan):
            raise ValueError("The receipt and run must match the exact frozen plan.")
        if (original / "continuation.json").exists():
            raise ValueError("This run already has a continuation receipt.")
        untouched, recovery = recover_scope(plan, read_json(original / "status.json"), original, cap, time.time())
        continuation = create_run(f"voice43-resume-{run_stamp()}-{uuid4().hex[:6]}")
        recovery["continuation_run"] = continuation.name
        write_json(original / "continuation.json", recovery, exclusive=True)
        write_json(continuation / "recovery.json", recovery, exclusive=True)
        remaining, seconds_left = Decimal(recovery["remaining_cap_usd"]), recovery["remaining_wall_seconds"]
        segment = {**plan, "phases": untouched, "maximum_runtime_seconds": seconds_left, "recovery": recovery}
        segment["id"] = text_request_digest({key: value for key, value in segment.items() if key != "id"})[:16]
        print(f"Continuing {len(untouched)} untouched legs in {continuation.name}. USD {remaining} available. "
              f"{seconds_left} seconds remain on the original clock.", flush=True)
        status = asyncio.run(execute_plan(settings, segment, remaining, continuation, pack))
        print(status["status"], len(status["completed_legs"]), status["reserved_usd"], flush=True)
    from .voice43_report import build_report

    print(build_report(continuation))
    return int(status["status"] != "awaiting_review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approval")
    parser.add_argument("maximum")
    parser.add_argument("--focused", action="store_true")
    args = parser.parse_args()
    try:
        raise SystemExit(resume(args.approval, args.maximum, focused=args.focused))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
