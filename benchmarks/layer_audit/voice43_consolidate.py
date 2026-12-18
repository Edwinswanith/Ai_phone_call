"""Build a new report from the original and resumed copies of a frozen run."""

from __future__ import annotations

import argparse
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from .evidence import read_json
from .local import create_run, read_run, run_stamp, write_json
from .voice43_report import build_report


def consolidate(run: str) -> Path:
    first = read_run(run)
    recovery = read_json(first / "continuation.json")
    continuation = read_run(recovery["continuation_run"])
    plan = read_json(first / "plan.json")
    final = read_json(continuation / "status.json")
    if final["status"] == "running" or recovery["approved_plan"] != plan["id"]:
        raise ValueError("The continuation must be terminal and match the approved comparison.")
    first_legs = set(recovery["completed_before_recovery"])
    continued = set(final["completed_legs"])
    if first_legs & continued or recovery["partial_unverified_leg"] in first_legs | continued:
        raise ValueError("A session appears in more than one source or would reuse uncertain evidence.")
    completed = [leg["id"] for leg in plan["phases"] if leg["id"] in first_legs | continued]
    reserved = sum(Decimal(value) for value in (recovery["reserved_completed_usd"], recovery["reserved_partial_usd"],
                                                 final["reserved_usd"]))
    if reserved > Decimal(plan["estimated_upper_usd"]):
        raise ValueError("The recorded reservations exceed the approved ceiling.")
    report = create_run(f"voice43-review-{run_stamp()}-{uuid4().hex[:6]}")
    write_json(report / "plan.json", plan, exclusive=True)
    write_json(report / "status.json", {"plan": plan["id"], "status": "partial-awaiting-review", "active": None,
                                        "completed_legs": completed, "reserved_usd": str(reserved),
                                        "reason": "Original worker interrupted one session. Untouched sessions used the original approval.",
                                        "continuation_status": final["status"], "continuation_reason": final.get("reason")}, exclusive=True)
    write_json(report / "provenance.json", recovery, exclusive=True)
    acoustic = report / "acoustic-review"
    acoustic.mkdir()
    for leg_id in completed:
        source = first if leg_id in first_legs else continuation
        shutil.copytree(source / leg_id, report / leg_id, ignore=shutil.ignore_patterns("scratch"))
        result = source / "acoustic-review" / f"{leg_id}.json"
        if result.is_file():
            shutil.copyfile(result, acoustic / result.name)
    return build_report(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_run")
    print(consolidate(parser.parse_args().original_run))
