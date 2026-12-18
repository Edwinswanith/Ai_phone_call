"""Execute the approved, rotated Phase 4.2D Gemini text comparison."""

from __future__ import annotations

import argparse
import asyncio
import sys
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
from google.genai.errors import APIError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from benchmarks.voice_baseline.simulator.planning import PRICES, Budget, LimitReached, Meter
from .context_eval import focused_context
from .evidence import digest, read_json
from .execute import llm_controls, text_request_digest
from .local import PROJECT, create_run, read_run, run_stamp, write_json
from .plan import check_approval
from .trace import Trace

PROPOSAL_RUN = "controls-text-20261211-152453-62bbe4"


class ComparisonTrace(Trace):
    trial: int = 0
    arm: str = ""

    def bind(self, call) -> None:
        if self.call is None:
            super().bind(call)

    def event(self, label: str, **values):
        if "turn_id" in values:
            values.update(turn_id=self.trial, arm=self.arm)
        super().event(label, **values)


def frozen_plan(settings: Settings, approval: str, maximum: str) -> tuple[dict, Decimal]:
    plan = read_json(read_run(PROPOSAL_RUN) / "MODEL_COMPARISON_PLAN.json")
    if text_request_digest({key: value for key, value in plan.items() if key != "id"})[:16] != plan["id"]:
        raise ValueError("The comparison proposal does not match its digest.")
    ceiling = check_approval({**plan, "compares_to": plan["source_plan"]}, approval, maximum, historical=False)
    if any(digest(PROJECT / path) != checksum for path, checksum in plan["source_sha256"].items()):
        raise ValueError("Frozen prompt, context, response control, or evaluation sources differ from the approved proposal.")
    if any(PRICES[unit] != price for unit, price in plan["planning_rates_usd"].items()):
        raise ValueError("Provider usage rates differ from the approved estimates.")
    current = plan["arms"][0]
    if (settings.cascade_opening_context_enabled or not settings.gemini_api_key
            or settings.gemini_model != current["model"] or settings.gemini_thinking()[0] != current["thinking"]
            or settings.gemini_temperature != plan["temperature"]
            or settings.gemini_max_output_tokens != plan["max_output_tokens_per_request"]):
        raise ValueError("The normal-call configuration does not match the frozen comparison control.")
    return plan, ceiling


async def run_comparison(settings: Settings, plan: dict, ceiling: Decimal, directory: Path) -> dict:
    cases = {case["id"]: case for case in plan["cases"]}
    arms = {arm["id"]: arm for arm in plan["arms"]}
    configurations = {key: settings.model_copy(update={"gemini_model": arm["model"],
                                                        "gemini_thinking_level": arm["thinking"],
                                                        "cascade_opening_context_enabled": True})
                      for key, arm in arms.items()}
    trace, rows, unavailable = ComparisonTrace(), [], set()
    budget = Budget(ceiling)
    meter = Meter(budget, plan["usage_bounds"], plan["request_count"], plan["reserved_output_and_thinking_tokens_per_request"])
    write_json(directory / "plan.json", plan, exclusive=True)
    stop = None
    try:
        async with asyncio.timeout(plan["wall_limit_seconds"]):
            for trial, entry in enumerate(plan["ordered_requests"], start=1):
                name, arm = entry["case"], entry["arm"]
                if arm in unavailable:
                    continue
                trace.trial, trace.arm = trial, arm
                invocation = {"text_only": True, "project_opening_control": True,
                              "text_conditions": [(name, arm, 1)], "input_byte_bounds": {name: entry["input_proxy_bound"]},
                              "request_digests": {name: entry["content_sha256"]}}
                try:
                    result = await llm_controls(configurations[arm], invocation, meter, trace,
                                                context_builder=lambda key: focused_context(cases[key]))
                except (APIError, httpx.TransportError) as exc:
                    status = getattr(exc, "code", None)
                    status = status if isinstance(status, int) else None
                    trace.event("gemini.provider_error", turn_id=trial, http_status=status, error_type=type(exc).__name__)
                    rows.append({"case": name, "arm": arm, "turn_id": trial, "complete": False,
                                 "http_status": status, "error_type": type(exc).__name__})
                    if status in (403, 404):
                        unavailable.add(arm)
                    if status == 401:
                        stop = "ProviderAuthentication"
                        break
                    continue
                row, = result
                row.update(arm=arm, turn_id=trial, expected_model=arms[arm]["expected_served_model"])
                if row["complete"] and row["served_model"] != row["expected_model"]:
                    unavailable.add(arm)
                rows.append(row)
                if trial % 14 == 0:
                    print("Comparison trials finished", trial, flush=True)
    except (LimitReached, TimeoutError, ValueError) as exc:
        stop = type(exc).__name__
    finally:
        trace.write(directory)
        complete = sum(bool(row["complete"] and row.get("generated") and row["served_model"] == row["expected_model"])
                       for row in rows)
        result = {"status": "awaiting_review" if complete == plan["request_count"] and not stop else "incomplete",
                  "provider_requests": meter.requests, "expected_model_replies": complete, "stop_reason": stop,
                  "reserved_usd": str(budget.reserved),
                  "estimated_usd": str(sum(Decimal(row.get("estimate_usd", "0")) for row in rows)), "rows": rows}
        write_json(directory / "metrics.json", result, exclusive=True)
    return result


def execute_approved(settings: Settings, plan: dict, ceiling: Decimal, *, prefix: str) -> int:
    folder = create_run(prefix + run_stamp() + "-" + uuid4().hex[:6])
    try:
        write_json(folder.parent / (plan["id"] + ".approval-claimed.json"),
                   {"run": folder.name, "usd": str(ceiling)}, exclusive=True)
    except FileExistsError as exc:
        raise ValueError("The approved plan already has an execution receipt.") from exc
    print("Audit run", folder.name, flush=True)
    result = asyncio.run(run_comparison(settings, plan, ceiling, folder))
    print("Audit status", result["status"], "provider requests", result["provider_requests"],
          "reserved USD", result["reserved_usd"])
    return int(result["status"] != "awaiting_review")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve", required=True)
    parser.add_argument("--max-usd", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        settings = Settings()
        plan, ceiling = frozen_plan(settings, args.approve, args.max_usd)
        if args.verify_only:
            print(f"Verified comparison {plan['id']} with {plan['request_count']} scheduled requests and USD {ceiling} ceiling")
            return 0
        return execute_approved(settings, plan, ceiling, prefix="model-comparison-")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
