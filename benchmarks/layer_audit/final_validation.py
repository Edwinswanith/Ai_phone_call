"""Freeze the post-fix Phase 4.2D text validation plan and run it only with approval."""

from __future__ import annotations

import argparse
import asyncio
import sys
from decimal import Decimal, ROUND_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from app.voice.pipeline import build_gemini
from benchmarks.voice_baseline.simulator.planning import PRICES, cost, snapshot
from .context_eval import focused_context
from .evidence import digest, read_json
from .execute import text_invocation, text_request_digest
from .local import PROJECT, read_run, write_json
from .model_comparison import PROPOSAL_RUN, execute_approved
from .plan import check_approval

COMPARISON_RUN = "model-comparison-20261211-153454-720a18"
HOLDOUT = Path(__file__).with_name("final_holdout.json")
PROPOSAL_FILE = "FINAL_VALIDATION_PLAN.json"


async def estimate(settings: Settings, comparison: dict) -> dict:
    baseline = read_json(read_run(PROPOSAL_RUN) / "plan.json")
    if baseline["id"] != comparison["source_plan"]:
        raise ValueError("The completed comparison differs from the frozen reference cases.")
    cases = baseline["cases"]
    held_out = read_json(HOLDOUT)
    new_by_id = {case["id"]: case for case in held_out}
    repeats = [{**new_by_id[key], "id": "repeat-" + key, "repeats": key}
               for key in ("final-holdout-technical-dns", "final-holdout-mixed-uncertainties")]
    cases = [*cases, *held_out, *repeats]
    arms = [arm for arm in comparison["arms"] if arm["id"] in {"current-minimal", "3.8-flash-low"}]
    base = snapshot(settings, PROJECT)
    if (settings.cascade_opening_context_enabled or not settings.gemini_api_key
            or settings.gemini_model != arms[0]["model"] or settings.gemini_thinking()[0] != arms[0]["thinking"]
            or settings.gemini_temperature != comparison["temperature"]
            or settings.gemini_max_output_tokens != comparison["max_output_tokens_per_request"]):
        raise ValueError("The normal-call Gemini settings must match the frozen control.")
    schedule = []
    digests = {}
    for index, case in enumerate(cases):
        for arm in arms[index % len(arms):] + arms[:index % len(arms)]:
            candidate = settings.model_copy(update={"cascade_opening_context_enabled": True,
                                                    "gemini_model": arm["model"], "gemini_thinking_level": arm["thinking"]})
            call, context = focused_context(case)
            service = build_gemini(candidate, call)
            try:
                _, config, content, bound = await text_invocation(service, context, single_attempt=True)
                if config.thinking_config.thinking_level.value.casefold() != arm["thinking"]:
                    raise ValueError("The SDK thinks at a different level from the proposal.")
            finally:
                await service._client.aio.aclose()
            checksum = text_request_digest(content)
            if digests.setdefault(case["id"], checksum) != checksum:
                raise ValueError("Both models must receive identical prompt and context content.")
            schedule.append({"arm": arm["id"], "case": case["id"], "input_proxy_bound": bound, "content_sha256": checksum})
    if any(case.get("repeats") and digests[case["id"]] != digests[case["repeats"]] for case in cases):
        raise ValueError("An exact repeat differs from its original request.")
    output = comparison["reserved_output_and_thinking_tokens_per_request"]
    bounds = {"gemini_input_token": sum(entry["input_proxy_bound"] for entry in schedule),
              "gemini_output_token": len(schedule) * output}
    sources = ("benchmarks/layer_audit/final_validation.py", "benchmarks/layer_audit/final_holdout.json",
               "benchmarks/layer_audit/model_comparison.py", "benchmarks/layer_audit/context_eval.py",
               "benchmarks/layer_audit/execute.py", "benchmarks/layer_audit/controlled_output.py",
               "benchmarks/voice_baseline/simulator/planning.py", "backend/app/voice/opening_guard.py")
    plan = {"source_plan": comparison["id"], "status": "proposal_only", "cases": cases, "arms": arms,
            "ordered_requests": schedule, "request_count": len(schedule), "wall_limit_seconds": 720,
            "automatic_retries": 0, "temperature": settings.gemini_temperature,
            "max_output_tokens_per_request": settings.gemini_max_output_tokens,
            "reserved_output_and_thinking_tokens_per_request": output,
            "live_first_token_limit_ms": settings.provider_timeout_seconds * 1000,
            "dependencies": base["dependencies"], "usage_bounds": bounds,
            "planning_rates_usd": {unit: PRICES[unit] for unit in bounds},
            "estimated_upper_usd": str(cost(bounds).quantize(Decimal(".01"), rounding=ROUND_UP)),
            "acceptance": [*comparison["acceptance"],
                           "An intro-only reply fails even if the application replaces it with a recovery prompt.",
                           "A model qualifies for end-to-end voice validation only if every reply meets the local first-token deadline."],
            "source_sha256": {**base["source_sha256"], **{path: digest(PROJECT / path) for path in sources}}}
    plan["id"] = text_request_digest(plan)[:16]
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    approved = commands.add_parser("run")
    approved.add_argument("--approve", required=True)
    approved.add_argument("--max-usd", required=True)
    args = parser.parse_args()
    try:
        settings = Settings()
        directory = read_run(COMPARISON_RUN)
        saved = directory / PROPOSAL_FILE
        comparison = read_json(directory / "plan.json")
        plan = asyncio.run(estimate(settings, comparison))
        if args.command == "plan":
            if saved.exists():
                if read_json(saved) != plan:
                    raise ValueError("A different validation plan was previously frozen.")
            else:
                write_json(saved, plan, exclusive=True)
            print(f"Plan {plan['id']} for {plan['request_count']} text requests. Estimated ceiling USD {plan['estimated_upper_usd']}.")
            return 0
        if read_json(saved) != plan:
            raise ValueError("The validation plan no longer matches the approved sources and settings.")
        ceiling = check_approval({**plan, "compares_to": plan["source_plan"]}, args.approve, args.max_usd, historical=False)
        return execute_approved(settings, plan, ceiling, prefix="final-validation-")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
