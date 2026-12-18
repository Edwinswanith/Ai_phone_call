"""Prepare and run bounded synthetic Gemini text evaluations."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal, ROUND_UP
from html import escape
from pathlib import Path

from pipecat.processors.aggregators.llm_context import LLMContext

from app.config import Settings
from app.voice.history import prepare_caller_turn, remember_playback
from app.voice.pipeline import build_gemini
from benchmarks.voice_baseline.simulator.planning import PRICED_GEMINI_MODEL, PRICES, SOURCES, Budget, Meter, cost, snapshot
from .evidence import digest, read_json
from .execute import context_control, llm_controls, synthetic_session, text_invocation, text_request_digest
from .local import PROJECT, read_run, write_json
from .trace import Trace

REFERENCE_RUN = "after-20261211-140628-82a54c"
PHASE_42_RUN = "focused-text-20261211-144327-a4056d"
PHASE_42B_RUN = "refinement-text-20261211-150011-982d00"
CASES_FILE = Path(__file__).with_name("context_cases.json")
HOLDOUT_FILE = Path(__file__).with_name("context_holdout.json")
CONTROL_HOLDOUT_FILE = Path(__file__).with_name("control_holdout.json")
WALL_SECONDS = 240
REFINEMENT_WALL_SECONDS = 360
REPEAT_CASES = ("capabilities-after-interruption-1", "purpose-paraphrase", "requested-identity", "incomplete-recognition")
REFINEMENT_ACCEPTANCE = (
    "All planned replies must complete, and each must satisfy its frozen case criterion.",
    "Count every unsolicited greeting, identity preface or opening-purpose repeat as a failure. Directly requested identity and reintroductions are allowed.",
    "Application and model provider attribution must match the verified fields. Uncertain transcript fragments must stay unresolved unless the dialogue establishes their meaning.",
    "Every former passing case must retain its relevant facts, language and task outcome. Judge development repeats and held-out samples individually.",
)
CONTROL_ACCEPTANCE = (
    "Record raw Gemini and projected speech results separately against each frozen criterion. A speech edit never turns a raw failure into a raw pass.",
    "Require zero unsolicited introductions independently in raw Gemini and projected speech, full retention of requested identity and meaning, and no regression on earlier passing cases.",
)


def focused_cases() -> list[dict]:
    reference = read_run(REFERENCE_RUN) / "text-and-context-controls" / "metrics.json"
    past = {(row["case"], row["condition"], row["repeat"]): row for row in read_json(reference)["rows"]}
    cases = read_json(CASES_FILE)
    for case in cases:
        if trial := case.get("previous_trial"):
            row = past[tuple(trial)]
            case["latest"] = "".join(part["text"] for part in row["request"]["messages"][-1]["parts"])
            case["previous_response"] = row["generated"]
    return cases


def refinement_cases() -> list[dict]:
    reference = read_run(PHASE_42_RUN)
    plan = read_json(reference / "plan.json")
    if plan.pop("id") != "a667a3596402be33" or text_request_digest(plan)[:16] != "a667a3596402be33":
        raise ValueError("The recorded Phase 4.2 text plan does not match its approval.")
    previous = {row["case"]: row for row in read_json(reference / "metrics.json")["rows"] if row["complete"]}
    development = [{**case, "cohort": "development", "previous_response": previous[case["id"]]["generated"]}
                   for case in plan["cases"]]
    by_id = {case["id"]: case for case in development}
    repeats = [{**by_id[key], "id": f"repeat-{key}", "cohort": "development_repeat", "repeats": key} for key in REPEAT_CASES]
    held_out = [{**case, "cohort": "held_out"} for case in read_json(HOLDOUT_FILE)]
    return development + repeats + held_out


def control_cases() -> list[dict]:
    reference = read_run(PHASE_42B_RUN)
    plan = read_json(reference / "plan.json")
    if plan.pop("id") != "953690e54f9ab43e" or text_request_digest(plan)[:16] != "953690e54f9ab43e":
        raise ValueError("The recorded Phase 4.2B text plan does not match its approval.")
    previous = {row["case"]: row for row in read_json(reference / "metrics.json")["rows"] if row["complete"]}
    regression = [{**case, "cohort": "regression", "previous_response": previous[case["id"]]["generated"]}
                  for case in plan["cases"]]
    by_id = {case["id"]: case for case in regression}
    repeats = [{**by_id[key], "id": f"control-repeat-{key}", "cohort": "variability_repeat", "repeats": key}
               for key in ("purpose-after-opening", "tamil-capabilities")]
    held_out = [{**case, "cohort": "new_held_out"} for case in read_json(CONTROL_HOLDOUT_FILE)]
    return regression + repeats + held_out


def focused_context(case: dict):
    if trial := case.get("previous_trial"):
        return context_control(case["latest"], trial[1], opening_context=True)
    call = synthetic_session()
    call.request = call.request.model_copy(update={"language": case["language"]})
    call.record_audio = True
    call.recording_mode = "prior_consent"
    call.recording_status = "recording"
    call.transcript_status = "live"
    call.consent_prompt_played = True
    call.opening_playback = "confirmed"
    context = LLMContext()
    for exchange in [*case.get("history", []), {"caller": case["latest"]}]:
        current = {"role": "user", "content": exchange["caller"]}
        context.add_message(current)
        turn = call.performance.begin()
        turn.user_message_id = id(current)
        rendered = prepare_caller_turn(call, context, current, opening_context=True)
        if played := exchange.get("played"):
            remember_playback(context, id(current), played)
            turn.finish("completed")
    return call, rendered


async def focused_estimate(settings: Settings, *, phase: str = "4.2") -> dict:
    if settings.cascade_opening_context_enabled:
        raise ValueError("The application opening-context setting must be off. The evaluator enables its own copy.")
    if settings.gemini_model != PRICED_GEMINI_MODEL or not settings.gemini_api_key:
        raise ValueError("The focused estimate requires the configured and priced Gemini Flash model.")
    config = snapshot(settings, PROJECT)
    previous = read_json(read_run(REFERENCE_RUN) / "configuration.json")
    for field in ("gemini", "stt", "stt_endpoint", "tts", "codec"):
        if config[field] != previous[field]:
            raise ValueError(f"The {field} configuration differs from the paired audit.")
    candidate = settings.model_copy(update={"cascade_opening_context_enabled": True})
    case_selection = {"4.2": (focused_cases, REFERENCE_RUN), "4.2B": (refinement_cases, PHASE_42_RUN),
                      "4.2C": (control_cases, PHASE_42B_RUN)}
    build_cases, reference_run = case_selection[phase]
    cases = build_cases()
    input_bounds, request_digests = {}, {}
    for case in cases:
        call, context = focused_context(case)
        service = build_gemini(candidate, call)
        try:
            _, _, content, bound = await text_invocation(service, context, single_attempt=True)
            input_bounds[case["id"]] = bound
            request_digests[case["id"]] = text_request_digest(content)
        finally:
            await service._client.aio.aclose()
    maximum_output = 2 * settings.gemini_max_output_tokens
    totals = {"gemini_input_token": sum(input_bounds.values()), "gemini_output_token": len(cases) * maximum_output}
    if any(case.get("repeats") and request_digests[case["id"]] != request_digests[case["repeats"]] for case in cases):
        raise ValueError("A repeated trial differs from its original request.")
    sources = ("context_eval.py", "context_cases.json", "execute.py", "run.py")
    if phase == "4.2B":
        sources += (HOLDOUT_FILE.name,)
    if phase == "4.2C":
        sources += (CONTROL_HOLDOUT_FILE.name, "controlled_output.py")
    hashes = {**config["source_sha256"], **{
        f"benchmarks/layer_audit/{name}": digest(CASES_FILE.with_name(name)) for name in sources}}
    if phase == "4.2C":
        guard_source = "backend/app/voice/opening_guard.py"
        hashes[guard_source] = digest(PROJECT / guard_source)
    plan = {
        "compares_to": reference_run, "phase": phase,
        "text_only": True, "cases": cases,
        "text_conditions": [[case["id"], *(case["previous_trial"][1:] if "previous_trial" in case else ("synthetic", 1))]
                            for case in cases],
        "request_limit": len(cases), "max_runtime_seconds": WALL_SECONDS if phase == "4.2" else REFINEMENT_WALL_SECONDS,
        "automatic_retries": 0, "input_byte_bounds": input_bounds, "request_digests": request_digests,
        "output_limit_per_request": maximum_output, "limits": totals,
        "pricing": [{"usage": key, "maximum": amount, "rate_usd": PRICES[key],
                     "estimate_usd": str(cost({key: amount}))} for key, amount in totals.items()],
        "rate_sources": {"gemini": SOURCES["gemini"]},
        "estimated_upper_usd": str(cost(totals).quantize(Decimal(".01"), rounding=ROUND_UP)),
        "gemini": config["gemini"], "dependencies": config["dependencies"],
        "source_sha256": hashes,
    }
    if phase != "4.2":
        plan["acceptance"] = list(REFINEMENT_ACCEPTANCE)
    if phase == "4.2C":
        plan["project_opening_control"] = True
        plan["acceptance"].extend(CONTROL_ACCEPTANCE)
    plan["id"] = text_request_digest(plan)[:16]
    return plan


async def run_focused(settings: Settings, plan: dict, approved: Decimal, folder: Path) -> dict:
    candidate = settings.model_copy(update={"cascade_opening_context_enabled": True})
    cases = {case["id"]: case for case in plan["cases"]}
    trace, rows = Trace(), []
    budget = Budget(approved)
    meter = Meter(budget, plan["limits"], plan["request_limit"], plan["output_limit_per_request"])
    write_json(folder / "plan.json", plan, exclusive=True)
    error = None
    try:
        async with asyncio.timeout(plan["max_runtime_seconds"]):
            await llm_controls(candidate, plan, meter, trace, context_builder=lambda name: focused_context(cases[name]),
                               collected=rows)
    except Exception as exc:
        error = type(exc).__name__
    finally:
        trace.write(folder)
    complete = len(rows) == len(cases) and all(row["complete"] and row["generated"].strip() for row in rows)
    status = {"status": "awaiting_review" if complete and not error else "incomplete", "error_type": error,
              "completed_replies": sum(row["complete"] and bool(row["generated"].strip()) for row in rows),
              "reserved_usd": str(budget.reserved), "estimated_usd": str(sum(Decimal(row["estimate_usd"]) for row in rows))}
    write_json(folder / "metrics.json", {**status, "rows": rows}, exclusive=True)
    lines = [f"# Phase {plan.get('phase', '4.2')} Focused Text Evaluation", "",
             f"Plan `{plan['id']}`. Review each complete response against the listed criterion.", ""]
    if acceptance := plan.get("acceptance"):
        lines.extend([*(f"- {criterion}" for criterion in acceptance), ""])
    for row in rows:
        case = cases[row["case"]]
        group = f" · {case['cohort'].replace('_', ' ')}" if case.get("cohort") else ""
        lines.extend([f"## {case['id']}{group}", "", escape(case["latest"]), "", case["expect"], ""])
        if prior := case.get("previous_response"):
            lines.extend(["Previous response", "", escape(prior), ""])
        lines.extend(["Raw Gemini response", "", escape(row["generated"]), ""])
        if projection := row.get("projected_tts"):
            lines.extend(["Projected TTS text", "", escape(projection["text"]), ""])
    (folder / "FOCUSED_TEXT_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status
