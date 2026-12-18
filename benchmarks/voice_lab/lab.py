"""Build immutable provider plans and run explicitly approved local experiments."""

import asyncio
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_UP
from pathlib import Path

from benchmarks.voice_baseline.simulator.fixtures import digest, load, verify
from benchmarks.voice_baseline.simulator.planning import INPUT_LIMIT, PRICES, Budget, LimitReached, cost, snapshot
from benchmarks.voice_baseline.simulator.scoring import contains
from .corpus import NOTICES, ROOT, fixture_directory
from .engines import Cascade, GeminiLive, LIVE_INPUT_TOKENS_PER_SECOND_BOUND, LIVE_MODEL, LIVE_OUTPUT_TOKENS
from .simulator import case_seconds

PROJECT = ROOT.parents[1]
SMOKE = ("interrupt-800", "business-memory", "tamil-tanglish", "failure-interrupted", "soft-speech")
PRESETS = {"smoke": 5, "standard": 20, "full": 50}
NETWORKS = ("normal", "jitter", "buffered")


def read_catalog():
    return load(ROOT / "scenarios.json")["scenarios"]


def timestamp():
    return datetime.now(timezone(timedelta(hours=5, minutes=30), "IST")).isoformat(timespec="seconds")


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as handle:
        partial = Path(handle.name)
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
    try:
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def money(amount):
    return str(Decimal(amount).quantize(Decimal(".01"), rounding=ROUND_UP))


def select_cases(stage, language, scenarios):
    rows = read_catalog()
    if scenarios:
        if len(scenarios) != len(set(scenarios)) or not set(scenarios) <= {row["id"] for row in rows}:
            raise ValueError("Choose unique scenarios from the catalog.")
        rows = [row for row in rows if row["id"] in scenarios]
    elif stage != "full":
        ordered = [next(row for row in rows if row["id"] == key) for key in SMOKE]
        if stage == "standard":
            ordered += [row for row in rows if row["id"] not in SMOKE][:15]
        rows = ordered
    selected = [row for row in rows if language == "all" or row["language"] == language]
    if not selected:
        raise ValueError("No scenarios match this language and preset.")
    return selected


def make_plan(settings, *, engine="compare", stage="smoke", language="all", scenarios=(), network="scenario",
              diagnostic="conversation", fixture="synthetic-v1", model=None, reference_run=None):
    registry = load(ROOT / "engine_registry.json")
    if engine not in {"compare", "cascade", "native"} or stage not in PRESETS or language not in {"all", "en", "ta", "mixed"}:
        raise ValueError("Select an existing engine, preset and language.")
    if network != "scenario" and network not in NETWORKS:
        raise ValueError("Select a verified fixture set and network profile.")
    engines = ("cascade", "native") if engine == "compare" else (engine,)
    options = {"cascade": settings.gemini_model, "native": LIVE_MODEL}
    if model and (engine == "compare" or model != options[engine]):
        raise ValueError("Use a model registered and priced for this engine.")
    if diagnostic not in registry["cascade"]["stages"] or (diagnostic != "conversation" and engine != "cascade"):
        raise ValueError("Component diagnostics apply to the modular engine.")
    reference_fingerprint = None
    if diagnostic == "llm":
        from .diagnostics import reference_rows
        reference = reference_rows(reference_run)
        reference_fingerprint = digest(json.dumps(reference, sort_keys=True).encode())
    rows = select_cases(stage, language, scenarios)
    directory = fixture_directory(fixture)
    try:
        manifest = verify(rows + NOTICES, directory)
    except KeyError as exc:
        raise ValueError("The fixture pack has missing clips for the selected scenarios.") from exc
    config = snapshot(settings, PROJECT)
    if "cascade" in engines and settings.gemini_model != "gemini-3.5-flash":
        raise ValueError("Add a current cost profile before benchmarking the configured Gemini model.")
    if not settings.gemini_api_key and ("native" in engines or diagnostic in {"conversation", "llm"}):
        raise ValueError("The configured Gemini credential is missing.")
    if not settings.deepgram_api_key and "cascade" in engines and diagnostic != "llm":
        raise ValueError("The configured Deepgram credential is missing.")
    if "cascade" in engines and diagnostic == "conversation" and not settings.recording_enabled:
        raise ValueError("The cascade needs the existing consent-based recording configuration for this plan.")
    entries, totals = [], dict.fromkeys(engines, Decimal(0))
    for row in rows:
        for candidate in engines:
            if candidate == "native" and any(t.get("trigger") in {"thinking", "synthesis"} for t in row["turns"]):
                continue
            seconds = case_seconds(row, manifest["entries"])
            requests = len(row["turns"]) + 2
            caps = {"id": row["id"], "engine": candidate, "model": options[candidate],
                    "network": row.get("network", "normal") if network == "scenario" else network,
                    "max_seconds": seconds, "request_limit": requests, "fixture": fixture}
            if candidate == "cascade":
                usage = {"stt_minute": (seconds + 15) / 60, "gemini_input_token": requests * INPUT_LIMIT,
                         "gemini_output_token": requests * 2 * settings.gemini_max_output_tokens,
                         "tts_character": requests * 1500 + 1000}
                if diagnostic != "conversation":
                    mask = {"stt": {"stt_minute"}, "llm": {"gemini_input_token", "gemini_output_token"},
                            "tts": {"tts_character"}}[diagnostic]
                    usage = {name: value if name in mask else 0 for name, value in usage.items()}
                caps["limits"] = usage
                reservation = cost(usage)
            else:
                input_max = requests * (8000 + LIVE_INPUT_TOKENS_PER_SECOND_BOUND * seconds + requests * LIVE_OUTPUT_TOKENS)
                reservation = Decimal(3 * input_max + 12 * requests * LIVE_OUTPUT_TOKENS) / 1_000_000
            caps["reservation"] = str(reservation)
            totals[candidate] += reservation
            entries.append(caps)
    if not entries:
        raise ValueError("The chosen engine exposes none of the selected scenario triggers.")
    inputs = {"engine": engine, "stage": stage, "language": language, "scenarios": list(scenarios), "network": network,
              "diagnostic": diagnostic, "fixture": fixture, "model": model, "reference_run": reference_run}
    fixture_hash = digest(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    rates = {"cascade": PRICES, "native": {"all_input_tokens": "0.000003", "all_output_tokens": "0.000012"}}
    source_files = [*ROOT.glob("*.py"), *(ROOT / "simulator").glob("*.py")]
    source = {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in sorted(source_files)}
    evidence = [inputs, rows, config, entries, rates, fixture_hash, load(ROOT / "scoring_rubric.json"), source,
                reference_fingerprint]
    signature = digest(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    engine_totals = {key: money(value) for key, value in totals.items()}
    total = sum(Decimal(value) for value in engine_totals.values())
    return {"id": signature, "inputs": inputs, "cases": entries, "estimated_upper_cost_usd": money(total),
            "by_engine_usd": engine_totals, "config": config, "rates": rates,
            "fixture_manifest_sha256": fixture_hash, "source_sha256": source,
            "excluded_native_component_triggers": [row["id"] for row in rows if "native" in engines
                                                   and any(t.get("trigger") in {"thinking", "synthesis"} for t in row["turns"])]}


def approve(plan, signature, maximum):
    try:
        maximum = Decimal(str(maximum))
    except InvalidOperation as exc:
        raise ValueError("Enter a valid USD budget.") from exc
    if signature != plan["id"]:
        raise ValueError("The plan changed. Review a new quote before approval.")
    if not maximum.is_finite() or maximum <= 0 or maximum < Decimal(plan["estimated_upper_cost_usd"]):
        raise ValueError("Enter a positive USD budget covering the estimated upper cost.")
    return maximum


def classify(row, peer, case):
    sent = [event for event in peer.events if event["event"] == "fixture_delivery"]
    row["fixtures"] = sent
    row["timeline"] = sorted(peer.events, key=lambda item: item["ms"])
    exclusions = case.get("critical_exclusions", [])
    if any(contains(" ".join(row.get("generated_assistant", [])), group) for group in exclusions):
        row["critical"].append("cross-session reference leakage")
    if case.get("recording_mode") == "disabled" and (peer.source_samples or peer.played_audio or
                                                     row.get("customer_transcripts") or row.get("generated_assistant")):
        row["critical"].append("retention without consent")
    if row["critical"]:
        category = "critical"
    elif row.get("budget_stop"):
        category = "budget"
    elif row.get("call_error") or row["outcome"] == "provider_failure":
        category = "provider_or_pipeline"
    elif len(sent) < len(case["turns"]) or any(turn["sent_frames"] != turn["planned_frames"] for turn in sent):
        category = "simulator_or_trigger"
    elif case.get("recording_mode") != "disabled" and any(line.get("phase_met") and not line.get("assistive") and not line.get("stt")
             for line in row.get("turns", [])):
        category = "recognition"
    elif row["outcome"] != "completed":
        category = "reply_unconfirmed"
    elif any(fact["status"] == "fail" for fact in row.get("facts", [])):
        category = "recognition_or_reasoning" if any(not entity["passed"] for entity in row.get("entities", [])) else "response_fact"
    else:
        category = "none"
    row["failure_category"] = category
    if category != "none":
        row["status"] = "inconclusive" if category in {"simulator_or_trigger", "reply_unconfirmed"} else "fail"
        row["investigation"].append({"stage": category, "evidence": row.get("call_error") or row["outcome"]})
    return row


@contextmanager
def run_lock():
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    with (directory / ".worker.lock").open("ab+") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("A lab worker is already running.") from exc
        yield


async def run_plan(settings, plan, maximum, run_id):
    from .reports import write_reports
    status_path = ROOT / "results" / run_id / "status.json"
    stop_path = status_path.with_name("stop")
    rows = {case["id"]: case for case in read_catalog()}
    manifest = load(fixture_directory(plan["inputs"]["fixture"]) / "manifest.json")
    budget = Budget(maximum)
    engines: dict[str, Cascade | GeminiLive] = {"cascade": Cascade(), "native": GeminiLive()}
    state = {"id": run_id, "plan": plan["id"], "status": "running", "started_at": timestamp(),
             "estimated_upper_cost_usd": plan["estimated_upper_cost_usd"], "maximum_usd": str(maximum),
             "diagnostic": plan["inputs"]["diagnostic"], "total": len(plan["cases"]), "rows": [],
             "reserved_usd": "0", "current": None, "reason": None, "simulated_only": True}

    async def cancellation():
        while not stop_path.exists():
            await asyncio.sleep(.16)

    with run_lock():
        save_json(ROOT / "configuration_snapshots" / (run_id + ".json"), plan)
        for index, cap in enumerate(plan["cases"], 1):
            case = rows[cap["id"]]
            row_id = f"{index:02d}-{cap['engine']}-{cap['id']}"
            if stop_path.is_file():
                state["reason"] = "Stopped by the operator."
                break
            state["current"] = row_id
            save_json(status_path, state)
            try:
                with tempfile.TemporaryDirectory(prefix="scenario-", dir=status_path.parent) as scratch:
                    work = engines[cap["engine"]].run(settings, case, cap, Path(scratch), manifest, budget, seed=4107)
                    if state["diagnostic"] != "conversation":
                        from .diagnostics import component
                        work = component(settings, case, cap, manifest, budget, plan["inputs"])
                    job = asyncio.create_task(work)
                    stop = asyncio.create_task(cancellation())
                    try:
                        done, _ = await asyncio.wait([job, stop], return_when=asyncio.FIRST_COMPLETED)
                        if job not in done:
                            state["reason"] = "Stopped by the operator."
                            break
                        row, peer, save = job.result()
                    finally:
                        stop.cancel()
                        if not job.done():
                            job.cancel()
                        await asyncio.gather(job, stop, return_exceptions=True)
                    if peer:
                        classify(row, peer, case)
                    folder = ROOT / "recordings" / run_id / row_id
                    transcript = ROOT / "transcripts" / run_id / (row_id + ".json")
                    artifacts = await asyncio.to_thread(save, folder, transcript)
                    row["artifacts"] = {key: Path(path).relative_to(ROOT).as_posix() for key, path in artifacts.items()}
                    if state["diagnostic"] == "conversation" and case.get("recording_mode") == "disabled" and artifacts:
                        row["critical"].append("retention without consent")
                        row["status"], row["failure_category"] = "fail", "critical"
                    elif (state["diagnostic"] == "conversation" and row.get("complete")
                          and case.get("recording_mode") != "disabled" and "stereo" not in artifacts):
                        row["status"], row["failure_category"] = "fail", "recording"
            except LimitReached as exc:
                state["reason"] = str(exc)
                break
            except Exception as exc:
                row = {"id": cap["id"], "status": "fail", "failure_category": "benchmark_or_provider",
                       "outcome": "exception", "investigation": [{"stage": "run", "evidence": type(exc).__name__}]}
            row.update(row_id=row_id, engine=cap["engine"], model=cap["model"], language=case["language"],
                       network=cap["network"], recording_mode=case.get("recording_mode", "prior_consent"))
            state["rows"].append(row)
            state["reserved_usd"] = str(budget.reserved)
            if row.get("critical") or budget.stopped or row.get("budget_stop"):
                state["reason"] = row.get("budget_stop") or "A critical failure or spend limit stopped the benchmark."
                break
        state.update(status="partial" if state["reason"] else "complete", finished_at=timestamp(), current=None,
                     reserved_usd=str(budget.reserved))
        write_reports(ROOT / "reports" / run_id, state, plan)
        save_json(status_path, state)
    return state
