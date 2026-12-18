"""Private operator endpoints for reproducible local voice experiments."""

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.operator_auth import PRIVATE_HEADERS, operator
from app.config import BACKEND_DIR, Settings, get_settings

PROJECT = BACKEND_DIR.parent
sys.path.append(str(PROJECT))

from benchmarks.voice_baseline.simulator.fixtures import load
from benchmarks.voice_lab.corpus import fixture_catalog
from benchmarks.voice_lab.diagnostics import RUN_ID
from benchmarks.voice_lab.lab import ROOT, approve, make_plan, read_catalog, save_json, timestamp
from benchmarks.voice_lab.run import queue_run
from benchmarks.voice_lab.sana import SCENARIOS as SANA_SCENARIOS, proposal as sana_proposal

router = APIRouter(prefix="/api/voice-lab", dependencies=[Depends(operator)])
REPORTS = {"comparison": "VOICE_ENGINE_COMPARISON.md", "leaderboard": "VOICE_ENGINE_LEADERBOARD.html",
           "metrics": "VOICE_ENGINE_METRICS.json", "csv": "VOICE_ENGINE_RESULTS.csv", "cost": "VOICE_ENGINE_COST_REPORT.md"}
ARTIFACT_TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".json": "application/json"}


class Selection(BaseModel):
    engine: Literal["compare", "cascade", "native"] = "compare"
    stage: Literal["smoke", "standard", "full"] = "smoke"
    language: Literal["all", "en", "ta", "mixed"] = "all"
    scenarios: list[str] = Field(default_factory=list, max_length=50)
    network: Literal["scenario", "normal", "jitter", "buffered"] = "scenario"
    diagnostic: Literal["conversation", "stt", "llm", "tts"] = "conversation"
    fixture: str = Field(default="synthetic-v1", max_length=36)
    model: str | None = Field(default=None, max_length=100)
    reference_run: str | None = Field(default=None, max_length=32)


class Approval(BaseModel):
    quote_id: str = Field(min_length=32, max_length=32)
    plan_id: str = Field(min_length=64, max_length=64)
    max_usd: str = Field(min_length=1, max_length=20, pattern=r"^\d+(\.\d{1,2})?$")


def read_run(run_id):
    path = ROOT / "results" / run_id / "status.json"
    if not RUN_ID.fullmatch(run_id) or not path.is_file():
        raise HTTPException(404, "Lab run not found.")
    return path, load(path)


@router.get("/catalog")
def lab_catalog(settings: Settings = Depends(get_settings)):
    engines = load(ROOT / "engine_registry.json")
    engines["cascade"]["model"] = settings.gemini_model
    return {"engines": engines, "scenarios": [
        {"id": row["id"], "focus": row["focus"], "language": row["language"], "turns": len(row["turns"]),
         "triggers": sorted({turn.get("trigger", "reply") for turn in row["turns"]})}
        for row in read_catalog()], "fixtures": fixture_catalog(),
        "availability": load(ROOT / "model_availability.json"), "rubric": load(ROOT / "scoring_rubric.json")}


@router.get("/sana")
def sana_cases(settings: Settings = Depends(get_settings)):
    scenarios = [{"id": row["id"], "focus": row["focus"], "turns": len(row["turns"])} for row in SANA_SCENARIOS]
    try:
        plan, _directory = sana_proposal(settings)
    except (ValueError, OSError, KeyError):
        return {"scenarios": scenarios, "plan": None}
    return {"scenarios": scenarios, "plan": {key: plan[key] for key in (
        "id", "estimated_upper_usd", "maximum_runtime_seconds", "usage_ceiling",
    )}}


@router.post("/quotes")
def quote(selection: Selection, settings: Settings = Depends(get_settings)):
    try:
        plan = make_plan(settings, **selection.model_dump())
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc) if isinstance(exc, ValueError) else "The verified fixture set is unavailable.") from exc
    quote_id = uuid4().hex
    save_json(ROOT / "results" / "quotes" / (quote_id + ".json"),
              {"inputs": plan["inputs"], "plan": plan["id"], "created_at": timestamp()})
    return {key: plan[key] for key in ("id", "estimated_upper_cost_usd", "by_engine_usd", "cases",
                                     "excluded_native_component_triggers")} | {"quote_id": quote_id}


@router.post("/runs", status_code=202)
def start_lab_run(body: Approval, settings: Settings = Depends(get_settings)):
    path = ROOT / "results" / "quotes" / (body.quote_id + ".json")
    if not RUN_ID.fullmatch(body.quote_id) or not path.is_file():
        raise HTTPException(404, "Quote not found.")
    saved = load(path)
    created = datetime.fromisoformat(saved["created_at"])
    if datetime.now(created.tzinfo) - created > timedelta(minutes=30):
        raise HTTPException(409, "The quote expired. Request a new estimate.")
    try:
        plan = make_plan(settings, **saved["inputs"])
        maximum = approve(plan, body.plan_id, body.max_usd)
        if saved["plan"] != plan["id"]:
            raise ValueError("The quoted configuration changed. Request a new estimate.")
        state = queue_run(body.quote_id, saved["inputs"], plan, maximum)
    except FileExistsError as exc:
        raise HTTPException(409, "This quote has already been used.") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    try:
        subprocess.Popen([sys.executable, str(ROOT / "run.py"), "worker", body.quote_id], cwd=PROJECT,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        status_path, _ = read_run(body.quote_id)
        save_json(status_path, {**state, "status": "partial", "reason": "The local lab worker could not start."})
        raise HTTPException(503, "The local lab worker could not start.") from exc
    return state


@router.get("/runs")
def run_list():
    rows = []
    for path in (ROOT / "results").glob("*/status.json"):
        if RUN_ID.fullmatch(path.parent.name):
            row = load(path)
            rows.append({key: row.get(key) for key in ("id", "status", "diagnostic", "started_at", "total")})
    return sorted(rows, key=lambda row: row["started_at"], reverse=True)


@router.get("/runs/{run_id}")
def lab_run(run_id: str):
    state = read_run(run_id)[1]
    metrics = ROOT / "reports" / run_id / REPORTS["metrics"]
    if metrics.is_file():
        state["summary"] = load(metrics)["engines"]
    return state


@router.post("/runs/{run_id}/stop", status_code=202)
def stop_lab_run(run_id: str):
    path, state = read_run(run_id)
    if state["status"] in {"queued", "running"}:
        path.with_name("stop").touch()
    return {"status": "stop_requested" if state["status"] in {"queued", "running"} else state["status"]}


@router.get("/runs/{run_id}/artifacts/{row_id}/{kind}")
def artifact(run_id: str, row_id: str, kind: str):
    _, state = read_run(run_id)
    row = next((row for row in state["rows"] if row["row_id"] == row_id), {})
    relative = row.get("artifacts", {}).get(kind)
    if not relative:
        raise HTTPException(404, "Artifact not found.")
    path = (ROOT / relative).resolve()
    parents = ((ROOT / directory / run_id).resolve() for directory in ("recordings", "transcripts"))
    if not any(path.is_relative_to(parent) for parent in parents) or path.suffix not in ARTIFACT_TYPES or not path.is_file():
        raise HTTPException(404, "Artifact not found.")
    return FileResponse(path, media_type=ARTIFACT_TYPES[path.suffix], headers=PRIVATE_HEADERS)


@router.get("/runs/{run_id}/reports/{kind}")
def lab_report(run_id: str, kind: str):
    read_run(run_id)
    if kind not in REPORTS or not (path := ROOT / "reports" / run_id / REPORTS[kind]).is_file():
        raise HTTPException(404, "Report not found.")
    return FileResponse(path, headers=PRIVATE_HEADERS, filename=REPORTS[kind])
