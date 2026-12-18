"""Join measured turns to exact STT and playback evidence after a Phase 4.3 run."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from benchmarks.voice_baseline.simulator.scoring import recognition
from .analysis import caption_alignment, trace_rows
from .evidence import read_json
from .local import read_run, write_json
from .voice43_report import summarize


def examine(folder: Path) -> dict:
    metrics = read_json(folder / "metrics.json")
    events = trace_rows(folder / "trace.jsonl")
    requests = {event.get("turn_id"): event.get("content", {}) for event in events if event["event"] == "gemini.request"}
    request_counts = Counter(event.get("turn_id") for event in events if event["event"] == "gemini.request")
    caller = {item.get("turn"): item for item in metrics.get("turns", []) if item.get("turn") is not None}
    model = {item["turn"]: item for item in metrics.get("gemini_requests", [])}
    joined = read_json(folder / "joined-evidence.json")
    turns = []
    for item in joined["turns"]:
        key = item["turn_id"]
        line = caller.get(key, {})
        turns.append({"turn_id": key, "fixture": line.get("fixture"), "reference": line.get("reference"),
                      "stt": item.get("recognition_alignment"), "gemini_input": item["caller_input"],
                      "raw": item["gemini"], "speak": item["tts_sent"], "played_at_ms": line.get("timing", {}).get("first_playback"),
                      "raw_output_complete": model.get(key, {}).get("finished"), "outcome": item.get("outcome")})
    corrected = []
    for line in metrics.get("turns", []):
        observed = caption_alignment(line, requests.get(line.get("turn")) or {}, events)
        if observed["text"]:
            corrected.append({**line, "recognition": recognition(line["reference"], observed["text"]),
                              "alignment_source": observed["source"]})
    unmatched = len(metrics.get("turns", [])) - len(corrected)
    metrics["turns"] = corrected
    return {"evaluation": metrics, "turns": turns, "repeat_requests_by_turn": {str(k): v for k, v in request_counts.items() if v > 1},
            "unmatched_stt_fixtures": unmatched,
            "playout_fidelity": joined.get("simulated_playout")}


def build(directory: Path) -> Path:
    plan = read_json(directory / "plan.json")
    state = read_json(directory / "status.json")
    legs = {leg["id"]: examine(directory / leg["id"]) for leg in plan["phases"] if leg["id"] in state["completed_legs"]}
    scheduled_turns = sum(len(case["turns"]) for case in plan["cases"])
    all_observed = [{key: value["evaluation"] for key, value in legs.items() if key.endswith("--" + arm["id"])} for arm in plan["arms"]]
    case_sets = [{row["case"] for row in observed.values() if row.get("complete")} for observed in all_observed]
    common = set.intersection(*case_sets) if case_sets else set()
    common_turns = sum(len(case["turns"]) for case in plan["cases"] if case["id"] in common)
    arms = {}
    for arm, observed in zip(plan["arms"], all_observed, strict=True):
        arms[arm["id"]] = {"captured": summarize(list(observed.values()), len(plan["cases"]), scheduled_turns),
                            "common_completed_cases": summarize([row for row in observed.values() if row["case"] in common],
                                                                len(common), common_turns)}
    for leg in legs.values():
        leg.pop("evaluation")
    path = directory / "assessment-evidence.json"
    write_json(path, {"arms": arms, "common_completed_cases": sorted(common), "legs": legs}, exclusive=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    print(build(read_run(parser.parse_args().run_id)))
