"""Render portable evidence and rank only complete, reviewed comparisons."""

import csv
import html
from collections import defaultdict
from pathlib import Path

from benchmarks.voice_baseline.simulator.fixtures import dump, load
from benchmarks.voice_baseline.simulator.scoring import statistics_ms
from .corpus import ROOT

PLAYBACK = "speech_end_to_simulated_playback"
RUBRIC = ROOT / "scoring_rubric.json"


def summarize(rows, reviews=None):
    reviews = reviews or {}
    weights = load(RUBRIC)["scores"]
    by_engine = defaultdict(list)
    for row in rows:
        by_engine[row["engine"]].append(row)
    results = {}
    for engine, evidence in by_engine.items():
        all_samples = defaultdict(list)
        for row in evidence:
            for metric, samples in row.get("latency_samples_ms", {}).items():
                all_samples[metric].extend(samples)
        metrics = {key: statistics_ms(samples) for key, samples in all_samples.items()}
        critical = [item for row in evidence for item in row.get("critical", [])]
        scores = dict.fromkeys(weights)
        checks = [fact for row in evidence for fact in row.get("facts", []) if fact["status"] in {"pass", "fail"}]
        entities = [entity for row in evidence if row.get("complete") for entity in row.get("entities", [])
                    if entity.get("passed") is not None]
        recognition = [line["recognition"] for row in evidence if row.get("complete") for line in row.get("turns", [])
                       if line.get("recognition") is not None and not line.get("assistive")]
        words = sum(line["word_count"] for line in recognition)
        characters = sum(line["character_count"] for line in recognition)
        if words and characters and entities:
            word_accuracy = max(0, 1 - sum(line["word_edits"] for line in recognition) / words)
            character_accuracy = max(0, 1 - sum(line["character_edits"] for line in recognition) / characters)
            fact_accuracy = sum(entity["passed"] for entity in entities) / len(entities)
            scores["recognition"] = round(50 * word_accuracy + 25 * character_accuracy + 25 * fact_accuracy, 2)
        if checks:
            scores["intent"] = round(100 * sum(fact["status"] == "pass" for fact in checks) / len(checks), 2)
        if (p95 := metrics.get(PLAYBACK, {}).get("p95")) is not None:
            scores["latency"] = round(max(0, min(100, (5000 - p95) / 30)), 2)
            scores["reliability"] = round(100 * sum(bool(row.get("complete")) and (
                not row.get("artifacts") if row.get("recording_mode") == "disabled"
                else {"stereo", "transcript"} <= row.get("artifacts", {}).keys()
            ) for row in evidence) / len(evidence), 2)
        if (review := reviews.get(engine)) and not critical:
            for key in weights:
                if scores[key] is None and isinstance(review.get(key), (int, float)) and 0 <= review[key] <= 4:
                    scores[key] = review[key] * 25
        rankable = not critical and all(value is not None for value in scores.values())
        results[engine] = {"scenario_count": len(evidence), "metrics_ms": metrics, "critical": critical,
                           "scores": scores, "weighted_score": (
                               round(sum(scores[key] * value / 100 for key, value in weights.items()), 2)
                               if rankable else None
                           )}
    if len(by_engine) > 1 and len({tuple(sorted(row["id"] for row in rows)) for rows in by_engine.values()}) != 1:
        for value in results.values():
            value["weighted_score"] = None
            value["ranking_blocker"] = "Different scenario coverage. Compare on the shared scenario set."
    return results


def write_reports(folder: Path, state, plan, reviews=None):
    folder.mkdir(parents=True, exist_ok=True)
    metrics = summarize(state["rows"], reviews)
    if state["status"] != "complete" or state.get("diagnostic", "conversation") != "conversation":
        for item in metrics.values():
            item["weighted_score"] = None
    payload = {"status": state["status"], "units": "milliseconds", "measurement_environment": "simulated Plivo",
               "engines": metrics, "rows": state["rows"], "plan_id": plan["id"]}
    dump(folder / "VOICE_ENGINE_METRICS.json", payload)
    with (folder / "VOICE_ENGINE_RESULTS.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "engine", "model", "status", "outcome", "failure_category", "estimated_usd"])
        writer.writerows([row.get(key) for key in ("id", "engine", "model", "status", "outcome",
                                                  "failure_category", "estimated_cost_usd")] for row in state["rows"])
    by_engine = "\n".join(f"- {name} estimated upper cost US${value}" for name, value in plan["by_engine_usd"].items())
    measured = [row["estimated_cost_usd"] for row in state["rows"] if row.get("estimated_cost_usd") is not None]
    actual = f"US${sum(measured):.4f}." if measured else "pending approved execution."
    (folder / "VOICE_ENGINE_COST_REPORT.md").write_text(
        f"# Voice Engine Cost Report\n\n{by_engine}\n\n"
        f"Combined estimated upper cost is US${plan['estimated_upper_cost_usd']}. "
        f"Estimated usage cost for recorded rows is {actual}\n\n"
        "This is a local usage estimate. Provider billing can include context, rounding and contracted rates. "
        "The cascade reserves the Phase 3D conservative rates. Native reserves audio rates for all tokens.\n",
        encoding="utf-8",
    )
    rows = []
    for row in state["rows"]:
        findings = " / ".join(f"{item['stage']} · {item['evidence']}" for item in row.get("investigation", []))
        rows.append(f"| {row['id']} | {row['engine']} | {row['status']} | {findings.replace('|', '/')} |")
    status = ("The approved real-provider run has yet to take place. Comparative performance and a recommendation are pending."
              if not state["rows"] else "Review scenario evidence and blind listening scores before selecting an engine.")
    (folder / "VOICE_ENGINE_COMPARISON.md").write_text(
        "# Voice Engine Comparison\n\n" + status + "\n\n"
        "All latency values describe local simulated playback.\n\n"
        "| Scenario | Engine | Result | Root-cause evidence |\n| --- | --- | --- | --- |\n" +
        "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    escape = html.escape
    entries = "".join(f"<tr><th>{escape(name)}</th><td>{item['scenario_count']}</td>"
                      f"<td>{item['weighted_score'] if item['weighted_score'] is not None else 'Pending'}</td>"
                      f"<td>{escape(', '.join(item['critical']) or 'None observed')}</td></tr>"
                      for name, item in sorted(metrics.items(), key=lambda pair: -(pair[1]["weighted_score"] or -1)))
    diagnostics = "".join("<li>" + escape(row.replace("|", " ").strip()) + "</li>" for row in rows)
    (folder / "VOICE_ENGINE_LEADERBOARD.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Voice Engine Leaderboard</title><style>body{font:16px system-ui;margin:4rem auto;'
        'max-width:68rem;padding:0 1rem;color:#1c2547;background:#f4f6fd}table{width:100%;border-collapse:collapse;'
        'background:white}th,td{padding:.8rem;border:1px solid #d9e0f0;text-align:left}</style>'
        f'<h1>Voice Engine Leaderboard</h1><p>{escape(status)}</p>'
        '<table><thead><tr><th>Engine</th><th>Scenarios</th><th>Weighted score</th><th>Critical findings</th>'
        f'</tr></thead><tbody>{entries}</tbody></table><h2>Scenario findings</h2><ul>{diagnostics}</ul></html>',
        encoding="utf-8",
    )
