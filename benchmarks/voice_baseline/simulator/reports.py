"""Write local benchmark artifacts without treating missing data as a score."""

from __future__ import annotations

import csv
import html
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .fixtures import dump
from .scoring import statistics_ms


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows: list[dict], rubric: dict, reviews: dict) -> dict:
    samples, language_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        language_groups[row["language"]].extend(turn["recognition"] for turn in row["turns"] if turn["recognition"])
        for name, values in row["latency_samples_ms"].items():
            samples[name].extend(values)
    timings = {name: statistics_ms(values) for name, values in samples.items()}
    language_groups["all"] = [score for scores in language_groups.values() for score in scores]
    rec = {lang: {"n": len(xs), "wer": ratio(sum(x["word_edits"] for x in xs), sum(x["word_count"] for x in xs)),
                  "cer": ratio(sum(x["character_edits"] for x in xs), sum(x["character_count"] for x in xs))}
           for lang, xs in language_groups.items()}
    entities = {}
    measured = [e for row in rows for e in row["entities"] if e["passed"] is not None]
    for key in ("entity", "money", "number"):
        xs = [e["passed"] for e in measured if e["kind"] == key]
        entities[key] = {"accuracy": ratio(sum(xs), len(xs)), "n": len(xs)}
    overall = rec["all"]
    recognition = None
    if overall["wer"] is not None and overall["cer"] is not None and measured:
        recognition = 50 * max(0, 1 - overall["wer"]) + 25 * max(0, 1 - overall["cer"]) + 25 * mean(
            e["passed"] for e in measured)
    expected = [t for row in rows for t in row["turns"] if t["trigger"] != "reply" and not t["assistive"]]
    backchannels = [t for row in rows for t in row["turns"] if t["assistive"] and t["phase_met"]]
    stop = timings.get("interruption_to_simulated_stop", {}).get("p95")
    interruption = None
    if expected and backchannels and stop is not None:
        interruption = (50 * mean(bool(t["phase_met"] and t["interrupted_target"] and t["leading_words_unmatched"] == 0)
                                  for t in expected) + 25 * mean(not t["interrupted_target"] for t in backchannels)
                        + 25 * (stop <= 300))
    end_to_end = timings.get("speech_end_to_simulated_playback", {}).get("p95")

    def rating(key):
        grades = [reviews.get(row["run_id"], {}).get(key) for row in rows]
        return 25 * mean(grades) if grades and all(type(v) in (int, float) and 0 <= v <= 4 for v in grades) else None

    def facts(key):
        answers = []
        for row in rows:
            for fact in row["facts"]:
                if fact["category"] != key:
                    continue
                outcome = fact["inclusions_passed"]
                if outcome and fact.get("review_exclusions"):
                    outcome = reviews.get(row["run_id"], {}).get("facts", {}).get(fact["id"])
                if type(outcome) is not bool:
                    return None
                answers.append(outcome)
        return 100 * mean(answers) if answers else None

    critical = [{"run_id": row["run_id"], "failures": row["critical"]} for row in rows if row["critical"]]
    objective_intent, human_intent = facts("intent"), rating("intent")
    values = {"recognition": recognition, "relevance": rating("relevance"), "interruption": interruption,
              "latency": None if end_to_end is None else max(0, min(100, (5000 - end_to_end) / 30)),
              "memory": facts("memory"),
              "intent": mean((objective_intent, human_intent)) if None not in (objective_intent, human_intent) else None,
              "naturalness": rating("naturalness"), "reliability": 100 * mean(row["complete"] for row in rows) if rows else None}
    weights = rubric["scores"]
    scorecard = {key: {"weight": weight, "score": None if values[key] is None else round(values[key], 2)}
                 for key, weight in weights.items()}
    total = None if critical or any(value is None for value in values.values()) else round(
        sum(values[key] * weight / 100 for key, weight in weights.items()), 2)
    dollars = sum(row["estimated_cost_usd"] for row in rows)
    completed = sum(row["complete"] for row in rows)
    return {"latency_ms": timings, "recognition": rec, "entity_accuracy": entities, "scorecard": scorecard,
            "weighted_score": total, "critical_failures": critical, "scenario_count": len(rows), "completed": completed,
            "usage": {key: sum(row["usage"][key] for row in rows) for key in
                      ("stt_minute", "tts_character", "gemini_input_token", "gemini_output_token")},
            "estimated_cost_usd": round(dollars, 6), "actual_billed_cost_usd": None,
            "usd_per_connected_minute": ratio(dollars, sum(row["duration_s"] or 0 for row in rows) / 60),
            "usd_per_completed_conversation": ratio(dollars, completed),
            "gemini_requests_without_final_usage": sum(row["gemini_requests_without_final_usage"] for row in rows)}


def results_csv(path: Path, run: dict) -> None:
    fields = ["run_id", "id", "language", "network", "status", "outcome", "duration_s", "first_playback_p95_ms",
              "recording_status", "transcript_status", "stale_playback_count", "missed_scheduled_phases",
              "estimated_cost_usd"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in run["rows"]:
            writer.writerow(row | {"first_playback_p95_ms": statistics_ms(
                row["latency_samples_ms"].get("speech_end_to_simulated_playback", []))["p95"]})
        if not run["rows"]:
            writer.writerows({"id": x["id"], "language": x["language"], "status": "planned"} for x in run["scenarios"])


def report_html(path: Path, run: dict) -> None:
    def esc(value):
        return html.escape(str(value))

    def detail(title, data):
        return f"<details><summary>{esc(title)}</summary><pre>{esc(json.dumps(data, indent=2, ensure_ascii=False))}</pre></details>"

    def show(value):
        return "Pending" if value is None else esc(value)

    summary = run["summary"]
    latency = summary["latency_ms"]
    scale = max((item["max"] or 0 for item in latency.values()), default=1) or 1
    charts = "".join(f"<p>{esc(key.replace('_', ' '))} · P50 {v['median']} ms · P95 {v['p95']} ms · n={v['n']}<br>"
                     f"<meter max='{scale}' value='{v['p95'] or 0}'>{v['p95']} ms</meter></p>"
                     for key, v in latency.items())
    scores = "".join(f"<tr><th>{esc(key.title())}</th><td>{v['weight']}%</td><td>{show(v['score'])}</td></tr>"
                     for key, v in summary["scorecard"].items())
    scenarios = []
    for row in run["rows"]:
        players = []
        for kind in ("stereo", "customer", "assistant", "simulated_assistant"):
            if audio := row.get("artifacts", {}).get(kind):
                url = Path(os.path.relpath(path.parent.parent / audio, path.parent)).as_posix()
                players.append(f"<p>{esc(kind.replace('_', ' ').title())}<br><audio controls preload=none src='{esc(url)}'></audio></p>")
        scenarios.append(f"<article><h3>{esc(row['run_id'])} · {esc(row['status'])}</h3>"
                         f"<p>{esc(row['outcome'])} · {esc(row['network'])} · USD {row['estimated_cost_usd']:.4f} estimated</p>"
                         + "".join(players) + detail("Reference, actual STT and model input", row["turns"])
                         + detail("Gemini generated text and exact request messages", row["gemini_requests"])
                         + detail("Playback-confirmed transcript", row["dialogue"])
                         + detail("Interruptions, stages and timeline", [row["performance"], row["timeline"]])
                         + detail("Expected facts and evaluation", row["facts"])
                         + detail("Failure evidence", row.get("investigation", [])) + "</article>")
    catalog = "".join(f"<li>{esc(x['id'])} · {esc(x['focus'])} · planned</li>" for x in run["scenarios"])
    plans = "".join(f"<li>{esc(x['stage'])} · USD {esc(x['estimated_upper_cost_usd'])} estimated cap · "
                    f"{len(x['cases'])} runs</li>" for x in run.get("plans", []))
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AiraLexo Voice Baseline</title><style>
body{{font:16px system-ui;color:#17243a;background:#f6f8fb;margin:0}}main{{max-width:900px;margin:auto;padding:24px}}
article,section{{background:#fff;border:1px solid #ccd6e2;border-radius:8px;padding:16px;margin-block:14px}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #e6edf5}}
meter{{width:min(100%,520px);height:20px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}summary{{cursor:pointer;padding:6px 0}}audio{{width:min(100%,460px)}}
</style><main><h1>AiraLexo Voice Baseline</h1><p>{esc(run['status'].replace('_', ' ').title())} · {summary['scenario_count']} real-provider runs ·
{summary['completed']} completed. Playback times are measured at the local simulator.</p>
<section><h2>Weighted scorecard</h2><p>Overall score {show(summary['weighted_score'])}</p><table><thead><tr><th>Category</th><th>Weight</th><th>Score</th></tr></thead><tbody>{scores}</tbody></table></section>
<section><h2>Latency</h2>{charts or '<p>Awaiting real-provider measurements.</p>'}{detail('Full latency statistics in milliseconds', latency)}</section>
<section><h2>Provider usage and estimated cost</h2><ul>{plans}</ul>{detail('Usage, recognition and critical failures', {k:v for k,v in summary.items() if k not in {'latency_ms','scorecard'}})}</section>
<section><h2>Scenarios</h2>{''.join(scenarios) if scenarios else '<ul>' + catalog + '</ul>'}</section></main></html>""", encoding="utf-8")


def write_reports(root: Path, run: dict, rubric: dict, human: dict | None = None) -> None:
    review = human or {}
    for row in run["rows"]:
        if row["status"] == "fail":
            continue
        grade = review.get(row["run_id"], {})
        scores = [grade.get(x) for x in ("relevance", "intent", "naturalness")]
        exclusions = [grade.get("facts", {}).get(x["id"]) for x in row["facts"] if x.get("review_exclusions")]
        if any(v is False for v in exclusions) or any(type(v) in (int, float) and v < 3 for v in scores):
            row["status"] = "fail"
        elif all(type(v) in (float, int) and 3 <= v <= 4 for v in scores) and all(v is True for v in exclusions) and (
            not row["missed_scheduled_phases"] and all(x["inclusions_passed"] is True for x in row["facts"])
        ):
            row["status"] = "pass"
    run["summary"] = summarize(run["rows"], rubric, review)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    dump(reports / "VOICE_BASELINE_METRICS.json", run)
    results_csv(reports / "VOICE_BASELINE_RESULTS.csv", run)
    report_html(reports / "VOICE_BASELINE_REPORT.html", run)
