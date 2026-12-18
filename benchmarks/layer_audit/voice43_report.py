"""Render the Phase 4.3 local comparison and its audio review worksheet."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from benchmarks.voice_baseline.simulator.planning import cost
from benchmarks.voice_baseline.simulator.scoring import statistics_ms
from .evidence import read_json
from .local import write_json
from .report import CSS, audio, href, phase_report, show

LABELS = {"original": "Original cascade", "optimized": "Optimized minimal", "challenger": "3.8 Flash low", "sana": "Sana · minimal thinking"}
PLAYBACK = "speech_end_to_simulated_playback"
STOP = "interruption_to_simulated_stop"


def summarize(rows: list[dict], scheduled_cases: int, scheduled_turns: int) -> dict:
    samples = defaultdict(list)
    usage = Counter()
    counts = Counter()
    for row in rows:
        for label, values in row.get("latency_samples_ms", {}).items():
            samples[label].extend(values)
        for line in row.get("turns", []):
            if measured := line.get("recognition"):
                counts.update({"words": measured["word_count"], "word_errors": measured["word_edits"],
                               "characters": measured["character_count"], "character_errors": measured["character_edits"]})
        counts["delivered"] += sum(item["sent_frames"] == item["planned_frames"] for item in row.get("fixture_deliveries", []))
        counts["stale"] += row.get("stale_playback_count", 0)
        counts["complete"] += int(bool(row.get("complete")))
        counts["infrastructure_incomplete"] += int(row.get("status") == "inconclusive_infrastructure")
        counts["automation_failures"] += int(row.get("status") in {"fail", "failed"})
        usage.update(row.get("usage") or row.get("reserved_usage", {}))
    wer = counts["word_errors"] / counts["words"] if counts["words"] else None
    cer = counts["character_errors"] / counts["characters"] if counts["characters"] else None
    return {"legs_observed": len(rows), "scheduled_cases": scheduled_cases, "completed": counts["complete"],
            "scheduled_turns": scheduled_turns, "delivered_turns": counts["delivered"],
            "word_error_rate": wer, "character_error_rate": cer, "recognition_counts": dict(counts),
            "latency_ms": {name: statistics_ms(series) for name, series in samples.items()},
            "usage": dict(usage), "estimated_usage_usd": str(cost(usage)), "listening_status": "pending"}


def timing(summary: dict, name: str) -> str:
    sample = summary["latency_ms"].get(name)
    return f'{sample["median"]} / {sample["p95"]} ms (n={sample["n"]})' if sample and sample["n"] else "Unobserved"


def percent(value: float | None) -> str:
    return "Unobserved" if value is None else f"{100 * value:.1f}%"


def html_page(title: str, body: str) -> str:
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{show(title)}</title><style>{CSS}</style>{body}</html>\n'


def build_report(directory: Path) -> Path:
    plan = read_json(directory / "plan.json")
    status = read_json(directory / "status.json")
    stage = plan.get("stage")
    if stage not in {"4.3", "4.3A", "Sana"} or status["plan"] != plan["id"]:
        raise ValueError("Choose a supported voice run.")
    phase_title = "Sana Phase 1" if stage == "Sana" else f"Phase {stage}"
    if status["status"] == "running":
        output = directory / "VOICE43_PROGRESS.html"
        active = status.get("active")
        progress = directory / active / "trace-progress.jsonl" if active else None
        journal = f'<a href="{href(directory, progress)}">Last saved checkpoints</a>' if progress and progress.is_file() else ""
        reserve = status.get("active_upper_usd") or "0"
        body = (f'<header><h1>{phase_title} run progress</h1><p>Plan {show(plan["id"])}</p>'
                f'<p>{len(status["completed_legs"])} saved sessions. Active session {show(active or "none")} with '
                f'US${show(reserve)} reserved.</p>{journal}</header>')
        output.write_text(html_page(f"{phase_title} progress", body), encoding="utf-8")
        return output
    output = directory / ("SANA_INTERVIEW_AUDIT.html" if stage == "Sana" else "VOICE43_AUDIT.html")
    if output.is_file():
        return output
    cases = {case["id"]: case for case in plan["cases"]}
    arms = dict.fromkeys(leg["arm"] for leg in plan["phases"])
    groups = defaultdict(list)
    paired = {}
    reviews = defaultdict(list)
    sections, judgments = [], {}
    for leg in plan["phases"]:
        if leg["id"] not in status["completed_legs"]:
            continue
        folder = directory / leg["id"]
        row = read_json(folder / "metrics.json")
        groups[leg["arm"]].append(row)
        paired[leg["case"], leg["arm"]] = summarize([row], 1, len(cases[leg["case"]]["turns"]))
        section, _ = phase_report(directory, folder, f"{cases[leg['case']]['id']} · {LABELS[leg['arm']]}")
        if failure := row.get("infrastructure_failure"):
            section = (f'<section><h3>{show(leg["id"])} was inconclusive</h3>'
                       f'<p>{show(failure.get("provider", "Simulator"))} · {show(failure["kind"])}</p></section>' + section)
        if interview := row.get("interview"):
            section += (f'<section><h3>Interview evidence</h3><pre>{show(interview)}</pre>'
                        f'<pre>{show(row.get("interview_report"))}</pre></section>')
        sections.append(section)
        item = row.get("artifacts", {}).get("simulated_assistant")
        if item:
            label = sha256((plan["id"] + leg["id"]).encode()).hexdigest()[:10]
            reviews[leg["case"]].append((label, folder / item))
            judgments[label] = {"opening_identity_count": None, "unsolicited_introductions": None,
                                "requested_identity_correct": None, "scenario_pass": None, "naturalness_0_to_4": None,
                                "issue_timestamp_and_first_incorrect_stage": ""}
    summaries = {arm: summarize(groups[arm], len(cases), sum(len(case["turns"]) for case in cases.values())) for arm in arms}
    write_json(directory / "summary.json", summaries, exclusive=True)
    write_json(directory / "listening-template.json", judgments, exclusive=True)
    review_path = directory / "VOICE43_LISTENING.html"
    review = [f"<header><h1>{phase_title} listening review</h1><p>Listen to the actual simulated assistant playback. Record the clip code, "
              "any unsolicited introduction timestamp and the first incorrect processing stage. Use the case checks, then rate "
              "voice naturalness from 0 (unusable) to 4 (consistently natural). Missing clips and unanswered turns are inconclusive.</p></header>"]
    for case in cases.values():
        review.append(f'<section><h2>{show(case["id"])}</h2><details><summary>Caller references</summary><ol>'
                      + "".join(f"<li>{show(turn['text'])}</li>" for turn in case["turns"])
                      + "</ol></details><ul>" + "".join(f"<li>{show(rule)}</li>" for rule in case["review"])
                      + "</ul>" + "".join(audio(directory, path, label) for label, path in sorted(reviews[case["id"]])) + "</section>")
    review_path.write_text(html_page(f"{phase_title} listening review", "".join(review)), encoding="utf-8")
    table_rows = []
    for arm, item in summaries.items():
        cells = (LABELS[arm], f'{item["completed"]}/{item["scheduled_cases"]}', f'{item["delivered_turns"]}/{item["scheduled_turns"]}',
                 percent(item["word_error_rate"]), percent(item["character_error_rate"]), timing(item, PLAYBACK), timing(item, STOP),
                 str(item["recognition_counts"].get("stale", 0)), str(item["recognition_counts"].get("infrastructure_incomplete", 0)),
                 item["estimated_usage_usd"])
        table_rows.append("<tr>" + "".join(f"<td>{show(value)}</td>" for value in cells) + "</tr>")
    headings = ("Arm", "Completed", "Input clips delivered", "WER", "CER", "Speech end to playback median / P95",
                "Interruption to stop median / P95", "Stale frames", "Infrastructure incomplete", "Estimated usage in USD")
    paired_rows = []
    for case_id in cases:
        cells = [case_id]
        for arm in arms:
            item = paired.get((case_id, arm))
            cells.append(f'{item["completed"]}/{item["scheduled_cases"]} complete · {timing(item, PLAYBACK)} · WER '
                         f'{percent(item["word_error_rate"])}' if item else "Unobserved")
        paired_rows.append("<tr>" + "".join(f"<td>{show(value)}</td>" for value in cells) + "</tr>")
    blocked = [f'{item["leg"]} · {endpoint["host"]} · {endpoint["kind"]}' for item in status.get("preflight", [])
               for endpoint in item["endpoints"] if not endpoint["reachable"]]
    preflight_note = f'<p>Provider preflight blocked further sessions. {show(". ".join(blocked))}.</p>' if blocked else ""
    summary_heading = "Paired comparison" if len(arms) > 1 else "Run summary"
    header = (f'<header><h1>{phase_title} end-to-end voice audit</h1><p>Plan {show(plan["id"])} · {show(status["status"])} · '
              f'Reserved US${show(status["reserved_usd"])}</p>{preflight_note}<p>Listening review pending. Timing measures the local peer. '
              f'<a href="{href(directory, review_path)}">Open playback review</a> before reviewing the arm labels.</p></header>'
              f'<section><h2>{summary_heading}</h2><div class="scroll"><table><thead><tr>'
              + "".join(f"<th>{header}</th>" for header in headings) + "</tr></thead><tbody>"
              + "".join(table_rows) + "</tbody></table></div><h3>Matched scenarios</h3><div class=\"scroll\">"
              + "<table><thead><tr><th>Scenario</th>" + "".join(f"<th>{show(LABELS[arm])}</th>" for arm in arms)
              + "</tr></thead><tbody>" + "".join(paired_rows) + "</tbody></table></div><ul>"
              + "".join(f"<li>{show(gate)}</li>" for gate in plan["review_gate"]) + "</ul></section>")
    output.write_text(html_page(f"{phase_title} voice audit", header + "".join(sections)), encoding="utf-8")
    return output
