"""Render the local benchmark worksheet and measured Sana run artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from benchmarks.layer_audit.evidence import read_json
from benchmarks.layer_audit.local import write_json
from benchmarks.layer_audit.report import audio, href, phase_report, show
from benchmarks.layer_audit.voice43_report import html_page, percent, summarize

LATENCY_FIELDS = {
    "stt_finalization": ("speech_end", "stt_final"),
    "turn_detection": ("stt_final", "user_finalized"),
    "gemini_first_token": ("gemini_started", "gemini_first_token"),
    "gemini_generation": ("gemini_started", "gemini_completed"),
    "tts_first_audio": ("tts_started", "tts_first_audio"),
    "speech_end_to_simulated_playback": ("speech_end", "first_playback"),
}


def write_turn_timings(folder: Path, result: dict) -> dict:
    early, interrupt_matches = 0, 0
    with (folder / "turn-latency.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["fixture", "turn", "trigger", "premature_candidate", "interruption_detected", *LATENCY_FIELDS]
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        for line in result.get("turns", []):
            marks = line["timing"]
            finalized = marks.get("user_finalized")
            premature = finalized is not None and finalized < marks["speech_end"] - 100
            hit = line["interrupted_target"] and line["trigger"] == "playback"
            early += int(premature)
            interrupt_matches += int(hit)
            out.writerow({key: line[key] for key in ("fixture", "turn", "trigger")} |
                         {"premature_candidate": premature, "interruption_detected": hit} |
                         {key: round(marks[after] - marks[before], 2)
                          for key, (before, after) in LATENCY_FIELDS.items()
                          if marks.get(before) is not None and marks.get(after) is not None})
    provider_audio = folder / "raw" / "flux-provider.pcm16"
    pcm = np.fromfile(provider_audio, dtype="<i2") if provider_audio.is_file() else None
    return {
        "premature_turns_to_review": early,
        "observed_deliberate_interruptions": interrupt_matches,
        "other_interruptions_to_review": max(0, len(result.get("performance", {}).get("barge_ins", [])) - interrupt_matches),
        "retained_synthesis_samples": len(pcm) if pcm is not None else None,
        "full_scale_synthesis_samples": int(np.count_nonzero((pcm == 32767) | (pcm == -32768))) if pcm is not None else None,
    }


def timing(summary: dict, label: str) -> str:
    if (values := summary["latency_ms"].get(label)) and values["n"]:
        return f'{values["median"]} / {values["p90"]} / {values["p95"]} / {values["max"]} ms (n={values["n"]})'
    return "Unverified"


def summarize_interviews(rows: list[dict], count: int) -> dict:
    evidence = []
    for row in rows:
        delivered = {item["fixture"] for item in row.get("fixture_deliveries", [])
                     if item["sent_frames"] == item["planned_frames"]}
        evidence.append(row | {"turns": [item for item in row.get("turns", [])
                                        if not item["assistive"] and item["fixture"] in delivered]})
    return summarize(evidence, count, 0)


def render(directory: Path, plan: dict) -> Path:
    status_path = directory / "status.json"
    status = read_json(status_path) if status_path.is_file() else {"status": "awaiting_approval", "completed_legs": []}
    case_index = {case["id"]: case for case in plan["cases"]}
    criteria = "<ul>" + "".join(f"<li>{show(item)}</li>" for item in plan["review_gate"]) + "</ul>"
    focused = plan["stage"] == "Sana Phase 1.1 focused"
    buffered_recovery = plan["stage"] in {"Sana Phase 1.4 buffered recovery validation", "Sana Phase 1.5 buffered interruption validation"}
    gates = plan["stage"] == "Sana Phase 1.2 gate validation" or buffered_recovery
    openings = all(case.get("first_question_only") for case in plan["cases"])
    title = plan["stage"] if gates or openings or plan["stage"] in {
        "Sana final comprehensive interview validation", "Sana Phase 2.0 comprehensive resume validation",
        "Sana focused candidate-contact and resume interview validation",
        "Sana targeted interview reliability validation",
    } else (
        "Sana Phase 1.1 focused reliability audit" if focused else "Sana Phase 1 comprehensive interview audit"
    )
    table, sections, rows, reviews = [], [], [], {}
    for leg in plan["phases"]:
        case = case_index[leg["case"]]
        application = case["interview"]
        folder = directory / leg["id"]
        measured = leg["id"] in status["completed_legs"]
        section = f'<section><h2>{show(application["candidate_name"])} · {show(case["focus"])}</h2>'
        section += f'<details><summary>Frozen candidate and job references</summary><pre>{show(application)}</pre></details>'
        if resume := case.get("resume_ingestion"):
            section += f'<details><summary>Verified resume ingestion</summary><pre>{show(resume)}</pre></details>'
        if contact := case.get("contact_ingestion"):
            section += f'<details><summary>Verified synthetic candidate contact</summary><pre>{show(contact)}</pre></details>'
        duration_note = (f'Opening probe capped at {show(leg["seconds"])} seconds' if case.get("first_question_only") else
                         f'Opening and recovery probe capped at {show(leg["seconds"])} seconds' if gates else
                         f'Long-answer fixture {show(leg["long_answer_fixture_seconds"])} seconds')
        section += f'<p>{duration_note} · Session ceiling US${show(leg["estimated_upper_usd"])}</p>'
        reviews[case["id"]] = {
            "case_status": "pending_review" if measured else "unverified",
            "priority_jd": [{"requirement": item, "coverage": None, "transcript_evidence": []} for item in case["priority_jd"]],
            "reference_facts": case["reference_facts"], "reviewed_turns": [], "notes": [],
            "naturalness": None, "technical_pronunciation": None, "report_accuracy": None,
            "early_responses": None, "unsolicited_introductions": None, "invented_candidate_facts": None,
            "root_causes": [],
        }
        section += f'<details><summary>Scoring references</summary><pre>{show(reviews[case["id"]])}</pre></details>'
        row_status, duration, usage, wer, latency = "Unverified", "Unverified", "Unverified", "Unverified", "Unverified"
        if measured:
            result = read_json(folder / "metrics.json")
            rows.append(result)
            metrics = summarize_interviews([result], 1)
            supplemental = write_turn_timings(folder, result)
            phase, _detail = phase_report(directory, folder, case["id"])
            row_status = result["status"]
            duration = result.get("duration_s")
            usage, wer = "$" + metrics["estimated_usage_usd"], percent(metrics["word_error_rate"])
            latency = timing(metrics, "speech_end_to_simulated_playback")
            median = metrics["latency_ms"].get("speech_end_to_simulated_playback", {})
            reviews[case["id"]].update(
                case_status=row_status, investigation=result.get("investigation", []),
                provider_failures=result.get("provider_failures", []), measured_response=median,
                reviewed_turns=[{"turn": item.get("turn"), "fixture": item["fixture"], "intent_accurate": None,
                                 "resume_grounded": None, "jd_grounded": None, "follow_up_relevant": None,
                                 "one_question": None, "correction_retained": None, "first_incorrect_stage": None,
                                 "evidence": []} for item in result.get("turns", []) if not item["assistive"]],
            )
            section += '<div class="tracks">' + "".join(
                audio(directory, folder / result["artifacts"][key], name) for key, name in
                (("customer", "Candidate only"), ("assistant", "Sana transmitted audio only"))
                if key in result.get("artifacts", {})
            ) + "</div>"
            section += f'<p><a href="{href(directory, folder / "turn-latency.csv")}">Per-turn latency CSV</a>'
            if (folder / "metadata.json").is_file():
                section += f' · <a href="{href(directory, folder / "metadata.json")}">Interview metadata</a>'
            section += "</p>" + phase
            supplemental.update(result.get("participation_recovery_review", {}))
            section += f'<details><summary>Objective checks and suspected boundary failures</summary><pre>{show(supplemental)}</pre></details>'
            if case.get("first_question_only"):
                section += f'<details open><summary>Integrated opening checks</summary><pre>{show(result.get("opening_review"))}</pre></details>'
            section += f'<details><summary>Provider usage and connection evidence</summary><pre>{show({key: result.get(key) for key in ("usage", "reserved_usage", "provider_failures", "served_models")})}</pre></details>'
            section += f'<details><summary>Interview report</summary><pre>{show(result.get("interview_report"))}</pre></details>'
        table.append((application["candidate_name"], case["focus"], row_status, duration, wer, latency, usage))
        sections.append(section + "</section>")
    headings = ("Candidate", "Profile", "Status", "Conversation seconds", "STT WER",
                "Playback median / P90 / P95 / max", "Estimated provider usage")
    overall = summarize_interviews(rows, len(plan["phases"]))
    write_json(directory / "summary.json", overall)
    review_file = directory / "review-template.json"
    if not review_file.exists():
        write_json(review_file, reviews, exclusive=True)
    ceiling, estimate = plan["estimated_upper_usd"], plan["estimated_typical_usd"]
    pricing = f"Typical usage estimate US${estimate}. Reserved ceiling US${ceiling}."
    spend = (f"Observed estimated usage US${overall['estimated_usage_usd']}."
             if rows else "No provider requests have been executed for this plan.")
    sources = ("[Deepgram pricing](https://deepgram.com/pricing) · "
               "[Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.6-flash)")
    note = ("Each session stops after the first interview question plays. Candidate audio is synthetic Indian English. "
            "The audit withholds pre-consent text and audio."
            if openings else
            "Candidate audio is synthetic Indian English. STT WER covers fully delivered post-consent fixtures. "
            "Naturalness and technical pronunciation remain pending human playback review. "
            "All recorded timings use the simulated speaker. One session per profile provides descriptive comparisons.")
    body = f'<header><h1>{title}</h1><p>Plan {show(plan["id"])} · {show(status["status"])}</p><p>{pricing} {spend}</p><p>{note}</p></header>'
    body += '<section><h2>Session comparison</h2><div class="scroll"><table><thead><tr>' + "".join(
        f"<th>{name}</th>" for name in headings) + "</tr></thead><tbody>"
    body += "".join("<tr>" + "".join(f"<td>{show(value)}</td>" for value in row) + "</tr>" for row in table)
    body += '</tbody></table></div></section><section><h2>Acceptance criteria</h2>' + criteria
    body += '<p><a href="plan.json">Frozen plan</a> · <a href="review-template.json">Structured review worksheet</a></p></section>'
    output = directory / "SANA_INTERVIEW_AUDIT.html"
    output.write_text(html_page(title, body + "".join(sections)), encoding="utf-8")
    lines = [f"# {title}", "", f'Plan `{plan["id"]}` · {status["status"].replace("_", " ")}.', "", pricing, spend,
             "", note, "", "## Session comparison", "", "| " + " | ".join(headings) + " |",
             "| " + " | ".join("---" for _ in headings) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in table)
    identity_review = (
        "Check the verified Backend candidate name in model context after identity and participation are confirmed."
        if buffered_recovery else
        "The application sends the verified candidate name after identity confirmation. The Full Stack fixture "
        "deliberately has a conflicting résumé name. Check the actual response and provenance."
        if focused or gates else
        "Review the candidate name source in each model request. Compare it with the application and recorded opening."
    )
    lines.extend(["", "## Acceptance criteria", "", *["- " + item for item in plan["review_gate"]],
                  "", identity_review,
                  "", "[Interactive audit](SANA_INTERVIEW_AUDIT.html) · [Frozen plan](plan.json) · "
                  "[Review worksheet](review-template.json)", "", sources, ""])
    (directory / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return output
