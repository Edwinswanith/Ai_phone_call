"""Write local interactive comparisons without sending diagnostic content anywhere."""

from __future__ import annotations

import asyncio
import csv
import html
import json
import os
from collections import Counter
from decimal import Decimal
from pathlib import Path

from benchmarks.voice_baseline.simulator.planning import cost
from .analysis import (
    derive_turns, inbound_comparison, introduction_review, layer_metrics,
    simulated_playout_comparison, stats, trace_rows,
)
from .evidence import read_json
from .local import read_run, write_json
from .plan import CASES


CSS = """
:root {font: 16px/1.55 system-ui,sans-serif; color:#162946; background:#f4f7fb}
body {max-width:80rem; margin:2.5rem auto; padding:0 1rem}
header,section {padding:1.15rem 1.4rem; margin:1rem 0; border:1px solid #d6e1ef; border-radius:12px; background:#fff}
h1,h2,h3 {line-height:1.25} a {color:#2159a6}
summary {cursor:pointer; font-weight:600} details {padding:.7rem .9rem; border:1px solid #d6e1ef; margin:.6rem 0; border-radius:8px}
pre {white-space:pre-wrap; overflow-wrap:anywhere; background:#f0f5fc; padding:.75rem; border-radius:6px}
table {border-collapse:collapse; width:100%} th,td {padding:.6rem; border-bottom:1px solid #d6e1ef; text-align:left; vertical-align:top}
.tracks {display:grid; grid-template-columns:repeat(auto-fit,minmax(15rem,1fr)); gap:1rem}
audio {display:block; width:100%; margin:.4rem 0}
.scroll {overflow-x:auto} small {color:#465a74} .bars {display:grid; grid-template-columns:minmax(10rem,1fr) 2fr 6rem; gap:.6rem; align-items:center}
.track {height:12px; border-radius:4px; background:#e9f0fa} .fill {height:100%; border-radius:4px; background:#2962af}
"""

PAIRED_TIMINGS = (
    ("stt_finalization", "STT finalization"),
    ("turn_detection", "Final STT to turn commit"),
    ("gemini_first_token", "Gemini first token"),
    ("tts_first_audio", "TTS first audio"),
    ("speech_end_to_audio_sent", "Speech end to first wire audio"),
    ("speech_end_to_simulated_playback", "Speech end to first simulated playback"),
    ("interruption_to_simulated_stop", "Interruption to simulated stop"),
    ("interruption_recovery_to_playback", "Interruption to next simulated reply"),
    ("isolated_first_token", "Isolated Gemini first token"),
)


def href(base: Path, target: Path) -> str:
    return html.escape(os.path.relpath(target, base).replace("\\", "/"), quote=True)


def audio(base: Path, target: Path, title: str) -> str:
    if not target.is_file():
        return ""
    return f'<div><b>{html.escape(title)}</b><audio controls preload="none" src="{href(base, target)}"></audio></div>'


def show(value) -> str:
    return html.escape(value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False))


def historical_section(root: Path, baseline: Path, evidence: dict) -> str:
    caller, assistant = evidence["audio"]["caller_only.wav"], evidence["audio"]["assistant_reference.wav"]
    return (
        '<section><h2>Historical call evidence</h2>'
        f'<p>Requested {show(evidence["requested_at_ist"])}. Media session {evidence["media_session_seconds"]:.3f} s. '
        f'The two decoded tracks each contain {caller["samples"]:,} samples and last {assistant["seconds"]:.6f} s.</p>'
        '<p>The caller and assistant tracks match an independent decode of the original MP3. '
        'The assistant track is transmitted audio. The call timeline and MP3 sample clock are displayed separately.</p>'
        '<div class="tracks">' + audio(root, baseline / "historical" / "caller_only.wav", "Caller channel")
        + audio(root, baseline / "historical" / "assistant_reference.wav", "Assistant transmission") + '</div>'
        f'<p><a href="{href(root, baseline / "historical" / "historical-transcript.txt")}">Authorized saved transcript</a></p>'
        f'<details><summary>Call timing and counters</summary><pre>{show(evidence["performance"])}</pre></details></section>'
    )


def turn_section(root: Path, folder: Path, turn: dict) -> str:
    text = "<h4>Exact Gemini output received</h4><pre>" + show(turn["gemini"] or "No captured output") + "</pre>"
    synth = "<h4>Exact Speak payload text</h4><pre>" + show(turn["tts_sent"]) + "</pre>"
    identifier = turn["turn_id"]
    tracks = "".join(audio(root, folder / name, key.title()) for key, name in turn["clips"].items())
    scope = {key: turn[key] for key in (
        "text_comparison", "ordered_audio_comparison", "raw_to_admitted", "raw_pcm_bytes", "admitted_pcm_bytes", "wire_bytes",
        "recognition_alignment", "gemini_complete", "picked_up_at_output",
    )}
    return (
        f'<details><summary>Turn {identifier} · {show(turn["outcome"] or "Unclassified")} · '
        f'{show(turn["opening_review"].replace("_", " "))}</summary>'
        f'<p>{show(turn["caller_input"])}</p><div class="tracks"><div>{text}</div><div>{synth}</div></div>'
        f'<div class="tracks">{tracks}</div>'
        f'<details><summary>Exact Gemini system and role messages</summary><pre>{show(turn["request"])}</pre></details>'
        f'<details><summary>Buffering, audio and timings</summary><pre>{show(scope)}</pre>'
        f'<pre>{show(turn["adapter_input"])}</pre><pre>{show(turn["marks_ms"])}</pre></details></details>'
    )


def phase_report(root: Path, folder: Path, name: str) -> tuple[str, dict]:
    metrics = read_json(folder / "metrics.json")
    events = trace_rows(folder / "trace.jsonl")
    detail = asyncio.run(derive_turns(folder, events, metrics)) if "performance" in metrics else []
    observed = layer_metrics(events, metrics)
    input_fidelity = inbound_comparison(folder, events) if "performance" in metrics else None
    artifacts = metrics.get("artifacts", {})
    play_fidelity = simulated_playout_comparison(folder, events, artifacts.get("simulated_assistant"))
    selected = {label: stats(series) for label, series in metrics.get("latency_samples_ms", {}).items()}
    if (native := metrics.get("performance", {}).get("latency")):
        for label, result in native.items():
            selected.setdefault(label, result)
    by_turn = [turn_section(root, folder, turn) for turn in detail]
    usage = metrics.get("usage")
    usage_basis = "observed audio and payload usage with Gemini reservation proxies where usage was missing"
    checks = Counter(intro["opening_review"] for intro in detail)
    controls = metrics.get("rows", [])
    latency = []
    for control in controls:
        if "generated" in control:
            label = introduction_review("", control["generated"], case=control["case"])
            checks[label] += 1
            time = control["first_token_ms"]
            if time is not None:
                latency.append(time)
            by_turn.append(
                f"<details><summary>{show(control['case'])} · {show(control['condition'])} · {show(label)}</summary>"
                f"<p>First token {show(time)} ms · served {show(control['served_model'])}</p>"
                f"<pre>{show(control['generated'])}</pre><details><summary>Exact model input</summary>"
                f"<pre>{show(control['request'])}</pre></details></details>"
            )
        elif "recording" in control:
            by_turn.append(
                f'<details><summary>{show(control["variant"])}</summary><p>{show(control["input"])}</p>'
                + audio(root, folder / control["recording"], "Raw synthesized audio") + "</details>"
            )
        else:
            by_turn.append(f'<details><summary>STT profile {show(control["profile"])}</summary><pre>{show(control)}</pre></details>')
    if latency:
        selected["isolated_first_token"] = stats(latency)
    if not usage and controls and all("usage" in row for row in controls):
        usage = {key: sum(row["usage"].get(key, 0) for row in controls)
                 for key in ("gemini_input_token", "gemini_output_token")}
        usage_basis = "Gemini usage metadata with reservation proxies for missing values"
    if not usage and metrics.get("reserved_usage"):
        usage = metrics["reserved_usage"]
        usage_basis = "conservative reservation when observed totals are unavailable"
    simple = {"status": metrics["status"], "outcome": metrics.get("outcome"),
              "error_type": metrics.get("error_type"), "counts": observed, "latency": selected,
              "inbound_audio": input_fidelity, "simulated_playout": play_fidelity,
              "facts": metrics.get("facts"), "entities": metrics.get("entities"),
              "scenario_outcome": {key: metrics.get(key) for key in ("complete", "critical", "media_drops", "investigation")},
              "opening_review_flags": dict(checks), "trace_truncated": metrics.get("trace_truncated", False),
              "fixture_deliveries": metrics.get("fixture_deliveries"), "usage": usage, "usage_basis": usage_basis,
              "first_boundary_comparison": dict(Counter(row["text_comparison"] for row in detail)),
              "cost_estimate_usd": str(cost(usage)) if usage else None, "reserved_start_cap": metrics.get("reserved_usage"),
              "turns": detail, "controls": controls}
    write_json(folder / "joined-evidence.json", simple)
    with (folder / "turns.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["turn_id", "fixture", "outcome", "served_model", "opening_review", "text_comparison", "raw_pcm_bytes",
                  "admitted_pcm_bytes", "wire_bytes", "gemini_complete", "picked_up_at_output"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(detail)
    media = "".join(audio(root, folder / artifacts[key], title) for key, title in (
        ("simulator_stereo", "Simulated stereo playback"), ("stereo", "App recording: caller and transmitted assistant"),
        ("simulated_assistant", "Lossless simulated assistant playback"),
    ) if key in artifacts)
    info = (
        f"<section><h2>{show(name.replace('-', ' ').capitalize())}</h2>"
        f"<p>Execution {show(metrics.get('outcome') or metrics['status'])} · Evaluation {show(metrics['status'])}"
        + (f" · {show(metrics['error_type'])}" if metrics.get("error_type") else "")
        + f'</p><div class="tracks">{media}</div>'
        f'<p><a href="{href(root, folder / "trace.jsonl")}">Monotonic JSONL</a> · '
        f'<a href="{href(root, folder / "turns.csv")}">Turn CSV</a>'
        + "".join(f' · <a href="{href(root, folder / f"transcript.{kind}")}">Transcript {kind.upper()}</a>'
                  for kind in ("txt", "json") if (folder / f"transcript.{kind}").is_file())
        + f'</p><details><summary>Measured layer and latency totals</summary><pre>{show({"counts": observed, "latency": selected, "input_fidelity": input_fidelity, "simulated_playout": play_fidelity})}</pre></details>'
        + "".join(by_turn) + "</section>"
    )
    return info, simple


def latency_bars(phases: dict) -> str:
    values = []
    for title, phase in phases.items():
        for key, label in (("speech_end_to_simulated_playback", "Local first playback"),
                           ("speech_end_to_audio_sent", "First wire audio")):
            if sample := phase["latency"].get(key):
                if sample.get("n"):
                    values.append((title, label, sample["median_ms"], sample["p95_ms"], sample["n"]))
    if not values:
        return ""
    scale = max(value[3] for value in values) or 1
    return '<section><h2>Response latency by measurement endpoint</h2>' + "".join(
        f'<div class="bars"><span>{show(title)} · {label}</span><div class="track">'
        f'<div class="fill" style="width:{min(100, 100 * p95 / scale):.2f}%"></div></div>'
        f'<b>{p95:.0f} ms</b></div><small>Median {median:.0f} ms · P95 bar · n={count}</small>'
        for title, label, median, p95, count in values
    ) + "</section>"


def latency_summary(values: dict | None) -> str:
    if not values or not values.get("n"):
        return "Unavailable"
    return f"{values['median_ms']:.0f} / {values['p95_ms']:.0f} / {values['max_ms']:.0f} ms (n={values['n']})"


def paired_timing_rows(original: dict, changed: dict) -> tuple[list[str], dict]:
    rows, measurements = [], {}
    for name, label in PAIRED_TIMINGS:
        b, a = original.get(name), changed.get(name)
        if b or a:
            measurements[name] = {"before": b, "after": a}
            rows.append(f"<tr><th>{label}</th><td>{latency_summary(b)}</td><td>{latency_summary(a)}</td></tr>")
    return rows, measurements


def pooled_fixture_timing(run: Path, cases: list[str]) -> dict:
    samples: dict[str, list[float]] = {}
    for name in cases:
        for key, values in read_json(run / name / "metrics.json").get("latency_samples_ms", {}).items():
            samples.setdefault(key, []).extend(values)
    return {key: stats(values) for key, values in samples.items()}


def paired_section(before: Path, after: Path, phases: dict) -> tuple[str, dict]:
    previous = read_json(before / "AUDIT_METRICS.json")["phases"]
    document = ["<section><h2>Paired comparison</h2>",
                f'<p><a href="{href(after, before / "LAYER_AUDIT_INTERACTIVE.html")}">Open the unchanged baseline</a></p>',
                "<small>Timing cells show median, P95, maximum and sample count. Pooled results use the fixture clock.</small>"]
    table = '<div class="scroll"><table><thead><tr><th>Measurement</th><th>Baseline</th><th>Candidate</th></tr></thead><tbody>'
    shared_cases = [case for case in CASES if case in previous and case in phases]
    pooled, timing = paired_timing_rows(pooled_fixture_timing(before, shared_cases), pooled_fixture_timing(after, shared_cases))
    totals = {"pooled_synthetic_conversations": timing}
    if pooled:
        document.extend(["<h3>All paired synthetic conversations</h3>", table, *pooled, "</tbody></table></div>"])
    for phase in (*CASES, "text-and-context-controls"):
        if phase not in phases or phase not in previous:
            continue
        original, changed = previous[phase], phases[phase]
        document.append(f"<h3>{show(phase.replace('-', ' ').capitalize())}</h3>")
        document.append(table)
        timing_rows, timing = paired_timing_rows(original["latency"], changed["latency"])
        document.extend(timing_rows)
        for label, key in (("Scenario evaluation", "status"), ("Generated opening review flags", "opening_review_flags")):
            document.append(f"<tr><th>{label}</th><td>{show(original[key])}</td><td>{show(changed[key])}</td></tr>")
        document.append("</tbody></table></div>")
        if original["controls"] and changed["controls"]:
            old_controls = {(item["case"], item["condition"], item["repeat"]): item for item in original["controls"]}
            for item in changed["controls"]:
                key = item["case"], item["condition"], item["repeat"]
                if b := old_controls.get(key):
                    document.append(f'<details><summary>{show(" · ".join(map(str, key)))}</summary><div class="tracks">'
                                    f'<div><b>Baseline</b><pre>{show(b["generated"])}</pre></div>'
                                    f'<div><b>Candidate</b><pre>{show(item["generated"])}</pre></div></div></details>')
        else:
            document.append('<div class="tracks">'
                            + audio(after, before / phase / "simulator-playback" / "conversation.mp3", "Baseline simulated stereo")
                            + audio(after, after / phase / "simulator-playback" / "conversation.mp3", "Candidate simulated stereo")
                            + "</div>")
            old_turns = {item["fixture"]: item for item in original["turns"] if item.get("fixture")}
            for item in changed["turns"]:
                if b := old_turns.get(item.get("fixture")):
                    document.append(f'<details><summary>{show(item["fixture"])}</summary><p>{show(item["reference"])}</p>'
                                    '<div class="tracks"><div><b>Baseline</b>' + turn_section(after, before / phase, b)
                                    + '</div><div><b>Candidate</b>' + turn_section(after, after / phase, item) + '</div></div></details>')
        totals[phase] = timing
    document.append("</section>")
    return "".join(document), totals


def build_report(baseline: Path, target: Path | None = None) -> Path:
    root = target or baseline
    evidence = read_json(baseline / "evidence.json")
    historical = evidence["historical"]
    phases = {}
    sections = []
    if target:
        state = read_json(target / "status.json")
        for row in state["phases"]:
            name = row["id"]
            rendered, findings = phase_report(root, target / name, name)
            sections.append(rendered)
            phases[name] = findings
    else:
        state = {"status": "snapshot_only"}
    previous = read_json(baseline / "previous-synthetic-wire-evidence.json")
    observations = []
    for row in previous:
        for request in row["matched_requests"]:
            messages = request.get("messages", [])
            latest = next((message["text"] for message in reversed(messages) if message["role"] == "user"), "")
            flag = introduction_review(latest, request.get("text", ""))
            observations.append({"scenario": row["scenario"], "turn": request["turn"], "input": latest,
                                 "raw_gemini": request.get("text", ""), "flag": flag})
    observations_markup = (
        "<section><h2>Earlier Phase 4 evidence with matching source hashes</h2>"
        "<p>These are preserved synthetic model inputs and outputs. They are independent of the target handset call.</p>"
        + "".join(f'<details><summary>{show(item["scenario"])} · turn {item["turn"]} · {show(item["flag"])}</summary>'
                  f'<pre>{show(item["input"])}</pre><pre>{show(item["raw_gemini"])}</pre></details>' for item in observations)
        + "</section>"
    )
    comparison_markup, before_after = "", {}
    paired_baseline = read_json(target / "plan.json").get("compares_to") if target else None
    if paired_baseline:
        before = read_run(paired_baseline)
        if not (before / "AUDIT_METRICS.json").is_file():
            build_report(baseline, before)
        comparison_markup, before_after = paired_section(before, target, phases)
    configuration = read_json(target / "configuration.json") if target else evidence["runtime"]
    configuration_markup = (
        "<section><h2>Effective configuration</h2><details><summary>Runtime, prompt and source hashes</summary>"
        f"<pre>{show(configuration)}</pre></details></section>"
    )
    supplemental = "" if paired_baseline else historical_section(root, baseline, historical) + observations_markup
    (root / "LAYER_AUDIT_INTERACTIVE.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"<title>AiraLexo layer audit</title><style>{CSS}</style>"
        "<header><h1>AiraLexo voice pipeline audit</h1>"
        f"<p>Phase 4.1 · {show(state['status'].replace('_', ' '))} · Private local diagnostic evidence</p>"
        "<small>Each run uses its own monotonic clock. Simulated playback and provider acknowledgements are labelled separately.</small></header>"
        + comparison_markup + latency_bars(phases) + configuration_markup + supplemental + "".join(sections) + "</html>\n",
        encoding="utf-8",
    )
    analysis = {"status": state["status"], "historical": historical["performance"]["latency"],
                "earlier_phase4_synthetic": observations, "baseline_snapshot": baseline.name, "phases": phases,
                "paired_latency": before_after}
    write_json(root / "AUDIT_METRICS.json", analysis)
    total = sum((Decimal(phase["cost_estimate_usd"] or 0) for phase in phases.values()), Decimal(0))
    lines = [
        "# Phase 4.1 Paired Voice Pipeline Audit", "",
        f"This run compares the opening-context candidate against `{paired_baseline}`. Both runs use the pinned synthetic audio and text trials.",
    ] if paired_baseline else [
        "# Phase 4.1 Voice Pipeline Audit", "",
        f"The authorized call was requested at {historical['requested_at_ist']}. The MP3 and both replay channels passed independent hash and channel checks.",
        f"The {historical['media_session_seconds']:.3f}-second media session and decoded tracks use different clocks. "
        f"A linear mapping from consent would put the recording end {historical['recording_would_outlast_media_if_linear_seconds']:.3f} seconds beyond media termination.",
        f"The confirmed English/default static prompt fingerprint is `{historical['prompt']['fingerprint']}`. "
        "The exact historical role messages and served Gemini model were unavailable.",
    ]
    lines += [
        "", "## Measurements", "",
        "| Phase | Execution | Evaluation | Simulated first playback median / P95 | Generated-text flags |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, phase in phases.items():
        timing = phase["latency"].get("speech_end_to_simulated_playback")
        label = (f"{timing['median_ms']:.0f} / {timing['p95_ms']:.0f} ms, n={timing['n']}"
                 if timing and timing.get("n") else "Unavailable")
        count = phase["opening_review_flags"].get("review_possible_reintroduction", 0)
        lines.append(f"| {key} | {phase['outcome'] or phase['status']} | {phase['status']} | {label} | {count} |")
    if not phases:
        lines.append("| Historical evidence only | Pinned | Review | Unavailable | See earlier synthetic traces |")
    if target:
        lines += ["", f"Observed or conservatively estimated usage from usable phase results was US${total:.4f}. "
                  f"The worker reserved US${Decimal(state.get('reserved_usd', '0')):.4f} against the approved "
                  f"US${state['approved_estimated_cap_usd']} ceiling. Some cancelled or failed provider requests may lack final usage."]
    if paired_baseline:
        lines += ["", "[Open the unchanged baseline](../" + paired_baseline + "/LAYER_AUDIT_INTERACTIVE.html)"]
    lines += [
        "", "## Evidence and limitations", "",
        "- VAD onset estimates subtract the configured look-back. Provider clear acknowledgements and the simulated playout clock cannot establish audible handset stopping time.",
        "- Exact turn-level model and synthesis trace details are in the private HTML and the joined evidence. Introduction patterns flag examples for review. Identity answers and explicit reintroductions have separate review labels.",
        "- Voice naturalness, TTS semantic fidelity, and the exact words heard during an interrupted turn require listening or reliable alignment evidence.",
        "", "[Open interactive audit](LAYER_AUDIT_INTERACTIVE.html)",
    ]
    (root / "LAYER_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root / "LAYER_AUDIT_INTERACTIVE.html"
