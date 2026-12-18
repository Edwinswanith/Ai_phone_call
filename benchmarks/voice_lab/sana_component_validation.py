"""Freeze a paired Sana STT and Gemini component validation on synthetic fixtures."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import json
import re
import sys
import wave
from decimal import ROUND_UP, Decimal
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from pipecat.processors.aggregators.llm_context import LLMContext

from app.config import Settings
from app.voice.history import LATEST_REQUEST
from app.voice.pipeline import build_gemini
from app.voice.recognition import Recognition, technical_keyterms
from benchmarks.layer_audit.evidence import digest, read_json
from benchmarks.layer_audit.execute import llm_controls, text_invocation, text_request_digest
from benchmarks.layer_audit.local import PRIVATE, PROJECT, create_run, private_root, run_stamp, write_json
from benchmarks.layer_audit.plan import check_approval
from benchmarks.layer_audit.trace import Trace
from benchmarks.voice_baseline.simulator.fixtures import RATE, read_wav
from benchmarks.voice_baseline.simulator.planning import Budget, Meter, cost
from benchmarks.voice_lab.lab import run_lock
from benchmarks.voice_lab.sana_audit_followup import SCORER
from benchmarks.voice_lab.sana_participation import stream
from benchmarks.voice_lab.sana_phase14_text import build_context

AUDIO_RUN = PRIVATE / "sana-final-integrated-20261216-111710-803776"
SESSION = AUDIO_RUN / "sana-backend--sana" / "metrics.json"
PROBE_IDS = ("sana-backend-04", "sana-backend-05", "sana-backend-24", "sana-backend-19")
GEMINI_TURNS = (1, 5, 8, 13, 15, 17)
CRITERIA = {
    1: "Ask a grounded question about one concrete personal action in the project.",
    5: "Use the specific stated work and probe a real remaining requirement without assuming missing details.",
    8: "Preserve what the candidate actually did around token verification and answer any technical cross-question.",
    13: "Keep the correction from twelve to seven and the colleague's contribution when present. Clarify it if missing.",
    15: "Distinguish work performed personally from teammate ownership. Probe one remaining job requirement.",
    17: "Use the candidate's database evidence when present. Clarify an important uncertain term without fabricating it.",
}
TERMS = {
    "FastAPI": r"\bfast\s*api\b",
    "Redis": r"\bredis\b",
    "PostgreSQL": r"\bpostgres(?:ql)?\b",
    "Docker": r"\bdocker\b",
}
TIMEOUT_PER_STREAM = 22


def audio_input(pack: Path, ids: list[str]) -> tuple[bytes, list[dict]]:
    manifest = read_json(pack / "manifest.json")["entries"]
    pcm = bytearray(bytes(RATE))
    cases = []
    for index, fixture in enumerate(ids, start=1):
        source = manifest[fixture]
        file = pack / source["file"]
        if digest(file) != source["sha256"]:
            raise ValueError("A frozen audio fixture changed.")
        samples = read_wav(file)
        start = len(pcm) / (2 * RATE)
        pcm.extend(samples)
        terms = [name for name, pattern in TERMS.items() if re.search(pattern, source["reference"], re.I)]
        cases.append({"case": f"{index}-{fixture}", "fixture": fixture, "reference": source["reference"],
                      "critical_words": terms, "start_seconds": start, "end_seconds": len(pcm) / (2 * RATE),
                      "source_sha256": source["sha256"]})
        pcm.extend(bytes(4 * RATE))
    return ulaw_to_pcm(pcm_to_ulaw(bytes(pcm))), cases


def context_for(case: dict, settings: Settings):
    call, _ = build_context(case, settings)
    return call, LLMContext([{"role": "user", "content": case["request_message"]}])


async def freeze(settings: Settings) -> tuple[dict, Path]:
    if (settings.sana_live_enabled or settings.sana_personal_test_number or settings.sana_technical_keyterms
            or not settings.deepgram_api_key or not settings.gemini_api_key):
        raise ValueError("Require the existing providers, keyterms off, and Sana calling disabled.")
    prior = read_json(AUDIO_RUN / "plan.json")
    if (settings.deepgram_ws_url != prior["config"]["stt_endpoint"]
            or settings.gemini_model != prior["config"]["gemini"]["model"]
            or settings.gemini_thinking()[0] != prior["config"]["gemini"]["thinking"]
            or settings.gemini_max_output_tokens != prior["config"]["gemini"]["max_output_tokens"]
            or settings.gemini_temperature != prior["config"]["gemini"]["temperature"]):
        raise ValueError("The provider configuration differs from the integrated baseline.")
    recognition = Recognition("indian_english", "none")
    if recognition.public(settings) != prior["config"]["stt"]:
        raise ValueError("The STT configuration differs from the integrated baseline.")
    pack = PRIVATE / prior["pack"]
    ids = read_json(AUDIO_RUN / "COMPARISON.json")["common_fixture_sequence"]
    if len(ids) != 18 or not set(PROBE_IDS).issubset(ids):
        raise ValueError("The 18 matched fixture occurrences are unavailable.")
    audio = {}
    for scope, fixtures in (("matched", ids), ("repeat", list(PROBE_IDS))):
        pcm, cases = audio_input(pack, fixtures)
        audio[scope] = {"ids": fixtures, "cases": cases, "seconds": len(pcm) / (2 * RATE)}
    application = prior["cases"][0]["interview"]
    terms = technical_keyterms("\n".join(application["priority_requirements"]), application["job_description"],
                               application["resume_text"])
    arms = {"baseline": recognition.provider_options(settings),
            "keyterms": recognition.provider_options(settings, interview_terms=terms)}
    order = [("matched", "baseline"), ("matched", "keyterms"), ("repeat", "keyterms"),
             ("repeat", "baseline"), ("repeat", "baseline"), ("repeat", "keyterms")]
    source = read_json(SESSION)
    examples = {}
    for turn in GEMINI_TURNS:
        utterance = next(row for row in source["turns"] if row["turn"] == turn)
        recorded = next(row for row in source["gemini_requests"] if row["turn"] == turn)
        prefix, raw = recorded["latest_caller_text"].split(LATEST_REQUEST, 1)
        # Keep the exact earlier conversation and planner snapshot fixed in both arms.
        state = json.JSONDecoder().raw_decode(prefix.split("\n", 1)[1])[0]
        for variant, text in (("deepgram", raw), ("reference", utterance["reference"])):
            examples[f"{turn}-{variant}"] = {
                "request_message": prefix + LATEST_REQUEST + text,
                "application": application, "latest": text, "prior_dialogue": [],
                "phase": state["phase"], "remaining_seconds": state["remaining_seconds"], "criterion": CRITERIA[turn],
                "fixture": utterance["fixture"],
            }
    bounds, hashes = {}, {}
    for name, example in examples.items():
        call, context = context_for(example, settings)
        service = build_gemini(settings, call)
        try:
            _, _, request, bound = await text_invocation(service, context, single_attempt=True)
        finally:
            await service._client.aio.aclose()
        bounds[name], hashes[name] = bound, text_request_digest(request)
    output_limit = settings.gemini_max_output_tokens * 2
    limits = {"gemini_input_token": sum(bounds.values()), "gemini_output_token": output_limit * len(examples)}
    stt_seconds = sum(audio[scope]["seconds"] for scope, _ in order)
    estimate = cost(limits | {"stt_minute": (stt_seconds + 7 * len(order)) / 60})
    path_names = ("backend/app/voice/interview_reply.py", "backend/app/voice/pipeline.py",
                  "backend/app/voice/recognition.py", "benchmarks/layer_audit/controlled_output.py",
                  "benchmarks/voice_lab/sana_participation.py", "benchmarks/layer_audit/execute.py",
                  str(Path(__file__).relative_to(PROJECT)))
    plan = {"stage": "Sana component isolation", "compares_to": prior["id"], "audio": audio, "arms": arms,
            "order": [list(leg) for leg in order], "stt_seconds": stt_seconds, "stt_host": settings.deepgram_ws_url,
            "text_only": True, "text_cases": examples, "output_limit": output_limit,
            "text_conditions": [[name, case["criterion"], 1] for name, case in examples.items()],
            "input_byte_bounds": bounds, "request_digests": hashes, "limits": limits, "project_opening_control": True,
            "estimated_upper_usd": str(estimate.quantize(Decimal(".01"), rounding=ROUND_UP)),
            "maximum_runtime_seconds": round(stt_seconds) + TIMEOUT_PER_STREAM * len(order) + 120,
            "source_sha256": {name: digest(PROJECT / name) for name in path_names},
            "baseline_sha256": digest(SESSION), "scorer_sha256": digest(SCORER),
            "audio_manifest_sha256": digest(pack / "manifest.json"),
            "pstn_calls": 0, "tts_requests": 0, "automatic_retries": 0}
    plan["id"] = text_request_digest(plan)[:16]
    return plan, pack


def score(rows: list[dict]) -> dict:
    for row in rows:
        text = row["stt"]
        row["terminology_recognized"] = [name for name in row["critical_words"] if re.search(TERMS[name], text, re.I)]
        row["unexpected_technical_terms"] = [name for name, pattern in TERMS.items()
                                             if name not in row["critical_words"] and re.search(pattern, text, re.I)]
        if row["fixture"] == "sana-backend-24":
            row["correction"] = {
                "earlier_twelve": bool(re.search(r"\b(?:twelve|12)\s+tests?\b", text, re.I)),
                "authored_seven": bool(re.search(r"\bwrote\s+(?:seven|7)\b", text, re.I)),
            }
        reference = re.findall(r"\w+", row["reference"].casefold())
        heard = re.findall(r"\w+", text.casefold())
        row["substitution_spans"] = [{"reference": reference[i:j], "recognized": heard[a:b]}
                                     for tag, i, j, a, b in SequenceMatcher(None, reference, heard, autojunk=False).get_opcodes()
                                     if tag == "replace"]
    return {"words": sum(row["recognition"]["word_count"] for row in rows),
            "word_errors": sum(row["recognition"]["word_edits"] for row in rows), "rows": rows}


async def execute(settings: Settings, plan: dict, pack: Path, folder: Path, approved: Decimal) -> int:
    spec = importlib.util.spec_from_file_location("sana_component_word_alignment", SCORER)
    assert spec and spec.loader
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    text_cap = cost(plan["limits"])
    meter = Meter(Budget(text_cap), plan["limits"], len(plan["text_cases"]), plan["output_limit"])
    completed = []
    results = []
    trace = Trace(folder / "gemini-progress.jsonl")
    status = "incomplete"
    try:
        async with asyncio.timeout(plan["maximum_runtime_seconds"]):
            for index, (scope, arm) in enumerate(plan["order"], 1):
                pcm, cases = audio_input(pack, plan["audio"][scope]["ids"])
                name = f"{index:02}-{scope}-{arm}"
                if cases != plan["audio"][scope]["cases"]:
                    raise ValueError("Frozen audio boundaries changed.")
                if not (wave_path := folder / f"{scope}-input.wav").exists():
                    with io.BytesIO() as output:
                        with wave.open(output, "wb") as audio:
                            audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                            audio.writeframes(pcm)
                        wave_path.write_bytes(output.getvalue())
                events = []
                try:
                    async with asyncio.timeout(plan["audio"][scope]["seconds"] + TIMEOUT_PER_STREAM):
                        await stream(settings, {"host": plan["stt_host"], "options": plan["arms"][arm]}, pcm, events)
                finally:
                    write_json(folder / f"{name}-events.json", events, exclusive=True)
                write_json(folder / f"{name}-results.json", score(scorer.align({"cases": cases}, events)), exclusive=True)
                completed.append(name)
            await llm_controls(settings, plan, meter, trace, collected=results,
                               context_builder=lambda name: context_for(plan["text_cases"][name], settings))
            if len(results) == len(plan["text_cases"]) and all(row["complete"] for row in results):
                completed.append("gemini")
                status = "awaiting_review"
    except Exception as exc:
        trace.provider_failed("component_validation", "comparison", exc)
    finally:
        trace.write(folder)
        write_json(folder / "gemini-results.json", results, exclusive=True)
        write_json(folder / "status.json", {"status": status, "completed": completed,
                                           "approved_ceiling_usd": str(approved)}, exclusive=True)
    return int(status != "awaiting_review")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve")
    parser.add_argument("--max-usd")
    args = parser.parse_args()
    settings = Settings()
    plan, pack = asyncio.run(freeze(settings))
    root = private_root()
    frozen = root / f"sana-components-{plan['id']}-plan.json"
    if not args.approve:
        if not frozen.exists():
            write_json(frozen, plan, exclusive=True)
        print(f"{frozen} | US${plan['estimated_upper_usd']} | "
              f"{plan['stt_seconds']:.1f}s synthetic audio | {plan['maximum_runtime_seconds']}s maximum", flush=True)
        return 0
    approved = check_approval(plan, args.approve, args.max_usd or "", historical=False)
    if read_json(frozen) != plan:
        raise ValueError("The approved audio, models or renderer changed.")
    with run_lock():
        receipt = root / f"{plan['id']}.approval-claimed.json"
        if receipt.exists():
            raise ValueError("This plan approval has already been claimed.")
        folder = create_run(f"sana-components-{run_stamp()}-{plan['id'][:6]}")
        write_json(receipt, {"run": folder.name, "ceiling_usd": str(approved)}, exclusive=True)
        write_json(folder / "plan.json", plan, exclusive=True)
        print(folder, flush=True)
        return asyncio.run(execute(settings, plan, pack, folder, approved))


if __name__ == "__main__":
    raise SystemExit(main())
