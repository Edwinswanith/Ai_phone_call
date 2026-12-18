"""Bounded Deepgram-only replay of the Phase 1.2 synthetic participation replies."""

from __future__ import annotations

import argparse
import asyncio
import json
import runpy
import sys
from bisect import bisect_left
from decimal import Decimal, ROUND_UP
from pathlib import Path
from time import monotonic
from urllib.parse import urlencode
from uuid import uuid4

from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from websockets.asyncio.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from app.voice.interview import InterviewGateReply, InterviewRequest, InterviewState
from app.voice.recognition import Recognition
from benchmarks.layer_audit.evidence import digest, read_json
from benchmarks.layer_audit.execute import text_request_digest
from benchmarks.layer_audit.local import PRIVATE, create_run, private_root, run_stamp, write_json
from benchmarks.layer_audit.plan import check_approval
from benchmarks.layer_audit.voice43_connectivity import provider_error
from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, read_wav
from benchmarks.voice_baseline.simulator.planning import PRICES, cost
from benchmarks.voice_baseline.simulator.scoring import recognition
from benchmarks.voice_lab.lab import run_lock

PACK = PRIVATE / "sana-gate-validation-synthetic-v1"
PRIOR = PRIVATE / "sana-gate-validation-20261215-113848-649928"
BEFORE = PRIVATE / "sana-participation-baseline-6356a658fea4d4d3" / "interview.py"
BEFORE_HASH = "a09a4172dfe9170d59c714d9105713fe2e0bf241b59ea5b16dae2a2374b44ae1"
FRAME_MS = FRAME * 1000 // RATE
RUNTIME_SECONDS = 75


def proposal(settings: Settings) -> dict:
    if not settings.deepgram_stt_configured() or settings.sana_live_enabled:
        raise ValueError("This replay requires Deepgram India and Sana live calling disabled.")
    if digest(BEFORE) != BEFORE_HASH or PACK.resolve() != PACK:
        raise ValueError("The offline classifier or synthetic fixture path changed.")
    manifest = read_json(PACK / "manifest.json")
    if manifest.get("source") != "locally synthesized speech":
        raise ValueError("The replay accepts only the frozen synthetic WAV files.")
    clip_ids = ("sana-full-stack-01", "sana-full-stack-02", "sana-backend-08", "sana-backend-02")
    clips = {key: manifest["entries"][key] for key in clip_ids}
    approved_hashes = read_json(PRIOR / "plan.json")["fixture_hashes"]
    for key, clip in clips.items():
        path = PACK / (key + ".wav")
        if (path.resolve() != path or clip["sha256"] != approved_hashes[key]
                or digest(path) != approved_hashes[key] or clip["file"] != path.name
                or len(read_wav(path)) != clip["samples"] * 2):
            raise ValueError(f"Frozen fixture mismatch for {key}.")

    leg = PRIOR / "sana-full-stack--sana"
    with (leg / "trace.jsonl").open(encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream]
    sent = [row["ms"] for row in trace if row["event"] == "stt.audio_sent"]
    played = [row["ms"] for row in trace if row["event"] == "output.provider_ack" and row["message_type"] == "playedStream"]
    placements = []
    for stimulus in read_json(leg / "metrics.json")["turn_selection"]:
        key = stimulus["fixture"]
        if key not in ("sana-full-stack-01", "sana-full-stack-02"):
            raise ValueError("The Full Stack leg has unexpected synthetic inputs.")
        first = stimulus["first_sample_ms"] - clips[key]["speech_start_sample"] * 1000 / RATE
        before = max(ms for ms in played if ms < first)
        placements.append({"fixture": key, "frame": bisect_left(sent, first),
                           "prompt_frame": bisect_left(sent, before), "gate": stimulus["reply_label"]})
    if [row["fixture"] for row in placements] != [clip_ids[0], clip_ids[1], clip_ids[1]]:
        raise ValueError("The failed opening no longer matches its three expected inputs.")
    control = [
        {"fixture": clip_ids[2], "frame": 25, "prompt_frame": 0, "gate": "unclear-participation"},
        {"fixture": clip_ids[3], "frame": 25 + frame_count(clips[clip_ids[2]]) + 110, "gate": "availability"},
    ]
    control[1]["prompt_frame"] = control[1]["frame"] - 20
    sessions = [{"id": name, "placements": positions,
                 "frames": positions[-1]["frame"] + frame_count(clips[positions[-1]["fixture"]]) + 110}
                for name, positions in (("matched-full-stack-timing", placements), ("isolated-participation", control))]
    duration = sum(row["frames"] for row in sessions) * FRAME_MS / 1000
    options = Recognition("indian_english", settings.stt_default_vocabulary).provider_options(settings)
    plan = {"compares_to": "6356a658fea4d4d3", "sessions": sessions, "fixtures": clips,
            "host": settings.deepgram_ws_url, "options": options, "audio_seconds": duration,
            "estimated_upper_usd": str(cost({"stt_minute": duration / 60}).quantize(Decimal(".01"), rounding=ROUND_UP)),
            "stt_usd_per_minute": PRICES["stt_minute"], "maximum_runtime_seconds": RUNTIME_SECONDS,
            "before_sha256": BEFORE_HASH, "candidate_sha256": digest(Path(sys.modules[InterviewState.__module__].__file__)),
            "runner_sha256": digest(Path(__file__)), "automatic_retries": 0, "pstn_calls": 0,
            "tts_requests": 0, "gemini_requests": 0, "source": "Frozen fictional candidate WAVs and silence"}
    plan["id"] = text_request_digest(plan)[:16]
    return plan


def frame_count(fixture: dict) -> int:
    return (fixture["samples"] + FRAME - 1) // FRAME


def build_audio(plan: dict, session: dict) -> bytes:
    packet_bytes = FRAME * 2
    pcm = bytearray(session["frames"] * packet_bytes)
    end = 0
    for row in session["placements"]:
        item = plan["fixtures"][row["fixture"]]
        path = PACK / item["file"]
        if path.resolve() != path or digest(path) != item["sha256"]:
            raise ValueError("The synthetic fixture changed after approval.")
        clip = ulaw_to_pcm(pcm_to_ulaw(read_wav(path)))
        start = row["frame"] * packet_bytes
        if start < end or start + len(clip) > len(pcm):
            raise ValueError("Synthetic speech overlaps or exceeds its reserved interval.")
        end = start + len(clip)
        pcm[start:end] = clip
    return bytes(pcm)


async def stream(settings: Settings, plan: dict, audio: bytes, events: list) -> None:
    options = {key: str(value).lower() if isinstance(value, bool) else value for key, value in plan["options"].items()}
    query = urlencode(options | {"encoding": "linear16", "sample_rate": RATE, "channels": 1, "multichannel": "false",
                                 "mip_opt_out": "true", "diarize": "false", "detect_entities": "false",
                                 "dictation": "false", "numerals": "false"}, doseq=True)
    async with connect(plan["host"] + "?" + query, open_timeout=5, close_timeout=1,
                       additional_headers={"Authorization": "Token " + settings.deepgram_api_key.get_secret_value()}) as socket:
        started = monotonic()

        async def receive():
            async for message in socket:
                row = json.loads(message)
                if row.get("type") == "Error":
                    raise RuntimeError("Deepgram returned an error on the synthetic stream.")
                if row.get("type") in {"Results", "UtteranceEnd", "SpeechStarted"}:
                    events.append({"ms": round((monotonic() - started) * 1000, 3), **row})

        receiver = asyncio.create_task(receive())
        try:
            for number, offset in enumerate(range(0, len(audio), FRAME * 2)):
                await asyncio.sleep(max(0, started + number * FRAME_MS / 1000 - monotonic()))
                if receiver.done():
                    receiver.result()
                    raise RuntimeError("The synthetic STT stream closed during replay.")
                await socket.send(audio[offset:offset + FRAME * 2])
            await socket.send('{"type":"CloseStream"}')
            await asyncio.wait_for(receiver, 7)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)


def score_reply(replies: list[dict], prompt_ms: float, classify_before, classify_after) -> dict:
    """Compare raw finals with the production accumulator using provider word offsets."""
    gate = InterviewGateReply()
    raw = []
    early = []
    evaluated = None
    endpoint = None
    seen = set()
    for event in replies:
        if event.get("type") == "UtteranceEnd":
            covers = gate.endpoint_covers_reply(event["last_word_end"])
        else:
            alternatives = event.get("channel", {}).get("alternatives") or []
            if not alternatives or not (text := alternatives[0].get("transcript", "").strip()):
                continue
            words = alternatives[0].get("words", [])
            start = words[0]["start"] if words else event["start"]
            word_end = words[-1]["end"] if words else event["start"] + event["duration"]
            if start * 1000 < prompt_ms:
                if event.get("is_final"):
                    early.append(text)
                continue
            if not event.get("is_final"):
                gate.pending_word_end = max(gate.pending_word_end, word_end)
                continue
            position = (round(event["start"], 3), round(event["duration"], 3))
            key = (*position, text)
            if key not in seen:
                raw.append((position, text))
                seen.add(key)
            gate.add_final(position, word_end, text, event["ms"] / 1000)
            covers = event.get("speech_final") and gate.endpoint_covers_reply(word_end)
        if covers and evaluated is None:
            evaluated, endpoint = gate.text(), event["ms"]
    raw_text = " ".join(text for _, text in sorted(raw))
    return {"raw_final_text": raw_text, "excluded_before_prompt": early, "buffered_text": gate.text(),
            "native_endpoint_ms": endpoint,
            "evaluated_text": evaluated, "before": classify_before(evaluated) if evaluated is not None else None,
            "after": classify_after(evaluated) if evaluated is not None else None}


def score_session(plan, session, events, old_state) -> list[dict]:
    request = InterviewRequest(candidate_name="Synthetic applicant", to="+919876543210",
                               role="Synthetic interview", job_description="Offline benchmark role",
                               resume_text="Offline benchmark candidate", contact_authorized=True)
    before = old_state(request, "AiraLexo", (), 120, phase="availability").gate_decision
    after = InterviewState(request, "AiraLexo", (), 120, phase="availability").gate_decision
    rows = []
    placements = session["placements"]
    for index, row in enumerate(placements):
        if row["gate"] == "identity":
            continue
        key = row["fixture"]
        reference = plan["fixtures"][key]["reference"]
        left = row["prompt_frame"] * FRAME_MS
        right = placements[index + 1]["prompt_frame"] * FRAME_MS if index + 1 < len(placements) else float("inf")
        evidence = score_reply([event for event in events if left <= event["ms"] < right], left, before, after)
        rows.append({"fixture": key, "gate": row["gate"], "reference": reference, "reference_before": before(reference),
                     "reference_after": after(reference), **evidence,
                     "recognition": recognition(reference, evidence["raw_final_text"])})
    return rows


async def execute(settings, plan, folder):
    old_state = runpy.run_path(str(BEFORE))["InterviewState"]
    status = {"plan": plan["id"], "status": "running", "sessions": [], "sent_audio_seconds_upper_bound": 0}
    write_json(folder / "status.json", status, exclusive=True)
    try:
        async with asyncio.timeout(plan["maximum_runtime_seconds"] - 2):
            for session in plan["sessions"]:
                events = []
                audio = build_audio(plan, session)
                status["sent_audio_seconds_upper_bound"] += len(audio) / (2 * RATE)
                write_json(folder / "status.json", status)
                try:
                    await stream(settings, plan, audio, events)
                finally:
                    write_json(folder / (session["id"] + "-events.json"), events, exclusive=True)
                status["sessions"].append({"id": session["id"], "replies": score_session(plan, session, events, old_state)})
                write_json(folder / "status.json", status)
        status["status"] = "awaiting_review"
    except Exception as error:
        status.update(status="incomplete", error=provider_error(error))
    write_json(folder / "status.json", status)
    return status["status"] != "awaiting_review"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    run = commands.add_parser("run")
    run.add_argument("--approve", required=True)
    run.add_argument("--max-usd", required=True)
    args = parser.parse_args()
    settings = Settings()
    plan = proposal(settings)
    root = private_root()
    frozen = root / ("sana-participation-" + plan["id"] + "-plan.json")
    if args.command == "plan":
        if not frozen.exists():
            write_json(frozen, plan, exclusive=True)
        print(f"{frozen} | {plan['audio_seconds']:.2f} seconds of synthetic media | US${plan['estimated_upper_usd']} ceiling")
        return 0
    limit = check_approval(plan, args.approve, args.max_usd, historical=False)
    if read_json(frozen) != plan:
        raise ValueError("The approved sources, settings or fixture timing changed.")
    with run_lock():
        receipt = root / (plan["id"] + ".approval-claimed.json")
        if receipt.exists():
            raise ValueError("This approval has already been used. Inspect the saved result.")
        folder = create_run(f"sana-participation-{run_stamp()}-{uuid4().hex[:6]}")
        write_json(receipt, {"run": folder.name, "usd": str(limit)}, exclusive=True)
        write_json(folder / "plan.json", plan, exclusive=True)
        print(folder, flush=True)
        return int(asyncio.run(execute(settings, plan, folder)))


if __name__ == "__main__":
    raise SystemExit(main())
