"""Approved component experiments with isolated provider sessions."""

import asyncio
import json
import re
import time
from contextlib import aclosing
from urllib.parse import urlencode

from google import genai
from google.genai import types
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from websockets.asyncio.client import connect

from app.voice.deepgram_speech import FluxSpeech
from app.voice.recognition import Recognition
from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, dump, fixture_key, load, read_wav, write_wav
from benchmarks.voice_baseline.simulator.planning import Meter, cost
from benchmarks.voice_baseline.simulator.scoring import contains, recognition
from .corpus import ROOT, fixture_directory

RUN_ID = re.compile(r"[0-9a-f]{32}")
FIXED_SPEECH = {
    "en": "Your appointment is on Thursday at nine thirty. Bring two documents and one photo.",
    "ta": "உங்கள் சந்திப்பு வியாழக்கிழமை காலை ஒன்பது முப்பதுக்கு. இரண்டு ஆவணங்களையும் ஒரு படத்தையும் கொண்டு வாருங்கள்.",
    "mixed": "உங்கள் appointment வியாழக்கிழமை காலை ஒன்பது முப்பதுக்கு. இரண்டு documents கொண்டு வாருங்கள்.",
}


def reference_rows(run_id):
    if not run_id or not RUN_ID.fullmatch(run_id):
        raise ValueError("Select a prior lab conversation run for the Gemini diagnostic.")
    path = ROOT / "results" / run_id / "status.json"
    if not path.is_file():
        raise ValueError("The reference run does not exist.")
    data = load(path)
    if data.get("diagnostic") != "conversation" or data["status"] not in {"complete", "partial"}:
        raise ValueError("Select a finished conversation run with a cascade result.")
    rows = {row["id"]: row for row in data["rows"] if row["engine"] == "cascade" and row.get("gemini_requests")}
    if not rows:
        raise ValueError("The reference run has no captured cascade model inputs.")
    return rows


async def speech_recognition(settings, case, pcm):
    profile = Recognition(case.get("recognition_profile") or settings.stt_default_profile, settings.stt_default_vocabulary)
    options = profile.provider_options(settings)
    options = {key: str(value).lower() if isinstance(value, bool) else value for key, value in options.items()}
    settings_url = settings.deepgram_ws_url + "?" + urlencode({
        **options, "encoding": "linear16", "sample_rate": RATE, "channels": 1, "mip_opt_out": "true",
    }, doseq=True)
    start = time.monotonic()
    audio_end = None
    texts, languages, final, interim = [], [], None, None
    async with connect(settings_url, additional_headers={
        "Authorization": "Token " + settings.deepgram_api_key.get_secret_value(),
    }, open_timeout=settings.provider_timeout_seconds, close_timeout=2) as socket:
        async def read():
            nonlocal final, interim
            async for raw in socket:
                event = json.loads(raw)
                if event.get("type") == "Error":
                    raise RuntimeError("Deepgram STT error")
                alternatives = event.get("channel", {}).get("alternatives") or []
                if not alternatives or not (value := alternatives[0].get("transcript")):
                    continue
                if event.get("is_final"):
                    final = time.monotonic()
                    texts.append(value)
                    languages.extend(event.get("languages") or alternatives[0].get("languages") or [])
                elif interim is None:
                    interim = time.monotonic()

        receiver = asyncio.create_task(read())
        try:
            start = time.monotonic()
            for number, index in enumerate(range(0, len(pcm), FRAME * 2)):
                await asyncio.sleep(max(0, start + number * .02 - time.monotonic()))
                await socket.send(pcm[index:index + FRAME * 2])
            audio_end = time.monotonic()
            await socket.send(json.dumps({"type": "CloseStream"}))
            await asyncio.wait_for(receiver, settings.provider_timeout_seconds)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
    return (" ".join(texts), sorted(set(languages)), (interim - start) * 1000 if interim else None,
            max(0, (final - audio_end) * 1000) if final else None)


async def response(client, settings, meter, saved, text):
    instruction = saved["system_instruction"]
    history = [types.Content(role=msg["role"], parts=[types.Part(text=msg["text"])]) for msg in saved["messages"]]
    user_index = max(i for i, row in enumerate(history) if row.role == "user")
    history[user_index] = types.Content(role="user", parts=[types.Part(text=text)])
    bound_input = len(instruction.encode()) + sum(len(row.parts[0].text.encode()) + 24 for row in history) + 256
    meter.gemini(bound_input)
    thinking, _ = settings.gemini_thinking()
    config = types.GenerateContentConfig(system_instruction=instruction, temperature=settings.gemini_temperature,
        max_output_tokens=settings.gemini_max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=thinking.upper()) if thinking else None)
    start = time.monotonic()
    answer, first, model, usage = [], None, None, None
    async with aclosing(await client.models.generate_content_stream(model=settings.gemini_model,
                                                                   contents=history, config=config)) as stream:
        async for chunk in stream:
            model = chunk.model_version or model
            if part := chunk.text:
                first = first if first is not None else (time.monotonic() - start) * 1000
                answer.append(part)
            if info := chunk.usage_metadata:
                usage = {"gemini_input_token": info.prompt_token_count or 0,
                         "gemini_output_token": (info.candidates_token_count or 0) + (info.thoughts_token_count or 0)}
    return {"provided_text": text, "generated": "".join(answer), "first_token_ms": first,
            "provider_model": model, "usage": usage}


async def component(settings, case, cap, manifest, budget, inputs):
    kind = inputs["diagnostic"]
    meter = Meter(budget, cap["limits"], cap["request_limit"], 2 * settings.gemini_max_output_tokens)
    row = {"id": case["id"], "status": "pending_human_review", "outcome": "completed", "critical": [],
           "investigation": [], "latency_samples_ms": {}, "measurements": []}
    traces = row["measurements"]
    audio = b""

    def measure(key, value):
        if value is not None:
            row["latency_samples_ms"].setdefault(key, []).append(value)

    async with asyncio.timeout(cap["max_seconds"]):
        if kind == "stt":
            meter.charge(stt_minute=cap["limits"]["stt_minute"])
            for i, turn in enumerate(case["turns"]):
                key = fixture_key(case["id"], i)
                pcm = read_wav(fixture_directory(cap["fixture"]) / manifest["entries"][key]["file"])
                heard, languages, interim, final = await speech_recognition(settings, case, ulaw_to_pcm(pcm_to_ulaw(pcm)))
                traces.append({"fixture": key, "reference": turn["text"], "stt": heard, "language_tags": languages,
                               "language_switch_unobserved": True if turn.get("voice") == "mixed" and len(languages) == 1 else None,
                               "critical_facts": [{**entity, "passed": contains(heard, entity["forms"])}
                                                  for entity in case.get("entities", []) if entity["turn"] == i],
                               "number_tokens_reference": re.findall(r"\d+", turn["text"]),
                               "number_tokens_recognized": re.findall(r"\d+", heard),
                               **recognition(turn["text"], heard)})
                measure("speech_start_to_first_interim", interim)
                measure("audio_end_to_final", final)
        elif kind == "llm":
            previous = reference_rows(inputs["reference_run"]).get(case["id"], {})
            saved_turns = {item["turn"]: item for item in previous.get("gemini_requests", []) if item.get("finished")}
            target = next((line for line in reversed(previous.get("turns", []))
                           if line["turn"] in saved_turns and line.get("latest_model_input")
                           and not line.get("assistive")), None)
            if target:
                saved = saved_turns[target["turn"]]
                async with genai.Client(api_key=settings.gemini_api_key.get_secret_value()).aio as client:
                    for condition in ("reference", "latest_model_input"):
                        info = await response(client, settings, meter, saved, target[condition])
                        info["condition"] = condition
                        info["checks"] = [{"expected": rule["include"], "pass": all(
                            contains(info["generated"], group) for group in rule["include"]
                        )} for rule in case.get("checks", [])] if target == previous["turns"][-1] else []
                        traces.append(info)
                        measure("first_token_" + condition, info["first_token_ms"])
            else:
                row.update(status="inconclusive", outcome="no_matched_reference_turn")
        elif kind == "tts":
            text = FIXED_SPEECH[case["language"]]
            model = settings.deepgram_tts_english_model if case["language"] == "en" else settings.deepgram_tts_tamil_model
            meter.charge(tts_character=len(text))
            start = time.monotonic()
            frames = []
            async with FluxSpeech(settings) as speech, aclosing(speech.stream(model, text)) as stream:
                async for frame in stream:
                    if not frames:
                        measure("tts_first_audio", (time.monotonic() - start) * 1000)
                    frames.append(frame)
            audio = b"".join(frames)
            if not audio or len(audio) % 2:
                raise ValueError("Deepgram returned invalid PCM")
            traces.append({"text": text, "model": model, "encoding": "PCM s16le mono", "sample_rate": RATE,
                           "seconds": len(audio) / 2 / RATE, "naturalness": None})
    row["usage"] = meter.reservations
    row["estimated_cost_usd"] = float(cost(meter.reservations))

    def save(folder, transcript):
        dump(transcript, traces)
        files = {"transcript": str(transcript)}
        if audio:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "speech.wav"
            write_wav(path, audio)
            files["speech"] = str(path)
        return files
    return row, None, save
