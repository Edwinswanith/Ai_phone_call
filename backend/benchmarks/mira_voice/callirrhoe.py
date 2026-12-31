"""Check Mira's Callirrhoe voice with invented lines. It never places a call and never opens a database.

    python -m benchmarks.mira_voice.callirrhoe                                          prints the plan and its cost, and sends nothing
    python -m benchmarks.mira_voice.callirrhoe --offline                                times Mira's own code against scripted audio
    python -m benchmarks.mira_voice.callirrhoe --run-approved --rupees 25 --out folder   spends money: real Google audio, saved in original and telephone quality
"""

import argparse
import asyncio
import json
import math
import statistics
import sys
import wave
from contextlib import aclosing
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from google.genai import types
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm

from app.config import Settings
from app.voice.mira_delivery import as_spoken
from app.voice.mira_gemini_speech import SAMPLE_RATE, GeminiSpeech, speech_prompt
from app.voice.mira_phone_identity import RECORDED_GREETING
from app.voice.mira_providers import MiraProviderError, ProviderUsage, gemini_client, speech_rates
from app.voice.mira_voice import pcm_onset

RUPEES = 95  # For one dollar, rounded up.
AUDIO_TOKENS = 25  # A second. Google states this for the newer voice, so the plan allows twice as much.
PAUSE_SECONDS = 6  # About the pace of a real call. Preview models have low limits for each minute.
# Scenario, feeling the model would choose, invented words. A "same words, calm" line shows what the feeling changes.
LINES = [
    ("01 greeting", "", RECORDED_GREETING),
    ("02 concern", "gentle concern", "Oh no, crying since last night... that must be so worrying. How old is she?"),
    ("03 concern, same words, calm", "", "Oh no, crying since last night... that must be so worrying. How old is she?"),
    ("04 concern, elderly mother", "soft and caring", "Ohh, she fell in the bathroom? Is she able to stand up now?"),
    ("05 amusement", "lightly amused", "Haha, that chair sounds dangerous! How long has your back been hurting?"),
    ("06 amusement, same words, calm", "", "Haha, that chair sounds dangerous! How long has your back been hurting?"),
    ("07 amusement, penguin", "amused, warm", "Like a penguin? Oh dear, okay, let's get that back looked at. Which day is good for you?"),
    ("08 reassurance, name", "warm reassurance", "That's completely fine, no problem. I only need a name to hold the appointment for you."),
    ("09 reassurance, nervous", "gentle and reassuring", "It's okay, take your time. Many people feel nervous before seeing a doctor."),
    ("10 times, Kulkarni", "", "Tomorrow, Dr Meera Kulkarni is free at 9:30 AM or 11 AM. Which one is better for you?"),
    ("11 times, Balan and Krishnan", "", "Dr Vikram Balan is free on Friday at 12:30 PM, and Dr Nisha Krishnan at 1:15 PM."),
    ("12 times, Pillai", "helpful", "Dr Siddharth Pillai has Saturday 2 January at 2:30 PM. Will that work for you?"),
    ("13 readback, Anita Rao", "", "Okay, so for Anita Rao, Dr Meera Kulkarni on Wednesday 30 December at 11:30 AM. Shall I book it?"),
    ("14 readback, Subramanian", "", "Okay, so for Karthik Subramanian, Dr Aditi Narang on Thursday 31 December at 10:30 AM. Shall I book it?"),
    ("15 readback, Lakshmi", "", "Okay, so for Lakshmi Narayanan, Dr Kavya Menon on Monday 4 January at 12:00 PM. Shall I book it?"),
    ("16 booked, Senthil", "", "Done, Senthil Kumar. Dr Dev Malhotra will see you on Tuesday 5 January at 9:30 AM."),
    ("17 move, Fathima", "", "So I'll move Fathima Begum's visit from Friday at 10 AM to Saturday 2 January at 11:30 AM. Is that right?"),
    ("18 emergency", "", "This could be an emergency. Please call 108 right now, or go to the nearest emergency department."),
    ("19 emergency check", "", "Is he able to breathe and speak normally right now?"),
]
F_LINES = [("20 interruption", "", LINES[10][2]), ("21 interruption", "gentle concern", LINES[1][2])]


def rupees(usage: ProviderUsage) -> float:
    text, audio = speech_rates(usage.speech_model)
    return (usage.speech_prompt_tokens * text + usage.speech_audio_tokens * audio) / 1e6 * RUPEES


def expected(settings: Settings, feeling: str, words: str) -> float:
    """Twice the likely price of one line."""
    text = len(speech_prompt(words, feeling, settings.mira_gemini_tts_accent)) / 4
    rates = speech_rates(settings.mira_gemini_tts_model)
    return 2 * (text * rates[0] + len(words) / 13 * AUDIO_TOKENS * rates[1]) / 1e6 * RUPEES


def summary(values: list[float]) -> str:
    ordered = sorted(values)
    p95 = ordered[max(0, math.ceil(len(ordered) * .95) - 1)]
    return f"median {statistics.median(ordered):.1f} ms, P95 {p95:.1f} ms, worst {ordered[-1]:.1f} ms, n={len(ordered)}"


class Original:
    """Google's client, with a copy of the sound before it is made smaller for the telephone."""

    def __init__(self, models):
        self.models, self.sound, self.finish, self.error = models, b"", None, None

    async def generate_content_stream(self, **request):
        self.sound, self.finish, self.error = b"", None, None
        try:
            stream = await self.models.generate_content_stream(**request)
        except Exception as error:
            self.error = f"{type(error).__name__} {getattr(error, 'code', '')} {getattr(error, 'status', '')}"
            raise

        async def copy():
            async with aclosing(stream):
                async for response in stream:
                    for candidate in (response.candidates or [])[:1]:
                        self.finish = str(candidate.finish_reason or "") or self.finish
                        for part in (candidate.content.parts if candidate.content else None) or []:
                            if part.inline_data:
                                self.sound += part.inline_data.data or b""
                    yield response
        return copy()


class Nobody:
    """Stands in for Priya, so that a failure is counted and never paid for twice."""

    async def stream(self, text):
        raise MiraProviderError("Priya would speak here.")
        yield b""


async def one(speech: GeminiSpeech, feeling: str, words: str, *, stop_early: bool = False) -> dict:
    speech.feeling, speech.failed = feeling, False
    start, first, voiced, audio = perf_counter(), None, None, b""
    row = {}
    try:
        async with aclosing(speech.stream(words)) as stream:
            async for chunk in stream:
                first = first or (perf_counter() - start) * 1000
                if voiced is None and pcm_onset(chunk) is not None:
                    voiced = (perf_counter() - start) * 1000
                audio += chunk
                if stop_early:
                    stopping = perf_counter()
                    break
        if stop_early:
            row["stop_ms"] = (perf_counter() - stopping) * 1000
    except MiraProviderError as error:
        row["failed"] = str(error)
    return row | {"first_audio_ms": first, "first_voiced_ms": voiced, "complete_ms": (perf_counter() - start) * 1000,
                  "seconds": round(len(audio) / 16000, 2), "audio": audio}


def save(path: Path, pcm: bytes, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm)


async def real(settings: Settings, budget: float, out: Path) -> None:
    threshold = settings.mira_gemini_tts_first_audio_seconds * 1000
    # Wait longer than a call would, so that a slow answer is measured and not only counted.
    settings = settings.model_copy(update={"mira_gemini_tts_first_audio_seconds": 8.0})
    out.mkdir(parents=True, exist_ok=True)
    rows, usage, reserved = [], ProviderUsage(), 0.0
    async with gemini_client(settings) as client:
        google = Original(client.models)
        jobs = [(line, False) for line in LINES] + [(line, True) for line in F_LINES]
        for index, ((name, feeling, words), cut) in enumerate(jobs):
            words = as_spoken(words)
            price = expected(settings, feeling, words)
            if rupees(usage) + reserved + price > budget:
                print("Stopped before passing the budget.")
                break
            if len(rows) >= 2 and all("failed" in row for row in rows[-2:]):
                print("Stopped after two failures in a row.")
                break
            if index:
                await asyncio.sleep(PAUSE_SECONDS)
            usage.tts_characters = 0  # The per-call limit does not apply across a whole check.
            unknown, before = usage.unmetered_requests, rupees(usage)
            row = await one(GeminiSpeech(settings, usage, Nobody(), google), feeling, words, stop_early=cut)
            metered = usage.unmetered_requests == unknown
            reserved += 0 if metered else price  # Google did not say what it used.
            sound = row.pop("audio")
            if sound:
                save(out / "telephone_8khz" / f"{name}.wav", ulaw_to_pcm(pcm_to_ulaw(sound)), 8000)  # As the telephone carries it.
            if google.sound:
                save(out / "original_24khz" / f"{name}.wav", google.sound[:len(google.sound) & ~1], SAMPLE_RATE)
            rows.append({"scenario": name, "feeling": feeling, "words": words, "finish": google.finish, "error": google.error,
                         "rupees": round(rupees(usage) - before, 3) if metered else None} | row)
            (out / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(json.dumps(rows[-1]), flush=True)
    for key in ("first_audio_ms", "first_voiced_ms", "stop_ms"):
        if values := [row[key] for row in rows if row.get(key) is not None]:
            print(f"{key}: {summary(values)}")
    slow = sum((row["first_voiced_ms"] or 1e9) > threshold for row in rows)
    print(f"No voice within {threshold:.0f} ms: {slow} of {len(rows)}. Failures: {sum('failed' in row for row in rows)} of {len(rows)}. "
          f"Cost: Rs {rupees(usage):.2f} metered, up to Rs {reserved:.2f} more. Tokens: {usage.speech_prompt_tokens} text, {usage.speech_audio_tokens} audio.")


async def offline(settings: Settings) -> None:
    """Scripted audio arrives at once, so every millisecond below is Mira's own code."""
    packet = types.Part.from_bytes(data=b"\x10\x18" * 4800, mime_type="audio/L16;codec=pcm;rate=24000")

    async def audio():
        for index in range(20):
            await asyncio.sleep(0)
            yield types.GenerateContentResponse(candidates=[types.Candidate(
                content=types.Content(role="model", parts=[packet]), finish_reason="STOP" if index == 19 else None)])

    async def generate_content_stream(**_request):
        return audio()

    models = SimpleNamespace(generate_content_stream=generate_content_stream)
    first, whole, stop = [], [], []
    for index in range(320):
        rows = [await one(GeminiSpeech(settings, ProviderUsage(), Nobody(), models), "gentle concern", LINES[1][2], stop_early=cut) for cut in (False, True)]
        if index >= 20:  # The first ones only warm up.
            first.append(rows[0]["first_audio_ms"])
            whole.append(rows[0]["complete_ms"])
            stop.append(rows[1]["stop_ms"])
    print("Mira's own code only. No network, no Google, no telephone.")
    print(f"Request to first telephone sound: {summary(first)}\nWhole 4-second reply converted:   {summary(whole)}\nInterruption to stream closed:    {summary(stop)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--run-approved", action="store_true")
    parser.add_argument("--rupees", type=float, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.offline:
        return asyncio.run(offline(Settings(_env_file=None)))
    settings = Settings()
    plan = [*LINES, *F_LINES]
    print(f"{settings.mira_gemini_tts_model}, {settings.mira_gemini_tts_voice}, {settings.mira_gemini_tts_language}: {len(plan)} requests, "
          f"likely Rs {sum(expected(settings, *line[1:]) for line in plan) / 2:.0f}, allowed for Rs {sum(expected(settings, *line[1:]) for line in plan):.0f}")
    if not args.run_approved:
        return print("Nothing was sent. Add --run-approved --rupees <limit> --out <folder> only after the spend is approved.")
    if args.rupees <= 0 or not args.out:
        sys.exit("Give --rupees and --out.")
    asyncio.run(real(settings, args.rupees, args.out))


if __name__ == "__main__":
    main()
