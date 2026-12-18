"""Bounded Nova-3 India screening and repeatable offline-corpus replay."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlencode

import httpx
import numpy as np
from pipecat.audio import g711
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from app.config import Settings, TELEPHONY_SAMPLE_RATE as RATE
from app.voice.deepgram_speech import FluxSpeech
from app.voice.extraction import GEMINI_API
from app.voice.prompts import BASELINE_POLICY, BASELINE_PROMPT

ROOT = Path(__file__).parent
TERMS = ("CRM", "ERP", "appointment", "customer", "billing", "inventory", "invoice", "subscription",
         "follow-up", "payment", "salon", "beauty parlour", "beautician", "haircut", "facial", "spa",
         "membership", "Chennai", "OMR", "ECR", "Tambaram", "Sholinganallur", "Neelankarai",
         "Palavakkam", "Besant Nagar")
LANGUAGES = {
    "A-live": {"language": "multi", "language_hint": ["en", "ta"]},
    "A-auto": {"language": "multi"},
    "B-en-IN": {"language": "en-IN"},
    "C-ta": {"language": "ta"},
    "D-ta-en": {"language": "multi", "language_hint": ["ta", "en"]},
    "E-keyterms": {"language": "multi", "language_hint": ["ta", "en"], "keyterm": TERMS},
}
ENDPOINTS = {str(ms): {"endpointing": ms} for ms in (200, 300, 400, 500)}
ENDPOINTS["400-with-utterance-end"] = {"endpointing": 400, "utterance_end_ms": 1000}


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()


def edits(reference, hypothesis) -> tuple[int, int, int]:
    """Return substitutions, deletions and insertions for a minimum edit alignment."""
    row = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, left in enumerate(reference, 1):
        previous, row = row, [(0, i, 0)]
        for j, right in enumerate(hypothesis, 1):
            s, d, ins = previous[j - 1]
            diagonal = (s + (left != right), d, ins)
            s, d, ins = previous[j]
            deletion = (s, d + 1, ins)
            s, d, ins = row[-1]
            insertion = (s, d, ins + 1)
            row.append(min((diagonal, deletion, insertion), key=sum))
    return row[-1]


def score(reference: str, actual: str, expected_terms: list[str]) -> dict:
    ref, hyp = words(reference), words(actual)
    char_ref, char_hyp = "".join(ref), "".join(hyp)
    substitutions, missing, insertions = edits(ref, hyp)
    mentioned = " " + " ".join(hyp) + " "
    vocab = " " + " ".join(ref) + " "
    return {
        "words": len(ref), "substitutions": substitutions, "missing_words": missing, "insertions": insertions,
        "chars": len(char_ref), "char_errors": sum(edits(char_ref, char_hyp)),
        "terms": len(expected_terms),
        "terms_hit": sum(" " + " ".join(words(term)) + " " in mentioned for term in expected_terms),
        "prompted_false_terms": [term for term in TERMS if (needle := " " + " ".join(words(term)) + " ") in mentioned
                                 and needle not in vocab],
        "unexpected_script_words": sum(bool(re.search(r"[\u0900-\u097f\u0c00-\u0c7f]", word)) for word in hyp),
    }


async def clip(sample: list, out: Path, speech: FluxSpeech, settings: Settings) -> tuple[bytes, int, int]:
    sample_id, _, _, parts, _, *options = sample
    audio_path = out / f"{sample_id}.pcm"
    if audio_path.is_file():
        return audio_path.read_bytes(), 0, 0

    chunks = []
    pause = options[0] if options else 180
    for part in parts:
        language, _, text = part.partition("|")
        model = settings.deepgram_tts_tamil_model if language == "ta" else settings.deepgram_tts_english_model
        audio = b"".join([packet async for packet in speech.stream(model, text)])
        values = np.frombuffer(audio, dtype="<i2")
        present = np.flatnonzero(np.abs(values.astype(np.int32)) > 190)
        if not len(present):
            raise ValueError(f"Synthesis produced no usable samples for {sample_id}")
        start, end = max(0, int(present[0]) - 120), int(present[-1]) + 121
        chunks.append(values[start:end].astype(np.int32))
    silence = np.zeros(RATE * pause // 1000, dtype=np.int32)
    waveform = np.concatenate([chunk for i, audio in enumerate(chunks) for chunk in
                               ((silence, audio) if i else (audio,))])
    if len(options) > 1 and options[1]:
        generator = np.random.default_rng(sum(map(ord, sample_id)))
        waveform += generator.normal(0, 150, len(waveform)).astype(np.int32)
    pcm = g711.ulaw_to_pcm(g711.pcm_to_ulaw(waveform.clip(-32768, 32767).astype("<i2").tobytes()))
    audio_path.write_bytes(pcm)
    characters = sum(len(part.partition("|")[2]) for part in parts)
    return pcm, len(parts), characters


async def replay(settings: Settings, pcm: bytes, overrides: dict) -> dict:
    params = {
        "model": settings.deepgram_model, "encoding": "linear16", "sample_rate": RATE, "channels": 1,
        "interim_results": "true", "smart_format": "true", "punctuate": "true", "mip_opt_out": "true",
        "endpointing": 600, **overrides,
    }
    headers = {"Authorization": "Token " + settings.deepgram_api_key.get_secret_value()}
    trailing = b"\0" * 2 * RATE * 2
    samples = pcm + trailing
    speech_seconds = len(pcm) / (2 * RATE)
    results, natural_finals, utterance_end = [], [], []
    hints, languages, versions, responses = set(), set(), set(), []
    done_sending = False
    try:
        async with connect(settings.deepgram_ws_url + "?" + urlencode(params, doseq=True),
                           additional_headers=headers, open_timeout=10, close_timeout=1) as ws:
            clock = time.monotonic()

            async def send():
                nonlocal done_sending
                for start in range(0, len(samples), 640):
                    await asyncio.sleep(max(0.0, clock + start / (2 * RATE) - time.monotonic()))
                    await ws.send(samples[start:start + 640])
                done_sending = True
                await ws.send('{"type":"CloseStream"}')

            async def receive():
                async for packet in ws:
                    message = json.loads(packet)
                    kind = message.get("type")
                    if kind == "UtteranceEnd":
                        utterance_end.append(round((time.monotonic() - clock - speech_seconds) * 1000, 1))
                    info = message.get("metadata", {}).get("model_info") or message.get("model_info") or {}
                    for value in ({0: info}.values() if "version" in info else info.values()):
                        if isinstance(value, dict) and value.get("version"):
                            versions.add(value["version"])
                    if kind != "Results":
                        continue
                    alternative = message["channel"]["alternatives"][0]
                    hints.update(alternative.get("languages_hinted") or [])
                    if message.get("is_final"):
                        text = alternative.get("transcript", "").strip()
                        if text:
                            results.append(text)
                            languages.update(alternative.get("languages") or [])
                            languages.update(word["language"] for word in alternative.get("words", []) if word.get("language"))
                    if message.get("speech_final") and not done_sending:
                        latency = time.monotonic() - clock - speech_seconds
                        (responses if latency < -0.08 else natural_finals).append(round(latency * 1000, 1))

            async with asyncio.timeout(speech_seconds + 12):
                await asyncio.gather(send(), receive())
    except InvalidStatus as exc:
        return {"status": f"HTTP {exc.response.status_code}"}
    except (TimeoutError, ConnectionClosed, OSError, ValueError, KeyError):
        return {"status": "incomplete stream"}
    return {"status": "ok", "text": " ".join(results), "versions": sorted(versions),
            "hints_reported": sorted(hints), "languages_reported": sorted(languages),
            "finalization_ms": natural_finals[0] if natural_finals else None,
            "early_signals": len(responses), "extra_signals": max(0, len(responses) + len(natural_finals) - 1),
            "utterance_end_ms": utterance_end, "wire_audio_seconds": round(len(samples) / (2 * RATE), 3)}


async def recognize(settings: Settings, args, out: Path) -> dict:
    samples = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = [sample for sample in samples if sample[2] == args.split] if args.split != "all" else samples
    if args.gain:
        samples = [sample for sample in samples if sample[0] in {"en03", "ta03", "mix02"}]
    requests = chars = 0
    clips = {}
    async with FluxSpeech(settings) as speech:
        for sample in samples:
            pcm, count, characters = await clip(sample, out, speech, settings)
            clips[sample[0]] = pcm
            requests += count
            chars += characters
    if args.prepare:
        return {"split": args.split, "prepared_clips": len(clips), "synthesis_requests": requests,
                "synthesis_characters": chars}
    if args.gain:
        candidates = {"quiet-raw": LANGUAGES["A-live"], "quiet-plus-6db": LANGUAGES["A-live"]}
    else:
        candidates = LANGUAGES | ({f"endpoint-{name}": LANGUAGES["A-live"] | params for name, params in ENDPOINTS.items()}
                                   if not args.languages_only else {})
        if args.configuration:
            candidates = {name: candidates[name] for name in args.configuration}
    limiter = asyncio.Semaphore(min(args.concurrency, 4))

    async def run(name, params, sample):
        sample_id, language, _, parts, expected, *_ = sample
        pcm = clips[sample_id]
        if args.gain:
            pcm = quiet_clip(pcm, compensate=name == "quiet-plus-6db")
        async with limiter:
            result = await replay(settings, pcm, params)
        if result["status"] == "ok":
            result.update(score(" ".join(part.partition("|")[2] for part in parts), result["text"], expected))
        return {"configuration": name, "sample": sample_id, "language": language, **result}

    results = []
    for name, params in candidates.items():
        rows = await asyncio.gather(*(run(name, params, sample) for sample in samples))
        print(name, len(rows), [row["status"] for row in rows], flush=True)
        results.extend(rows)
        if all(row["status"] == "HTTP 429" for row in rows):
            break
    return {"split": args.split, "synthesis_requests": requests, "synthesis_characters": chars, "results": results}


def quiet_clip(pcm: bytes, *, compensate: bool) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2").astype(float)
    frames = samples[:len(samples)//160*160].reshape(-1, 160)
    energy = np.mean(frames**2, axis=1)
    rms = np.sqrt(np.mean(energy[energy >= 260**2]))
    waveform = (samples * (32768 * 10**(-31.1/20) / rms)).clip(-32768, 32767).astype("<i2")
    decoded = g711.ulaw_to_pcm(g711.pcm_to_ulaw(waveform.tobytes()))
    if not compensate:
        return decoded
    quiet = np.frombuffer(decoded, dtype="<i2").astype(float)
    gain = min(2, (32768 * 10**(-3/20)) / np.max(np.abs(quiet)))
    return (quiet * gain).astype("<i2").tobytes()


async def gemini(settings: Settings) -> dict:
    headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}
    instruction = f"{BASELINE_PROMPT}\n\n{BASELINE_POLICY}"
    cases = [
        ("en", "My appointment is Tuesday.", "Which day did I mention?", "tuesday"),
        ("ta", "என் விருப்பமான நாள் வெள்ளிக்கிழமை.", "நான் எந்த நாளைச் சொன்னேன்?", "வெள்ளி"),
        ("mixed", "நான் Chennai office பற்றி கேட்டேன்.", "Which city did I name? ஆங்கிலத்தில் நகரத்தின் பெயரை சொல்லுங்க.", "chennai"),
        ("en", "The expected amount is fifty rupees.", "What is the expected amount? Spell out the number.", "fifty"),
    ]
    results = []
    url = f"{GEMINI_API}/{settings.gemini_model}:streamGenerateContent"
    async with httpx.AsyncClient(timeout=20) as client:
        for index, (language, previous, question, expected) in enumerate(cases):
            for level in ((None, "minimal") if index % 2 == 0 else ("minimal", None)):
                start = time.monotonic()
                first = usage = reason = None
                text = ""
                generation = {"temperature": settings.gemini_temperature, "maxOutputTokens": settings.gemini_max_output_tokens}
                if level:
                    generation["thinkingConfig"] = {"thinkingLevel": level.upper()}
                body = {"generationConfig": generation, "systemInstruction": {"parts": [{"text": instruction}]},
                        "contents": [{"role": "user", "parts": [{"text": previous}]},
                                     {"role": "model", "parts": [{"text": "Understood."}]},
                                     {"role": "user", "parts": [{"text": question}]}]}
                async with client.stream("POST", url, params={"alt": "sse"}, headers=headers, json=body) as response:
                    status = response.status_code
                    if response.is_success:
                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            packet = json.loads(line[6:])
                            usage = packet.get("usageMetadata", usage)
                            for candidate in packet.get("candidates", []):
                                reason = candidate.get("finishReason", reason)
                                for part in candidate.get("content", {}).get("parts", []):
                                    if part.get("text") and not part.get("thought"):
                                        first = (time.monotonic() - start) * 1000 if first is None else first
                                        text += part["text"]
                results.append({"case": index + 1, "language": language, "thinking": level or "provider-default",
                                "status": status, "first_token_ms": first, "completion_ms": (time.monotonic()-start)*1000,
                                "has_expected_answer": expected in text.casefold(), "empty": not text.strip(),
                                "finish_reason": reason, "usage": usage, "text": text})
    return {"results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("screen", "development", "heldout", "all"), default="screen")
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--manifest", type=Path, default=ROOT / "phase3b_samples.json")
    parser.add_argument("--output", type=Path, default=ROOT / ".runs")
    parser.add_argument("--languages-only", action="store_true")
    parser.add_argument("--configuration", action="append", choices=tuple(LANGUAGES),
                        help="Replay only these specified language configurations.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gemini", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--gain", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(gemini(settings) if args.gemini else recognize(settings, args, out))
    name = "gemini" if args.gemini else "gain" if args.gain else "corpus" if args.prepare else f"stt-{args.split}"
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {name}.json", flush=True)


if __name__ == "__main__":
    main()
