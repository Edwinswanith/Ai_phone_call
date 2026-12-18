"""Cross-check consented simulator playback with a local speech recognizer."""

from __future__ import annotations

import argparse
import audioop
import json
import os
import sys
import wave
from pathlib import Path

PRIVATE = Path(__file__).resolve().parent / "_local"
RATE = 8000


def playback_alignment(leg: Path, pcm: bytes, events: list[dict]) -> dict:
    """Align audible G.711 packets to the lossless peer WAV in write order."""
    wire = (leg / "raw" / "transmitted.ulaw").read_bytes()
    cursor = confirmed = unmatched = samples = 0
    turns = {}
    for row in events:
        if row["event"] != "output.wire" or not row.get("audio"):
            continue
        location = row["audio"]
        if location["file"] != "transmitted.ulaw":
            raise ValueError("Unexpected wire track in playback trace.")
        offset = location["offset"]
        encoded = wire[offset:offset + location["length"]]
        if not encoded.strip(b"\xff\x7f"):
            continue
        key = str(row.get("turn_id"))
        turn = turns.setdefault(key, {"confirmed_packets": 0, "unmatched_packets": 0,
                                      "audio_start_s": None, "audio_end_s": None})
        decoded = audioop.ulaw2lin(encoded, 2)
        index = pcm.find(decoded, cursor)
        while index >= 0 and index % 2:
            index = pcm.find(decoded, index + 1)
        if index < 0:
            unmatched += 1
            turn["unmatched_packets"] += 1
            continue
        cursor = index + len(decoded)
        confirmed += 1
        samples += len(decoded) // 2
        turn["confirmed_packets"] += 1
        if turn["audio_start_s"] is None:
            turn["audio_start_s"] = index / (2 * RATE)
        turn["audio_end_s"] = cursor / (2 * RATE)
    return {"confirmed_packets": confirmed, "unmatched_packets": unmatched, "confirmed_samples": samples, "turns": turns}


def examine(model, directory: Path, output: Path) -> None:
    with (directory / "plan.json").open(encoding="utf-8") as source:
        plan = json.load(source)
    cases = {case["id"]: case for case in plan["cases"]}
    for leg in plan["phases"]:
        folder = directory / leg["id"]
        destination = output / f'{leg["id"]}.json'
        if destination.is_file() or not (folder / "metrics.json").is_file():
            continue
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        relative = metrics.get("artifacts", {}).get("simulated_assistant")
        result = {"leg": leg["id"], "asr": "Whisper Small, CPU, local", "audio": relative, "segments": []}
        if relative:
            path = folder / relative
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Playback must resolve inside the private session directory.")
            with wave.open(str(path), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                    raise ValueError("Expected mono 8 kHz PCM playback audio.")
                pcm = wav.readframes(wav.getnframes())
            events = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            result["alignment"] = playback_alignment(folder, pcm, events)
            language = cases[leg["case"]]["language"]
            segments, info = model.transcribe(str(path), language=language if language in {"en", "ta"} else None,
                                              multilingual=language == "mixed", vad_filter=True, beam_size=3,
                                              condition_on_previous_text=False)
            result["segments"] = [{"start_s": part.start, "end_s": part.end, "text": part.text.strip(),
                                   "no_speech_probability": part.no_speech_prob, "average_log_probability": part.avg_logprob}
                                  for part in segments]
            result["asr_language"] = info.language
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(f'{leg["id"]}: {len(result["segments"])} acoustic segments', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(PRIVATE / "voice43-offline-asr-tools"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from faster_whisper import WhisperModel

    model = WhisperModel(str(PRIVATE / "voice43-offline-asr-model"), device="cpu", compute_type="int8",
                         cpu_threads=8, local_files_only=True)
    for run_id in args.run_id:
        directory = PRIVATE / run_id
        if not directory.is_dir() or directory.resolve().parent != PRIVATE.resolve():
            raise ValueError("Choose a local audit run.")
        output = directory / "acoustic-review"
        output.mkdir(exist_ok=True)
        examine(model, directory, output)


if __name__ == "__main__":
    main()
