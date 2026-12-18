"""Generate and validate portable, synthetic 8 kHz speech without cloud calls."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 8000
FRAME = 160
TAMIL = re.compile(r"[\u0b80-\u0bff]")
STYLES = {"normal": (157, 100), "fast": (205, 100), "slow": (121, 100), "soft": (152, 24), "pauses": (153, 100)}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_wav(path: Path, pcm: bytes, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as dst:
        dst.setparams((channels, 2, RATE, 0, "NONE", "not compressed"))
        dst.writeframes(pcm)


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, RATE):
            raise ValueError(f"Expected 8 kHz mono PCM: {path.name}")
        return src.readframes(src.getnframes())


def activity(pcm: np.ndarray) -> tuple[int, int]:
    windows = [pcm[i:i + FRAME] for i in range(0, len(pcm), FRAME)]
    peaks = [np.sqrt(np.mean(window.astype(float) ** 2)) for window in windows]
    active = [i for i, peak in enumerate(peaks) if peak >= max(peaks, default=0) * .05 and peak > 5]
    if not active:
        raise ValueError("Fixture has no speech energy")
    return active[0] * FRAME, min(len(pcm), (active[-1] + 1) * FRAME)


def voice_chunks(text: str, voice: str, english: str) -> list[tuple[str, str]]:
    if voice != "mixed":
        return [("ta" if voice == "ta" else english, text)]
    return [(lang, " ".join(words)) for lang, words in itertools.groupby(
        text.split(), key=lambda word: "ta" if TAMIL.search(word) else english,
    )]


def generate(scenarios: list[dict], out: Path, espeak: str, english: str, ffmpeg: str,
             wsl_root: str | None = None, *, smooth: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [espeak]
    if wsl_root:
        library = wsl_root + "/usr/lib/x86_64-linux-gnu"
        cmd = ["wsl.exe", "-d", "Ubuntu", "--", "env", f"LD_LIBRARY_PATH={library}",
               wsl_root + "/usr/bin/espeak-ng", f"--path={library}"]
    version = subprocess.check_output([*cmd, "--version"], text=True, timeout=15).strip().split("Data at:")[0].strip()
    entries = {}
    rng = np.random.default_rng(20261211)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        scratch = Path(temp)
        windows_audio = {}
        if english == "windows-en-IN":
            keys = set()
            for scenario in scenarios:
                for turn in scenario["turns"]:
                    snippets = turn.get("segments", [turn["text"]])
                    if turn.get("background"):
                        keys.add(("normal", "Please close the window before leaving."))
                    for text in snippets:
                        for lang, part in voice_chunks(text, turn.get("voice", "en"), english):
                            if lang == english:
                                keys.add((turn.get("style", "normal"), part))
            rates = {"fast": "+30%", "slow": "-23%"}
            for i, key in enumerate(sorted(keys)):
                windows_audio[key] = str((scratch / f"en-{i}.wav").resolve())
            dump(scratch / "english.json", [
                {"text": key[1], "file": output, "rate": rates.get(key[0], "0%"),
                 "volume": "x-soft" if key[0] == "soft" else "medium"}
                for key, output in windows_audio.items()
            ])
            result = subprocess.run(["powershell.exe", "-NoProfile", "-File", str(Path(__file__).with_name("windows_voice.ps1")),
                                     str((scratch / "english.json").resolve())], capture_output=True, text=True, timeout=240)
            if result.returncode:
                raise RuntimeError("Local Indian English synthesis failed: " + result.stderr.strip()[:300])

        def engine_path(path: Path) -> str:
            if not wsl_root:
                return str(path)
            root, relative = path.resolve().as_posix().split(":/", 1)
            return f"/mnt/{root.lower()}/{relative}"

        def utterance(text: str, voice: str, style: str) -> np.ndarray:
            chunks = []
            speed, volume = STYLES[style]
            for lang, part in voice_chunks(text, voice, english):
                source = windows_audio.get((style, part)) if lang == "windows-en-IN" else None
                if not source:
                    (scratch / "input.txt").write_text(part, encoding="utf-8")
                    source = str(scratch / "audio.wav")
                    subprocess.run([*cmd, "-v", lang, "-s", str(speed), "-a", str(volume), "-b", "1",
                                    "-f", engine_path(scratch / "input.txt"), "-w", engine_path(Path(source))],
                                   check=True, capture_output=True, timeout=20)
                data = subprocess.check_output([ffmpeg, "-nostdin", "-v", "error", "-i", source,
                                                "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"], timeout=20)
                samples = np.frombuffer(data, dtype="<i2")
                start, end = activity(samples)
                chunk = samples[start:end]
                if smooth:
                    chunk = chunk.astype(float)
                    peak = np.max(np.abs(chunk))
                    chunk *= min(2, (3000 if style == "soft" else 18000) / max(1, peak))
                    fade = min(len(chunk) // 2, 40)
                    if fade:
                        ramp = np.linspace(0, 1, fade)
                        chunk[:fade] *= ramp
                        chunk[-fade:] *= ramp[::-1]
                    if chunks:
                        chunks.append(np.zeros(320, dtype="<i2"))
                chunks.append(chunk)
            return np.concatenate(chunks)

        for scenario in scenarios:
            for i, turn in enumerate(scenario["turns"]):
                key = fixture_key(scenario["id"], i)
                style = turn.get("style", "normal")
                voice = turn.get("voice", "en")
                parts = [utterance(part, voice, style) for part in turn.get("segments", [turn["text"]])]
                primary = parts[0]
                for part in parts[1:]:
                    pause = round(turn.get("pause_ms", 900) * RATE / 1000)
                    primary = np.concatenate([primary, np.zeros(pause, dtype="<i2"), part])
                start, end = activity(primary)
                mixed = primary.astype(float)
                if turn.get("noise"):
                    mixed += rng.normal(0, 290, len(mixed))
                if turn.get("echo"):
                    delay = round(.075 * RATE)
                    mixed = np.pad(mixed, (0, delay)) + .23 * np.pad(mixed, (delay, 0))
                if turn.get("background"):
                    background = utterance("Please close the window before leaving.", "en", "normal")
                    total = max(len(mixed), len(background))
                    mixed = np.pad(mixed, (0, total - len(mixed)))
                    mixed[:len(background)] += background * .20
                file = key + ".wav"
                samples = np.clip(mixed, -32768, 32767).astype("<i2")
                write_wav(out / file, samples.tobytes())
                entries[key] = {"file": file, "reference": turn["text"], "voice": voice, "style": style,
                                "noise": bool(turn.get("noise")), "background": bool(turn.get("background")),
                                "speech_start_sample": start, "speech_end_sample": end, "samples": len(samples),
                                "sha256": digest((out / file).read_bytes())}
    result = {"source": "locally synthesized speech", "engine": version,
              "english_voice": "Microsoft Heera en-IN" if english == "windows-en-IN" else english, "tamil_voice": "ta",
              "rate": RATE, "encoding": "PCM s16le mono, converted to G.711 µ-law for replay", "entries": entries}
    dump(out / "manifest.json", result)
    return result


def fixture_key(scenario_id: str, index: int) -> str:
    return f"{scenario_id}-{index + 1:02}"


def verify(scenarios: list[dict], directory: Path) -> dict:
    manifest = load(directory / "manifest.json")
    for scenario in scenarios:
        for i, turn in enumerate(scenario["turns"]):
            key = fixture_key(scenario["id"], i)
            item = manifest["entries"][key]
            path = directory / (key + ".wav")
            if (item["file"] != path.name or item["reference"] != turn["text"]
                    or digest(path.read_bytes()) != item["sha256"]):
                raise ValueError(f"Fixture or reference changed: {key}")
            samples = len(read_wav(path)) // 2
            if samples != item["samples"] or not 0 <= item["speech_start_sample"] < item["speech_end_sample"] <= samples:
                raise ValueError(f"Invalid sample boundaries: {key}")
    return manifest
