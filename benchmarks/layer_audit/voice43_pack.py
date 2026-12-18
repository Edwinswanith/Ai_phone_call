"""Prepare one private fixture pack from pinned Lab audio and local synthetic speech."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.voice_baseline.simulator.fixtures import fixture_key, generate, verify
from benchmarks.voice_lab.corpus import FIXTURES
from benchmarks.voice_lab.lab import read_catalog
from .evidence import digest, read_json
from .local import private_root, read_run, write_json

RECIPE = Path(__file__).with_name("voice43_cases.json")
PACK_ID = "voice43-synthetic-v1"
FOCUSED_RECIPE = Path(__file__).with_name("voice43_intro_cases.json")
FOCUSED_PACK_ID = "voice43a-introduction-v2"


def load_pack(*, focused: bool = False) -> tuple[Path, list[dict], dict]:
    recipe = FOCUSED_RECIPE if focused else RECIPE
    pack = read_run(FOCUSED_PACK_ID if focused else PACK_ID)
    cases = read_json(pack / "cases.json")
    manifest = verify(cases, pack)
    if manifest["recipe_sha256"] != digest(recipe):
        raise ValueError("The prepared fixture pack uses a different scenario recipe.")
    return pack, cases, manifest


def prepare_pack(*, espeak: str, wsl_root: str | None, english: str, ffmpeg: str, focused: bool = False) -> Path:
    parent = private_root()
    target = parent / (FOCUSED_PACK_ID if focused else PACK_ID)
    if target.exists():
        return load_pack(focused=focused)[0]
    recipe_path = FOCUSED_RECIPE if focused else RECIPE
    recipe = read_json(recipe_path)
    pinned = read_json(FIXTURES / "manifest.json")["entries"]
    catalog = {case["id"]: case for case in read_catalog()}
    fresh = {"id": "voice43-local-speech", "turns": [
        {"text": turn["text"], "voice": turn.get("voice", case["language"])}
        for case in recipe for turn in case["turns"] if "source" not in turn
    ]}
    with TemporaryDirectory(prefix="voice43-pack-", dir=parent) as staged:
        source = Path(staged) / "generated"
        ready = Path(staged) / "ready"
        ready.mkdir()
        synthetic = generate([fresh], source, espeak, english, ffmpeg, wsl_root, smooth=True)
        entries, cases = {}, []
        fresh_index = 0
        for scenario in recipe:
            case = {"id": scenario["id"], "language": scenario["language"], "network": scenario["network"],
                    "limit_seconds": scenario["seconds"], "recording_mode": "prior_consent",
                    "review": scenario["review"], "turns": []}
            for index, recipe_turn in enumerate(scenario["turns"]):
                turn = dict(recipe_turn)
                turn.pop("voice", None)
                if original := turn.pop("source", None):
                    sample, directory, provenance = pinned[original], FIXTURES, "pinned Lab synthetic speech"
                else:
                    original = fixture_key(fresh["id"], fresh_index)
                    fresh_index += 1
                    sample, directory, provenance = synthetic["entries"][original], source, "locally synthesized for the voice audit"
                incoming = directory / sample["file"]
                if incoming.name != original + ".wav" or digest(incoming) != sample["sha256"]:
                    raise ValueError(f"Source audio changed for {original}.")
                key = fixture_key(case["id"], index)
                filename = key + ".wav"
                shutil.copyfile(incoming, ready / filename)
                entries[key] = {**sample, "file": filename, "origin": original, "provenance": provenance}
                case["turns"].append({**turn, "text": sample["reference"]})
            if score_source := scenario.get("scoring_source"):
                reference = catalog[score_source]
                if [turn["text"] for turn in case["turns"]] != [turn["text"] for turn in reference["turns"]]:
                    raise ValueError(f"Scoring references do not match {case['id']}.")
                case.update(checks=reference.get("checks", []), entities=reference.get("entities", []))
            cases.append(case)
        write_json(ready / "cases.json", cases, exclusive=True)
        write_json(ready / "manifest.json", {**synthetic, "recipe_sha256": digest(recipe_path), "entries": entries}, exclusive=True)
        verify(cases, ready)
        if ready.resolve().parent.parent != parent or target.parent.resolve() != parent:
            raise ValueError("The prepared fixture pack must stay in the private audit directory.")
        ready.rename(target)
    return target
