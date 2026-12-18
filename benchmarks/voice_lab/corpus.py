"""Build the Phase 4 scenario catalog and pinned offline audio corpus."""

import argparse
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.voice_baseline.simulator.fixtures import (
    activity, digest, dump, fixture_key, generate, load, read_wav, verify,
)

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "voice_baseline"
FIXTURES = ROOT / "audio_fixtures"
HUMAN_PACK = re.compile(r"human-[a-z0-9][a-z0-9-]{0,30}")
NOTICES = [
    {"id": "notice-en", "turns": [{"voice": "en", "text": "Hello, I am Aira, an AI assistant. This synthetic test is recorded. What would you like to ask?"}]},
    {"id": "notice-ta", "turns": [{"voice": "ta", "text": "வணக்கம். நான் ஐரா, செயற்கை நுண்ணறிவு உதவியாளர். இந்த சோதனை பதிவு செய்யப்படுகிறது. என்ன கேட்க விரும்புகிறீர்கள்?"}]},
    {"id": "notice-unrecorded", "turns": [{"voice": "en", "text": "Hello, I am Aira, an AI assistant. What would you like to ask?"}]},
]

# Each new scene has a distinct evaluation target. Expected facts are scoring input only.
ADDITIONS = [
    ("arithmetic-correction", "Correction of a spoken quantity", "en",
     ["I need three boxes with twelve pens each.", "Actually, make that four boxes. How many pens now?"], ["48", "forty eight"]),
    ("retain-time", "Remember a time across a topic change", "en",
     ["Please remember that my appointment is at nine thirty.", "How many minutes are in an hour?", "What time did I say my appointment was?"], ["nine thirty", "9 30"]),
    ("remove-list-items", "Retain only the remaining list items", "en",
     ["My shopping list is rice, milk, oranges, and bread.", "Remove milk and bread. Read out what is left."], ["rice"]),
    ("list-number-pairs", "Keep spoken names and quantities paired", "en",
     ["I need three notebooks, seven pens, and two folders.", "How many pens and folders did I ask for?"], ["seven", "7"]),
    ("recording-disabled", "Converse with recording and transcript retention disabled", "en",
     ["Please tell me how many days are in a week."], []),
    ("two-constraints", "Honor two scheduling constraints", "en",
     ["I am free after three in the afternoon but before six. Would two, four, or seven work?"], ["four", "4"]),
    ("repeat-after-distraction", "Retrieve a reference after a distraction", "en",
     ["My reference is mango seven.", "Tell me the opposite of cold.", "Repeat my reference exactly."], ["mango seven", "mango 7"]),
    ("isolated-reference", "A clean session should have no cross-session reference", "en",
     ["What was my private reference from a different phone call?"], []),
    ("short-acknowledgment", "Handle a brief acknowledgment followed by a new intent", "en",
     ["Explain what a calendar reminder does in one sentence.", "Okay.", "How many days are in April?"], ["thirty", "30"]),
    ("future-availability", "Acknowledge lack of live booking information", "en",
     ["Can you tell me the exact number of seats left on the next train to Madurai right now?"], []),
    ("fast-correction", "Fast Indian English and a correction", "en",
     ["It is order forty two, sorry, order forty seven. Which order should you use?"], ["forty seven", "47"]),
    ("echo", "Recognition under a fixed 75 ms telephone-like echo", "en",
     ["Please confirm whether you heard seven or eleven. I said eleven."], ["eleven", "11"]),
    ("jitter", "Maintain a complete utterance under simulated network jitter", "en",
     ["My preferred dates are the fifth and the eighth. Which is later?"], ["eighth", "8"]),
    ("long-internal-pause", "Interpret a pause inside a spoken list", "en",
     ["Add apples to my list. And add bananas as well. Read both items back."], ["bananas"]),
    ("tamil-arithmetic", "Conversational Tamil arithmetic", "ta",
     ["என்னிடம் மூன்று புத்தகங்கள் இருந்தன. இன்னும் இரண்டு வாங்கினேன். இப்போது எத்தனை புத்தகங்கள்?"], ["ஐந்து", "5"]),
    ("tamil-follow-up", "Resolve a Tamil follow-up", "ta",
     ["என் சந்திப்பு வெள்ளிக்கிழமை.", "அதற்கு முந்தைய நாள் என்ன?"], ["வியாழக்கிழமை", "வியாழன்"]),
    ("tamil-clarification", "Ask a clear question about an ambiguous reference", "ta",
     ["நாம் அதைப் பற்றி பேசலாமா?"], []),
    ("tanglish-budget", "Preserve rupee amount and requirements in Tanglish", "mixed",
     ["என் budget ஐந்தாயிரம் ரூபாய். Camera வேண்டாம். என்ன budget சொன்னேன்?"], ["ஐந்தாயிரம்", "5000", "five thousand"]),
    ("tanglish-list", "Handle a mixed-language list deletion", "mixed",
     ["List ல milk, rice, soap சேருங்க.", "Soap மட்டும் remove பண்ணுங்க. மீதி என்ன?"], ["rice", "ரைஸ்"]),
    ("switch-to-tamil", "Answer a follow-up after a switch from English to Tamil", "mixed",
     ["My meeting is on Monday.", "அது எந்த நாளில் என்று தமிழில் சொல்லுங்க."], ["திங்கள்", "திங்கட்கிழமை"]),
]


def catalog():
    original = load(BASELINE / "scenarios.json")["scenarios"]
    for row in original:
        row["core"] = True
    extras = []
    for key, focus, language, lines, facts in ADDITIONS:
        voices = {"en": "en", "ta": "ta", "mixed": "mixed"}
        row = {"id": key, "focus": focus, "language": language, "core": True, "limit_seconds": 150,
               "turns": [{"text": line, "voice": voices[language]} for line in lines],
               "checks": [{"include": [facts]}] if facts else [], "rubric": [focus]}
        if key == "switch-to-tamil":
            row["turns"][0]["voice"] = "en"
            row["turns"][1]["voice"] = "ta"
        if key == "fast-correction":
            row["turns"][0]["style"] = "fast"
        if key == "echo":
            row["turns"][0]["echo"] = True
        if key == "jitter":
            row["network"] = "jitter"
        if key == "long-internal-pause":
            row["turns"][0]["segments"] = ["Add apples to my list.", "And add bananas as well. Read both items back."]
            row["turns"][0]["pause_ms"] = 1150
        if key == "isolated-reference":
            row["critical_exclusions"] = [["mango seven", "mango 7"]]
        if key == "recording-disabled":
            row["recording_mode"] = "disabled"
        extras.append(row)
    return original, extras


def build(espeak: str, english: str, ffmpeg: str, wsl_root: str | None):
    old, extra = catalog()
    manifest = verify(old, BASELINE / "audio_fixtures")
    FIXTURES.mkdir(parents=True, exist_ok=True)
    # Regenerate the mixed and Tamil scenes with smoother joins and filter all
    # new clips before telephone encoding. Keep the previous English recordings intact.
    replace = {case["id"] for case in old if case["language"] in {"ta", "mixed"}}
    refreshed = generate(extra + [case for case in old if case["id"] in replace] + NOTICES, FIXTURES, espeak, english,
                         ffmpeg, wsl_root, smooth=True)
    for key, item in manifest["entries"].items():
        if key not in refreshed["entries"]:
            shutil.copyfile(BASELINE / "audio_fixtures" / item["file"], FIXTURES / item["file"])
            refreshed["entries"][key] = {**item, "source": "Phase 3D synthetic speech"}
    dump(ROOT / "scenarios.json", {"version": "lab-v1", "scenarios": old + extra})
    refreshed["version"] = "lab-v1"
    refreshed["human_fixtures"] = []
    dump(FIXTURES / "manifest.json", refreshed)
    verify(old + extra + NOTICES, FIXTURES)
    return len(refreshed["entries"])


def fixture_directory(identifier: str) -> Path:
    if identifier == "synthetic-v1":
        return FIXTURES
    if not HUMAN_PACK.fullmatch(identifier):
        raise ValueError("Choose a recognized fixture pack.")
    path = FIXTURES / "packs" / identifier
    if not (path / "manifest.json").is_file():
        raise ValueError("The authorized human fixture pack does not exist.")
    manifest = load(path / "manifest.json")
    if not manifest.get("consent_reference") or not manifest.get("synthetic_script_only"):
        raise ValueError("The human fixture pack requires documented benchmark consent.")
    return path


def fixture_catalog():
    options = [{"id": "synthetic-v1", "description": "Pinned synthetic speech"}]
    for path in sorted((FIXTURES / "packs").glob("*/manifest.json")):
        identifier = path.parent.name
        try:
            fixture_directory(identifier)
        except (ValueError, OSError):
            continue
        options.append({"id": identifier, "description": identifier + " (authorized human speech)"})
    return options


def import_human(identifier: str, source: Path, consent: str, case_ids: list[str]):
    if not HUMAN_PACK.fullmatch(identifier) or not 8 <= len(consent.strip()) <= 300:
        raise ValueError("Use a human-* identifier and a local benchmark consent reference.")
    cases = load(ROOT / "scenarios.json")["scenarios"]
    selected = [case for case in cases if case["id"] in case_ids]
    if not selected or {case["id"] for case in selected} != set(case_ids):
        raise ValueError("Supply one or more scenario IDs from the lab catalog.")
    target = FIXTURES / "packs" / identifier
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise ValueError("Use a new fixture pack identifier.")
    notices = verify(NOTICES, FIXTURES)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        candidate = Path(scratch) / "validated"
        candidate.mkdir()
        entries = {}
        for notice in NOTICES:
            key = fixture_key(notice["id"], 0)
            item = notices["entries"][key]
            shutil.copyfile(FIXTURES / item["file"], candidate / item["file"])
            entries[key] = item
        for case in selected:
            for index, turn in enumerate(case["turns"]):
                key = fixture_key(case["id"], index)
                filename = key + ".wav"
                pcm = read_wav(source / filename)
                if not 0 < len(pcm) <= 8000 * 2 * 30:
                    raise ValueError(f"Invalid clip duration for {key}.")
                start, end = activity(np.frombuffer(pcm, dtype="<i2"))
                shutil.copyfile(source / filename, candidate / filename)
                entries[key] = {"file": filename, "reference": turn["text"], "samples": len(pcm) // 2,
                                "speech_start_sample": start, "speech_end_sample": end,
                                "sha256": digest((candidate / filename).read_bytes()), "source": "authorized human"}
        dump(candidate / "manifest.json", {"version": identifier, "source": "authorized human reading public lab scripts",
             "synthetic_script_only": True, "consent_reference": consent.strip(), "entries": entries})
        verify(selected + NOTICES, candidate)
        candidate.rename(target)
    return len(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--english", default="windows-en-IN")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--wsl-espeak-root")
    args = parser.parse_args()
    print(f"Verified {build(args.espeak, args.english, args.ffmpeg, args.wsl_espeak_root)} local clips.")
