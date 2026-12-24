"""Likely names behind words that recognition wrote down differently, for callers with any accent.

These are hints for the model. They never change the caller's words or authorize a change.
"""

import re
from difflib import SequenceMatcher

# Common spoken problems and requests in Indian English. Recognition is told to expect them.
HEALTH_TERMS = [
    "appointment", "reschedule", "loose motion", "body pain", "knee pain", "back pain", "chest pain", "stomach pain",
    "giddiness", "vomiting", "skin rash", "sugar", "BP", "check-up",
]
SOUNDS = (("tion", "sn"), ("sion", "sn"), ("ph", "f"), ("bh", "b"), ("dh", "d"), ("th", "t"), ("kh", "k"), ("gh", "g"),
          ("sh", "s"), ("ch", "s"), ("ck", "k"), ("j", "s"), ("z", "s"), ("x", "ks"), ("q", "k"), ("c", "k"), ("w", "v"),
          ("p", "b"), ("t", "d"), ("g", "k"), ("f", "b"), ("v", "b"), ("y", ""), ("h", ""))
CLOSE = .8  # A whole name.
VERY_CLOSE = .88  # One word of a name, or a short name, has less evidence.


def sound_key(text: str) -> str:
    """Consonants with the pairs merged that accents and telephone audio confuse most: p/b, t/d, v/w, s/sh/z."""
    text = re.sub(r"[^a-z]", "", text.casefold())
    for spelling, sound in SOUNDS:
        text = text.replace(spelling, sound)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiou]", "", text))


def similarity(heard: str, name: str) -> float:
    return (.6 * SequenceMatcher(None, sound_key(heard), sound_key(name)).ratio()
            + .4 * SequenceMatcher(None, heard.casefold(), name.casefold()).ratio())


def likely_doctors(text: str, doctors: list[str]) -> list[tuple[str, str]]:
    """(heard, doctor) for up to three phrases that sound like a doctor's name but are written differently."""
    words = re.findall(r"[A-Za-z']+", text)
    spoken = {word.casefold() for word in words}
    found: dict[str, tuple[float, str]] = {}
    for doctor in doctors:
        name = re.sub(r"^dr\.?\s+", "", doctor, flags=re.I)
        parts = name.split()
        if any(part.casefold() in spoken for part in parts):
            continue  # Heard correctly, at least in part.
        for target, limit in [(name, CLOSE if len(sound_key(name)) > 3 else VERY_CLOSE), *((part, VERY_CLOSE) for part in parts if len(part) > 4)]:
            size = len(target.split())
            for start in range(len(words) - size + 1):
                heard = " ".join(words[start:start + size])
                if len(heard) >= 5 and (score := similarity(heard, target)) >= limit and score > found.get(doctor, (0, ""))[0]:
                    found[doctor] = score, heard
    ranked = sorted(((score, heard, doctor) for doctor, (score, heard) in found.items()), reverse=True)
    return [(heard, doctor) for _, heard, doctor in ranked[:3]]
