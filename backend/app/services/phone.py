"""Phone number helpers."""

from __future__ import annotations

import re

# E.164: "+", country code starting 1-9, total of at most 15 digits.
# A minimum of 8 digits rules out obviously truncated input.
_E164 = re.compile(r"^\+[1-9]\d{7,14}$")
_INDIAN_MOBILE = re.compile(r"\+91[6-9][0-9]{9}")


def is_valid_e164(number: str) -> bool:
    return bool(_E164.fullmatch(number or ""))


def is_indian_mobile(number: str) -> bool:
    return bool(_INDIAN_MOBILE.fullmatch(number))


def normalize_indian_mobile(value: str) -> str | None:
    """Accept a national Indian mobile number or its international form."""
    compact = re.sub(r"[\s()-]+", "", value)
    if re.fullmatch(r"\+91[6-9][0-9]{9}", compact):
        return compact
    national = re.fullmatch(r"(?:0091|91|0)?([6-9][0-9]{9})", compact)
    return f"+91{national[1]}" if national else None


def mask_number(number: str) -> str:
    """Mask a phone number for display: +9198•••••210."""
    if not number:
        return ""
    if len(number) <= 7:
        return number[:2] + "•" * max(len(number) - 2, 0)
    return number[:5] + "•" * (len(number) - 8) + number[-3:]


def mask_identifier(value: str) -> str:
    """Mask an account identifier, keeping only the last 4 characters."""
    if not value:
        return ""
    if len(value) <= 4:
        return "•" * len(value)
    return "•" * (len(value) - 4) + value[-4:]
