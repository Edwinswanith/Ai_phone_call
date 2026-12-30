"""Versioned reception routing for the hospital dashboard and phone callbacks."""

import re

from pymongo.errors import DuplicateKeyError

from app.services.mira_appointments import MiraError
from app.services.mira_mongodb import Document, MongoMiraRepository

INDIAN_PHONE = re.compile(r"\+91[1-9][0-9]{9}")
# People type 98765 43210, 098765 43210, 91 98765 43210 or +91 98765 43210.
TYPED_PHONE = re.compile(r"(?:\+91|0091|91|0)?([1-9][0-9]{9})")
SETTING = {"_id": "transfer"}
FIELDS = ("number", "version", "updated_at", "updated_by")


def validate_number(number: object) -> str | None:
    if number is None:
        return None
    typed = TYPED_PHONE.fullmatch(re.sub(r"[\s()-]+", "", number)) if isinstance(number, str) else None
    if typed is None:
        raise MiraError("invalid_number", "Please enter a valid 10-digit Indian phone number.", 422)
    return "+91" + typed[1]


def _stale() -> MiraError:
    return MiraError("settings_changed", "The transfer setting changed. Reload it before saving.", 409)


class MiraTransferSettings:
    def __init__(self, repo: MongoMiraRepository, seed: str, inbound: str):
        self.repo = repo
        self.inbound = inbound
        self.seed = seed if INDIAN_PHONE.fullmatch(seed) and seed != inbound else None

    def _public(self, row: Document | None) -> Document:
        if row is None:
            return {"number": self.seed, "version": 0, "updated_at": None, "updated_by": None}
        return {key: row[key] for key in FIELDS}

    def read(self) -> Document:
        with self.repo._atomic() as db:
            return self._public(db.one("hospital_settings", SETTING))

    def destination(self) -> str | None:
        number = self.read()["number"]
        # Re-check the current inbound number in case the receiving line was reconfigured.
        return number if number and INDIAN_PHONE.fullmatch(number) and number != self.inbound else None

    def save(self, number: str | None, version: int, actor: str) -> Document:
        number = validate_number(number)
        if number and number == self.inbound:
            raise MiraError("transfer_loop", "The transfer number must be different from Mira's incoming number.", 422)
        try:
            # Update the setting and its audit record together without serializing appointments.
            with self.repo._atomic() as db:
                current = db.one("hospital_settings", SETTING)
                before = self._public(current)
                if before["version"] != version:
                    raise _stale()
                if current is not None and before["number"] == number:
                    return before
                after = {"number": number, "version": version + 1, "updated_at": self.repo.clock(),
                         "updated_by": actor}
                if current is None:
                    try:
                        db.add("hospital_settings", SETTING | after)
                    except DuplicateKeyError:
                        raise _stale() from None
                else:
                    db.update("hospital_settings", SETTING | {"version": version}, **after)
                db.add("hospital_settings_history", {"_id": f"transfer:{after['version']}",
                       "who": actor, "when": after["updated_at"], "old_number": before["number"],
                       "new_number": number, "version": after["version"]})
                return after
        except MiraError as error:
            if error.code == "database_busy" and self.read()["version"] != version:
                raise _stale() from None
            raise
