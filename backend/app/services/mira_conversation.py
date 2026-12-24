"""Provider-free simulation and typed contracts for a future Mira tool dispatcher."""

from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.services.mira_appointments import MiraError
from app.services.mira_safety import EMERGENCY

GREETING = "Hello, thanks for calling Mira Demo Hospital. I'm Mira, your virtual receptionist. How can I help?"
MIRA_INSTRUCTIONS = (
    "Help with the doctor directory and appointments. Use the hospital schedule for availability. "
    "Ask one short clarification at a time, and read back the exact appointment action. "
    "Use Indian English and present dates and times in IST."
)
MIRA_PROMPT = (
    f"You are Mira, the virtual receptionist for the fictional Mira Demo Hospital. {MIRA_INSTRUCTIONS} "
    "Never diagnose, recommend treatment, disclose unverified patient details, or claim an unconfirmed transfer "
    "or appointment change. A model response cannot authorize a change. Follow the hospital escalation path."
)

CONFIRMATION = re.compile(
    r"(?:yes|yeah|yep|sure|okay|ok|please do|go ahead|i confirm|confirm)"
    r"(?:\s+(?:please|go ahead|please do|i confirm|thank you|thanks))?"
)
DECLINE = re.compile(r"^(?:no|nope|don't|do not|stop|never mind|not now)\b")
QUALIFICATION = re.compile(r"\b(?:but|unless|instead|actually|rather|different|another|except|change)\b")
RECEPTION = re.compile(r"\b(?:receptionist|human|real person|speak to someone|transfer)\b")
MEDICAL = re.compile(
    r"\b(?:diagnos\w*|prescrib\w*|treatment|dosage|what should i take|which medicine|what medicine)\b",
)
GUIDANCE = (
    "You can ask about a department, a doctor, available times, or your appointments. "
    "Use the directory or appointment controls to select an exact slot."
)

DoctorId = Annotated[str, Field(pattern=r"^D\d{2}$")]
PatientId = Annotated[str, Field(pattern=r"^P\d{3}$")]
SlotId = Annotated[str, Field(pattern=r"^D\d{2}-\d{8}-\d{4}$")]
AppointmentId = Annotated[int, Field(gt=0)]
ProposalId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Generation = Annotated[int, Field(gt=0)]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDoctors(ToolInput):
    query: str = Field(default="", max_length=100)
    department: str | None = Field(default=None, max_length=32)


class DoctorDetails(ToolInput):
    doctor_id: DoctorId


class AvailableSlots(DoctorDetails):
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    local_time: str | None = Field(default=None, pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    period: Literal["morning", "afternoon", "evening"] | None = None


class Clarification(ToolInput):
    subject: Literal["doctor", "specialty", "date", "time", "appointment", "patient", "intent"]


class VerificationStart(ToolInput):
    patient_id: PatientId


class PrepareBooking(ToolInput):
    slot_id: SlotId


class PrepareExisting(ToolInput):
    appointment_id: AppointmentId


class PrepareRescheduling(PrepareBooking, PrepareExisting):
    pass


class ProposalRef(ToolInput):
    proposal_id: ProposalId
    generation: Generation


class Transfer(ToolInput):
    reason: Literal["caller_requested", "emergency", "clinical_question", "verification_help"]


@dataclass(frozen=True)
class ToolContract:
    arguments: type[ToolInput]
    authority: Literal["public", "verified", "trusted_simulator"]
    result: str


TOOL_CONTRACTS = MappingProxyType({
    "search_doctors": ToolContract(SearchDoctors, "public", "doctor directory matches"),
    "get_doctor_details": ToolContract(DoctorDetails, "public", "public doctor and working hours"),
    "get_available_slots": ToolContract(AvailableSlots, "public", "current open slots"),
    "initiate_patient_verification": ToolContract(VerificationStart, "trusted_simulator", "inbox delivery status"),
    "get_verification_status": ToolContract(ToolInput, "public", "verification status for this call"),
    "verify_patient": ToolContract(ToolInput, "trusted_simulator", "verification status from the dedicated code form"),
    "get_patient_appointments": ToolContract(ToolInput, "verified", "verified patient's appointments"),
    "get_appointment_history": ToolContract(ToolInput, "verified", "verified patient's appointment history"),
    "prepare_booking": ToolContract(PrepareBooking, "verified", "exact readback and expiring proposal"),
    "prepare_rescheduling": ToolContract(PrepareRescheduling, "verified", "old and new appointment readback"),
    "prepare_cancellation": ToolContract(PrepareExisting, "verified", "exact cancellation readback"),
    "prepare_existing_confirmation": ToolContract(PrepareExisting, "verified", "existing appointment readback"),
    "confirm_booking": ToolContract(ProposalRef, "trusted_simulator", "committed booking"),
    "confirm_rescheduling": ToolContract(ProposalRef, "trusted_simulator", "committed rescheduling"),
    "confirm_cancellation": ToolContract(ProposalRef, "trusted_simulator", "committed cancellation"),
    "confirm_existing_appointment": ToolContract(ProposalRef, "trusted_simulator", "committed confirmation"),
    "transfer_to_receptionist": ToolContract(Transfer, "public", "simulated handoff outcome"),
    "ask_clarification": ToolContract(Clarification, "public", "one relevant clarification"),
})


@dataclass(frozen=True)
class MiraState:
    session_id: str
    verified_patient: str | None
    pending: dict | None


class MiraRepository(Protocol):
    def start(self, owner: str, *, mode: str = "text") -> str: ...
    def close(self, owner: str, session_id: str) -> None: ...
    def reset(self) -> None: ...
    def directory(self, query: str = "", department: str | None = None) -> list[dict]: ...
    def catalog(self) -> dict: ...
    def doctor(self, doctor_id: str) -> dict: ...
    def slots(self, doctor_id: str, date: str | None = None) -> list[dict]: ...
    def demo_patients(self) -> list[dict]: ...
    def initiate_verification(self, owner: str, session_id: str, patient_id: str) -> None: ...
    def inbox(self, owner: str, session_id: str) -> dict | None: ...
    def verify(self, owner: str, session_id: str, code: str) -> bool: ...
    def appointments(self, owner: str, session_id: str) -> list[dict]: ...
    def history(self, owner: str, session_id: str) -> list[dict]: ...
    def snapshot(self, owner: str, session_id: str) -> dict: ...
    def record(self, owner: str, session_id: str, tool: str, outcome: str) -> None: ...
    def prepare(
        self, owner: str, session_id: str, operation: str, *, slot_id: str | None, appointment_id: int | None,
    ) -> dict: ...
    def acknowledge(self, owner: str, session_id: str, proposal_id: str, generation: int) -> None: ...
    def withdraw(self, owner: str, session_id: str, proposal_id: str, generation: int, outcome: str) -> None: ...
    def repeat_readback(self, owner: str, session_id: str, proposal_id: str, generation: int) -> None: ...
    def mark_handoff(self, owner: str, session_id: str, reason: str) -> None: ...
    def commit_patient_confirmation(self, owner: str, session_id: str, proposal_id: str, generation: int) -> dict: ...


class MiraConversation:
    def __init__(self, repository: MiraRepository):
        self.repository = repository

    def handoff(self, owner: str, session_id: str, reason: str) -> dict:
        self.repository.mark_handoff(owner, session_id, reason)
        if reason == "emergency":
            reply = "If this is an emergency in India, call 112 now. This simulation cannot connect you to anyone."
        else:
            reply = "A receptionist can help with that. This is a simulated handoff. No transfer was made."
        return {"intent": "emergency" if reason == "emergency" else "handoff",
                "outcome": "simulated_not_transferred", "reply": reply}

    @staticmethod
    def _text(text: str) -> str:
        normalized = text.casefold().replace("’", "'")
        return " ".join(re.sub(r"[^a-z0-9' ]", " ", normalized).split())

    def respond(self, owner: str, session_id: str, text: str, proposal: ProposalRef | None) -> dict:
        repo = self.repository
        snapshot = repo.snapshot(owner, session_id)
        state = MiraState(session_id, snapshot["verified_patient"], snapshot["pending"])
        words = self._text(text)
        if EMERGENCY.search(words) or RECEPTION.search(words) or MEDICAL.search(words):
            reason = "emergency" if EMERGENCY.search(words) else (
                "clinical_question" if MEDICAL.search(words) else "caller_requested"
            )
            return self.handoff(owner, session_id, reason)
        if re.search(r"\b\d{6}\b", words):
            return {"intent": "verification", "reply": "Verification codes go in the dedicated code field."}
        if CONFIRMATION.fullmatch(words) and "?" not in text and proposal:
            try:
                result = repo.commit_patient_confirmation(owner, session_id, proposal.proposal_id, proposal.generation)
            except MiraError as exc:
                repo.record(owner, session_id, "confirmation", exc.code)
                raise
            operation = result["operation"]
            reply = {
                "book": "Your appointment is booked.", "reschedule": "Your appointment has been rescheduled.",
                "cancel": "Your appointment is cancelled.", "confirm_existing": "Your appointment is confirmed.",
            }[operation]
            return {"intent": "confirmation", "outcome": "committed", "reply": reply, "result": result}
        if state.pending or proposal:
            ref = proposal or ProposalRef(proposal_id=state.pending["id"], generation=state.pending["generation"])
            if DECLINE.search(words) or QUALIFICATION.search(words):
                repo.withdraw(owner, session_id, ref.proposal_id, ref.generation, "proposal_withdrawn")
                return {"intent": "declined_or_changed", "reply": "I haven't made a change. Which appointment or time would you prefer?"}
            repo.repeat_readback(owner, session_id, ref.proposal_id, ref.generation)
            return {"intent": "clarification", "reply": "Let's check the exact appointment details again. Please read the proposal before replying."}
        if re.search(r"\b(?:my|existing) appointments?\b", words):
            if state.verified_patient is None:
                repo.record(owner, session_id, "get_patient_appointments", "verification_required")
                return {"intent": "verification", "reply": "Please verify the fictional patient before I show any appointments."}
            appointments = repo.appointments(owner, session_id)
            repo.record(owner, session_id, "get_patient_appointments", "returned")
            return {"intent": "appointments", "reply": "I found your appointment records.", "appointments": appointments}
        matches = [
            doctor for doctor in repo.directory()
            if any(term in words for term in (
                self._text(doctor["name"]), self._text(doctor["name"].removeprefix("Dr ")),
                self._text(doctor["specialization"]),
            )) or re.search(rf"\b{re.escape(self._text(doctor['department']))}\b", words)
        ]
        if matches:
            if len(matches) == 1 and re.search(r"\b(?:available|availability|slots?|when|times?)\b", words):
                slots = repo.slots(matches[0]["id"])
                repo.record(owner, session_id, "get_available_slots", "returned")
                reply = "Here are the available times in IST." if slots else "I couldn't find an open slot."
                return {"intent": "availability", "reply": reply, "doctors": matches, "slots": slots[:12]}
            repo.record(owner, session_id, "search_doctors", "returned")
            return {"intent": "directory", "reply": "Here are the matching doctors.", "doctors": matches}
        repo.record(owner, session_id, "conversation", "clarification_needed")
        return {"intent": "clarification", "reply": GUIDANCE}
