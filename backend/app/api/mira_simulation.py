"""Local-only, operator-authenticated routes for the fictional Mira simulator."""

import hashlib
from datetime import date
from ipaddress import ip_address
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.requests import HTTPConnection
from pydantic import Field

from app.agent_profiles import agent_profile
from app.api.operator_auth import SESSION_COOKIE, operator
from app.config import Settings, get_settings
from app.services.mira_appointments import MiraError
from app.services.mira_conversation import (
    AppointmentId, DoctorId, Generation, GREETING, MiraConversation, MiraRepository, ProposalId, ProposalRef,
    SlotId, TOOL_CONTRACTS, ToolInput, Transfer, VerificationStart,
)
from app.voice.mira_providers import readiness


class SimulationRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except MiraError as exc:
                return JSONResponse(
                    {"detail": {"code": exc.code, "message": str(exc)}},
                    status_code=exc.status, headers={"Cache-Control": "private, no-store"},
                )

        return handle


def is_local_simulator(request: HTTPConnection, settings: Settings) -> bool:
    try:
        loopback = request.client is not None and ip_address(request.client.host).is_loopback
    except ValueError:
        loopback = False
    return (settings.app_env in {"development", "test"} and loopback
            and request.url.hostname in {"localhost", "127.0.0.1", "::1"})


def local_simulator(request: Request, settings: Settings = Depends(get_settings)) -> None:
    if not is_local_simulator(request, settings):
        raise HTTPException(404)


def owner(request: HTTPConnection) -> str:
    credential = request.cookies.get(SESSION_COOKIE) or request.headers["authorization"]
    return hashlib.sha256(credential.encode()).hexdigest()


def repository(request: Request) -> MiraRepository:
    return request.app.state.mira_repository


router = APIRouter(
    prefix="/api/mira/simulation", route_class=SimulationRoute,
    dependencies=[Depends(local_simulator), Depends(operator)],
)
Repo = Annotated[MiraRepository, Depends(repository)]
Owner = Annotated[str, Depends(owner)]
SessionId = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]


def require_text_session(repo: MiraRepository, actor: str, session_id: str) -> None:
    if repo.snapshot(actor, session_id)["mode"] != "text":
        raise MiraError("voice_session", "Use the voice session to prepare or confirm a change.", 403)


class CodeInput(ToolInput):
    code: str = Field(pattern=r"^\d{6}$")


class PrepareInput(ToolInput):
    operation: Literal["book", "reschedule", "cancel", "confirm_existing"]
    slot_id: SlotId | None = None
    appointment_id: AppointmentId | None = None


class TextTurn(ToolInput):
    text: str = Field(min_length=1, max_length=500)
    proposal: ProposalRef | None = None


@router.get("/configuration")
def configuration(settings: Settings = Depends(get_settings)) -> dict:
    profile = agent_profile("mira", settings)
    return {
        "agent_id": profile.agent_id, "name": profile.name, "hospital": "Mira Demo Hospital", "mode": "text_simulation",
        "language": profile.language, "timezone": "Asia/Kolkata", "recording": False,
        "tools": [{
            "name": name, "parameters": contract.arguments.model_json_schema(),
            "authority": contract.authority, "result": contract.result,
        } for name, contract in TOOL_CONTRACTS.items()],
    }


@router.get("/catalog")
def catalog(repo: Repo) -> dict:
    return repo.catalog()


@router.get("/provider-readiness")
def provider_readiness(settings: Settings = Depends(get_settings)) -> dict:
    return readiness(settings)


@router.get("/doctors")
def doctors(repo: Repo, query: str = Query("", max_length=100), department: str | None = Query(None, max_length=32)):
    return repo.directory(query, department)


@router.get("/doctors/{doctor_id}")
def doctor(doctor_id: DoctorId, repo: Repo):
    return repo.doctor(doctor_id)


@router.get("/slots")
def slots(doctor_id: DoctorId, repo: Repo, day: date | None = None):
    return repo.slots(doctor_id, day.isoformat() if day else None)


@router.get("/patients")
def patients(repo: Repo):
    return repo.demo_patients()


@router.post("/sessions", status_code=201)
def start(repo: Repo, actor: Owner):
    session_id = repo.start(actor)
    return {**repo.snapshot(actor, session_id), "greeting": GREETING}


@router.get("/sessions/{session_id}")
def snapshot(session_id: SessionId, repo: Repo, actor: Owner):
    return repo.snapshot(actor, session_id)


@router.delete("/sessions/{session_id}", status_code=204)
def close(session_id: SessionId, repo: Repo, actor: Owner) -> Response:
    repo.close(actor, session_id)
    return Response(status_code=204, headers={"Cache-Control": "private, no-store"})


@router.post("/sessions/{session_id}/verification", status_code=202)
def start_verification(session_id: SessionId, payload: VerificationStart, repo: Repo, actor: Owner):
    repo.initiate_verification(actor, session_id, payload.patient_id)
    return {"outcome": "code_sent_to_simulated_inbox"}


@router.get("/sessions/{session_id}/inbox")
def inbox(session_id: SessionId, repo: Repo, actor: Owner):
    return repo.inbox(actor, session_id)


@router.post("/sessions/{session_id}/verification/verify")
def verify(session_id: SessionId, payload: CodeInput, repo: Repo, actor: Owner):
    return {"verified": repo.verify(actor, session_id, payload.code)}


@router.get("/sessions/{session_id}/appointments")
def appointments(session_id: SessionId, repo: Repo, actor: Owner):
    return repo.appointments(actor, session_id)


@router.get("/sessions/{session_id}/history")
def history(session_id: SessionId, repo: Repo, actor: Owner):
    return repo.history(actor, session_id)


@router.post("/sessions/{session_id}/proposals", status_code=201)
def prepare(session_id: SessionId, payload: PrepareInput, repo: Repo, actor: Owner):
    require_text_session(repo, actor, session_id)
    return repo.prepare(
        actor, session_id, payload.operation, slot_id=payload.slot_id, appointment_id=payload.appointment_id,
    )


@router.post("/sessions/{session_id}/proposals/{proposal_id}/readback", status_code=204)
def readback(
    session_id: SessionId, proposal_id: ProposalId, generation: Generation, repo: Repo, actor: Owner,
) -> Response:
    require_text_session(repo, actor, session_id)
    repo.acknowledge(actor, session_id, proposal_id, generation)
    return Response(status_code=204, headers={"Cache-Control": "private, no-store"})


@router.post("/sessions/{session_id}/messages")
def message(session_id: SessionId, payload: TextTurn, repo: Repo, actor: Owner):
    require_text_session(repo, actor, session_id)
    return MiraConversation(repo).respond(actor, session_id, payload.text, payload.proposal)


@router.post("/sessions/{session_id}/handoff")
def handoff(session_id: SessionId, payload: Transfer, repo: Repo, actor: Owner):
    return MiraConversation(repo).handoff(actor, session_id, payload.reason)


@router.post("/reset", status_code=204)
def reset(repo: Repo) -> Response:
    repo.reset()
    return Response(status_code=204, headers={"Cache-Control": "private, no-store"})
