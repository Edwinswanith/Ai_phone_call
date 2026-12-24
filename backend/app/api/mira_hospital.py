"""Local staff dashboard reads for the fictional Mira hospital."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException

from app.api.mira_phone import enabled as phone_line_open
from app.api.mira_simulation import SimulationRoute, local_simulator
from app.api.operator_auth import PRIVATE_HEADERS, operator
from app.config import Settings, get_settings
from app.services.mira_appointments import MiraError
from app.services.mira_hospital import HospitalRead, Status
from app.services.mira_hospital_monitoring import AssistanceStatus, CallMode, CallStatus, HospitalMonitoring
from app.services.mira_mongodb import Document, MongoMiraRepository
from app.services.mira_transfer_settings import MiraTransferSettings, validate_number


class HospitalRoute(SimulationRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await handler(request)
            except RequestValidationError:
                status, code, message = 422, "invalid_request", "Check the hospital query parameters."
            except HTTPException as exc:
                status, message = exc.status_code, exc.detail
                code = {401: "operator_required", 403: "forbidden", 404: "not_found"}.get(status, "request_failed")
            return JSONResponse({"detail": {"code": code, "message": message}},
                                status_code=status, headers=PRIVATE_HEADERS)

        return handle


router = APIRouter(prefix="/api/mira/hospital", route_class=HospitalRoute,
                   dependencies=[Depends(local_simulator), Depends(operator)])


def mongo_repository(request: Request) -> MongoMiraRepository:
    repo = request.app.state.mira_phone_repository or request.app.state.mira_repository
    if not isinstance(repo, MongoMiraRepository):
        raise MiraError("mira_database_unavailable", "The Mira hospital requires MongoDB.", 503)
    return repo


@contextmanager
def snapshot(repo: MongoMiraRepository) -> Iterator[HospitalRead]:
    with repo.hospital_snapshot() as db:
        yield HospitalRead(db, repo.clock())


@contextmanager
def monitoring(repo: MongoMiraRepository, request: Request) -> Iterator[HospitalMonitoring]:
    simulator = request.app.state.mira_repository
    with repo.hospital_snapshot() as db:
        as_of = repo.clock()
        if simulator is not repo and isinstance(simulator, MongoMiraRepository):
            with simulator.hospital_snapshot() as browser_db:
                yield HospitalMonitoring(db, as_of, HospitalMonitoring(browser_db, as_of))
        else:
            yield HospitalMonitoring(db, as_of)


Repo = Annotated[MongoMiraRepository, Depends(mongo_repository)]
Department = Annotated[str | None, Query(min_length=1, max_length=100)]
Doctor = Annotated[str | None, Query(min_length=1, max_length=100)]
Cursor = Annotated[str | None, Query(min_length=1, max_length=200)]
Limit = Annotated[int, Query(ge=1, le=100)]


class TransferUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    number: str | None
    version: int = Field(ge=0, strict=True)

    @field_validator("number", mode="before")
    @classmethod
    def indian_number(cls, value: object) -> str | None:
        return validate_number(value)


def transfer_settings(request: Request) -> MiraTransferSettings:
    store = request.app.state.mira_transfer_settings
    if store is None:
        raise MiraError("mira_database_unavailable", "Transfer settings require MongoDB.", 503)
    return store


TransferStore = Annotated[MiraTransferSettings, Depends(transfer_settings)]


@router.get("/settings/transfer")
def get_transfer(store: TransferStore) -> Document:
    return store.read()


@router.put("/settings/transfer")
def put_transfer(update: TransferUpdate, store: TransferStore) -> Document:
    return store.save(update.number, update.version, "operator")


@router.get("/me")
def me(repo: Repo) -> Document:
    return {"user_id": "operator", "name": "Shared operator", "role": "operator",
            "permissions": ["overview:read", "calendar:read", "appointments:read", "patients:read",
                            "activity:read", "calls:read", "assistance:read"], "storage": "mongodb"}


@router.get("/overview")
def overview(repo: Repo, day: Annotated[date, Query(alias="date")]) -> Document:
    with snapshot(repo) as read:
        return read.overview(day)


@router.get("/calendar")
def calendar(repo: Repo, first: Annotated[date, Query(alias="from")], last: Annotated[date, Query(alias="to")],
             department: Department = None, doctor_id: Doctor = None) -> Document:
    if not 0 <= (last - first).days < 7:
        raise MiraError("invalid_date_range", "Select an inclusive range of at most seven days.", 422)
    with snapshot(repo) as read:
        return read.calendar(first, last, department, doctor_id)


@router.get("/appointments")
def appointments(
    repo: Repo, q: Annotated[str, Query(max_length=150)] = "", status: Status | None = None,
    department: Department = None, doctor_id: Doctor = None,
    patient_id: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
    first: Annotated[date | None, Query(alias="from")] = None,
    last: Annotated[date | None, Query(alias="to")] = None,
    cursor: Cursor = None, limit: Limit = 50,
) -> Document:
    if first is not None and last is not None and first > last:
        raise MiraError("invalid_date_range", "The end date must be on or after the start date.", 422)
    with snapshot(repo) as read:
        return read.appointments(query=q, status=status, department=department, doctor_id=doctor_id,
                                 patient_id=patient_id, first=first, last=last, cursor=cursor, limit=limit)


@router.get("/appointments/{id}")
def appointment(repo: Repo, identifier: Annotated[int, Path(alias="id", ge=1)]) -> Document:
    with snapshot(repo) as read:
        return read.appointment(identifier)


@router.get("/calls")
def calls(
    repo: Repo, request: Request, mode: CallMode | None = None, status: CallStatus | None = None,
    first: Annotated[date | None, Query(alias="from")] = None,
    last: Annotated[date | None, Query(alias="to")] = None,
    cursor: Cursor = None, limit: Limit = 50,
) -> Document:
    if first is not None and last is not None and first > last:
        raise MiraError("invalid_date_range", "The end date must be on or after the start date.", 422)
    with monitoring(repo, request) as read:
        return read.calls(mode, status, first, last, cursor, limit)


@router.get("/calls/{id}")
def call(repo: Repo, request: Request, identifier: Annotated[str, Path(alias="id", min_length=1, max_length=100)]) -> Document:
    with monitoring(repo, request) as read:
        return read.call(identifier)


@router.get("/live-call")
async def live_call(request: Request, repo: Repo, settings: Annotated[Settings, Depends(get_settings)]) -> Document:
    """The current call's words, or the latest call's for ten minutes after it ends."""
    live = request.app.state.mira_live_call
    recent = live is not None and (live.ended_at is None or repo.clock() - live.ended_at < 600)
    return {"line_open": phone_line_open(settings), "text_on": settings.mira_recording_enabled,
            "call": live.view() if recent else None}


@router.get("/assistance-requests")
def assistance_requests(repo: Repo, request: Request, status: AssistanceStatus | None = None,
                        cursor: Cursor = None, limit: Limit = 50) -> Document:
    with monitoring(repo, request) as read:
        return read.assistance_requests(status, cursor, limit)


@router.get("/patients")
def patients(repo: Repo, q: Annotated[str, Query(max_length=150)] = "",
             cursor: Cursor = None, limit: Limit = 50) -> Document:
    with snapshot(repo) as read:
        return read.patients(q, cursor, limit)


@router.get("/patients/{id}")
def patient(repo: Repo, identifier: Annotated[str, Path(alias="id", min_length=1, max_length=100)]) -> Document:
    with snapshot(repo) as read:
        return read.patient(identifier)


@router.get("/activity")
def activity(repo: Repo, cursor: Cursor = None, limit: Limit = 50) -> Document:
    with snapshot(repo) as read:
        return read.activity(cursor, limit)
