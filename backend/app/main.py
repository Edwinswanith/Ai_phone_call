"""FastAPI application entry point.

Run: uvicorn app.main:app --reload --port 8000   (from the backend directory)
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.api.conversations import Conversations, router as conversations_router
from app.api.interviews import router as interviews_router
from app.api.mira_hospital import router as mira_hospital_router
from app.api.mira_phone import router as mira_phone_router
from app.api.mira_simulation import router as mira_router
from app.api.mira_voice import router as mira_voice_router
from app.api.operator_auth import router as operator_router
from app.api.recipients import router as recipients_router
from app.api.voice_lab import router as voice_lab_router
from app.api.sana_microphone import router as sana_microphone_router
from app.config import BACKEND_DIR, DASHBOARD_ORIGINS, Settings, get_settings
from app.services.mira_appointments import SqliteMiraRepository
from app.services.mira_mongodb import MongoMiraRepository
from app.services.mira_phone_store import MiraPhoneRepository
from app.services.mira_transfer_settings import MiraTransferSettings
from app.services.operator_sessions import OperatorSessions
from app.services.safety import CallGuard
from app.voice.mira_recording import keep_deleting_old_calls

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# httpx logs full request URLs at INFO, which include the Plivo auth ID. Keep it quiet.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)


def create_app(
    settings: Settings | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the app. ``settings``/``http_transport`` are injected by tests."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = app.state.conversations
        recovery = asyncio.create_task(manager.recover_pending())
        # Tests use the real recordings folder by default, so they never start this.
        forgetting = [] if settings.app_env == "test" else [asyncio.create_task(keep_deleting_old_calls(settings))]
        try:
            yield
        finally:
            tasks = [recovery, *forgetting]
            if manager.active and manager.active.deadline_task:
                tasks.append(manager.active.deadline_task)
            for task in tasks:
                task.cancel()
            for task in tasks:
                with suppress(asyncio.CancelledError):
                    await task
            if isinstance(app.state.mira_repository, MongoMiraRepository):
                app.state.mira_repository.client.close()
            if app.state.mira_phone_repository is not None:
                app.state.mira_phone_repository.client.close()

    app = FastAPI(title="AiraLexo Voice AI", version="0.1.0", lifespan=lifespan)
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    else:
        settings = get_settings()
    app.state.http_transport = http_transport
    app.state.conversations = Conversations(settings, http_transport)
    mira_sqlite_path = settings.recordings_dir / "mira-simulation.local" / "demo.sqlite3"
    app.state.mira_repository = (
        MongoMiraRepository(settings.mira_mongodb_uri.get_secret_value(), settings.mira_mongodb_database, mira_sqlite_path)
        if settings.mira_mongodb_uri else SqliteMiraRepository(mira_sqlite_path)
    )
    phone_database = settings.mira_inbound_database.strip()
    phone_uri = settings.mira_inbound_mongodb_uri or settings.mira_mongodb_uri
    app.state.mira_phone_repository = (
        MiraPhoneRepository(phone_uri.get_secret_value(), phone_database, mira_sqlite_path)
        if phone_uri and phone_database
        and phone_database.casefold() != settings.mira_mongodb_database.strip().casefold() else None
    )
    transfer_repository = (app.state.mira_repository if isinstance(app.state.mira_repository, MongoMiraRepository)
                           else app.state.mira_phone_repository)
    app.state.mira_live_call = None
    app.state.mira_transfer_settings = (
        MiraTransferSettings(transfer_repository, settings.mira_reception_number, settings.mira_inbound_number)
        if transfer_repository is not None else None
    )
    app.state.operator_sessions = OperatorSessions(BACKEND_DIR / settings.conversation_session_db,
                                                  settings.conversation_session_days * 86400)
    app.state.authorized_recipients = app.state.conversations.recipients
    app.state.call_guard = CallGuard(
        rate_limit_max=settings.call_rate_limit_max,
        rate_limit_window=settings.call_rate_limit_window_seconds,
        recipient_cooldown=settings.recipient_cooldown_seconds,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=DASHBOARD_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "Idempotency-Key", "Authorization", "X-AiraLexo-Request"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = ", ".join(".".join(str(p) for p in e.get("loc", [])[1:]) or "body" for e in exc.errors())
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": f"Invalid request body ({fields}).",
                    "hint": 'Send JSON like {"to": "+919876543210"}.',
                    "outcome_uncertain": False,
                    "retry_after_seconds": None,
                    "events": [],
                }
            },
        )

    app.include_router(router)
    app.include_router(operator_router)
    app.include_router(recipients_router)
    app.include_router(mira_phone_router)
    app.include_router(conversations_router)
    app.include_router(interviews_router)
    app.include_router(mira_router)
    app.include_router(mira_hospital_router)
    app.include_router(mira_voice_router)
    app.include_router(voice_lab_router)
    app.include_router(sana_microphone_router)
    return app


app = create_app()
