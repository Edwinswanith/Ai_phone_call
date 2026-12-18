"""Provider-neutral telephony abstraction.

Business logic (``app.services.call_service``) depends only on this module,
so Plivo can later be swapped for Vobiz, Exotel, etc. by adding an adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class OutboundCallRequest:
    to_number: str
    from_number: str
    answer_url: str
    answer_method: str = "GET"
    ring_url: str | None = None
    hangup_url: str | None = None
    time_limit: int | None = None
    ring_timeout: int | None = None


@dataclass(frozen=True)
class OutboundCallAccepted:
    """The provider *accepted the request* to place the call.

    This does NOT mean the recipient's phone rang or that anyone answered.
    """

    provider: str
    request_id: str
    api_id: str | None = None
    provider_message: str | None = None


class VerificationState(str, Enum):
    NOT_CHECKED = "not_checked"
    VERIFIED = "verified"
    AUTH_FAILED = "auth_failed"
    UNREACHABLE = "unreachable"
    ERROR = "error"


@dataclass
class ConnectionCheck:
    state: VerificationState
    detail: str
    info: dict[str, str] = field(default_factory=dict)


class TelephonyError(Exception):
    """Base class for telephony failures.

    ``outcome_uncertain`` is True when the provider *may* have placed the call
    (e.g. a timeout after the request was sent). Such requests must never be
    retried automatically.
    """

    code = "provider_error"
    outcome_uncertain = False

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.provider_status_code = status_code


class ProviderAuthError(TelephonyError):
    code = "provider_auth_failed"


class ProviderRejectedError(TelephonyError):
    """Provider refused the request (4xx other than auth). Call not placed."""

    code = "provider_rejected"


class ProviderUnreachableError(TelephonyError):
    """Connection to the provider could not be opened. Call not placed."""

    code = "provider_unreachable"


class ProviderTimeoutError(TelephonyError):
    code = "provider_timeout"
    outcome_uncertain = True


class ProviderUnavailableError(TelephonyError):
    """Network error / 5xx. The call may or may not have been placed."""

    code = "provider_unavailable"
    outcome_uncertain = True


class TelephonyProvider(ABC):
    name: str

    @abstractmethod
    async def place_call(self, request: OutboundCallRequest) -> OutboundCallAccepted:
        """Submit exactly one outbound call request. Must never retry."""

    @abstractmethod
    async def check_connection(self) -> ConnectionCheck:
        """Perform a read-only credential check against the provider."""
