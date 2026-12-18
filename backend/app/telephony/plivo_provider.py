"""Plivo Voice adapter using Plivo's documented REST API.

Docs:
  Create a call:   POST https://api.plivo.com/v1/Account/{auth_id}/Call/
                   https://www.plivo.com/docs/voice/api/calls
  Account details: GET  https://api.plivo.com/v1/Account/{auth_id}/
                   https://plivo.com/docs/account/api/account

Why httpx and not the ``plivo`` SDK: plivo-python 4.x automatically re-sends
call-creation requests to fallback hosts when it receives a 5xx response
(see ``plivo/rest/client.py``, ``voice_retry_count``). A 5xx does not prove the
call was not placed, so that behaviour could dial the recipient twice. This
adapter sends exactly one request and reports uncertain outcomes instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.telephony.base import (
    ConnectionCheck,
    OutboundCallAccepted,
    OutboundCallRequest,
    ProviderAuthError,
    ProviderRejectedError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ProviderUnreachableError,
    TelephonyProvider,
    VerificationState,
)

PLIVO_API_BASE = "https://api.plivo.com/v1"


@dataclass(frozen=True)
class PlivoHangup:
    call_uuid: str | None = None
    code: int | None = None
    name: str | None = None

    @classmethod
    def from_fields(cls, call_uuid: str, code: object, name: object) -> PlivoHangup:
        digits = str(code)
        safe_name = name if isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9 (),./_+-]{1,100}", name) else None
        return cls(call_uuid, int(digits) if re.fullmatch(r"[0-9]{4}", digits) else None, safe_name)

    def failure_message(self) -> str:
        if self.name and self.code:
            return f"Plivo ended the call before audio connected. {self.name} ({self.code})."
        return "The call ended before the Plivo media stream connected."


def _plivo_error_message(response: httpx.Response) -> str:
    try:
        body: Any = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, str) and err:
            return err
        if isinstance(err, dict) and err:
            return "; ".join(f"{k}: {v}" for k, v in err.items())
        msg = body.get("message")
        if isinstance(msg, str) and msg:
            return msg
    return f"HTTP {response.status_code}"


class PlivoProvider(TelephonyProvider):
    name = "plivo"

    def __init__(
        self,
        auth_id: str,
        auth_token: str,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._auth_id = auth_id
        self._auth_token = auth_token
        self._timeout = timeout_seconds
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=PLIVO_API_BASE,
            auth=(self._auth_id, self._auth_token),
            timeout=self._timeout,
            transport=self._transport,
            headers={"User-Agent": "airalexo-voice-ai/0.1"},
        )

    async def place_call(self, request: OutboundCallRequest) -> OutboundCallAccepted:
        payload = {
            "from": request.from_number,
            "to": request.to_number,
            "answer_url": request.answer_url,
            "answer_method": request.answer_method,
        }
        if request.ring_url:
            payload.update(ring_url=request.ring_url, ring_method="POST")
        if request.hangup_url:
            payload.update(hangup_url=request.hangup_url, hangup_method="POST")
        if request.time_limit is not None:
            payload["time_limit"] = request.time_limit
        if request.ring_timeout is not None:
            payload["ring_timeout"] = request.ring_timeout
        path = f"/Account/{self._auth_id}/Call/"
        try:
            async with self._client() as client:
                response = await client.post(path, json=payload)
        except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
            # The connection was never established, so the request never
            # reached Plivo: the call was definitely not placed.
            raise ProviderUnreachableError(
                f"Could not connect to Plivo ({type(exc).__name__}). The call was not placed."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Plivo did not respond in time. The call may or may not have been placed."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"Network error talking to Plivo ({type(exc).__name__}). "
                "The call may or may not have been placed."
            ) from exc

        status = response.status_code
        if status in (401, 403):
            raise ProviderAuthError(
                f"Plivo rejected the credentials: {_plivo_error_message(response)}",
                status_code=status,
            )
        if 400 <= status < 500:
            raise ProviderRejectedError(
                f"Plivo rejected the call request: {_plivo_error_message(response)}",
                status_code=status,
            )
        if status >= 500:
            raise ProviderUnavailableError(
                f"Plivo returned a server error (HTTP {status}). "
                "The call may or may not have been placed.",
                status_code=status,
            )

        try:
            body = response.json()
        except ValueError:
            body = {}
        request_uuid = body.get("request_uuid") if isinstance(body, dict) else None
        if isinstance(request_uuid, list):  # multi-destination form; we only send one
            request_uuid = request_uuid[0] if request_uuid else None
        if not request_uuid:
            raise ProviderUnavailableError(
                f"Plivo returned HTTP {status} without a request_uuid. "
                "The call may or may not have been placed.",
                status_code=status,
            )
        return OutboundCallAccepted(
            provider=self.name,
            request_id=str(request_uuid),
            api_id=body.get("api_id"),
            provider_message=body.get("message"),
        )

    async def hang_up(self, call_uuid: str | None, request_id: str | None = None) -> bool:
        """End the call, live or still ringing. True only once Plivo shows the call is gone.

        Plivo's hang-up (``DELETE /Call/{uuid}/``) covers answered calls; a call
        that is still ringing is cancelled with ``DELETE /Request/{request_uuid}/``.
        A 404 from both means neither exists, so the call record must show an
        end time before the call is reported as ended.
        """
        targets = [(kind, identity) for kind, identity in (("Call", call_uuid), ("Request", request_id)) if identity]
        if not targets:
            return False
        async with self._client() as client:
            for kind, identity in targets:
                response = await client.delete(f"/Account/{self._auth_id}/{kind}/{identity}/")
                if response.status_code == 204:
                    return True
                if response.status_code != 404:
                    return False
        return await self.completed_call(call_uuid or request_id) is not None

    async def completed_call(self, call_uuid: str) -> PlivoHangup | None:
        async with self._client() as client:
            response = await client.get(f"/Account/{self._auth_id}/Call/{call_uuid}/")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        body = response.json()
        if isinstance(body, dict) and body.get("call_uuid") == call_uuid and body.get("end_time"):
            return PlivoHangup.from_fields(call_uuid, body.get("hangup_cause_code"), body.get("hangup_cause_name"))
        return None

    async def has_live_or_queued_calls(self) -> bool:
        async with self._client() as client:
            async def ids(status: str) -> list:
                response = await client.get(f"/Account/{self._auth_id}/Call/", params={"status": status})
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict) or not isinstance(body.get("calls"), list):
                    raise ValueError("Plivo did not return a call list")
                return body["calls"]

            if await ids("queued"):
                return True
            return bool(await ids("live"))

    async def check_connection(self) -> ConnectionCheck:
        path = f"/Account/{self._auth_id}/"
        try:
            async with self._client() as client:
                response = await client.get(path)
        except httpx.TimeoutException:
            return ConnectionCheck(VerificationState.UNREACHABLE, "Timed out contacting Plivo.")
        except httpx.HTTPError as exc:
            return ConnectionCheck(
                VerificationState.UNREACHABLE, f"Could not reach Plivo ({type(exc).__name__})."
            )
        if response.status_code in (401, 403):
            return ConnectionCheck(
                VerificationState.AUTH_FAILED,
                f"Plivo rejected the credentials (HTTP {response.status_code}).",
            )
        if response.status_code != 200:
            return ConnectionCheck(
                VerificationState.ERROR,
                f"Unexpected Plivo response (HTTP {response.status_code}): "
                f"{_plivo_error_message(response)}",
            )
        try:
            body = response.json()
        except ValueError:
            body = {}
        info: dict[str, str] = {}
        account_type = body.get("account_type") if isinstance(body, dict) else None
        if account_type:
            info["account_type"] = str(account_type)
        return ConnectionCheck(VerificationState.VERIFIED, "Plivo credentials verified.", info)
