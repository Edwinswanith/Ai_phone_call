# AiraLexo Voice AI: Phase 1

The app also includes an opt-in [Phase 2 AI Conversation mode](PHASE2.md). The Phase 1 setup and Basic Telephone Test below remain available.

A standalone outbound voice-calling test console. Phase 1 places **one** outbound call through the
**Plivo Voice API** to an allowlisted test number. When the call is answered, Plivo plays its
**standard sample greeting** with `<Speak>`:

> "Congratulations! You've made your first outbound call!"

That greeting comes from Plivo's official sample answer XML
(`https://s3.amazonaws.com/static.plivo.com/answer.xml`). It is **not** AI-generated and **not**
configurable in this phase. Deepgram STT and TTS and Gemini power the separate AI Conversation mode.

---

## Architecture

```
frontend/ (React + TS + Vite + Tailwind + shadcn/ui)  ──/api (Vite dev proxy)──▶  backend/ (FastAPI)
                                                                                     │
   routes.py ──▶ services/call_service.py (safety gates, duplicate guard, rate limit)
                     │
                     ▼
              telephony/base.py  (TelephonyProvider interface, provider-neutral errors)
                     │
                     ▼
              telephony/plivo_provider.py  ──HTTPS──▶  POST https://api.plivo.com/v1/Account/{auth_id}/Call/
```

* **The provider abstraction** (`TelephonyProvider`) keeps Plivo-specific code in one adapter. To add
  Vobiz or Exotel later, write another adapter and select it in `app/telephony/__init__.py`.
* **Plivo is called through its documented REST API with `httpx`, not the `plivo` SDK.** The
  plivo-python 4.x SDK automatically resends call-creation requests to fallback hosts when it gets a
  5xx response. A 5xx does not prove the call wasn't placed, so the SDK could dial the recipient
  twice. This adapter sends exactly one request and reports uncertain outcomes instead.
* **Credentials stay on the backend.** They are loaded into `SecretStr` and never returned by the
  API or written to logs. The browser only sees masked values.

### Calling safety

| Rule | Behaviour |
|---|---|
| Live calls off by default | `LIVE_CALLS_ENABLED=false` returns `403 live_calls_disabled` |
| Allowlist only | The recipient must be in the Authorized Recipients registry, otherwise the backend returns `403 recipient_not_allowlisted`. An empty registry blocks every call |
| E.164 only | `^\+[1-9]\d{7,14}$`, otherwise `422 invalid_phone_number` |
| Single recipient | `to` is one string. Lists and Plivo's `<` multi-destination syntax are rejected |
| Duplicate clicks | A fresh `Idempotency-Key` per click, a per-number in-flight lock, and a 60 s per-number cooldown, otherwise `409 duplicate_request`. The UI also disables the button synchronously |
| Rate limit | At most 3 provider requests per 10 minutes per backend process, otherwise `429 rate_limited` |
| No automatic retries | A timeout or 5xx returns `outcome_uncertain: true` and starts the cooldown. Nothing is resent |
| Acceptance vs answer | Success means **Plivo accepted the request** (`request_uuid`). Phase 1 does **not** track ringing or answering. Confirm on the handset or in Plivo console Call Logs |

---

## Prerequisites (Windows)

* Python 3.11+ (tested with 3.12.10)
* Node.js 20.19+ (tested with 20.19.6) and npm
* A Plivo account. To call **Indian (+91)** numbers, Plivo's docs require:
  * an **India data-region** Plivo organization ("Indian phone numbers are only available to India data region organizations"),
  * completed **KYC** (GST Certificate, Certificate of Incorporation or Udyam Registration; Business PAN alone is not accepted),
  * a **Plivo-rented Indian number** as the caller ID (`PLIVO_FROM_NUMBER`) with its compliance application in `accepted` status.

  Sources: <https://www.plivo.com/docs/voice/concepts/india-calling>,
  <https://www.plivo.com/docs/numbers/rent-india-numbers>, <https://www.plivo.com/docs/voice/api/calls>.
  Plivo also states that "Only businesses registered in India" can make domestic calls within India, and that cold calling is prohibited.

---

## Setup (PowerShell)

### 1. Backend

```powershell
cd D:\Ai_Calling\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

These commands call `.venv\Scripts\python.exe` directly, so you never need `Activate.ps1` (it is
often blocked by PowerShell's execution policy).

### 2. Configure `backend\.env`

| Variable | Example | Notes |
|---|---|---|
| `APP_ENV` | `development` | Display only |
| `LIVE_CALLS_ENABLED` | `false` | Set to `true` **only** when you are ready to place the first call |
| `TEST_CALL_ALLOWLIST` | `+919876543210` | Comma-separated Indian mobile numbers in E.164 format. Imported once when the recipient registry is created |
| `PLIVO_AUTH_ID` | `MAxxxxxxxxxxxxxxxxxx` | Plivo console → Overview |
| `PLIVO_AUTH_TOKEN` | `••••` | Plivo console → Overview |
| `PLIVO_FROM_NUMBER` | `+9180xxxxxxxx` | A voice-enabled number rented on your Plivo account, E.164 |
| `DEEPGRAM_API_KEY` | | Optional in Phase 1 (status check only) |
| `GEMINI_API_KEY` | | Optional in Phase 1 (status check only) |

`.env` is listed in `.gitignore`. Never commit it. Restart the backend after you edit it.

### 3. Frontend

```powershell
cd D:\Ai_Calling\frontend
npm install
```

The frontend has **no** environment variables and never sees credentials. It calls `/api`, which
the Vite dev server proxies to `http://127.0.0.1:8000`.

---

## Run

Terminal 1, the backend:

```powershell
cd D:\Ai_Calling\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Terminal 2, the frontend:

```powershell
cd D:\Ai_Calling\frontend
npm run dev
```

Open <http://localhost:5173>. Interactive API docs are at <http://127.0.0.1:8000/docs>.

## Tests and build

```powershell
cd D:\Ai_Calling\backend
.\.venv\Scripts\python.exe -m pytest -v

cd D:\Ai_Calling\frontend
npm run build
```

All backend tests use mocked HTTP transports. A test fixture also blocks every real HTTP transport,
so the test suite cannot place a call or contact any provider.

---

## Making the first test call

1. Fill in the Plivo values in `backend\.env`. To seed a new installation, add consented Indian test numbers to `TEST_CALL_ALLOWLIST`. Manage later additions and removals under **AI Conversation → Authorized Recipients**. Leave `LIVE_CALLS_ENABLED=false` for now.
2. Start both servers and open the dashboard. Click **Verify connections**. The Plivo card should
   show **Connected**. This is a read-only `GET /v1/Account/{auth_id}/` request and places no call.
   * **Auth failed**: re-check `PLIVO_AUTH_ID` and `PLIVO_AUTH_TOKEN`.
3. Check the safety strip. The allowlist should show your masked number.
4. Set `LIVE_CALLS_ENABLED=true` in `backend\.env`. The `--reload` flag does **not** watch `.env`,
   so stop the backend (Ctrl+C) and start it again.
5. Reload the dashboard. Enter the 10-digit mobile number after the fixed `+91` prefix, tick the
   authorization checkbox, then click **Place test call** **once**.
6. Read the result:
   * **Request accepted**: Plivo returned a `request_uuid`, shown as the *Provider request ID*.
     Your phone should ring within a few seconds. Answer it and you should hear the standard greeting.
     The app does **not** confirm ringing or answering. Check the handset, or look up the request in
     Plivo console → Voice → Call Logs.
   * **Not placed**: the error message and hint explain why. Common causes:
     `provider_rejected` with "from parameter is invalid … not associated with your account" means
     the India caller ID or KYC requirements above are not met.
   * **Outcome uncertain** (timeout or Plivo 5xx): **do not retry**. Check your phone and Plivo's
     Call Logs first. The number is locked for 60 s.
7. Set `LIVE_CALLS_ENABLED=false` again when you finish testing.

### Without the dashboard (PowerShell)

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod "http://127.0.0.1:8000/api/providers/status?verify=true" | ConvertTo-Json -Depth 5

# Places a REAL call if LIVE_CALLS_ENABLED=true and the number is allowlisted.
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/calls/test `
  -ContentType "application/json" `
  -Headers @{ "Idempotency-Key" = [guid]::NewGuid().ToString() } `
  -Body '{"to": "+919876543210"}'
```

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness, environment, phase, live-calls flag |
| GET | `/api/providers/status?verify=false` | Configuration status from environment variables (no network calls) |
| GET | `/api/providers/status?verify=true` | Same, plus read-only Plivo and Gemini checks when configured |
| POST | `/api/calls/test` | Body `{"to": "+91…"}`, header `Idempotency-Key`. Places one call |

Read-only verification endpoints:

| Provider | Request |
|---|---|
| Plivo | `GET https://api.plivo.com/v1/Account/{auth_id}/` (HTTP Basic auth) |
| Gemini | `GET https://generativelanguage.googleapis.com/v1beta/models` with `x-goog-api-key` |

A restricted (scoped) key that is valid but lacks permission for the check endpoint is reported as
**Auth failed (HTTP 401/403)**. The message says so.

Error responses always look like this:

```json
{"error": {"code": "…", "message": "…", "hint": "…", "outcome_uncertain": false,
           "retry_after_seconds": null, "events": [ … ]}}
```

| Code | HTTP | Call placed? |
|---|---|---|
| `missing_idempotency_key` | 400 | No |
| `invalid_phone_number`, `invalid_request` | 422 | No |
| `live_calls_disabled`, `recipient_not_allowlisted` | 403 | No |
| `duplicate_request` | 409 | No |
| `rate_limited` | 429 | No |
| `provider_not_configured` | 503 | No |
| `provider_auth_failed`, `provider_rejected`, `provider_unreachable` | 502 | No |
| `provider_timeout` | 504 | **Unknown**: do not retry |
| `provider_unavailable` (Plivo 5xx) | 502 | **Unknown**: do not retry |

---

## Project structure

```
backend/
  app/
    main.py                  FastAPI app factory, CORS, validation error format
    config.py                Settings from backend/.env (secrets as SecretStr), sample answer URL
    schemas.py               Request/response models
    api/routes.py            /api/health, /api/providers/status, /api/calls/test
    services/call_service.py Safety gates and the single provider request
    services/safety.py       Idempotency, in-flight lock, cooldown, rate limit (in-memory)
    services/phone.py        E.164 validation and masking
    services/provider_status.py  Config status and read-only credential checks
    telephony/base.py        TelephonyProvider interface and errors
    telephony/plivo_provider.py  Plivo REST adapter
    telephony/__init__.py    Provider factory
  tests/                     pytest suite (mocked HTTP, real network blocked)
  .env.example
frontend/
  src/App.tsx                Page state and orchestration
  src/lib/api.ts             Typed backend client
  src/components/            Header, safety strip, provider cards, call form, status panel, log
  src/components/ui/         shadcn/ui primitives (components.json is set up for `npx shadcn add`)
```

## Known limitations (Phase 1)

* Ringing and answering are not tracked. That would need Plivo `ring_url`/`hangup_url` callbacks to a
  publicly reachable URL (for example a tunnel), which is planned for a later phase.
* The duplicate guard and rate-limit state live in memory, are per process, and reset on restart.
  Run a single uvicorn worker.
* Custom greetings, real-time conversation, recording and transcripts are available in AI Conversation mode.
