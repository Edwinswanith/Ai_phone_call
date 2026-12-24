# Mira Demo Hospital

Mira is a local text simulator for an incoming hospital appointment call. It uses fictional data, simulated verification, IST appointment times, and recording off. The backend binds the agent when the simulation starts. Arjun keeps its existing routes, voice pipeline, prompts, and interview state.

## Run locally

Start the local backend with the existing Python environment. The following commands use a virtual environment in the checkout. If necessary, create it with `python -m venv .venv` and install `requirements-dev.txt` from the backend directory.

```powershell
Set-Location D:\Ai_Calling\github-main\backend
$env:APP_ENV = 'development'
$env:LIVE_CALLS_ENABLED = 'false'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Use another PowerShell window for Vite.

```powershell
Set-Location D:\Ai_Calling\github-main\frontend
npm run dev -- --host 127.0.0.1
```

Open [Mira Hospital](http://127.0.0.1:5173/?view=mira) and sign in with the existing conversation operator token. Use the direct Mira URL for a provider-free dashboard session.

1. Start a simulated incoming call and select a fictional patient.
2. Send a verification code, read it in the simulated inbox, and enter it in the verification field.
3. Find a doctor and select a slot to propose a booking. For an existing appointment, propose a reschedule, cancellation, or confirmation from the appointment list.
4. Read the exact proposal, acknowledge the readback, then send a patient response such as “Yes, please.” Review the operation result and appointment history.
5. End the simulation before using **Reset fictional data**. Reset also checks for active simulations in other tabs.

## Data and authorization

The SQLite database is created lazily under the configured recording directory in `mira-simulation.local/demo.sqlite3`. It has its own schema and sits outside the dated folders used for call recordings. Seeding creates eight departments, 15 doctors and specializations, 30 fictional patients, doctor working hours and unavailable periods, 30 calendar days of schedules, and 12 pre-existing appointments with history. Reset reseeds the next 30 days from the current date.

| Tables | Purpose |
|---|---|
| `departments`, `specializations`, `doctors` | Directory and specialty search |
| `doctor_schedules`, `doctor_unavailability`, `appointment_slots` | Weekly hours, leave and meeting exclusions, concrete slots |
| `patients`, `verification_challenges`, `simulation_inbox` | Fictional patient registry, expiring challenges, separate local code inbox |
| `mira_sessions`, `appointment_proposals` | Operator-scoped simulated calls, exact readback, expiry, and playback generation |
| `appointments`, `appointment_events`, `mira_tool_events` | Appointment state, change history, and tool outcome codes |

The doctor directory and free slots are available before patient verification. Appointment records and changes are scoped to the verified patient. The operator-only fictional fixture list contains names and demo IDs. Codes go through the dedicated verification endpoint and stay out of the conversation service and tool history. The simulated text readback expires after two minutes. A correction, decline, or handoff revokes the proposal. An unclear reply requires a fresh acknowledgment. Confirmation validates the exact generation and appointment version under a SQLite write transaction. A unique active slot index prevents double booking. Committing a proposal stores its result for retries, and a failed reschedule keeps the old appointment.

## API and tool contracts

All routes use `/api/mira/simulation` and require a local operator.

| Method and route | Operation |
|---|---|
| `GET /configuration`, `GET /catalog` | Agent metadata and machine-readable tool schemas, departments, specialties |
| `GET /doctors`, `GET /doctors/{id}`, `GET /slots` | Find doctors and read available slots |
| `GET /patients` | Operator-only fictional names and lookup IDs |
| `POST /sessions`, `GET /sessions/{id}`, `DELETE /sessions/{id}` | Start, inspect, and end a simulation |
| `POST /sessions/{id}/verification`, `GET /sessions/{id}/inbox`, `POST /sessions/{id}/verification/verify` | Simulated verification |
| `GET /sessions/{id}/appointments`, `GET /sessions/{id}/history` | Verified patient records |
| `POST /sessions/{id}/proposals`, `POST /sessions/{id}/proposals/{proposal}/readback?generation=N` | Prepare and acknowledge the readback |
| `POST /sessions/{id}/messages`, `POST /sessions/{id}/handoff` | Patient text and simulated escalation or handoff |
| `POST /reset` | Reset the isolated dataset when no simulation is active |

Tool contracts distinguish directory reads, verified patient operations, and trusted simulator actions. The confirmation contracts describe the operation and result. Only the patient-turn handler can approve a proposal, after receipt of an explicit matching reply and readback acknowledgment. The next phase can register only the model-appropriate contracts and supply verification and confirmation context from the backend.

## Verify

```powershell
Set-Location D:\Ai_Calling\github-main\backend
.\.venv\Scripts\python.exe -m pytest -q tests/test_mira_simulation.py
.\.venv\Scripts\python.exe -m pytest -q
Set-Location ..\frontend
npm run lint
npm run build
```

Phase 2 uses targeted text routing and conservative appointment confirmation. Live inbound telephony, Gemini function execution, voice and playback events, new-patient registration, a real verification channel, and a staffed transfer are future integration work. No real patient data should be entered into the simulator.
