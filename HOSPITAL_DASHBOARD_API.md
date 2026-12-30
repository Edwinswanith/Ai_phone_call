# Hospital dashboard: backend requirements

For the backend owner (Codex). The dashboard lives in `frontend/hospital.html` and `frontend/src/hospital/` on branch `feature/hospital-dashboard`. It changes no backend files.

## Product decision

Appointment calls are fully automated. Mira books, confirms, reschedules and cancels during the call, and verifies the patient there. The dashboard only shows appointments: do not build staff endpoints that change them.

## Status

| Dashboard page | State | Needs |
|---|---|---|
| Doctor directory and profile | Built | Nothing |
| Home, full calendar, appointment list and details | Built on the P0 endpoints | Nothing |
| Patients, activity | Built on the P1 endpoints | Nothing |
| AI calls, requests for human help | Built on the P2 read endpoints | Nothing |
| Closing a help request, doctor leave | Not started | P2 write endpoints |

Endpoints in use:

- `/api/operator/session`
- Under `/api/mira/simulation`: `GET /catalog`, `/doctors`, `/doctors/{id}`
- Under `/api/mira/hospital`: `GET /calendar`, `/appointments`, `/appointments/{id}`, `/patients`, `/patients/{id}`, `/activity`, `/calls`, `/calls/{id}`, `/assistance-requests`

`GET /me` and `/overview` are available but not used. `Appointment` also includes `appointment_type`, the doctor's specialty. The doctor and activity lists still work but are not in the menu, to keep the dashboard simple. Open pages refresh every 30 seconds.

## 1. Remove SQLite

The product owner requires MongoDB to be the only database. SQLite is still used in these places:

| Location | Current use | Change needed |
|---|---|---|
| `app/main.py` | Falls back to `SqliteMiraRepository` when `MIRA_MONGODB_URI` is empty | Remove the fallback. Return 503 `mira_database_unavailable` |
| `services/mira_mongodb.py` | Imports `demo.sqlite3` on first start; builds seed data in an in-memory SQLite database; borrows `_code_digest`, `_patient`, `_slot_label` and `_readback` from the SQLite class | Move the shared helpers to a neutral module, generate seed documents directly, drop the import |
| `services/mira_appointments.py`, `mira_dataset.py`, `mira_schema.sql` | SQLite repository, seed and schema | Remove after moving `MiraError`, the constants and the helpers |
| `services/operator_sessions.py` | Sign-in sessions | Move to MongoDB. Existing sessions may be dropped, so users sign in again |
| `services/authorized_recipients.py` | Authorized recipients, opt-outs and recording consent for phone calls | Move to MongoDB **with a verified data migration** |
| `api/conversations.py`, `api/interviews.py`, `services/call_service.py`, `voice/pipeline.py` | SQLite references or `sqlite3.Error` handling | Handle MongoDB errors and still refuse the call when a check fails |
| Tests, including `test_mira_*`, `test_operator_auth`, `test_authorized_recipients` | Run on SQLite | Run on an isolated MongoDB test database that supports transactions |

Two cautions:

- **Do not delete the recipients database before its migration is verified.** It holds opt-outs. Losing them could allow calls to people who asked not to be called.
- **Do the Mira part first.** Sessions and recipients also serve Arjun, so they should be a separate change.

## 2. Rules for the new endpoints

Prefix: `/api/mira/hospital`.

- **Sign-in:** require the existing operator dependency and dashboard origin check on every route.
- **Times:** slot times are ISO 8601 with `+05:30`. Event times are Unix seconds, as today. `date`, `from` and `to` are IST dates, and ranges include both ends.
- **Errors:** `{"detail": {"code": "...", "message": "..."}}`. Keep the existing codes: `slot_unavailable`, `appointment_changed`, `appointment_unavailable`, `patient_schedule_conflict`, `database_busy`, `mira_database_unavailable`.
- **Lists:** `cursor` is opaque, `limit` defaults to 50 with a maximum of 100, and the response is `{items, next_cursor, total}`.
- **Changes (P2 only):** require an `Idempotency-Key` header (UUID). The same key and body returns the original result. The same key with a different body returns 409 `idempotency_conflict`.

### Shared types

```ts
type Status = 'booked' | 'confirmed' | 'cancelled'   // the dashboard labels 'booked' as "Pending confirmation"
type Appointment = {
  id: number; version: number; status: Status
  patient: { id: string; name: string }
  doctor: { id: string; name: string; department_id: string; department: string }
  slot_id: string; starts_at: string; ends_at: string
}
type AppointmentEvent = {
  id: number; appointment_id: number; operation: 'book' | 'reschedule' | 'cancel' | 'confirm_existing'
  source: 'staff' | 'mira'; actor: string | null
  old_starts_at: string | null; new_starts_at: string | null; happened_at: number
}
type Unavailability = { id: string; doctor_id: string; starts_at: string; ends_at: string; reason: string }
```

## 3. P0: reading the hospital (implemented)

**`GET /me`** → `{ user_id, name, role, permissions: string[], storage: 'mongodb' }`

Until staff accounts exist, return the shared operator with `role: 'operator'`.

**`GET /overview?date=`**

```ts
{
  date: string; as_of: number
  slots: { total: number; available: number; occupied: number; blocked: number; elapsed: number }
  appointments: { total: number; booked: number; confirmed: number; cancelled: number }
  doctors: { id: string; name: string; state: 'available' | 'full' | 'on_leave' | 'not_working'; next_available_at: string | null }[]
}
```

- Appointments count toward the day of their slot.
- Slot counts add up to `total`. Precedence is occupied, blocked, elapsed, available.
- `occupied` equals `booked + confirmed`.

**`GET /calendar?from=&to=&department=&doctor_id=`** (7 days maximum)

```ts
{
  as_of: number
  doctors: { id: string; name: string; department_id: string; specialization: string
             working_hours: { weekday: number; opens: string; closes: string }[] }[]
  slots: { id: string; doctor_id: string; starts_at: string; ends_at: string
           state: 'available' | 'occupied' | 'blocked' | 'elapsed'; appointment: Appointment | null }[]
  unavailability: Unavailability[]
}
```

Return `unavailability` even where no slots exist. The current seed creates no slots during leave or meetings.

**`GET /appointments?q=&status=&department=&doctor_id=&patient_id=&from=&to=&cursor=&limit=`** → a list of `Appointment`, ordered by start time. `q` matches patient name, patient ID or appointment ID.

**`GET /appointments/{id}`** → `Appointment & { history: AppointmentEvent[] }`

## 4. P1: patients and activity (read-only, implemented)

- **`GET /patients?q=&cursor=&limit=`** → a list of `{ id, name, phone_number: string | null, booking_status: 'booked' | 'confirmed' | 'past' | 'none', appointment_type: string | null, next_appointment_at: string | null }`. `q` matches name, ID or phone digits
- **`GET /patients/{id}`** → the same fields plus `{ last_verified_at: number | null, upcoming: Appointment[], past: Appointment[] }`
- **`GET /activity?cursor=&limit=`** → a list of `AppointmentEvent & { patient: {id, name}, doctor: {id, name} }`, newest first

`last_verified_at` must come from a successful verification event. Verification belongs to one session, not permanently to the patient.

## 5. P2: AI receptionist and doctor leave

The three `GET` endpoints are implemented. The `POST` and `DELETE` endpoints are not.

- **`GET /calls?mode=&status=&from=&to=&cursor=&limit=`** → a list of:

```ts
type Call = {
  id: string; mode: 'text' | 'voice'; status: 'active' | 'ended' | 'expired'
  opened_at: number; ended_at: number | null; duration_seconds: number | null
  patient: { id: string; name: string } | null
  outcome: 'booked' | 'rescheduled' | 'cancelled' | 'confirmed' | 'assistance' | 'no_change' | null
  assistance_reason: string | null
}
```

- **`GET /calls/{id}`** → `Call & { events: {tool, outcome, happened_at}[], appointment_ids: number[] }`
- **`GET /assistance-requests?status=open|resolved`** → a list of `{ id, call_id, reason, requested_at, resolved_at, resolved_by, note }`
- **`POST /assistance-requests/{id}/resolve`** with `{note}`
- **`POST /doctors/{id}/unavailability`** with `{starts_at, ends_at, reason}` → 201 `Unavailability`, or 409 `appointments_affected` with the affected appointment IDs in `detail.appointment_ids`
- **`DELETE /unavailability/{id}`** → 204

Return `null` for the duration of an expired session with no end time. Transcripts and response-time metrics aren't stored today and aren't requested here.

## 6. Risks to fix

1. **Reset erases shared data.** `POST /api/mira/simulation/reset` deletes every Mira collection in the configured database, including patients and appointments. It must be impossible against the dashboard's database.
2. **Slots run out.** They are seeded for 30 days and nothing creates more.
3. **Production access.** Mira routes work only from localhost in development or test mode. Staff accounts and a production access rule are needed before real patient data.

4. **Requests for human help reach nobody.** `transfer_to_receptionist` only records a `simulated_` outcome, including for possible emergencies. The dashboard says so. A real transfer or alert is needed before real patients call.

## 7. Local setup

The running backend accepts dashboards only on port 5173 and returns 403 for port 5180. To run both frontends side by side, start the backend with:

```powershell
$env:DASHBOARD_ORIGINS = 'http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5180'
```
