CREATE TABLE IF NOT EXISTS departments (
    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS specializations (
    id INTEGER PRIMARY KEY, department_id TEXT NOT NULL REFERENCES departments(id),
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS doctors (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, department_id TEXT NOT NULL REFERENCES departments(id),
    specialization_id INTEGER NOT NULL REFERENCES specializations(id)
);
CREATE TABLE IF NOT EXISTS doctor_schedules (
    doctor_id TEXT NOT NULL REFERENCES doctors(id), weekday INTEGER NOT NULL CHECK (weekday BETWEEN 0 AND 6),
    opens TEXT NOT NULL, closes TEXT NOT NULL CHECK (closes > opens),
    PRIMARY KEY (doctor_id, weekday)
);
CREATE TABLE IF NOT EXISTS doctor_unavailability (
    doctor_id TEXT NOT NULL REFERENCES doctors(id), starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL CHECK (ends_at > starts_at), reason TEXT NOT NULL,
    PRIMARY KEY (doctor_id, starts_at)
);
CREATE TABLE IF NOT EXISTS appointment_slots (
    id TEXT PRIMARY KEY, doctor_id TEXT NOT NULL REFERENCES doctors(id), starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL CHECK (ends_at > starts_at), UNIQUE (doctor_id, starts_at)
);
CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY, name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mira_sessions (
    id TEXT PRIMARY KEY, agent_id TEXT NOT NULL CHECK (agent_id = 'mira'), owner TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'text' CHECK (mode IN ('text', 'voice')),
    opened_at REAL NOT NULL, expires_at REAL NOT NULL, closed_at REAL,
    verified_patient TEXT REFERENCES patients(id), generation INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS verification_challenges (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE REFERENCES mira_sessions(id) ON DELETE CASCADE,
    patient_id TEXT NOT NULL REFERENCES patients(id), code_digest TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
    consumed_at REAL
);
CREATE TABLE IF NOT EXISTS simulation_inbox (
    challenge_id TEXT PRIMARY KEY REFERENCES verification_challenges(id) ON DELETE CASCADE,
    code TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL REFERENCES patients(id),
    slot_id TEXT NOT NULL REFERENCES appointment_slots(id),
    status TEXT NOT NULL CHECK (status IN ('booked', 'confirmed', 'cancelled')),
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_booking_per_slot ON appointments(slot_id)
WHERE status IN ('booked', 'confirmed');
CREATE INDEX IF NOT EXISTS patient_appointments ON appointments(patient_id, id);
CREATE TABLE IF NOT EXISTS appointment_proposals (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES mira_sessions(id) ON DELETE CASCADE,
    patient_id TEXT NOT NULL REFERENCES patients(id),
    operation TEXT NOT NULL CHECK (operation IN ('book', 'reschedule', 'cancel', 'confirm_existing')),
    appointment_id INTEGER REFERENCES appointments(id), appointment_version INTEGER,
    old_slot TEXT REFERENCES appointment_slots(id), slot_id TEXT NOT NULL REFERENCES appointment_slots(id),
    generation INTEGER NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL,
    acknowledged_at REAL, revoked_at REAL, result TEXT,
    UNIQUE (session_id, generation),
    CHECK ((operation = 'book' AND appointment_id IS NULL AND appointment_version IS NULL AND old_slot IS NULL)
           OR (operation <> 'book' AND appointment_id IS NOT NULL AND appointment_version IS NOT NULL AND old_slot IS NOT NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending_proposal ON appointment_proposals(session_id)
WHERE result IS NULL AND revoked_at IS NULL;
CREATE TABLE IF NOT EXISTS appointment_events (
    id INTEGER PRIMARY KEY, appointment_id INTEGER NOT NULL REFERENCES appointments(id),
    patient_id TEXT NOT NULL REFERENCES patients(id), proposal_id TEXT UNIQUE REFERENCES appointment_proposals(id),
    operation TEXT NOT NULL, old_slot TEXT REFERENCES appointment_slots(id),
    new_slot TEXT REFERENCES appointment_slots(id), happened_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS patient_appointment_events ON appointment_events(patient_id, id);
CREATE TABLE IF NOT EXISTS mira_tool_events (
    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES mira_sessions(id) ON DELETE CASCADE,
    tool TEXT NOT NULL, outcome TEXT NOT NULL, happened_at REAL NOT NULL
);
