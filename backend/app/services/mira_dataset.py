"""Invented directory and schedules for Mira Demo Hospital."""

import sqlite3
from datetime import datetime, time, timedelta, timezone

# Asia/Kolkata is UTC+05:30 throughout the seeded period.
KOLKATA = timezone(timedelta(hours=5, minutes=30), "Asia/Kolkata")

DEPARTMENTS = {
    "cardiology": "Cardiology",
    "dermatology": "Dermatology",
    "orthopaedics": "Orthopaedics",
    "neurology": "Neurology",
    "paediatrics": "Paediatrics",
    "general-medicine": "General Medicine",
    "ent": "ENT",
    "ophthalmology": "Ophthalmology",
}

DOCTORS = (
    ("Ananya Deshmukh", "cardiology", "Preventive Cardiology"),
    ("Rohan Iyer", "cardiology", "Cardiac Rhythm"),
    ("Kavya Menon", "dermatology", "Medical Dermatology"),
    ("Neel Shah", "dermatology", "Paediatric Dermatology"),
    ("Vikram Balan", "orthopaedics", "Sports Orthopaedics"),
    ("Meera Kulkarni", "orthopaedics", "Joint Care"),
    ("Aditi Narang", "neurology", "Headache Medicine"),
    ("Siddharth Pillai", "neurology", "Movement Disorders"),
    ("Diya Rao", "paediatrics", "General Paediatrics"),
    ("Arvind Sethi", "paediatrics", "Adolescent Medicine"),
    ("Nisha Krishnan", "general-medicine", "Internal Medicine"),
    ("Dev Malhotra", "general-medicine", "Preventive Medicine"),
    ("Isha Bhat", "ent", "Audiology and Otology"),
    ("Rahul Das", "ent", "Rhinology"),
    ("Tara Sen", "ophthalmology", "Comprehensive Ophthalmology"),
)

GIVEN_NAMES = ("Aarav", "Maya", "Riya", "Kabir", "Ira", "Ved", "Tanya", "Nikhil", "Asha", "Vihaan")
FAMILY_NAMES = ("Varma", "Sundar", "Raman")


def seed(db: sqlite3.Connection, now: float) -> None:
    day = datetime.fromtimestamp(now, KOLKATA).date()
    db.executemany("INSERT INTO departments VALUES (?, ?)", DEPARTMENTS.items())
    for index, (name, department, specialty) in enumerate(DOCTORS, 1):
        doctor = f"D{index:02d}"
        db.execute("INSERT INTO specializations VALUES (?, ?, ?)", (index, department, specialty))
        db.execute("INSERT INTO doctors VALUES (?, ?, ?, ?)", (doctor, f"Dr {name}", department, index))
        hour = 9 + index % 3
        weekdays = (0, 1, 2, 3, 4, 5) if index % 2 else (0, 1, 2, 3, 4)
        for weekday in weekdays:
            db.execute("INSERT INTO doctor_schedules VALUES (?, ?, ?, ?)",
                       (doctor, weekday, f"{hour:02d}:00", f"{hour + 3:02d}:00"))
        leave = day + timedelta(days=3 + (index - 1) % 4)
        meeting = day + timedelta(days=7 + (index - 1) % 3)
        db.executemany(
            "INSERT INTO doctor_unavailability VALUES (?, ?, ?, ?)",
            ((doctor, datetime.combine(leave, time.min, KOLKATA).isoformat(),
              datetime.combine(leave + timedelta(days=1), time.min, KOLKATA).isoformat(), "Leave"),
             (doctor, datetime.combine(meeting, time(hour + 1), KOLKATA).isoformat(),
              datetime.combine(meeting, time(hour + 2), KOLKATA).isoformat(), "Hospital meeting")),
        )
        for offset in range(30):
            current = day + timedelta(days=offset)
            if current == leave or current.weekday() not in weekdays:
                continue
            for minute in range(0, 180, 30):
                if current == meeting and 60 <= minute < 120:
                    continue
                starts = datetime.combine(current, time(hour), KOLKATA) + timedelta(minutes=minute)
                db.execute("INSERT INTO appointment_slots VALUES (?, ?, ?, ?)",
                           (f"{doctor}-{starts:%Y%m%d-%H%M}", doctor, starts.isoformat(),
                            (starts + timedelta(minutes=30)).isoformat()))
    for index, (family, given) in enumerate(
        ((family, given) for family in FAMILY_NAMES for given in GIVEN_NAMES), 1
    ):
        db.execute("INSERT INTO patients VALUES (?, ?)", (f"P{index:03d}", f"{given} {family}"))
    slots = db.execute(
        "SELECT id FROM appointment_slots WHERE starts_at >= ? ORDER BY starts_at, id LIMIT 12",
        (datetime.fromtimestamp(now + 86400, KOLKATA).isoformat(),),
    ).fetchall()
    for index, slot in enumerate(slots, 1):
        patient = f"P{index:03d}"
        cursor = db.execute(
            "INSERT INTO appointments(patient_id, slot_id, status) VALUES (?, ?, 'booked')",
            (patient, slot["id"]),
        )
        db.execute(
            "INSERT INTO appointment_events(appointment_id, patient_id, operation, new_slot, happened_at) "
            "VALUES (?, ?, 'book', ?, ?)", (cursor.lastrowid, patient, slot["id"], now),
        )
