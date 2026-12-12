import sqlite3
from pathlib import Path

DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "patient_records.db"
)

SYNTHETIC_LABEL = (
    "SYNTHETIC DEMO — NOT A REAL CLINICAL RECORD."
)

DEMO_PATIENTS = [
    {
        "patient_id": "DEMO001",
        "name": "Demo Patient One",
        "age": 45,
        "sex": "Female",
    },
    {
        "patient_id": "DEMO002",
        "name": "Demo Patient Two",
        "age": 61,
        "sex": "Male",
    },
]

DEMO_NOTES = [
    {
        "patient_id": "DEMO001",
        "note_date": "2026-10-10 09:00:00",
        "note_type": "Initial Consultation",
        "note_text": (
            f"{SYNTHETIC_LABEL} "
            "Patient reports occasional episodes of palpitations "
            "over the past two weeks. Episodes are described as "
            "brief and intermittent. No previous cardiac history "
            "is documented in this synthetic scenario. "
            "A follow-up assessment is planned."
        ),
    },
    {
        "patient_id": "DEMO001",
        "note_date": "2026-10-12 11:30:00",
        "note_type": "Clinical History",
        "note_text": (
            f"{SYNTHETIC_LABEL} "
            "During the simulated history-taking session, the "
            "patient reports that palpitations sometimes occur "
            "after drinking coffee. The patient does not report "
            "chest discomfort in this fictional visit. "
            "Family cardiac history is recorded as unknown."
        ),
    },
    {
        "patient_id": "DEMO001",
        "note_date": "2026-10-20 10:15:00",
        "note_type": "Follow-up",
        "note_text": (
            f"{SYNTHETIC_LABEL} "
            "At the simulated follow-up, the patient reports "
            "that palpitations have occurred less frequently "
            "during the previous week. No new symptoms are "
            "documented in this fictional note. "
            "Further clinical review is planned."
        ),
    },
    {
        "patient_id": "DEMO002",
        "note_date": "2026-10-08 14:00:00",
        "note_type": "Initial Consultation",
        "note_text": (
            f"{SYNTHETIC_LABEL} "
            "Patient reports intermittent fatigue over the "
            "past month. The patient mentions a history of "
            "hypertension in this fictional scenario. "
            "Current medication details are not available "
            "in the synthetic record."
        ),
    },
    {
        "patient_id": "DEMO002",
        "note_date": "2026-10-15 10:00:00",
        "note_type": "Clinical History",
        "note_text": (
            f"{SYNTHETIC_LABEL} "
            "During the simulated review, the patient reports "
            "occasional shortness of breath while climbing "
            "stairs. No episode duration or measured oxygen "
            "saturation is documented. These are fictional "
            "patient-reported details, not verified findings."
        ),
    },
    {
        "patient_id": "DEMO002",
        "note_date": "2026-10-25 12:00:00",
        "note_type": "Follow-up",
        "note_text": (
            f"{SYNTHETIC_LABEL} "
            "At this simulated follow-up, the patient reports "
            "that fatigue is still present. The previous "
            "shortness-of-breath complaint is also mentioned. "
            "No new test results are included in this note."
        ),
    },
]


def seed_demo_data():
    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()

        # Insert demo patients only if they do not already exist.
        for patient in DEMO_PATIENTS:
            cursor.execute(
                """
                INSERT OR IGNORE INTO patients
                    (patient_id, name, age, sex)
                VALUES (?, ?, ?, ?)
                """,
                (
                    patient["patient_id"],
                    patient["name"],
                    patient["age"],
                    patient["sex"],
                ),
            )

        inserted_notes = 0

        # Avoid inserting the same synthetic note more than once.
        for note in DEMO_NOTES:
            cursor.execute(
                """
                SELECT 1 FROM clinical_notes
                WHERE patient_id = ?
                  AND note_date = ?
                  AND note_type = ?
                  AND note_text = ?
                """,
                (
                    note["patient_id"],
                    note["note_date"],
                    note["note_type"],
                    note["note_text"],
                ),
            )

            if cursor.fetchone() is None:
                cursor.execute(
                    """
                    INSERT INTO clinical_notes
                        (patient_id, note_date, note_type, note_text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        note["patient_id"],
                        note["note_date"],
                        note["note_type"],
                        note["note_text"],
                    ),
                )
                inserted_notes += 1

        conn.commit()

        print("Synthetic demo data seeded successfully.")
        print("New notes inserted:", inserted_notes)

        for patient_id in ["DEMO001", "DEMO002"]:
            cursor.execute(
                """
                SELECT COUNT(*) FROM clinical_notes
                WHERE patient_id = ?
                """,
                (patient_id,),
            )
            count = cursor.fetchone()[0]
            print(f"{patient_id}: {count} clinical notes")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    seed_demo_data()
