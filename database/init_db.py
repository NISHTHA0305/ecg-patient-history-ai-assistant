
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "patient_records.db"

def initialize_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    try:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                age INTEGER,
                sex TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ecg_records (
                ecg_id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                recording_date TEXT NOT NULL,
                ecg_signal TEXT NOT NULL,
                superclass_predictions TEXT,
                subclass_predictions TEXT,
                FOREIGN KEY (patient_id)
                    REFERENCES patients(patient_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS clinical_notes (
                note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                note_date TEXT DEFAULT CURRENT_TIMESTAMP,
                note_type TEXT,
                note_text TEXT NOT NULL,
                FOREIGN KEY (patient_id)
                    REFERENCES patients(patient_id)
            )
        """)

        conn.commit()
        print("Database initialized successfully.")
        print(f"Database location: {DB_PATH}")

    finally:
        conn.close()


if __name__ == "__main__":
    initialize_database()
