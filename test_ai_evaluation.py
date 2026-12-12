import unittest

from database.db_tools import get_patient_history
from agent.tools import (
    get_patient_details,
    get_clinical_notes,
    get_ecg_history,
    compare_ecg_predictions,
)


class TestAIAssistantEvaluation(unittest.TestCase):

    # 1. Patient retrieval
    def test_patient_details(self):
        result = get_patient_details.invoke({
            "patient_id": "DEMO001"
        })

        self.assertNotIn("error", result)
        self.assertEqual(result["patient_id"], "DEMO001")

    # 2. ECG history retrieval
    def test_ecg_history_for_patient_302(self):
        records = get_ecg_history.invoke({
            "patient_id": "302"
        })

        self.assertGreaterEqual(len(records), 2)

        dates = [record["recording_date"] for record in records]
        self.assertEqual(dates, sorted(dates, reverse=True))

        for record in records:
            self.assertIn("superclass_predictions", record)
            self.assertIn("subclass_predictions", record)

    # 3. Clinical notes retrieval
    def test_demo_patient_clinical_notes(self):
        notes = get_clinical_notes.invoke({
            "patient_id": "DEMO001"
        })

        self.assertEqual(len(notes), 3)

        for note in notes:
            self.assertIn("SYNTHETIC DEMO", note["note_text"])

    # 4. Missing ECG data
    def test_patient_without_ecg_records(self):
        history = get_patient_history("DEMO001")

        self.assertNotIn("error", history)
        self.assertEqual(history["ecg_records"], [])

    # 5. Deterministic ECG comparison
    def test_ecg_comparison(self):
        result = compare_ecg_predictions.invoke({
            "patient_id": "302"
        })

        self.assertNotIn("error", result)

        self.assertEqual(
            result["older_ecg"]["recording_date"],
            "1989-02-22 10:28:39"
        )

        self.assertEqual(
            result["newer_ecg"]["recording_date"],
            "1989-02-23 08:20:31"
        )

        superclass = result["superclass_comparison"]

        mi = next(
            item for item in superclass["increased"]
            if item["class"] == "MI"
        )

        self.assertAlmostEqual(
            mi["change_percentage_points"],
            40.5248,
            places=3
        )

    # 6. Comparison with insufficient ECG records
    def test_comparison_with_one_ecg(self):
        result = compare_ecg_predictions.invoke({
            "patient_id": "15709"
        })

        self.assertIn("error", result)
        self.assertIn("At least two ECG records", result["error"])

    # 7. Unknown patient handling
    def test_unknown_patient(self):
        result = get_patient_details.invoke({
            "patient_id": "UNKNOWN999"
        })

        self.assertIn("error", result)

    # 8. Unknown patient ECG comparison
    def test_comparison_for_unknown_patient(self):
        result = compare_ecg_predictions.invoke({
            "patient_id": "UNKNOWN999"
        })

        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
