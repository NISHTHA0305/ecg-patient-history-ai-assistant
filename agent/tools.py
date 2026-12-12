
import math

from agent.rag import search_clinical_notes
from langchain.tools import tool
from database.db_tools import get_patient_history


@tool
def get_patient_details(patient_id: str) -> dict:
    """Retrieve demographic details for a patient using their patient ID."""

    history = get_patient_history(patient_id)

    if "error" in history:
        return history

    return history["patient"]


@tool
def get_ecg_history(patient_id: str) -> list:
    """Retrieve all stored ECG records and their superclass and subclass predictions for a patient."""

    history = get_patient_history(patient_id)

    if "error" in history:
        return history

    return history["ecg_records"]


@tool
def get_clinical_notes(patient_id: str) -> list:
    """Retrieve all clinical notes, dates and note types associated with a patient."""

    history = get_patient_history(patient_id)

    if "error" in history:
        return history

    return history["clinical_notes"]


@tool
def search_patient_clinical_notes(patient_id: str, query: str) -> list:
    """Search a specific patient's clinical notes using semantic similarity."""

    try:
        results = search_clinical_notes(
            query=query,
            patient_id=patient_id,
            k=3
        )

        return [
            {
                "patient_id": doc.metadata["patient_id"],
                "note_id": doc.metadata["note_id"],
                "date": doc.metadata["note_date"],
                "note_type": doc.metadata["note_type"],
                "content": doc.page_content
            }
            for doc in results
        ]

    except Exception as e:
        return {"error": str(e)}


@tool
def compare_ecg_predictions(patient_id: str) -> dict:
    """
    Compare superclass and subclass prediction probabilities
    between the two most recent ECG records for a patient.

    Calculations are performed in Python, not by the LLM.
    Changes are expressed in percentage points.
    These comparisons do not establish clinical progression.
    """

    history = get_patient_history(patient_id)

    if "error" in history:
        return history

    records = history["ecg_records"]

    if len(records) < 2:
        return {
            "error": "At least two ECG records are required for comparison."
        }

    # Database returns newest first.
    # Reverse the two latest records to compare older -> newer.
    older, newer = records[1], records[0]

    def compare_category(old_predictions, new_predictions):
        old_map = {
            item["class"]: item
            for item in old_predictions
        }
        new_map = {
            item["class"]: item
            for item in new_predictions
        }

        if set(old_map) != set(new_map):
            raise ValueError(
                "Prediction labels do not match between ECG records."
            )

        increased = []
        decreased = []
        unchanged = []

        for label in sorted(old_map):
            old_probability = float(old_map[label]["probability"])
            new_probability = float(new_map[label]["probability"])

            if not (
                math.isfinite(old_probability)
                and math.isfinite(new_probability)
                and 0 <= old_probability <= 1
                and 0 <= new_probability <= 1
            ):
                raise ValueError(
                    f"Invalid probability value for {label}."
                )

            difference = (
                new_probability - old_probability
            ) * 100

            result = {
                "class": label,
                "older_probability_percent": round(
                    old_probability * 100, 4
                ),
                "newer_probability_percent": round(
                    new_probability * 100, 4
                ),
                "change_percentage_points": round(
                    difference, 4
                ),
                "older_predicted": bool(
                    old_map[label]["predicted"]
                ),
                "newer_predicted": bool(
                    new_map[label]["predicted"]
                )
            }

            if difference > 1e-9:
                increased.append(result)
            elif difference < -1e-9:
                decreased.append(result)
            else:
                unchanged.append(result)

        return {
            "increased": increased,
            "decreased": decreased,
            "unchanged": unchanged
        }

    try:
        superclass_comparison = compare_category(
            older["superclass_predictions"],
            newer["superclass_predictions"]
        )

        subclass_comparison = compare_category(
            older["subclass_predictions"],
            newer["subclass_predictions"]
        )

    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"Could not compare ECG predictions: {e}"}

    return {
        "patient_id": patient_id,
        "comparison_basis": "Model prediction probabilities",
        "older_ecg": {
            "ecg_id": older["ecg_id"],
            "recording_date": older["recording_date"]
        },
        "newer_ecg": {
            "ecg_id": newer["ecg_id"],
            "recording_date": newer["recording_date"]
        },
        "superclass_comparison": superclass_comparison,
        "subclass_comparison": subclass_comparison,
        "clinical_interpretation": (
            "Changes in model prediction probabilities do not "
            "establish disease progression or a confirmed diagnosis."
        )
    }


patient_tools = [
    get_patient_details,
    get_ecg_history,
    get_clinical_notes,
    search_patient_clinical_notes,
    compare_ecg_predictions
]
