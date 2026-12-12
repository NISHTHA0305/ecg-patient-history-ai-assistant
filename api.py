from uuid import uuid4
from threading import RLock

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from agent.graph import agent
import sys
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import wfdb

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form
)
from fastapi.middleware.cors import CORSMiddleware

# --------------------------------------------------
# PROJECT PATHS AND MODEL IMPORT
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path.home() / "Downloads" / "ecg-patient-history-ai-assistant-main-2" / "model"

sys.path.insert(0, str(MODEL_DIR))

from predict import predict_ecg

from database.db_tools import (
    get_all_patients,
    get_all_patient_ids,
    get_patient_history,
    save_ecg_record
)

# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ECG Patient AI Assistant API",
    description="Backend API for ECG analysis and patient history",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# --------------------------------------------------
# CHAT SESSION MANAGEMENT
# --------------------------------------------------

chat_sessions = {}
chat_sessions_lock = RLock()

MAX_CHAT_TURNS = 6
MAX_CHAT_CHARS = 24000


class ChatRequest(BaseModel):
    patient_id: Optional[str] = None
    session_id: Optional[str] = None
    question: str = Field(min_length=1, max_length=5000)


def trim_chat_history(messages):
    """
    Keep recent complete conversation turns.
    Preserve AI tool calls and their corresponding tool results.
    """

    turns = []
    current_turn = []

    for message in messages:

        if getattr(message, "type", None) == "human":

            if current_turn:
                turns.append(current_turn)

            current_turn = [message]

        elif current_turn:
            current_turn.append(message)

    if current_turn:
        turns.append(current_turn)

    selected_turns = []
    total_chars = 0

    for turn in reversed(turns[-MAX_CHAT_TURNS:]):

        turn_size = sum(
            len(str(getattr(message, "content", "")))
            + len(str(getattr(message, "tool_calls", "")))
            for message in turn
        )

        if selected_turns and total_chars + turn_size > MAX_CHAT_CHARS:
            break

        selected_turns.append(turn)
        total_chars += turn_size

    selected_turns.reverse()

    return [
        message
        for turn in selected_turns
        for message in turn
    ]


def format_chat_response(content):
    """Convert Gemini structured text responses into readable text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return str(content)

# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "running",
        "message": "ECG Patient AI Assistant API is active"
    }

# --------------------------------------------------
# LIST PATIENTS
# --------------------------------------------------

@app.get("/patients")
def list_patients():
    return {
        "patients": get_all_patients()
    }

# --------------------------------------------------
# PATIENT HISTORY
# --------------------------------------------------

@app.get("/patients/{patient_id}/history")
def patient_history(patient_id: str):

    history = get_patient_history(patient_id)

    if "error" in history:
        raise HTTPException(
            status_code=404,
            detail=history["error"]
        )

    ecg_records = []

    for record in history["ecg_records"]:
        ecg_records.append({
            "ecg_id": record["ecg_id"],
            "recording_date": record["recording_date"],
            "superclass_predictions":
                record["superclass_predictions"],
            "subclass_predictions":
                record["subclass_predictions"]
        })

    return {
        "patient": history["patient"],
        "ecg_records": ecg_records,
        "clinical_notes": history["clinical_notes"]
    }

# --------------------------------------------------
# ECG UPLOAD AND PREDICTION
# --------------------------------------------------

@app.post("/ecg/upload")
async def upload_ecg(
    patient_id: str = Form(...),
    hea_file: UploadFile = File(...),
    dat_file: UploadFile = File(...),
    recording_date: Optional[str] = Form(None)
):

    # 1. Verify patient exists

    if patient_id not in get_all_patient_ids():
        raise HTTPException(
            status_code=404,
            detail=f"Patient {patient_id} not found"
        )

    # 2. Validate uploaded filenames

    hea_name = Path(
        hea_file.filename.replace("\\", "/")
    ).name

    dat_name = Path(
        dat_file.filename.replace("\\", "/")
    ).name

    if not hea_name.lower().endswith(".hea"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a .hea header file"
        )

    if not dat_name.lower().endswith(".dat"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a .dat signal file"
        )

    if Path(hea_name).stem != Path(dat_name).stem:
        raise HTTPException(
            status_code=400,
            detail="The .hea and .dat files must have matching names"
        )

    # 3. Save temporary files and read ECG

    try:
        with tempfile.TemporaryDirectory() as temp_dir:

            hea_path = Path(temp_dir) / hea_name
            dat_path = Path(temp_dir) / dat_name

            with open(hea_path, "wb") as f:
                shutil.copyfileobj(hea_file.file, f)

            with open(dat_path, "wb") as f:
                shutil.copyfileobj(dat_file.file, f)

            record_base = Path(temp_dir) / Path(hea_name).stem

            record = wfdb.rdrecord(str(record_base))

            signal = np.asarray(
                record.p_signal,
                dtype=np.float32
            )

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read ECG recording: {str(e)}"
        )

    # 4. Validate ECG format

    if record.fs != 100:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 100 Hz sampling rate, got {record.fs}"
        )

    if signal.shape != (1000, 12):
        raise HTTPException(
            status_code=400,
            detail=f"Expected (1000, 12), got {signal.shape}"
        )

    if not np.isfinite(signal).all():
        raise HTTPException(
            status_code=400,
            detail="ECG contains invalid or non-finite values"
        )

    # 5. Run existing trained model

    try:
        predictions = predict_ecg(signal)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"ECG prediction failed: {str(e)}"
        )

    # 6. Save ECG and predictions in SQLite

    try:
        ecg_id = save_ecg_record(
            patient_id=patient_id,
            signal=signal,
            predictions=predictions,
            recording_date=recording_date
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save ECG record: {str(e)}"
        )

    # 7. Return results

    return {
        "status": "success",
        "message": "ECG analyzed and saved successfully",
        "patient_id": patient_id,
        "ecg_id": ecg_id,
        "recording_date": recording_date,
        "model_input_shape": [1, 12, 1000],
        "superclass_predictions":
            predictions["superclass"],
        "subclass_predictions":
            predictions["subclass"]
    }

# --------------------------------------------------
# AI PATIENT CHAT
# --------------------------------------------------

@app.post("/chat")
def chat_with_patient(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    # 1. Retrieve or create a conversation session

    if request.session_id:

        with chat_sessions_lock:
            session = chat_sessions.get(request.session_id)

        if session is None:
            raise HTTPException(
                status_code=404,
                detail="Chat session not found. Start a new conversation."
            )

        # Prevent mixing different patients in one session.
        if (
            request.patient_id
            and request.patient_id != session["patient_id"]
        ):
            raise HTTPException(
                status_code=409,
                detail="This chat session belongs to another patient. "
                       "Start a new session."
            )

        session_id = request.session_id

    else:

        if not request.patient_id:
            raise HTTPException(
                status_code=400,
                detail="Patient ID is required to start a new chat."
            )

        patient_history = get_patient_history(request.patient_id)

        if "error" in patient_history:
            raise HTTPException(
                status_code=404,
                detail=patient_history["error"]
            )

        session_id = str(uuid4())

        session = {
            "patient_id": request.patient_id,
            "messages": []
        }

        with chat_sessions_lock:
            chat_sessions[session_id] = session

    patient_id = session["patient_id"]

    # 2. Add patient context to the latest question

    contextual_question = (
        f"The patient ID for this conversation is {patient_id}.\n"
        f"User question: {question}"
    )

    candidate_messages = trim_chat_history(
        session["messages"] + [
            HumanMessage(content=contextual_question)
        ]
    )

    # 3. Invoke the existing Gemini agent

    try:

        result = agent.invoke({
            "messages": candidate_messages
        })

        updated_messages = result["messages"]

        response = format_chat_response(
            updated_messages[-1].content
        )

        # Save history only after a successful response.
        with chat_sessions_lock:
            session["messages"] = updated_messages

        return {
            "status": "success",
            "session_id": session_id,
            "patient_id": patient_id,
            "response": response
        }

    except Exception as e:

        error_message = str(e)
        error_upper = error_message.upper()

        if (
            "429" in error_upper
            or "RESOURCE_EXHAUSTED" in error_upper
        ):
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. "
                       "Please wait and retry your question.",
                headers={"Retry-After": "20"}
            )

        raise HTTPException(
            status_code=502,
            detail=f"AI assistant request failed: {error_message}"
        )
