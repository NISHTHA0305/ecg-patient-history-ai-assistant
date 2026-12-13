
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from database.db_tools import get_connection


# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Store FAISS index locally
VECTOR_STORE_PATH = PROJECT_ROOT / "data" / "clinical_notes_index"

# Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


def load_clinical_notes():
    """Fetch clinical notes from SQLite and convert them into documents."""

    conn = get_connection()

    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT note_id, patient_id, note_date, note_type, note_text
            FROM clinical_notes
            WHERE note_text IS NOT NULL
              AND TRIM(note_text) != ''
        """)

        rows = cursor.fetchall()

    finally:
        conn.close()

    documents = []

    for row in rows:
        note_id, patient_id, note_date, note_type, note_text = row

        documents.append(
            Document(
                page_content=note_text,
                metadata={
                    "note_id": note_id,
                    "patient_id": patient_id,
                    "note_date": note_date,
                    "note_type": note_type
                }
            )
        )

    return documents


def build_vector_store():
    """Create embeddings and save the FAISS index."""

    documents = load_clinical_notes()

    if not documents:
        raise ValueError("No clinical notes found in the database.")

    vector_store = FAISS.from_documents(
        documents,
        embeddings
    )

    vector_store.save_local(str(VECTOR_STORE_PATH))

    return len(documents)


def get_vector_store():
    """Load the previously saved FAISS index."""

    if not VECTOR_STORE_PATH.exists():
        raise FileNotFoundError(
            "FAISS index not found. Build the vector store first."
        )

    return FAISS.load_local(
        str(VECTOR_STORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )


def search_clinical_notes(
    query: str,
    patient_id: str,
    k: int = 3,
    score_threshold: float = 0.55
):
    """
    Retrieve relevant clinical notes for a specific patient.

    Notes below the relevance threshold are excluded.
    """

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_relevance_scores(
        query,
        k=k,
        filter={"patient_id": patient_id}
    )

    relevant_documents = [
        document
        for document, score in results
        if score >= score_threshold
    ]

    return relevant_documents
