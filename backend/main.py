
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from rag.vector_store import FAISSVectorStore

from services.ingestion_service import ingest_documents
from services.qa_service import answer_question
from services.summarization_service import summarize_document
from services.document_understanding_service import understand_document
from services.comparison_service import compare_documents
from services.data_analytics_service import profile_spreadsheet
from services.spreadsheet_qa_service import answer_spreadsheet_question


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="DocuMind API",
    description="Multi-format Document Intelligence Assistant",
    version="3.4.0"
)


# --------------------------------------------------
# SESSION STORAGE CONFIGURATION
# --------------------------------------------------

SESSIONS_DIRECTORY = Path("data/sessions")


def get_session_directory(session_id: str):
    """
    Validate session ID and return its storage directory.
    """

    try:
        validated_session_id = str(UUID(session_id))

    except (ValueError, TypeError, AttributeError):

        raise HTTPException(
            status_code=400,
            detail="Invalid session ID."
        )

    return SESSIONS_DIRECTORY / validated_session_id


# --------------------------------------------------
# LOAD SESSION VECTOR STORE
# --------------------------------------------------

def load_session_vector_store(session_id: str):
    """
    Load the FAISS vector store belonging to a session.
    """

    session_directory = get_session_directory(session_id)

    index_path = session_directory / "faiss_index.bin"
    metadata_path = session_directory / "metadata.pkl"

    if not index_path.exists() or not metadata_path.exists():

        raise HTTPException(
            status_code=404,
            detail="No processed documents found for this session."
        )

    try:

        vector_store = FAISSVectorStore.load(
            session_directory
        )

    except (ValueError, FileNotFoundError, RuntimeError):

        raise HTTPException(
            status_code=500,
            detail="Unable to load the document vector store."
        )

    return vector_store


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str


class ComparisonRequest(BaseModel):
    document_ids: list[str]


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "Welcome to DocuMind API",
        "version": "3.4.0",
        "status": "running"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "DocuMind"
    }


# --------------------------------------------------
# DOCUMENT UPLOAD ENDPOINT
# --------------------------------------------------

@app.post("/sessions/{session_id}/documents")
async def upload_documents(
    session_id: str,
    files: list[UploadFile] = File(...)
):
    """
    Upload and process multiple documents.
    """

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one document."
        )

    session_directory = get_session_directory(session_id)

    uploaded_documents = []

    for file in files:

        if not file.filename:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file must have a filename."
            )

        file_bytes = await file.read()

        if not file_bytes:

            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is empty."
            )

        uploaded_documents.append({
            "filename": file.filename,
            "file_bytes": file_bytes
        })

    try:

        result = ingest_documents(
            uploaded_documents,
            session_directory
        )

        return {
            "message": "Documents uploaded and processed successfully.",
            "session_id": session_id,
            "processed_documents": result.get(
                "processed_documents", []
            ),
            "processed_files": result.get(
                "processed_files", []
            ),
            "total_files": result.get("total_files", 0),
            "total_records": result.get("total_records", 0),
            "total_chunks": result.get("total_chunks", 0),
            "total_embeddings": result.get(
                "total_embeddings", 0
            ),
            "total_stored_vectors": result.get(
                "total_stored_vectors", 0
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )


# --------------------------------------------------
# GENERAL DOCUMENT QUESTION ANSWERING ENDPOINT
# --------------------------------------------------

@app.post("/sessions/{session_id}/questions")
def ask_question(
    session_id: str,
    request: QuestionRequest
):
    """
    Answer a question using uploaded documents.
    """

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    vector_store = load_session_vector_store(session_id)

    try:

        result = answer_question(
            question=request.question,
            vector_store=vector_store
        )

        return {
            "session_id": session_id,
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "formatted_sources": result["formatted_sources"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# SPREADSHEET QUESTION ANSWERING ENDPOINT
# --------------------------------------------------

@app.post(
    "/sessions/{session_id}/documents/{document_id}/questions"
)
def ask_spreadsheet_question(
    session_id: str,
    document_id: str,
    request: QuestionRequest
):
    """
    Answer questions about a specific Excel or CSV document.

    Numerical calculations are performed directly using Pandas.
    """

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    vector_store = load_session_vector_store(session_id)

    try:

        result = answer_spreadsheet_question(
            question=request.question,
            vector_store=vector_store,
            document_id=document_id
        )

        return {
            "message": "Spreadsheet question answered successfully.",
            "session_id": session_id,
            "document_id": result["document_id"],
            "filename": result["filename"],
            "question": result["question"],
            "answer": result["answer"],
            "calculation": result["calculation"],
            "sources": result["sources"],
            "method": result["method"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# DOCUMENT SUMMARIZATION ENDPOINT
# --------------------------------------------------

@app.post(
    "/sessions/{session_id}/documents/{document_id}/summary"
)
def summarize_uploaded_document(
    session_id: str,
    document_id: str
):
    """
    Generate a summary of an uploaded document.
    """

    vector_store = load_session_vector_store(session_id)

    try:

        result = summarize_document(
            document_id=document_id,
            vector_store=vector_store
        )

        return {
            "message": "Document summarized successfully.",
            "session_id": session_id,
            "document_id": result["document_id"],
            "filename": result["filename"],
            "total_chunks": result["total_chunks"],
            "summary": result["summary"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# DOCUMENT UNDERSTANDING ENDPOINT
# --------------------------------------------------

@app.post(
    "/sessions/{session_id}/documents/{document_id}/understanding"
)
def understand_uploaded_document(
    session_id: str,
    document_id: str
):
    """
    Generate a structured understanding report.
    """

    vector_store = load_session_vector_store(session_id)

    try:

        result = understand_document(
            document_id=document_id,
            vector_store=vector_store
        )

        return {
            "message": "Document understanding generated successfully.",
            "session_id": session_id,
            "document_id": result["document_id"],
            "filename": result["filename"],
            "total_chunks": result["total_chunks"],
            "understanding": result["understanding"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# MULTI-DOCUMENT COMPARISON ENDPOINT
# --------------------------------------------------

@app.post("/sessions/{session_id}/compare")
def compare_uploaded_documents(
    session_id: str,
    request: ComparisonRequest
):
    """
    Compare multiple uploaded documents.
    """

    if len(request.document_ids) < 2:

        raise HTTPException(
            status_code=400,
            detail="At least two documents are required."
        )

    if len(request.document_ids) > 5:

        raise HTTPException(
            status_code=400,
            detail="A maximum of five documents can be compared."
        )

    vector_store = load_session_vector_store(session_id)

    try:

        result = compare_documents(
            document_ids=request.document_ids,
            vector_store=vector_store
        )

        return {
            "message": "Documents compared successfully.",
            "session_id": session_id,
            "total_documents": result["total_documents"],
            "documents": result["documents"],
            "comparison": result["comparison"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# SPREADSHEET ANALYTICS ENDPOINT
# --------------------------------------------------

@app.post(
    "/sessions/{session_id}/documents/{document_id}/analytics"
)
def analyze_spreadsheet(
    session_id: str,
    document_id: str
):
    """
    Generate automatic analytics for an uploaded
    Excel or CSV document.
    """

    vector_store = load_session_vector_store(session_id)

    try:

        result = profile_spreadsheet(
            document_id=document_id,
            vector_store=vector_store
        )

        return {
            "message": "Spreadsheet analytics generated successfully.",
            "session_id": session_id,
            "document_id": result["document_id"],
            "filename": result["filename"],
            "total_sheets": result["total_sheets"],
            "total_rows": result["total_rows"],
            "sheets": result["sheets"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
