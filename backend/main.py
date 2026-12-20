
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from rag.vector_store import FAISSVectorStore

from services.ingestion_service import ingest_documents
from services.session_storage import (
    restore_session_files,
    save_session_files
)

from services.qa_service import answer_question
from services.summarization_service import summarize_document
from services.document_understanding_service import understand_document
from services.comparison_service import compare_documents
from services.data_analytics_service import profile_spreadsheet
from services.spreadsheet_qa_service import answer_spreadsheet_question


app = FastAPI(
    title="DocuMind API",
    description="Multi-format Document Intelligence Assistant",
    version="3.5.0"
)


def validate_session_id(session_id: str):
    try:
        return str(UUID(session_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid session ID."
        )


def load_session_vector_store(session_id: str):
    """
    Restore the session from persistent storage,
    then load its FAISS index into memory.
    """

    session_id = validate_session_id(session_id)

    with TemporaryDirectory() as temporary_directory:

        restored = restore_session_files(
            session_id,
            temporary_directory
        )

        if not restored:
            raise HTTPException(
                status_code=404,
                detail="No processed documents found for this session."
            )

        try:
            vector_store = FAISSVectorStore.load(
                temporary_directory
            )

        except (ValueError, FileNotFoundError, RuntimeError):
            raise HTTPException(
                status_code=500,
                detail="Unable to load the document vector store."
            )

        return vector_store


class QuestionRequest(BaseModel):
    question: str


class ComparisonRequest(BaseModel):
    document_ids: list[str]


@app.get("/")
def root():
    return {
        "message": "Welcome to DocuMind API",
        "version": "3.5.0",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "DocuMind"
    }


@app.post("/sessions/{session_id}/documents")
async def upload_documents(
    session_id: str,
    files: list[UploadFile] = File(...)
):
    """
    Process uploaded documents and persist the
    updated FAISS index and metadata.
    """

    session_id = validate_session_id(session_id)

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one document."
        )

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

        with TemporaryDirectory() as temporary_directory:

            # Restore existing session data before ingestion.
            restore_session_files(
                session_id,
                temporary_directory
            )

            result = ingest_documents(
                uploaded_documents,
                temporary_directory
            )

            # Persist updated session data.
            save_session_files(
                session_id,
                temporary_directory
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
            "total_embeddings": result.get("total_embeddings", 0),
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


@app.post("/sessions/{session_id}/questions")
def ask_question(
    session_id: str,
    request: QuestionRequest
):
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
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post(
    "/sessions/{session_id}/documents/{document_id}/questions"
)
def ask_spreadsheet_question(
    session_id: str,
    document_id: str,
    request: QuestionRequest
):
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
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post(
    "/sessions/{session_id}/documents/{document_id}/summary"
)
def summarize_uploaded_document(
    session_id: str,
    document_id: str
):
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
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post(
    "/sessions/{session_id}/documents/{document_id}/understanding"
)
def understand_uploaded_document(
    session_id: str,
    document_id: str
):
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
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/sessions/{session_id}/compare")
def compare_uploaded_documents(
    session_id: str,
    request: ComparisonRequest
):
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
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post(
    "/sessions/{session_id}/documents/{document_id}/analytics"
)
def analyze_spreadsheet(
    session_id: str,
    document_id: str
):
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
        raise HTTPException(status_code=400, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))
