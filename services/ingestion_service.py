
import os
import re
import uuid

from document_processing.dispatcher import process_document
from document_processing.normalizer import normalize_document

from rag.chunking import chunk_documents
from rag.embeddings import (
    generate_embeddings,
    EMBEDDING_DIMENSION
)
from rag.vector_store import FAISSVectorStore


def ingest_documents(
    uploaded_documents,
    storage_directory="data/vector_store"
):
    """
    Process uploaded documents and store their
    Gemini embeddings in a FAISS vector store.
    """

    if not isinstance(uploaded_documents, list):
        raise TypeError(
            "uploaded_documents must be a list."
        )

    if not uploaded_documents:
        raise ValueError(
            "At least one document must be provided."
        )

    all_normalized_records = []
    processed_documents = []

    # STEP 1: Parse and normalize documents
    for document in uploaded_documents:

        filename = document.get("filename")
        file_bytes = document.get("file_bytes")

        if not filename:
            raise ValueError(
                "Every document must have a filename."
            )

        if not isinstance(file_bytes, bytes) or not file_bytes:
            raise ValueError(
                f"Invalid file content: {filename}"
            )

        safe_filename = re.sub(
            r"[^a-z0-9]+",
            "_",
            filename.lower()
        ).strip("_")

        document_id = (
            f"{safe_filename}_{uuid.uuid4().hex}"
        )

        print(f"Processing: {filename}")
        print(f"Document ID: {document_id}")

        extracted_content = process_document(
            file_bytes,
            filename
        )

        normalized_records = normalize_document(
            extracted_content,
            filename,
            document_id=document_id
        )

        all_normalized_records.extend(
            normalized_records
        )

        processed_documents.append({
            "filename": filename,
            "document_id": document_id
        })

    if not all_normalized_records:
        raise ValueError(
            "No readable content found in uploaded documents."
        )

    # STEP 2: Create document chunks
    chunks = chunk_documents(
        all_normalized_records
    )

    if not chunks:
        raise ValueError(
            "No document chunks were generated."
        )

    # STEP 3: Generate Gemini embeddings
    chunk_texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(
        chunk_texts
    )

    # STEP 4: Load existing vector store or create a new one
    index_path = os.path.join(
        storage_directory,
        "faiss_index.bin"
    )

    metadata_path = os.path.join(
        storage_directory,
        "metadata.pkl"
    )

    index_exists = os.path.exists(index_path)
    metadata_exists = os.path.exists(metadata_path)

    if index_exists != metadata_exists:
        raise ValueError(
            "Vector store files are incomplete. "
            "Check the storage directory."
        )

    if index_exists and metadata_exists:

        vector_store = FAISSVectorStore.load(
            storage_directory
        )

    else:

        vector_store = FAISSVectorStore(
            embedding_dimension=EMBEDDING_DIMENSION
        )

    # STEP 5: Add embeddings and metadata
    vector_store.add_embeddings(
        embeddings,
        chunks
    )

    # STEP 6: Save vector store
    vector_store.save(
        storage_directory
    )

    # STEP 7: Return ingestion summary
    return {
        "processed_files": [
            document["filename"]
            for document in processed_documents
        ],
        "processed_documents": processed_documents,
        "total_files": len(processed_documents),
        "total_records": len(all_normalized_records),
        "total_chunks": len(chunks),
        "total_embeddings": len(embeddings),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "total_stored_vectors": vector_store.index.ntotal,
        "storage_directory": storage_directory
    }
