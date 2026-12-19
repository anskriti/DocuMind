
from services.llm_service import summarize_text


def get_document_text(document_id, vector_store):
    """
    Collect all chunks belonging to one document
    and combine them in their original order.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    # Find all chunks belonging to this document.
    document_chunks = [
        metadata
        for metadata in vector_store.metadata
        if metadata.get("document_id") == document_id
    ]

    if not document_chunks:
        raise ValueError(
            "No chunks found for the requested document."
        )

    # Arrange chunks in their original order.
    document_chunks.sort(
        key=lambda chunk: chunk.get("chunk_index", 0)
    )

    # Combine all chunk text.
    combined_text = "\n\n".join(
        chunk["text"]
        for chunk in document_chunks
        if chunk.get("text")
    )

    if not combined_text.strip():
        raise ValueError(
            "The selected document contains no readable text."
        )

    return {
        "document_id": document_id,
        "filename": document_chunks[0].get("filename"),
        "total_chunks": len(document_chunks),
        "text": combined_text
    }


def summarize_document(document_id, vector_store):
    """
    Generate a summary of the complete selected document.
    """

    document = get_document_text(
        document_id=document_id,
        vector_store=vector_store
    )

    summary = summarize_text(
        document["text"]
    )

    return {
        "document_id": document["document_id"],
        "filename": document["filename"],
        "total_chunks": document["total_chunks"],
        "summary": summary
    }
