
import re

from rag.embeddings import generate_embedding


def normalize_text_for_comparison(text):
    """
    Normalize text to identify duplicate chunks.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


def retrieve_documents(
    query,
    vector_store,
    top_k=3,
    score_threshold=0.40
):
    """
    Retrieve relevant document chunks using FAISS.
    Remove duplicate content and return the
    highest-scoring unique results.
    """

    # Step 1: Validate query
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 2: Validate vector store
    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    if vector_store.index.ntotal == 0:
        return []

    # Step 3: Validate top_k
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    # Step 4: Validate similarity threshold
    if (
        not isinstance(score_threshold, (int, float))
        or isinstance(score_threshold, bool)
    ):
        raise TypeError("score_threshold must be a number.")

    if not -1 <= score_threshold <= 1:
        raise ValueError(
            "score_threshold must be between -1 and 1."
        )

    # Step 5: Generate query embedding
    query_embedding = generate_embedding(query.strip())

    # Step 6: Retrieve a larger candidate pool
    total_vectors = vector_store.index.ntotal

    candidate_count = min(
        total_vectors,
        top_k * 5
    )

    search_results = vector_store.search(
        query_embedding,
        top_k=candidate_count
    )

    # Step 7: Filter and remove duplicates
    retrieved_documents = []
    seen_chunks = set()

    for result in search_results:

        score = result["score"]

        if score < score_threshold:
            continue

        metadata = result["metadata"]

        text = metadata.get("text", "")
        filename = metadata.get("filename", "")

        normalized_text = normalize_text_for_comparison(text)

        # Ignore empty chunks
        if not normalized_text:
            continue

        # Identify duplicate content from the same filename
        duplicate_key = (
            filename.lower().strip(),
            normalized_text
        )

        if duplicate_key in seen_chunks:
            continue

        seen_chunks.add(duplicate_key)

        retrieved_documents.append({
            "score": score,
            "chunk_id": metadata.get("chunk_id"),
            "document_id": metadata.get("document_id"),
            "filename": filename,
            "text": text,
            "source": metadata.get("source", {})
        })

        # Stop after collecting enough unique results
        if len(retrieved_documents) >= top_k:
            break

    return retrieved_documents
