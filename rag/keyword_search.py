
import re

from rank_bm25 import BM25Okapi


def tokenize_text(text):
    """
    Convert text into lowercase words.
    """

    if not isinstance(text, str):
        return []

    return re.findall(r"\b\w+\b", text.lower())


def keyword_search(
    query,
    vector_store,
    top_k=5
):
    """
    Search document chunks using BM25 keyword matching.
    """

    # Step 1: Validate query
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 2: Validate vector store
    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    if not vector_store.metadata:
        return []

    # Step 3: Validate top_k
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    # Step 4: Tokenize query
    query_tokens = tokenize_text(query)

    if not query_tokens:
        return []

    # Step 5: Collect document chunks
    documents = vector_store.metadata

    tokenized_documents = [
        tokenize_text(document.get("text", ""))
        for document in documents
    ]

    # Step 6: Build BM25 index
    bm25 = BM25Okapi(tokenized_documents)

    # Step 7: Calculate keyword relevance scores
    scores = bm25.get_scores(query_tokens)

    # Step 8: Rank documents by score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    # Step 9: Prepare results
    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        metadata = documents[index]

        results.append({
            "keyword_score": score,
            "chunk_id": metadata.get("chunk_id"),
            "document_id": metadata.get("document_id"),
            "filename": metadata.get("filename"),
            "text": metadata.get("text"),
            "source": metadata.get("source", {})
        })

        if len(results) >= top_k:
            break

    return results
