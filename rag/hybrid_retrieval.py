
from rag.retrieval import retrieve_documents
from rag.keyword_search import keyword_search


def normalize_text(text):
    """Normalize text to identify duplicate chunks."""
    if not isinstance(text, str):
        return ""

    return " ".join(text.lower().split())


def hybrid_search(
    query,
    vector_store,
    top_k=5,
    semantic_threshold=0.0,
    rrf_constant=60
):
    """
    Combine FAISS semantic search and BM25 keyword search
    using Reciprocal Rank Fusion.
    """

    # Step 1: Validate inputs
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if vector_store.index.ntotal == 0:
        return []

    if not isinstance(rrf_constant, int) or rrf_constant <= 0:
        raise ValueError("rrf_constant must be a positive integer.")

    # Step 2: Determine candidate pool size
    candidate_count = min(
        vector_store.index.ntotal,
        top_k * 5
    )

    # Step 3: Run semantic search
    semantic_results = retrieve_documents(
        query=query,
        vector_store=vector_store,
        top_k=candidate_count,
        score_threshold=semantic_threshold
    )

    # Step 4: Run keyword search
    keyword_results = keyword_search(
        query=query,
        vector_store=vector_store,
        top_k=candidate_count
    )

    # Step 5: Combine results
    combined_results = {}

    for rank, result in enumerate(semantic_results, start=1):

        key = (
            result.get("filename", "").lower().strip(),
            normalize_text(result.get("text", ""))
        )

        if not key[1]:
            continue

        combined_results[key] = {
            **result,
            "semantic_score": result["score"],
            "keyword_score": 0.0,
            "semantic_rank": rank,
            "keyword_rank": None,
            "rrf_score": 1 / (rrf_constant + rank)
        }

    # Step 6: Add BM25 rankings
    for rank, result in enumerate(keyword_results, start=1):

        key = (
            result.get("filename", "").lower().strip(),
            normalize_text(result.get("text", ""))
        )

        if not key[1]:
            continue

        keyword_contribution = 1 / (rrf_constant + rank)

        if key in combined_results:

            combined_results[key]["keyword_score"] = (
                result["keyword_score"]
            )

            combined_results[key]["keyword_rank"] = rank

            combined_results[key]["rrf_score"] += (
                keyword_contribution
            )

        else:

            combined_results[key] = {
                **result,
                "semantic_score": None,
                "keyword_score": result["keyword_score"],
                "semantic_rank": None,
                "keyword_rank": rank,
                "rrf_score": keyword_contribution
            }

    # Step 7: Sort by combined RRF score
    ranked_results = sorted(
        combined_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    # Step 8: Return top results
    return ranked_results[:top_k]
