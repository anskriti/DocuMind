
from rag.hybrid_retrieval import hybrid_search
from services.llm_service import generate_answer
from services.source_formatter import format_sources


NO_INFORMATION_MESSAGE = (
    "I couldn't find relevant information "
    "in the uploaded documents to answer this question."
)


def answer_question(
    question,
    vector_store,
    top_k=5,
    score_threshold=0.20
):
    """
    Answer questions using hybrid retrieval and Gemini.
    """

    # Step 1: Validate inputs
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    # Step 2: Retrieve relevant chunks using hybrid search
    retrieved_documents = hybrid_search(
        query=question,
        vector_store=vector_store,
        top_k=top_k,
        semantic_threshold=score_threshold
    )

    # Step 3: Handle questions with no relevant results
    if not retrieved_documents:
        return {
            "answer": NO_INFORMATION_MESSAGE,
            "sources": [],
            "formatted_sources": [],
            "retrieved_chunks": []
        }

    # Step 4: Prepare document context for Gemini
    context_parts = []

    for index, document in enumerate(
        retrieved_documents,
        start=1
    ):

        source = document.get("source", {})

        source_details = ", ".join(
            f"{key}: {value}"
            for key, value in source.items()
            if value is not None
        )

        context_parts.append(
            f"""
SOURCE {index}

Filename: {document.get('filename')}

Source details: {source_details}

Content:
{document.get('text')}
"""
        )

    context = "\n".join(context_parts)

    # Step 5: Generate grounded answer
    answer = generate_answer(
        question=question,
        context=context
    )

    # Step 6: Prepare source information
    sources = []

    for document in retrieved_documents:

        sources.append({
            "filename": document.get("filename"),
            "chunk_id": document.get("chunk_id"),
            "source": document.get("source", {}),
            "relevance_score": document.get("rrf_score"),
            "semantic_score": document.get("semantic_score"),
            "keyword_score": document.get("keyword_score")
        })

    # Step 7: Format citations
    formatted_sources = format_sources(sources)

    # Step 8: Return complete response
    return {
        "answer": answer,
        "sources": sources,
        "formatted_sources": formatted_sources,
        "retrieved_chunks": retrieved_documents
    }
