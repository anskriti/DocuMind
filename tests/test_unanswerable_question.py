
from unittest.mock import patch

from rag.vector_store import FAISSVectorStore

from rag.embeddings import (
    generate_embeddings,
    EMBEDDING_DIMENSION
)

from services.qa_service import (
    answer_question,
    NO_INFORMATION_MESSAGE
)


def test_unanswerable_question():

    print("\nTEST 1: Prepare sample document")

    documents = [
        {
            "chunk_id": "chunk_1",
            "filename": "python.txt",
            "text": "Python is a programming language used in AI and machine learning.",
            "source": {"page_number": 1}
        }
    ]

    embeddings = generate_embeddings(
        [document["text"] for document in documents]
    )

    vector_store = FAISSVectorStore(
        embedding_dimension=EMBEDDING_DIMENSION
    )

    vector_store.add_embeddings(
        embeddings,
        documents
    )

    assert vector_store.index.d == EMBEDDING_DIMENSION

    print("Sample document stored.")
    print("Embedding dimensions:", vector_store.index.d)
    print("TEST 1 PASSED")

    print("\nTEST 2: Ask an unrelated question")

    with patch(
        "services.qa_service.generate_answer"
    ) as mock_gemini:

        result = answer_question(
            question="Who is the Prime Minister of Japan?",
            vector_store=vector_store,
            score_threshold=0.99
        )

        mock_gemini.assert_not_called()

    print("Answer:", result["answer"])
    print("Sources:", result["sources"])

    assert result["answer"] == NO_INFORMATION_MESSAGE
    assert result["sources"] == []
    assert result["retrieved_chunks"] == []

    print("Gemini was not called unnecessarily.")
    print("No unsupported answer was generated.")

    print("TEST 2 PASSED")

    print("\nALL UNANSWERABLE QUESTION TESTS PASSED!")


if __name__ == "__main__":
    test_unanswerable_question()