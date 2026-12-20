
from rag.vector_store import FAISSVectorStore

from rag.embeddings import (
    generate_embeddings,
    EMBEDDING_DIMENSION
)

from services.qa_service import answer_question


def test_qa_grounding():

    print("\nTEST 1: Prepare document")

    documents = [
        {
            "chunk_id": "python_chunk_1",
            "filename": "python.txt",
            "text": (
                "Python is a programming language widely used "
                "in artificial intelligence and machine learning. "
                "It is also used for data analysis and automation."
            ),
            "source": {
                "page_number": 1
            }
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

    print("Document stored successfully.")
    print("Embedding dimensions:", vector_store.index.d)
    print("TEST 1 PASSED")

    print("\nTEST 2: Ask a related but unanswerable question")

    question = "Who created the Python programming language?"

    result = answer_question(
        question=question,
        vector_store=vector_store,
        top_k=3,
        score_threshold=0.0
    )

    print("\nQUESTION:")
    print(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nRETRIEVED SOURCES:")
    print(result["sources"])

    print("\nTEST 3: Verify grounding")

    assert len(result["retrieved_chunks"]) > 0, (
        "Expected a related document chunk to be retrieved."
    )

    assert len(result["sources"]) > 0, (
        "Expected source information to be returned."
    )

    assert "guido van rossum" not in result["answer"].lower(), (
        "The answer contains unsupported information."
    )

    assert (
        "not contain sufficient information"
        in result["answer"].lower()
    ), "DocuMind did not acknowledge missing information."

    print("Related document was retrieved.")
    print("Unsupported information was not introduced.")
    print("Missing information was acknowledged.")

    print("\nALL QA GROUNDING TESTS PASSED!")


if __name__ == "__main__":
    test_qa_grounding()
