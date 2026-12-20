
from rag.vector_store import FAISSVectorStore

from rag.embeddings import (
    generate_embeddings,
    EMBEDDING_DIMENSION
)

from rag.retrieval import retrieve_documents


def test_retrieval_threshold():

    print("\nTEST 1: Prepare sample document")

    documents = [
        {
            "chunk_id": "chunk_1",
            "filename": "python.txt",
            "text": "Python is a programming language used in AI and machine learning.",
            "source": {"page_number": 1}
        }
    ]

    embeddings = generate_embeddings([
        document["text"] for document in documents
    ])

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

    print("\nTEST 2: Ask a relevant question")

    relevant_results = retrieve_documents(
        query="Which programming language is used in AI?",
        vector_store=vector_store,
        score_threshold=0.40
    )

    print("Relevant results:", len(relevant_results))

    assert len(relevant_results) > 0

    print("TEST 2 PASSED")

    print("\nTEST 3: Test a very high threshold")

    filtered_results = retrieve_documents(
        query="Which programming language is used in AI?",
        vector_store=vector_store,
        score_threshold=0.99
    )

    print("Results after filtering:", len(filtered_results))

    assert len(filtered_results) == 0

    print("TEST 3 PASSED")

    print("\nALL THRESHOLD TESTS PASSED!")


if __name__ == "__main__":
    test_retrieval_threshold()
