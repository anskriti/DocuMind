
from pathlib import Path

from rag.vector_store import FAISSVectorStore
from rag.hybrid_retrieval import hybrid_search


SESSION_ID = "6e321d59-a282-4d1b-a61c-514e0696ef21"

STORAGE_DIRECTORY = (
    Path("data") / "sessions" / SESSION_ID
)


def main():

    print("\nTEST 1: Load document store")

    vector_store = FAISSVectorStore.load(
        STORAGE_DIRECTORY
    )

    print("Total vectors:", vector_store.index.ntotal)

    print("\nTEST 2: Run hybrid search")

    query = "mobile number of Arpan"

    results = hybrid_search(
        query=query,
        vector_store=vector_store,
        top_k=10
    )

    print("Query:", query)
    print("Results found:", len(results))

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Filename:", result["filename"])
        print("Semantic score:", result["semantic_score"])
        print("Keyword score:", round(result["keyword_score"], 4))
        print("Semantic rank:", result["semantic_rank"])
        print("Keyword rank:", result["keyword_rank"])
        print("RRF score:", round(result["rrf_score"], 6))
        print("Text preview:", result["text"][:250])

    print("\nTEST 3: Verify relevant information")

    assert results, "Hybrid search returned no results."

    assert any(
        "7059494842" in result["text"]
        for result in results
    ), "Phone number was not found."

    print("Relevant phone number found!")

    print("\nTEST 4: Verify duplicate removal")

    unique_chunks = [
        (
            result["filename"].lower().strip(),
            " ".join(result["text"].lower().split())
        )
        for result in results
    ]

    assert len(unique_chunks) == len(set(unique_chunks)), (
        "Duplicate chunks were found."
    )

    print("No duplicate chunks found!")

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
