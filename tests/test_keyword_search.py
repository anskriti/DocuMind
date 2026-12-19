
from pathlib import Path

from rag.vector_store import FAISSVectorStore
from rag.keyword_search import keyword_search


SESSION_ID = "6e321d59-a282-4d1b-a61c-514e0696ef21"

STORAGE_DIRECTORY = (
    Path("data") / "sessions" / SESSION_ID
)


def main():

    print("\nTEST 1: Load existing document store")

    vector_store = FAISSVectorStore.load(
        STORAGE_DIRECTORY
    )

    print("Total vectors:", vector_store.index.ntotal)

    print("\nTEST 2: Search using BM25")

    query = "mobile number of Arpan"

    results = keyword_search(
        query=query,
        vector_store=vector_store,
        top_k=5
    )

    print("Query:", query)
    print("Results found:", len(results))

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Filename:", result["filename"])
        print("Keyword score:", round(result["keyword_score"], 4))
        print("Chunk ID:", result["chunk_id"])
        print("Text preview:", result["text"][:300])

    print("\nTEST 3: Verify relevant result")

    assert results, "BM25 returned no results."

    assert any(
        "7059494842" in result["text"]
        for result in results
    ), "Expected phone number was not found."

    print("Relevant phone number found!")

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
