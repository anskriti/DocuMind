
from pathlib import Path

from rag.vector_store import FAISSVectorStore
from rag.retrieval import retrieve_documents


# Existing Streamlit session containing Arpan's CV
SESSION_ID = "6e321d59-a282-4d1b-a61c-514e0696ef21"

STORAGE_DIRECTORY = (
    Path("data") / "sessions" / SESSION_ID
)

QUESTIONS = [
    "mobile number of Arpan",
    "phone number of Arpan",
    "contact details of Arpan",
    "Arpan's telephone number",
]


def main():

    print("\nTEST 1: Load FAISS vector store")

    vector_store = FAISSVectorStore.load(
        STORAGE_DIRECTORY
    )

    print("Total vectors:", vector_store.index.ntotal)

    print("\nTEST 2: Compare retrieval results")

    for question in QUESTIONS:

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        results = retrieve_documents(
            query=question,
            vector_store=vector_store,
            top_k=10,
            score_threshold=0.0
        )

        print("Retrieved chunks:", len(results))

        for index, result in enumerate(results, start=1):

            text = result.get("text", "")

            print(f"\nResult {index}")
            print("Filename:", result.get("filename"))
            print("Score:", round(result.get("score", 0), 4))

            print(
                "Contains phone number:",
                "7059494842" in text
            )

            print("Text preview:")
            print(text[:350])


if __name__ == "__main__":
    main()
