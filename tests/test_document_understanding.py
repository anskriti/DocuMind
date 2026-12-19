
from pathlib import Path

from rag.vector_store import FAISSVectorStore
from services.document_understanding_service import (
    understand_document
)


# Existing session containing the uploaded CV
SESSION_ID = "6e321d59-a282-4d1b-a61c-514e0696ef21"

# First uploaded CV
DOCUMENT_ID = (
    "arpan_goswami_cv_pdf_ec638216e07f41e4b4b189741fa2bbf8"
)

STORAGE_DIRECTORY = (
    Path("data") / "sessions" / SESSION_ID
)


def main():

    print("\nTEST 1: Load document store")

    vector_store = FAISSVectorStore.load(
        STORAGE_DIRECTORY
    )

    print("Total vectors:", vector_store.index.ntotal)

    assert vector_store.index.ntotal > 0

    print("TEST 1 PASSED")

    print("\nTEST 2: Run document understanding")

    result = understand_document(
        document_id=DOCUMENT_ID,
        vector_store=vector_store
    )

    print("Filename:", result["filename"])
    print("Document ID:", result["document_id"])
    print("Total chunks:", result["total_chunks"])

    assert result["understanding"].strip()

    print("TEST 2 PASSED")

    print("\nTEST 3: Display understanding report")

    print("\n" + "=" * 65)
    print("DOCUMENT UNDERSTANDING REPORT")
    print("=" * 65)

    print(result["understanding"])

    print("\n" + "=" * 65)

    print("\nTEST 3 PASSED")

    print("\nALL DOCUMENT UNDERSTANDING TESTS PASSED!")


if __name__ == "__main__":
    main()
