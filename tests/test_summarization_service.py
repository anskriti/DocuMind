
from rag.vector_store import FAISSVectorStore

from services.summarization_service import (
    get_document_text,
    summarize_document
)


SESSION_DIRECTORY = (
    "data/sessions/"
    "550e8400-e29b-41d4-a716-446655440000"
)

DOCUMENT_ID = (
    "sample_company_txt_"
    "c252153dffbb441d9feb4ab45f43adb6"
)


def main():

    print("\nTEST 1: Load session vector store")

    vector_store = FAISSVectorStore.load(
        SESSION_DIRECTORY
    )

    print("Vector store loaded.")
    print("Total vectors:", vector_store.index.ntotal)

    print("\nTEST 2: Retrieve selected document")

    document = get_document_text(
        DOCUMENT_ID,
        vector_store
    )

    print("Filename:", document["filename"])
    print("Total chunks:", document["total_chunks"])
    print("Extracted characters:", len(document["text"]))

    assert document["filename"] == "sample_company.txt"
    assert "TechNova Solutions" in document["text"]

    print("TEST 2 PASSED")

    print("\nTEST 3: Generate document summary")

    result = summarize_document(
        DOCUMENT_ID,
        vector_store
    )

    print("\nDOCUMENT SUMMARY")
    print("=" * 60)
    print(result["summary"])
    print("=" * 60)

    assert result["summary"].strip()

    print("\nALL SUMMARIZATION TESTS PASSED!")


if __name__ == "__main__":
    main()
