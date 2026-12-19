
from rag.vector_store import FAISSVectorStore

from services.information_extraction_service import (
    extract_document_information
)


# Existing CV session
SESSION_ID = "6e321d59-a282-4d1b-a61c-514e0696ef21"

# Existing CV document
DOCUMENT_ID = (
    "arpan_goswami_cv_pdf_ec638216e07f41e4b4b189741fa2bbf8"
)


def main():

    print("\nTEST 1: Load CV document store")

    session_directory = (
        f"data/sessions/{SESSION_ID}"
    )

    vector_store = FAISSVectorStore.load(
        session_directory
    )

    print("Vector store loaded successfully.")
    print("Total vectors:", vector_store.index.ntotal)

    print("\nTEST 2: Extract document information")

    result = extract_document_information(
        document_id=DOCUMENT_ID,
        vector_store=vector_store
    )

    print("Document:", result["filename"])
    print("Total chunks:", result["total_chunks"])

    print("\nTEST 3: Display extracted information")

    print("\n" + "=" * 60)

    import json

    print(
        json.dumps(
            result["extracted_information"],
            indent=4,
            ensure_ascii=False
        )
    )

    print("=" * 60)

    print("\nTEST 4: Verify extracted structure")

    data = result["extracted_information"]

    assert "personal_information" in data
    assert "education" in data
    assert "experience" in data
    assert "skills" in data
    assert "projects" in data
    assert "certifications" in data

    print("All required fields are present.")

    print("\nALL INFORMATION EXTRACTION TESTS PASSED!")


if __name__ == "__main__":
    main()
