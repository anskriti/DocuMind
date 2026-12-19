
import os
import shutil

from services.ingestion_service import ingest_documents
from rag.vector_store import FAISSVectorStore


def test_duplicate_filenames():

    print("\nTEST 1: Prepare two documents with the same filename")

    uploaded_documents = [
        {
            "filename": "report.txt",
            "file_bytes": (
                b"The first report discusses Python programming "
                b"and software development."
            )
        },
        {
            "filename": "report.txt",
            "file_bytes": (
                b"The second report discusses machine learning "
                b"and artificial intelligence."
            )
        }
    ]

    storage_directory = "data/duplicate_test"

    if os.path.exists(storage_directory):
        shutil.rmtree(storage_directory)

    print("Two documents prepared.")
    print("Both filenames: report.txt")
    print("TEST 1 PASSED")

    print("\nTEST 2: Ingest both documents")

    result = ingest_documents(
        uploaded_documents=uploaded_documents,
        storage_directory=storage_directory
    )

    print("Processed documents:")
    for document in result["processed_documents"]:
        print(document)

    assert result["total_files"] == 2

    document_ids = [
        document["document_id"]
        for document in result["processed_documents"]
    ]

    assert len(set(document_ids)) == 2

    print("Both documents have unique IDs.")
    print("TEST 2 PASSED")

    print("\nTEST 3: Verify FAISS metadata")

    vector_store = FAISSVectorStore.load(
        storage_directory
    )

    stored_metadata = vector_store.metadata

    stored_document_ids = {
        item["document_id"]
        for item in stored_metadata
    }

    print("Stored document IDs:")
    for document_id in stored_document_ids:
        print(document_id)

    assert stored_document_ids == set(document_ids)

    print("Both documents exist in FAISS metadata.")
    print("TEST 3 PASSED")

    print("\nTEST 4: Verify chunk IDs")

    chunk_ids = [
        item["chunk_id"]
        for item in stored_metadata
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    for item in stored_metadata:
        print(
            item["filename"],
            "->",
            item["document_id"],
            "->",
            item["chunk_id"]
        )

    print("All chunk IDs are unique.")
    print("TEST 4 PASSED")

    print("\nALL DUPLICATE FILENAME TESTS PASSED!")


if __name__ == "__main__":
    test_duplicate_filenames()
