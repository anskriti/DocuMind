
import os
import shutil

from services.ingestion_service import ingest_documents
from services.qa_service import answer_question
from rag.vector_store import FAISSVectorStore


def test_qa_pipeline():

    print("\nTEST 1: Prepare sample document")

    sample_text = """
    DocuMind is an AI-powered document intelligence assistant.

    It can process PDF, DOCX, XLSX, CSV and TXT files.

    It uses natural language processing, embeddings,
    FAISS vector search and large language models.

    The objective is to retrieve relevant information
    from uploaded documents and answer user questions.
    """

    uploaded_documents = [
        {
            "filename": "documind_qa_sample.txt",
            "file_bytes": sample_text.encode("utf-8")
        }
    ]

    storage_directory = "data/qa_test"

    if os.path.exists(storage_directory):
        shutil.rmtree(storage_directory)

    print("Sample document prepared.")
    print("TEST 1 PASSED")

    print("\nTEST 2: Run document ingestion")

    ingestion_result = ingest_documents(
        uploaded_documents=uploaded_documents,
        storage_directory=storage_directory
    )

    print("Processed files:", ingestion_result["processed_files"])
    print("Total chunks:", ingestion_result["total_chunks"])
    print("Total vectors:", ingestion_result["total_stored_vectors"])

    assert ingestion_result["total_files"] == 1
    assert ingestion_result["total_chunks"] > 0

    print("TEST 2 PASSED")

    print("\nTEST 3: Load vector store")

    vector_store = FAISSVectorStore.load(
        storage_directory
    )

    print("Stored vectors:", vector_store.index.ntotal)

    assert vector_store.index.ntotal > 0

    print("TEST 3 PASSED")

    print("\nTEST 4: Generate answer using DocuMind")

    question = "Which vector search technology does DocuMind use?"

    response = answer_question(
        question=question,
        vector_store=vector_store,
        top_k=3
    )

    print("\nQUESTION:")
    print(question)

    print("\nGEMINI ANSWER:")
    print(response["answer"])

    assert isinstance(response["answer"], str)
    assert len(response["answer"]) > 0

    print("TEST 4 PASSED")

    print("\nTEST 5: Verify retrieved sources")

    print("Number of sources:", len(response["sources"]))

    for index, source in enumerate(response["sources"], start=1):

        print(f"\nSource {index}")
        print("Filename:", source["filename"])
        print("Chunk ID:", source["chunk_id"])
        print("Relevance score:", round(source["relevance_score"], 4))
        print("Metadata:", source["source"])

    assert len(response["sources"]) > 0

    assert any(
        source["filename"] == "documind_qa_sample.txt"
        for source in response["sources"]
    )

    print("TEST 5 PASSED")

    print("\nTEST 6: Verify formatted citations")

    print("Formatted citations:")

    for source in response["formatted_sources"]:
        print("-", source["citation"])

    assert len(response["formatted_sources"]) == len(response["sources"])

    for source in response["formatted_sources"]:
        assert "citation" in source
        assert source["filename"]

    print("TEST 6 PASSED")

    print("\nALL QA PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    test_qa_pipeline()
