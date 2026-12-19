
import os
import shutil

from services.ingestion_service import ingest_documents

from rag.vector_store import FAISSVectorStore

from rag.retrieval import retrieve_documents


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
        "filename": "documind_sample.txt",
        "file_bytes": sample_text.encode("utf-8")
    }
]

storage_directory = "data/ingestion_test"

if os.path.exists(storage_directory):
    shutil.rmtree(storage_directory)

print("Sample document prepared.")

print("TEST 1 PASSED")


print("\nTEST 2: Run ingestion pipeline")

result = ingest_documents(
    uploaded_documents=uploaded_documents,
    storage_directory=storage_directory
)

for key, value in result.items():
    print(f"{key}: {value}")

assert result["total_files"] == 1
assert result["total_records"] > 0
assert result["total_chunks"] > 0
assert result["total_embeddings"] > 0

print("TEST 2 PASSED")


print("\nTEST 3: Verify saved vector store")

loaded_store = FAISSVectorStore.load(
    storage_directory
)

print("Stored vectors:", loaded_store.index.ntotal)

assert loaded_store.index.ntotal == result["total_chunks"]

print("TEST 3 PASSED")


print("\nTEST 4: Retrieve information")

query = "Which technologies does DocuMind use?"

retrieved_results = retrieve_documents(
    query=query,
    vector_store=loaded_store,
    top_k=3
)

for rank, item in enumerate(retrieved_results, start=1):

    print(f"\nRank {rank}")

    print("Filename:", item["filename"])

    print("Similarity:", round(item["score"], 4))

    print("Text:", item["text"])

assert len(retrieved_results) > 0

assert any(
    "faiss" in item["text"].lower()
    for item in retrieved_results
)

print("\nTEST 4 PASSED")


print("\nALL INGESTION TESTS PASSED!")
