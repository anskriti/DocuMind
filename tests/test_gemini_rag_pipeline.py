
import tempfile

from services.ingestion_service import ingest_documents
from rag.vector_store import FAISSVectorStore
from rag.retrieval import retrieve_documents
from rag.embeddings import EMBEDDING_DIMENSION


print("\nTEST 1: Ingest a document")

document_text = """
DocuMind is an AI-powered Document Intelligence Assistant.

It supports PDF, DOCX, XLSX, CSV and TXT documents.

Users can upload documents and ask questions about their content.
The application uses Retrieval-Augmented Generation (RAG).

Gemini generates document embeddings and query embeddings.
FAISS stores vectors and performs similarity search.
"""

uploaded_documents = [
    {
        "filename": "documind_test.txt",
        "file_bytes": document_text.encode("utf-8"),
    }
]

with tempfile.TemporaryDirectory() as temp_directory:

    result = ingest_documents(
        uploaded_documents,
        storage_directory=temp_directory
    )

    assert result["total_chunks"] > 0
    assert result["embedding_dimension"] == EMBEDDING_DIMENSION

    print("Processed files:", result["processed_files"])
    print("Generated chunks:", result["total_chunks"])
    print("Embedding dimension:", result["embedding_dimension"])
    print("TEST 1 PASSED")

    print("\nTEST 2: Load the saved FAISS index")

    vector_store = FAISSVectorStore.load(temp_directory)

    assert vector_store.index.ntotal == result["total_chunks"]
    assert vector_store.index.d == EMBEDDING_DIMENSION

    print("Stored vectors:", vector_store.index.ntotal)
    print("Vector dimensions:", vector_store.index.d)
    print("TEST 2 PASSED")

    print("\nTEST 3: Retrieve relevant document content")

    query = "What is DocuMind designed to do?"

    retrieved_results = retrieve_documents(
        query=query,
        vector_store=vector_store,
        top_k=3,
        score_threshold=0.0
    )

    assert retrieved_results, "No documents were retrieved."

    print("Retrieved chunks:", len(retrieved_results))

    for item in retrieved_results:
        print("\nRetrieved text:")
        print(item["text"][:300])

    print("TEST 3 PASSED")

print("\nALL GEMINI RAG PIPELINE TESTS PASSED!")
