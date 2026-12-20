
import numpy as np

from rag.embeddings import (
    generate_embedding,
    generate_embeddings,
    EMBEDDING_DIMENSION,
)
from rag.vector_store import FAISSVectorStore


print("\nTEST 1: Generate document embeddings")

documents = [
    "DocuMind is an AI-powered document intelligence assistant.",
    "Retrieval-Augmented Generation combines retrieval with language models.",
    "FAISS enables efficient similarity search over vector embeddings.",
]

document_embeddings = generate_embeddings(documents)

assert document_embeddings.shape == (
    len(documents),
    EMBEDDING_DIMENSION,
)

assert np.isfinite(document_embeddings).all()

print("Document embedding shape:", document_embeddings.shape)
print("TEST 1 PASSED")


print("\nTEST 2: Generate a query embedding")

query = "What is DocuMind?"

query_embedding = generate_embedding(query)

assert query_embedding.shape == (EMBEDDING_DIMENSION,)
assert np.isfinite(query_embedding).all()

print("Query embedding shape:", query_embedding.shape)
print("TEST 2 PASSED")


print("\nTEST 3: Verify embedding normalization")

document_norms = np.linalg.norm(
    document_embeddings,
    axis=1
)

query_norm = np.linalg.norm(query_embedding)

assert np.allclose(document_norms, 1.0, atol=1e-5)
assert np.isclose(query_norm, 1.0, atol=1e-5)

print("Document vector norms:", document_norms)
print("Query vector norm:", query_norm)
print("TEST 3 PASSED")


print("\nTEST 4: Store embeddings in FAISS")

vector_store = FAISSVectorStore(
    embedding_dimension=EMBEDDING_DIMENSION
)

metadata = [
    {
        "chunk_id": f"test_chunk_{i}",
        "document_id": "test_document",
        "filename": "test.txt",
        "text": text,
    }
    for i, text in enumerate(documents)
]

vector_store.add_embeddings(
    document_embeddings,
    metadata
)

assert vector_store.index.ntotal == len(documents)

print("FAISS stored vectors:", vector_store.index.ntotal)
print("FAISS dimensions:", vector_store.index.d)
print("TEST 4 PASSED")


print("\nTEST 5: Search using the query embedding")

scores, indices = vector_store.index.search(
    query_embedding.reshape(1, -1),
    2
)

assert indices.shape == (1, 2)
assert indices[0][0] >= 0

print("Retrieved vector indices:", indices)
print("Similarity scores:", scores)
print("TEST 5 PASSED")


print("\nALL GEMINI + FAISS INTEGRATION TESTS PASSED!")
