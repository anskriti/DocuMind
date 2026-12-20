
from rag.embeddings import (
    generate_embeddings,
    generate_embedding,
    EMBEDDING_DIMENSION,
)

from rag.vector_store import FAISSVectorStore


print("\nTEST 1: Generate Gemini document embeddings")

documents = [
    {
        "chunk_id": "chunk_1",
        "filename": "python.pdf",
        "text": "Python is a programming language."
    },
    {
        "chunk_id": "chunk_2",
        "filename": "java.pdf",
        "text": "Java is an object-oriented programming language."
    },
    {
        "chunk_id": "chunk_3",
        "filename": "city.pdf",
        "text": "Kolkata is the capital of West Bengal."
    }
]

texts = [
    document["text"]
    for document in documents
]

embeddings = generate_embeddings(texts)

print("Embeddings shape:", embeddings.shape)

assert embeddings.shape == (3, EMBEDDING_DIMENSION)

print("TEST 1 PASSED")


print("\nTEST 2: Create FAISS vector store")

vector_store = FAISSVectorStore(
    embedding_dimension=EMBEDDING_DIMENSION
)

print("Initial vector count:", vector_store.index.ntotal)
print("FAISS dimensions:", vector_store.index.d)

assert vector_store.index.ntotal == 0
assert vector_store.index.d == EMBEDDING_DIMENSION

print("TEST 2 PASSED")


print("\nTEST 3: Add document embeddings")

vector_store.add_embeddings(
    embeddings,
    documents
)

print("Stored vectors:", vector_store.index.ntotal)

assert vector_store.index.ntotal == 3

print("TEST 3 PASSED")


print("\nTEST 4: Search relevant documents")

query = "Tell me about programming languages."

query_embedding = generate_embedding(query)

results = vector_store.search(
    query_embedding,
    top_k=2
)

for rank, result in enumerate(results, start=1):

    print(f"\nRank {rank}")
    print("Similarity:", round(result["score"], 4))
    print("Filename:", result["metadata"]["filename"])
    print("Text:", result["metadata"]["text"])


assert len(results) == 2
assert results[0]["score"] >= results[1]["score"]

print("\nTEST 4 PASSED")


print("\nALL FAISS VECTOR STORE TESTS PASSED!")
