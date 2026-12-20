
import os
import shutil

from rag.embeddings import (
    generate_embeddings,
    generate_embedding,
    EMBEDDING_DIMENSION
)

from rag.vector_store import FAISSVectorStore


print("\nTEST 1: Generate document embeddings")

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

assert embeddings.shape == (
    len(documents),
    EMBEDDING_DIMENSION
)

print("TEST 1 PASSED")


print("\nTEST 2: Create and populate vector store")

vector_store = FAISSVectorStore(
    embedding_dimension=EMBEDDING_DIMENSION
)

vector_store.add_embeddings(
    embeddings,
    documents
)

print("Stored vectors:", vector_store.index.ntotal)
print("Vector dimensions:", vector_store.index.d)

assert vector_store.index.ntotal == 3
assert vector_store.index.d == EMBEDDING_DIMENSION

print("TEST 2 PASSED")


print("\nTEST 3: Save vector store")

storage_directory = "data/vector_store_test"

if os.path.exists(storage_directory):
    shutil.rmtree(storage_directory)

vector_store.save(storage_directory)

assert os.path.exists(
    os.path.join(storage_directory, "faiss_index.bin")
)

assert os.path.exists(
    os.path.join(storage_directory, "metadata.pkl")
)

print("FAISS index saved.")
print("Metadata saved.")

print("TEST 3 PASSED")


print("\nTEST 4: Load vector store")

loaded_store = FAISSVectorStore.load(
    storage_directory
)

print("Loaded vectors:", loaded_store.index.ntotal)
print("Loaded metadata:", len(loaded_store.metadata))
print("Loaded dimensions:", loaded_store.index.d)

assert loaded_store.index.ntotal == 3
assert len(loaded_store.metadata) == 3
assert loaded_store.index.d == EMBEDDING_DIMENSION

print("TEST 4 PASSED")


print("\nTEST 5: Search after loading")

query = "Tell me about programming languages."

query_embedding = generate_embedding(query)

results = loaded_store.search(
    query_embedding,
    top_k=2
)

for rank, result in enumerate(results, start=1):

    print(f"\nRank {rank}")
    print("Similarity:", round(result["score"], 4))
    print("Filename:", result["metadata"]["filename"])
    print("Text:", result["metadata"]["text"])

assert len(results) == 2

assert results[0]["metadata"]["filename"] == "python.pdf"

print("TEST 5 PASSED")

print("\nALL PERSISTENCE TESTS PASSED!")
