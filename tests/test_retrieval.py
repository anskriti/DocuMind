
from rag.embeddings import (
    generate_embeddings,
    EMBEDDING_DIMENSION,
)

from rag.vector_store import FAISSVectorStore

from rag.retrieval import retrieve_documents


print("\nTEST 1: Prepare sample documents")

documents = [
    {
        "chunk_id": "chunk_1",
        "filename": "python.pdf",
        "text": "Python is a programming language used in AI and machine learning.",
        "source": {
            "page_number": 1
        }
    },
    {
        "chunk_id": "chunk_2",
        "filename": "java.pdf",
        "text": "Java is an object-oriented programming language used in enterprise applications.",
        "source": {
            "page_number": 2
        }
    },
    {
        "chunk_id": "chunk_3",
        "filename": "kolkata.pdf",
        "text": "Kolkata is the capital city of West Bengal.",
        "source": {
            "page_number": 1
        }
    }
]

texts = [
    document["text"]
    for document in documents
]

print("Total documents:", len(documents))
print("TEST 1 PASSED")


print("\nTEST 2: Generate Gemini embeddings")

embeddings = generate_embeddings(texts)

print("Embedding shape:", embeddings.shape)

assert embeddings.shape == (
    len(documents),
    EMBEDDING_DIMENSION
)

print("TEST 2 PASSED")


print("\nTEST 3: Create and populate FAISS")

vector_store = FAISSVectorStore(
    embedding_dimension=EMBEDDING_DIMENSION
)

vector_store.add_embeddings(
    embeddings,
    documents
)

print("Stored vectors:", vector_store.index.ntotal)
print("FAISS dimensions:", vector_store.index.d)

assert vector_store.index.ntotal == 3
assert vector_store.index.d == EMBEDDING_DIMENSION

print("TEST 3 PASSED")


print("\nTEST 4: Retrieve relevant documents")

query = "Which programming language is used in AI?"

results = retrieve_documents(
    query=query,
    vector_store=vector_store,
    top_k=2
)

for rank, document in enumerate(results, start=1):

    print(f"\nRank {rank}")

    print("Similarity:", round(document["score"], 4))

    print("Chunk ID:", document["chunk_id"])

    print("Filename:", document["filename"])

    print("Text:", document["text"])

    print("Source:", document["source"])


assert len(results) == 2

assert results[0]["filename"] == "python.pdf"

assert results[0]["source"]["page_number"] == 1

print("\nTEST 4 PASSED")


print("\nTEST 5: Validate empty query")

try:

    retrieve_documents(
        query="   ",
        vector_store=vector_store
    )

    raise AssertionError(
        "Empty query should have raised ValueError."
    )

except ValueError:

    print("Empty query correctly rejected.")

print("TEST 5 PASSED")


print("\nALL RETRIEVAL TESTS PASSED!")
