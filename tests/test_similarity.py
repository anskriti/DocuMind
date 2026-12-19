
from rag.embeddings import (
    generate_embedding,
    generate_embeddings
)

from rag.similarity import calculate_cosine_similarity


print("\nTEST 1: Generate query embedding")

query = "Tell me about programming languages."

query_embedding = generate_embedding(query)

print("Query embedding shape:", query_embedding.shape)


print("\nTEST 2: Generate document embeddings")

documents = [
    "Python is used for artificial intelligence development.",
    "Java supports object-oriented programming.",
    "Kolkata is a city in India."
]

document_embeddings = generate_embeddings(documents)

print("Document embeddings shape:", document_embeddings.shape)


print("\nTEST 3: Calculate cosine similarity")

scores = calculate_cosine_similarity(
    query_embedding,
    document_embeddings
)

for document, score in zip(documents, scores):
    print(f"\nSimilarity: {score:.4f}")
    print("Document:", document)


print("\nTEST 4: Rank documents")

ranked_indices = scores.argsort()[::-1]

for rank, index in enumerate(ranked_indices, start=1):
    print(f"\nRank {rank}")
    print("Score:", round(float(scores[index]), 4))
    print("Document:", documents[index])


assert scores.shape == (3,)
assert scores[0] > scores[2]
assert scores[1] > scores[2]

print("\nAll similarity tests completed successfully!")
