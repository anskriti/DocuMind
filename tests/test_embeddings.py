
import numpy as np

from rag.embeddings import (
    generate_embedding,
    generate_embeddings,
    EMBEDDING_DIMENSION,
)


print("\nTEST 1: Single text embedding")

text = "Python is a programming language."

embedding = generate_embedding(text)

print("Embedding shape:", embedding.shape)
print("First 10 values:", embedding[:10])

assert embedding.shape == (EMBEDDING_DIMENSION,)
assert np.isfinite(embedding).all()

print("TEST 1 PASSED")


print("\nTEST 2: Multiple text embeddings")

texts = [
    "Python is a programming language.",
    "Java is also a programming language.",
    "The weather is sunny today."
]

embeddings = generate_embeddings(texts)

print("Embeddings shape:", embeddings.shape)

assert embeddings.shape == (3, EMBEDDING_DIMENSION)
assert np.isfinite(embeddings).all()

print("TEST 2 PASSED")


print("\nTEST 3: Similarity comparison")

similarity_1 = np.dot(embeddings[0], embeddings[1])
similarity_2 = np.dot(embeddings[0], embeddings[2])

print("Python vs Java:", similarity_1)
print("Python vs Weather:", similarity_2)

assert similarity_1 > similarity_2

print("TEST 3 PASSED")


print("\nTEST 4: Embedding normalization")

norms = np.linalg.norm(embeddings, axis=1)

print("Embedding norms:", norms)

assert np.allclose(norms, 1.0, atol=1e-5)

print("TEST 4 PASSED")


print("\nALL GEMINI EMBEDDING TESTS PASSED!")
