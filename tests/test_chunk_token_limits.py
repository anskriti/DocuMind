
from rag.embeddings import load_embedding_model

from rag.chunking import split_text_into_token_chunks


print("\nTEST 1: Load embedding model")

model = load_embedding_model()

print("Maximum model sequence length:", model.max_seq_length)

print("TEST 1 PASSED")


print("\nTEST 2: Create long sample text")

text = (
    "DocuMind is an AI-powered document intelligence assistant. "
    "It processes documents and retrieves relevant information. "
) * 100

print("Original text created.")

print("TEST 2 PASSED")


print("\nTEST 3: Generate token-aware chunks")

chunks = split_text_into_token_chunks(
    text=text,
    model=model,
    chunk_overlap=50
)

print("Generated chunks:", len(chunks))

assert len(chunks) > 1

print("TEST 3 PASSED")


print("\nTEST 4: Verify token limits")

for index, chunk in enumerate(chunks, start=1):

    tokens = model.tokenizer(
        chunk,
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    print(
        f"Chunk {index}: {len(tokens)} tokens"
    )

    assert len(tokens) <= model.max_seq_length

print("All chunks are within the token limit.")

print("TEST 4 PASSED")


print("\nALL TOKEN LIMIT TESTS PASSED!")
