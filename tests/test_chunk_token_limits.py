
from rag.chunking import split_text_into_token_chunks


print("\nTEST 1: Create long sample text")

text = (
    "DocuMind is an AI-powered document intelligence assistant. "
    "It processes documents and retrieves relevant information. "
) * 100

print("Original text created.")
print("TEST 1 PASSED")


print("\nTEST 2: Generate safe chunks")

chunks = split_text_into_token_chunks(
    text=text,
    chunk_size=400,
    chunk_overlap=50,
    max_chars=6000
)

print("Generated chunks:", len(chunks))

assert len(chunks) > 1

print("TEST 2 PASSED")


print("\nTEST 3: Verify chunk character limits")

for index, chunk in enumerate(chunks, start=1):

    print(
        f"Chunk {index}: "
        f"{len(chunk)} characters"
    )

    assert len(chunk) <= 6000

print("All chunks are within the character limit.")
print("TEST 3 PASSED")


print("\nTEST 4: Verify chunk content")

assert all(
    isinstance(chunk, str) and chunk.strip()
    for chunk in chunks
)

print("All chunks contain valid text.")
print("TEST 4 PASSED")


print("\nTEST 5: Verify invalid input")

try:

    split_text_into_token_chunks(
        text,
        chunk_size=0
    )

    raise AssertionError(
        "Expected ValueError for invalid chunk size."
    )

except ValueError:
    print("Invalid chunk size correctly rejected.")

print("TEST 5 PASSED")


print("\nALL CHUNKING TESTS PASSED!")
