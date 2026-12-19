
from document_processing.dispatcher import process_document
from document_processing.normalizer import normalize_document

from rag.chunking import (
    split_text_into_chunks,
    chunk_documents
)

import os


# --------------------------------------------------
# TEST 1: Test basic text chunking
# --------------------------------------------------

print("\nTEST 1: Basic text chunking")

sample_text = " ".join(
    [f"word{i}" for i in range(1, 1001)]
)

chunks = split_text_into_chunks(
    sample_text,
    chunk_size=400,
    chunk_overlap=50
)

print("Total words:", len(sample_text.split()))
print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(
        f"Chunk {index}:",
        len(chunk.split()),
        "words"
    )


# --------------------------------------------------
# TEST 2: Test document-level chunking
# --------------------------------------------------

print("\nTEST 2: Document-level chunking")

test_files = [
    "data/uploads/tcs.pdf",
    "data/uploads/sample.docx",
    "data/uploads/sample.xlsx",
    "data/uploads/sample.csv",
    "data/uploads/sample.txt"
]

all_chunks = []

for file_path in test_files:

    filename = os.path.basename(file_path)

    with open(file_path, "rb") as file:
        file_bytes = file.read()

    extracted_content = process_document(
        file_bytes,
        filename
    )

    normalized_records = normalize_document(
        extracted_content,
        filename
    )

    document_chunks = chunk_documents(
        normalized_records,
        chunk_size=400,
        chunk_overlap=50
    )

    all_chunks.extend(document_chunks)

    print("\nFile:", filename)
    print("Normalized records:", len(normalized_records))
    print("Generated chunks:", len(document_chunks))

    if document_chunks:
        print("\nFirst chunk:")
        print(document_chunks[0])


# --------------------------------------------------
# TEST 3: Verify chunk metadata
# --------------------------------------------------

print("\nTEST 3: Metadata verification")

if all_chunks:

    first_chunk = all_chunks[0]

    required_fields = [
        "chunk_id",
        "document_id",
        "filename",
        "content_type",
        "chunk_index",
        "text",
        "source"
    ]

    for field in required_fields:

        assert field in first_chunk, (
            f"Missing field: {field}"
        )

    print("All required metadata fields are present.")

print("\nAll chunking tests completed.")
# --------------------------------------------------
# TEST 4: Verify chunk IDs are unique
# --------------------------------------------------

print("\nTEST 4: Chunk ID uniqueness")

chunk_ids = [
    chunk["chunk_id"]
    for chunk in all_chunks
]

assert len(chunk_ids) == len(set(chunk_ids)), (
    "Duplicate chunk IDs found!"
)

print("All chunk IDs are unique.")