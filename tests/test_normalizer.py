
from document_processing.dispatcher import process_document
from document_processing.normalizer import normalize_document

import os


test_files = [
    "data/uploads/tcs.pdf",
    "data/uploads/sample.docx",
    "data/uploads/sample.xlsx",
    "data/uploads/sample.csv",
    "data/uploads/sample.txt"
]


for file_path in test_files:

    filename = os.path.basename(file_path)

    print("\n" + "=" * 60)
    print("Testing:", filename)
    print("=" * 60)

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

    print("Normalized records:", len(normalized_records))

    if normalized_records:
        print("\nFirst normalized record:")
        print(normalized_records[0])
