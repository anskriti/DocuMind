
from document_processing.dispatcher import process_document

import os


# Sample files to test
sample_files = [
    "data/uploads/tcs.pdf",
    "data/uploads/sample.docx",
    "data/uploads/sample.xlsx",
    "data/uploads/sample.csv",
    "data/uploads/sample.txt"
]


for file_path in sample_files:

    print("\n" + "=" * 50)
    print("Testing:", file_path)

    # Read file in binary mode
    with open(file_path, "rb") as file:
        file_bytes = file.read()

    filename = os.path.basename(file_path)

    # Process using the central dispatcher
    result = process_document(file_bytes, filename)

    print("Successfully processed:", filename)
    print("Extracted items:", len(result))

    # Display a preview of extracted content
    if result:
        print("First extracted item:")
        print(result[0])
