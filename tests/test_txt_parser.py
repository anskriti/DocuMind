
from document_processing.txt_parser import extract_txt_data

file_path = "data/uploads/sample.txt"

# Read the TXT file in binary mode
with open(file_path, "rb") as file:
    txt_bytes = file.read()

# Extract text
result = extract_txt_data(
    txt_bytes,
    "sample.txt"
)

# Display extracted information
for item in result:

    print("\nFilename:", item["filename"])
    print("Content Type:", item["content_type"])
    print("Character Count:", item["character_count"])
    print("Extracted Text:")
    print(item["text"])
