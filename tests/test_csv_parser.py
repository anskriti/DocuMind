
from document_processing.csv_parser import extract_csv_data

file_path = "data/uploads/sample.csv"

# Open the CSV file in binary mode
with open(file_path, "rb") as file:
    csv_bytes = file.read()

# Extract CSV content
result = extract_csv_data(
    csv_bytes,
    "sample.csv"
)

# Display extracted information
for item in result:

    print("\nFilename:", item["filename"])
    print("Columns:", item["columns"])
    print("Rows:", item["row_count"])
    print("Data:", item["data"])
    print("Text:", item["text"])

