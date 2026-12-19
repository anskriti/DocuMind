
from document_processing.docx_parser import extract_docx_text

file_path = "data/uploads/sample.docx"

with open(file_path, "rb") as file:
    docx_bytes = file.read()

result = extract_docx_text(
    docx_bytes,
    "sample.docx"
)

for item in result:
    print(item)
