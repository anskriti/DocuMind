
from document_processing.pdf_parser import extract_pdf_text

with open("data/uploads/tcs.pdf", "rb") as file:
    pdf_bytes = file.read()

result = extract_pdf_text(pdf_bytes, "tcs.pdf")

for page in result:
    print(f"\nPage: {page['page_number']}")
    print(page["text"][:500])
