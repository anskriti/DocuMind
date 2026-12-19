
from docx import Document
from io import BytesIO


def extract_docx_text(file_bytes, filename):
    """
    Extract paragraphs and tables from a DOCX document.
    """

    # Convert raw bytes into a file-like object
    document_stream = BytesIO(file_bytes)

    # Open the Word document
    document = Document(document_stream)

    extracted_content = []

    # Extract paragraphs
    for paragraph_number, paragraph in enumerate(
        document.paragraphs, start=1
    ):
        text = paragraph.text.strip()

        if text:
            extracted_content.append({
                "filename": filename,
                "content_type": "paragraph",
                "paragraph_number": paragraph_number,
                "text": text
            })

    # Extract tables
    for table_number, table in enumerate(
        document.tables, start=1
    ):
        for row_number, row in enumerate(
            table.rows, start=1
        ):
            row_text = [
                cell.text.strip()
                for cell in row.cells
            ]

            extracted_content.append({
                "filename": filename,
                "content_type": "table",
                "table_number": table_number,
                "row_number": row_number,
                "text": " | ".join(row_text)
            })

    return extracted_content
