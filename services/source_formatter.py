
import os


def format_source(source_record):
    """
    Convert a QA source record into a readable citation.

    Expected input:
    {
        "filename": "report.pdf",
        "chunk_id": "report_pdf_chunk_1",
        "source": {"page_number": 1},
        "relevance_score": 0.85
    }
    """

    if not isinstance(source_record, dict):
        raise TypeError("Source record must be a dictionary.")

    filename = source_record.get("filename") or "Unknown file"
    metadata = source_record.get("source") or {}

    if not isinstance(metadata, dict):
        raise TypeError("Source metadata must be a dictionary.")

    extension = os.path.splitext(filename)[1].lower()

    location = "Document"

    # PDF citation
    if extension == ".pdf":
        page_number = metadata.get("page_number")

        if page_number is not None:
            location = f"Page {page_number}"

    # DOCX citation
    elif extension == ".docx":

        table_number = metadata.get("table_number")
        row_number = metadata.get("row_number")
        paragraph_number = metadata.get("paragraph_number")

        if table_number is not None:
            location = f"Table {table_number}"

            if row_number is not None:
                location += f", Row {row_number}"

        elif paragraph_number is not None:
            location = f"Paragraph {paragraph_number}"

    # Excel citation
    elif extension in [".xlsx", ".xls"]:

        sheet_name = metadata.get("sheet_name")
        row_number = metadata.get("row_number")

        parts = []

        if sheet_name is not None:
            parts.append(f"Sheet: {sheet_name}")

        if row_number is not None:
            parts.append(f"Data row {row_number}")

        if parts:
            location = ", ".join(parts)

    # CSV citation
    elif extension == ".csv":

        row_number = metadata.get("row_number")

        if row_number is not None:
            location = f"Data row {row_number}"

    # TXT citation
    elif extension == ".txt":
        location = "Text document"

    citation = f"{filename}, {location}"

    return {
        "filename": filename,
        "location": location,
        "citation": citation,
        "chunk_id": source_record.get("chunk_id"),
        "relevance_score": source_record.get("relevance_score")
    }


def format_sources(source_records):
    """
    Format a list of QA source records.
    """

    if not isinstance(source_records, list):
        raise TypeError("Source records must be a list.")

    return [
        format_source(source_record)
        for source_record in source_records
    ]
