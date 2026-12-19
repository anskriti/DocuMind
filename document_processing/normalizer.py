
import re
import uuid


def normalize_document(
    extracted_content,
    filename,
    document_id=None
):
    """
    Convert parser-specific output into a common
    document representation.

    Every document receives a unique document ID.
    """

    normalized_records = []

    # Generate a unique ID if one was not supplied.
    if document_id is None:

        safe_filename = re.sub(
            r"[^a-z0-9]+",
            "_",
            filename.lower()
        ).strip("_")

        document_id = (
            f"{safe_filename}_{uuid.uuid4().hex}"
        )

    for item in extracted_content:

        # Case 1: Excel or CSV data
        if "data" in item and isinstance(item["data"], list):

            for row_number, row in enumerate(
                item["data"], start=1
            ):

                row_text = ", ".join(
                    f"{column}: {value}"
                    for column, value in row.items()
                )

                normalized_records.append({
                    "document_id": document_id,
                    "filename": filename,
                    "content_type": "spreadsheet_row",
                    "text": row_text,
                    "source": {
                        "sheet_name": item.get("sheet_name"),
                        "row_number": row_number,
                        "columns": item.get("columns", [])
                    },
                    "structured_data": row
                })

        # Case 2: PDF, DOCX, or TXT content
        elif "text" in item:

            source_metadata = {
                key: value
                for key, value in item.items()
                if key not in [
                    "filename",
                    "text",
                    "data",
                    "columns",
                    "row_count"
                ]
            }

            normalized_records.append({
                "document_id": document_id,
                "filename": filename,
                "content_type": item.get(
                    "content_type", "text"
                ),
                "text": item["text"],
                "source": source_metadata
            })

    return normalized_records
