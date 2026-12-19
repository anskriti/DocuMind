
import os

from document_processing.pdf_parser import extract_pdf_text
from document_processing.docx_parser import extract_docx_text
from document_processing.excel_parser import extract_excel_data
from document_processing.csv_parser import extract_csv_data
from document_processing.txt_parser import extract_txt_data


def process_document(file_bytes, filename):
    """
    Identify the uploaded document type and call
    the appropriate parser.

    Args:
        file_bytes: Uploaded file content in bytes.
        filename: Original filename.

    Returns:
        Extracted document content.
    """

    # Get the file extension
    file_extension = os.path.splitext(filename)[1].lower()

    # Map file extensions to their parser functions
    parser_mapping = {
        ".pdf": extract_pdf_text,
        ".docx": extract_docx_text,
        ".xlsx": extract_excel_data,
        ".csv": extract_csv_data,
        ".txt": extract_txt_data
    }

    # Check whether the file format is supported
    if file_extension not in parser_mapping:
        raise ValueError(
            f"Unsupported file format: {file_extension}"
        )

    # Select the appropriate parser
    parser_function = parser_mapping[file_extension]

    # Extract document content
    extracted_content = parser_function(
        file_bytes,
        filename
    )

    return extracted_content
