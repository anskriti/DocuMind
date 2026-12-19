
def extract_txt_data(file_bytes, filename):
    """
    Extract text content from a TXT file.

    Args:
        file_bytes: Text file content in bytes.
        filename: Original text filename.

    Returns:
        A list containing extracted text and metadata.
    """

    # Try decoding the file using UTF-8
    try:
        extracted_text = file_bytes.decode("utf-8")

    # If UTF-8 fails, try Windows-compatible encoding
    except UnicodeDecodeError:
        extracted_text = file_bytes.decode("cp1252")

    # Remove unnecessary whitespace at the beginning and end
    extracted_text = extracted_text.strip()

    # Store extracted information
    extracted_content = [{
        "filename": filename,
        "content_type": "text",
        "text": extracted_text,
        "character_count": len(extracted_text)
    }]

    return extracted_content
