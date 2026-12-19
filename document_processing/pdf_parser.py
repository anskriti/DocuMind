
import pymupdf


def extract_pdf_text(file_bytes, filename):
    """
    Extract text from a PDF document.

    Args:
        file_bytes: PDF file content in bytes.
        filename: Original name of the PDF.

    Returns:
        A list containing extracted text and page metadata.
    """

    pdf_document = pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    )

    extracted_pages = []

    for page_number, page in enumerate(pdf_document, start=1):

        page_text = page.get_text("text")

        extracted_pages.append({
            "filename": filename,
            "page_number": page_number,
            "text": page_text
        })

    pdf_document.close()

    return extracted_pages
