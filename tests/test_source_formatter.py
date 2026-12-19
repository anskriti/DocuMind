
from services.source_formatter import format_source, format_sources


def test_source_formatter():

    print("\nTEST 1: PDF citation")

    pdf_source = {
        "filename": "architecture.pdf",
        "chunk_id": "pdf_chunk_1",
        "source": {
            "page_number": 3
        },
        "relevance_score": 0.91
    }

    result = format_source(pdf_source)

    print(result["citation"])

    assert result["citation"] == "architecture.pdf, Page 3"

    print("TEST 1 PASSED")


    print("\nTEST 2: DOCX paragraph citation")

    docx_source = {
        "filename": "report.docx",
        "chunk_id": "docx_chunk_1",
        "source": {
            "paragraph_number": 5
        },
        "relevance_score": 0.85
    }

    result = format_source(docx_source)

    print(result["citation"])

    assert result["citation"] == "report.docx, Paragraph 5"

    print("TEST 2 PASSED")


    print("\nTEST 3: DOCX table citation")

    table_source = {
        "filename": "report.docx",
        "chunk_id": "docx_chunk_2",
        "source": {
            "table_number": 2,
            "row_number": 4
        },
        "relevance_score": 0.88
    }

    result = format_source(table_source)

    print(result["citation"])

    assert result["citation"] == "report.docx, Table 2, Row 4"

    print("TEST 3 PASSED")


    print("\nTEST 4: Excel citation")

    excel_source = {
        "filename": "sales.xlsx",
        "chunk_id": "excel_chunk_1",
        "source": {
            "sheet_name": "2026",
            "row_number": 8
        },
        "relevance_score": 0.89
    }

    result = format_source(excel_source)

    print(result["citation"])

    assert result["citation"] == (
        "sales.xlsx, Sheet: 2026, Data row 8"
    )

    print("TEST 4 PASSED")


    print("\nTEST 5: CSV citation")

    csv_source = {
        "filename": "sales.csv",
        "chunk_id": "csv_chunk_1",
        "source": {
            "row_number": 8
        },
        "relevance_score": 0.82
    }

    result = format_source(csv_source)

    print(result["citation"])

    assert result["citation"] == "sales.csv, Data row 8"

    print("TEST 5 PASSED")


    print("\nTEST 6: TXT citation")

    txt_source = {
        "filename": "notes.txt",
        "chunk_id": "txt_chunk_1",
        "source": {
            "character_count": 300
        },
        "relevance_score": 0.80
    }

    result = format_source(txt_source)

    print(result["citation"])

    assert result["citation"] == "notes.txt, Text document"

    print("TEST 6 PASSED")


    print("\nTEST 7: Format multiple sources")

    results = format_sources([
        pdf_source,
        excel_source,
        csv_source
    ])

    assert len(results) == 3
    assert results[0]["filename"] == "architecture.pdf"
    assert results[1]["filename"] == "sales.xlsx"
    assert results[2]["filename"] == "sales.csv"

    print("Formatted sources:", len(results))
    print("TEST 7 PASSED")

    print("\nALL SOURCE FORMATTER TESTS PASSED!")


if __name__ == "__main__":
    test_source_formatter()
