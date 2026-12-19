
from unittest.mock import patch

from services.comparison_service import compare_documents


# --------------------------------------------------
# SAMPLE DOCUMENTS
# --------------------------------------------------

DOCUMENT_1 = {
    "document_id": "document_1",
    "filename": "Candidate_A.pdf",
    "total_chunks": 3,
    "text": """
    Name: Rahul Sharma
    Education: B.Tech in Computer Science
    Skills: Python, Machine Learning, SQL
    Experience: 2 years
    """
}

DOCUMENT_2 = {
    "document_id": "document_2",
    "filename": "Candidate_B.pdf",
    "total_chunks": 4,
    "text": """
    Name: Priya Das
    Education: B.Tech in Information Technology
    Skills: Python, Java, Data Science
    Experience: 1 year
    """
}


# --------------------------------------------------
# TESTS
# --------------------------------------------------

def main():

    print("\nTEST 1: Validate document count")

    try:
        compare_documents(
            document_ids=["document_1"],
            vector_store=object()
        )
        raise AssertionError(
            "Comparison should require at least two documents."
        )

    except ValueError as error:
        print("Expected validation error:", error)

    print("TEST 1 PASSED")

    print("\nTEST 2: Validate duplicate document IDs")

    try:
        compare_documents(
            document_ids=["document_1", "document_1"],
            vector_store=object()
        )
        raise AssertionError(
            "Duplicate document IDs should be rejected."
        )

    except ValueError as error:
        print("Expected validation error:", error)

    print("TEST 2 PASSED")

    print("\nTEST 3: Compare two documents")

    mock_report = """
    # 1. OVERVIEW

    Candidate A has two years of experience.
    Candidate B has one year of experience.

    # 2. KEY SIMILARITIES

    Both candidates have a B.Tech degree and Python skills.

    # 3. KEY DIFFERENCES

    Candidate A has Machine Learning and SQL skills.
    Candidate B has Java and Data Science skills.

    # 4. FINAL SUMMARY

    Both candidates have technical backgrounds with
    different areas of expertise.
    """

    with patch(
        "services.comparison_service.get_document_text"
    ) as mock_get_document:

        with patch(
            "services.comparison_service._generate_text"
        ) as mock_generate:

            mock_get_document.side_effect = [
                DOCUMENT_1,
                DOCUMENT_2
            ]

            mock_generate.return_value = mock_report

            result = compare_documents(
                document_ids=[
                    "document_1",
                    "document_2"
                ],
                vector_store=object()
            )

    print("Documents compared:", result["total_documents"])

    for document in result["documents"]:
        print("Filename:", document["filename"])

    print("\nComparison report:")
    print(result["comparison"])

    assert result["total_documents"] == 2

    assert len(result["documents"]) == 2

    assert result["documents"][0]["filename"] == "Candidate_A.pdf"

    assert result["documents"][1]["filename"] == "Candidate_B.pdf"

    assert "KEY SIMILARITIES" in result["comparison"]

    print("\nTEST 3 PASSED")

    print("\nALL COMPARISON SERVICE TESTS PASSED!")


if __name__ == "__main__":
    main()
