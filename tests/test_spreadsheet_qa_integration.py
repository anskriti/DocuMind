
from pathlib import Path

from rag.vector_store import FAISSVectorStore
from services.spreadsheet_qa_service import (
    answer_spreadsheet_question
)


# Actual session containing Sales..xlsx
SESSION_ID = "ed3d977b-2294-4146-9146-1213c280f299"

DOCUMENT_ID = (
    "sales_xlsx_91a70d1e54544c009a0d74320910c135"
)

STORAGE_DIRECTORY = (
    Path("data") / "sessions" / SESSION_ID
)


def main():

    print("\nTEST 1: Load spreadsheet document store")

    vector_store = FAISSVectorStore.load(
        STORAGE_DIRECTORY
    )

    print("Total vectors:", vector_store.index.ntotal)

    assert vector_store.index.ntotal > 0

    print("TEST 1 PASSED")

    questions = [
        {
            "question": "What is the total sales revenue?",
            "expected": 338000
        },
        {
            "question": "Which product generated the highest revenue?",
            "expected": 160000
        },
        {
            "question": "What is the total expense?",
            "expected": 82000
        },
        {
            "question": "Which category generated the most revenue?",
            "expected": 310000
        },
        {
            "question": "What is the average selling price?",
            "expected": 25166.666666666668
        }
    ]

    print("\nTEST 2: Answer questions using actual Excel data")

    for index, item in enumerate(questions, start=1):

        print("\n" + "=" * 65)
        print(f"QUESTION {index}: {item['question']}")
        print("=" * 65)

        result = answer_spreadsheet_question(
            question=item["question"],
            vector_store=vector_store,
            document_id=DOCUMENT_ID
        )

        print("Filename:", result["filename"])
        print("Answer:", result["answer"])
        print("Calculation:", result["calculation"])
        print("Method:", result["method"])

        assert result["method"] == "pandas_structured_calculation"

        actual_value = (
            result["calculation"].get("result")
            or result["calculation"].get("highest_value")
        )

        assert actual_value is not None

        assert abs(
            actual_value - item["expected"]
        ) < 0.01, (
            f"Expected {item['expected']}, "
            f"but got {actual_value}"
        )

        assert result["sources"], "Source references are missing."

        print(f"QUESTION {index} PASSED")

    print("\n" + "=" * 65)
    print("ALL SPREADSHEET INTEGRATION TESTS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
