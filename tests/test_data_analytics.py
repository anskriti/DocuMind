
import pandas as pd

from services.data_analytics_service import (
    profile_dataframe,
    profile_spreadsheet
)


def test_dataframe_profiling():

    print("\nTEST 1: DataFrame profiling")

    dataframe = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop", "Tablet"],
        "Sales": [50000, 20000, 50000, None],
        "Quantity": [2, 5, 2, 3]
    })

    result = profile_dataframe(dataframe)

    assert result["total_rows"] == 4
    assert result["total_columns"] == 3
    assert result["duplicate_rows"] == 1
    assert result["missing_cells"] == 1

    assert result["column_profiles"]["Sales"]["column_type"] == "numerical"

    assert result["column_profiles"]["Sales"]["statistics"]["sum"] == 120000

    assert result["column_profiles"]["Product"]["column_type"] == "categorical"

    print("DataFrame profiling passed.")
    print(result)

    print("TEST 1 PASSED")


def test_spreadsheet_profiling():

    print("\nTEST 2: Spreadsheet profiling")

    class MockVectorStore:

        metadata = [
            {
                "document_id": "sales_test",
                "filename": "sales.xlsx",
                "content_type": "spreadsheet_row",
                "source": {
                    "sheet_name": "Sales",
                    "row_number": 1
                },
                "structured_data": {
                    "Product": "Laptop",
                    "Sales": 50000
                }
            },
            {
                "document_id": "sales_test",
                "filename": "sales.xlsx",
                "content_type": "spreadsheet_row",
                "source": {
                    "sheet_name": "Sales",
                    "row_number": 2
                },
                "structured_data": {
                    "Product": "Mobile",
                    "Sales": 20000
                }
            }
        ]

    result = profile_spreadsheet(
        "sales_test",
        MockVectorStore()
    )

    assert result["filename"] == "sales.xlsx"
    assert result["total_sheets"] == 1
    assert result["total_rows"] == 2

    sales_profile = result["sheets"][0]["profile"]

    assert sales_profile["column_profiles"]["Sales"]["statistics"]["sum"] == 70000

    print("Spreadsheet profiling passed.")
    print(result)

    print("TEST 2 PASSED")


if __name__ == "__main__":

    test_dataframe_profiling()
    test_spreadsheet_profiling()

    print("\nALL DATA ANALYTICS TESTS PASSED")
