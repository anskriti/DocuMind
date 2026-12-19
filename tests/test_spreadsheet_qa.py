
import pandas as pd

from services.spreadsheet_qa_service import (
    calculate_total,
    calculate_highest_group,
    calculate_average
)


def test_spreadsheet_calculations():

    dataframe = pd.DataFrame({
        "Product": [
            "Laptop",
            "Mobile",
            "Chair",
            "Table",
            "Laptop",
            "Mobile"
        ],
        "Category": [
            "Electronics",
            "Electronics",
            "Furniture",
            "Furniture",
            "Electronics",
            "Electronics"
        ],
        "Quantity": [2, 5, 4, 2, 1, 3],
        "Unit Price": [
            50000, 20000, 3000, 8000, 50000, 20000
        ],
        "Revenue": [
            100000, 100000, 12000, 16000, 50000, 60000
        ]
    })

    records = [
        {
            "filename": "Sales.xlsx",
            "source": {
                "sheet_name": "Sales",
                "row_number": i + 2
            }
        }
        for i in range(len(dataframe))
    ]

    # TEST 1: Total revenue
    result = calculate_total(
        dataframe,
        "Revenue",
        "sales revenue",
        records,
        "Sales"
    )

    assert result["calculation"]["result"] == 338000

    print("TEST 1 PASSED: Total revenue = 338000")

    # TEST 2: Highest-revenue product
    result = calculate_highest_group(
        dataframe,
        "Product",
        "Revenue",
        "product",
        "revenue",
        records,
        "Sales"
    )

    assert result["calculation"]["highest_value"] == 160000
    assert result["calculation"]["winners"] == ["Mobile"]

    print("TEST 2 PASSED: Highest-revenue product = Mobile")

    # TEST 3: Highest-revenue category
    result = calculate_highest_group(
        dataframe,
        "Category",
        "Revenue",
        "category",
        "revenue",
        records,
        "Sales"
    )

    assert result["calculation"]["highest_value"] == 310000
    assert result["calculation"]["winners"] == ["Electronics"]

    print("TEST 3 PASSED: Highest-revenue category = Electronics")

    # TEST 4: Average unit price
    result = calculate_average(
        dataframe,
        "Unit Price",
        "unit price",
        records,
        "Sales"
    )

    assert round(result["calculation"]["result"], 2) == 25166.67

    print("TEST 4 PASSED: Average unit price = 25166.67")

    # TEST 5: Total expenses
    expenses = pd.DataFrame({
        "Expense": [
            "Marketing",
            "Salaries",
            "Rent",
            "Software"
        ],
        "Amount": [15000, 50000, 12000, 5000]
    })

    expense_records = [
        {
            "filename": "Sales.xlsx",
            "source": {
                "sheet_name": "Expenses",
                "row_number": i + 2
            }
        }
        for i in range(len(expenses))
    ]

    result = calculate_total(
        expenses,
        "Amount",
        "expenses",
        expense_records,
        "Expenses"
    )

    assert result["calculation"]["result"] == 82000

    print("TEST 5 PASSED: Total expenses = 82000")

    print("\nALL 5 SPREADSHEET CALCULATION TESTS PASSED!")


if __name__ == "__main__":
    test_spreadsheet_calculations()
