
import re
import pandas as pd

from services.data_analytics_service import (
    get_spreadsheet_records,
    prepare_dataframe
)


# =========================================================
# 1. COLUMN NAME ALIASES
# =========================================================

COLUMN_ALIASES = {
    "revenue": [
        "revenue",
        "sales revenue",
        "total sales",
        "sales amount",
        "turnover"
    ],
    "product": [
        "product",
        "item",
        "product name",
        "item name"
    ],
    "category": [
        "category",
        "product category",
        "type"
    ],
    "expense": [
        "expense",
        "expenses",
        "expense type",
        "cost type"
    ],
    "amount": [
        "amount",
        "total amount",
        "expense amount",
        "cost"
    ],
    "unit_price": [
        "unit price",
        "selling price",
        "price per unit",
        "price"
    ],
    "quantity": [
        "quantity",
        "units sold",
        "units",
        "count"
    ]
}


# =========================================================
# 2. TEXT HELPERS
# =========================================================

def normalize_text(value):
    """
    Normalize text for matching questions and column names.
    """
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value).lower()
    ).strip()


def format_number(value):
    """
    Format numerical values for readable answers.
    """
    if pd.isna(value):
        return "N/A"

    return f"{float(value):,.2f}"


def find_column(dataframe, alias_group):
    """
    Find a column using known aliases.
    Exact matches are preferred over partial matches.
    """
    aliases = COLUMN_ALIASES.get(
        alias_group,
        [alias_group]
    )

    normalized_columns = {
        column: normalize_text(column)
        for column in dataframe.columns
    }

    # Exact match
    for alias in aliases:
        normalized_alias = normalize_text(alias)

        for column, normalized_column in normalized_columns.items():
            if normalized_column == normalized_alias:
                return column

    # Partial match
    for alias in aliases:
        normalized_alias = normalize_text(alias)

        for column, normalized_column in normalized_columns.items():
            if (
                normalized_alias in normalized_column
                or normalized_column in normalized_alias
            ):
                return column

    return None


# =========================================================
# 3. RETRIEVE SPREADSHEET DATA
# =========================================================

def load_spreadsheet_data(document_id, vector_store):
    """
    Retrieve all structured rows and reconstruct DataFrames
    for every worksheet.
    """
    records = get_spreadsheet_records(
        document_id,
        vector_store
    )

    if not records:
        raise ValueError(
            "No spreadsheet records were found for this document."
        )

    grouped = {}

    for record in records:
        sheet_name = record.get(
            "source", {}
        ).get("sheet_name")

        if sheet_name not in grouped:
            grouped[sheet_name] = []

        grouped[sheet_name].append(record)

    sheets = []

    for sheet_name, sheet_records in grouped.items():
        rows = [
            record["structured_data"]
            for record in sheet_records
        ]

        dataframe = prepare_dataframe(
            pd.DataFrame(rows)
        )

        dataframe = dataframe.reset_index(drop=True)

        sheets.append({
            "sheet_name": sheet_name or "CSV Data",
            "dataframe": dataframe,
            "records": sheet_records
        })

    return records[0].get("filename", "Unknown document"), sheets


# =========================================================
# 4. SELECT RELEVANT WORKSHEET
# =========================================================

def select_sheet(sheets, question, preferred_word=None):
    """
    Select the most relevant worksheet.
    Uses worksheet names and column names.
    """
    normalized_question = normalize_text(question)

    if preferred_word:
        matches = [
            sheet
            for sheet in sheets
            if preferred_word in normalize_text(
                sheet["sheet_name"]
            )
        ]

        if matches:
            return matches[0]

    # Prefer a worksheet containing words from the question.
    for sheet in sheets:
        sheet_name = normalize_text(
            sheet["sheet_name"]
        )

        if sheet_name and sheet_name in normalized_question:
            return sheet

    # If there is only one worksheet, use it.
    if len(sheets) == 1:
        return sheets[0]

    return None


# =========================================================
# 5. NUMERICAL COLUMN CONVERSION
# =========================================================

def get_numeric_series(dataframe, column):
    """
    Safely convert a column into numerical values.
    """
    if column not in dataframe.columns:
        raise ValueError(
            f"Column '{column}' was not found."
        )

    series = dataframe[column]

    if not pd.api.types.is_numeric_dtype(series):
        series = pd.to_numeric(
            series.astype(str).str.replace(
                r"[₹,$,\s]",
                "",
                regex=True
            ),
            errors="coerce"
        )

    return series


# =========================================================
# 6. SOURCE REFERENCES
# =========================================================

def build_sources(records, sheet_name=None):
    """
    Generate worksheet and row references for the answer.
    """
    sources = []

    for record in records:
        source = record.get("source", {})
        current_sheet = source.get("sheet_name")

        if (
            sheet_name is not None
            and current_sheet != sheet_name
        ):
            continue

        sources.append({
            "filename": record.get("filename"),
            "sheet_name": current_sheet or "CSV Data",
            "row_number": source.get("row_number")
        })

    return sources


# =========================================================
# 7. TOTAL CALCULATION
# =========================================================

def calculate_total(
    dataframe,
    column,
    label,
    records,
    sheet_name
):
    """
    Calculate the total of a numerical column.
    """
    series = get_numeric_series(
        dataframe,
        column
    )

    total = series.sum()

    return {
        "answer": (
            f"The total {label} is "
            f"{format_number(total)}."
        ),
        "calculation": {
            "operation": "sum",
            "column": str(column),
            "result": float(total)
        },
        "sources": build_sources(
            records,
            sheet_name
        )
    }


# =========================================================
# 8. CATEGORY-SPECIFIC TOTAL CALCULATION
# =========================================================

def calculate_category_total(
    dataframe,
    category_column,
    metric_column,
    category_value,
    records,
    sheet_name
):
    """
    Calculate the total metric for one specific category.

    Example:
        Total revenue from Electronics.
    """

    category_mask = (
        dataframe[category_column]
        .astype(str)
        .str.strip()
        .str.casefold()
        == str(category_value).strip().casefold()
    )

    filtered_dataframe = dataframe.loc[
        category_mask
    ].copy()

    if filtered_dataframe.empty:
        raise ValueError(
            f"No rows were found for category '{category_value}'."
        )

    numeric_values = get_numeric_series(
        filtered_dataframe,
        metric_column
    )

    total = numeric_values.sum()

    # Keep only source records belonging to the matched category.
    filtered_records = []

    for record in records:
        structured_data = record.get(
            "structured_data",
            {}
        )

        record_category = structured_data.get(
            category_column
        )

        if (
            str(record_category).strip().casefold()
            == str(category_value).strip().casefold()
        ):
            filtered_records.append(record)

    return {
        "answer": (
            f"The total {metric_column} for "
            f"{category_value} is "
            f"{format_number(total)}."
        ),
        "calculation": {
            "operation": "filtered_sum",
            "column": str(metric_column),
            "filter_column": str(category_column),
            "filter_value": str(category_value),
            "result": float(total)
        },
        "sources": build_sources(
            filtered_records,
            sheet_name
        )
    }


def find_category_in_question(question, dataframe, category_column):
    """
    Find an exact category value mentioned in the question.
    """
    normalized_question = normalize_text(question)

    category_values = (
        dataframe[category_column]
        .dropna()
        .unique()
    )

    for value in category_values:
        normalized_value = normalize_text(value)

        if not normalized_value:
            continue

        padded_question = f" {normalized_question} "
        padded_value = f" {normalized_value} "

        if padded_value in padded_question:
            return value

    return None


# =========================================================
# 9. HIGHEST-VALUE GROUP CALCULATION
# =========================================================

def calculate_highest_group(
    dataframe,
    group_column,
    metric_column,
    group_label,
    metric_label,
    records,
    sheet_name
):
    """
    Find the group with the highest aggregated metric.
    """
    working = dataframe[
        [group_column, metric_column]
    ].copy()

    working[metric_column] = get_numeric_series(
        dataframe,
        metric_column
    )

    working = working.dropna(
        subset=[group_column, metric_column]
    )

    if working.empty:
        raise ValueError(
            "There is not enough valid numerical data to calculate this."
        )

    grouped = (
        working.groupby(group_column)[metric_column]
        .sum()
        .sort_values(ascending=False)
    )

    highest_value = grouped.iloc[0]

    winners = grouped[
        grouped == highest_value
    ]

    winner_names = [
        str(value)
        for value in winners.index.tolist()
    ]

    winner_text = ", ".join(winner_names)

    answer = (
        f"{winner_text} generated the highest "
        f"{metric_label}, totaling "
        f"{format_number(highest_value)}."
    )

    return {
        "answer": answer,
        "calculation": {
            "operation": "group_by_and_sum",
            "grouped_by": str(group_column),
            "metric": str(metric_column),
            "highest_value": float(highest_value),
            "winners": winner_names,
            "all_group_totals": {
                str(key): float(value)
                for key, value in grouped.items()
            }
        },
        "sources": build_sources(
            records,
            sheet_name
        )
    }


# =========================================================
# 10. AVERAGE CALCULATION
# =========================================================

def calculate_average(
    dataframe,
    column,
    label,
    records,
    sheet_name
):
    """
    Calculate the arithmetic mean of a numerical column.
    """
    series = get_numeric_series(
        dataframe,
        column
    ).dropna()

    if series.empty:
        raise ValueError(
            f"No numerical values found in {column}."
        )

    average = series.mean()

    return {
        "answer": (
            f"The average {label} is "
            f"{format_number(average)}."
        ),
        "calculation": {
            "operation": "mean",
            "column": str(column),
            "result": float(average),
            "number_of_values": int(len(series))
        },
        "sources": build_sources(
            records,
            sheet_name
        )
    }


# =========================================================
# 11. MAIN QUESTION-ANSWERING FUNCTION
# =========================================================

def answer_spreadsheet_question(
    question,
    vector_store,
    document_id
):
    """
    Answer spreadsheet questions using Pandas calculations.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    filename, sheets = load_spreadsheet_data(
        document_id,
        vector_store
    )

    normalized_question = normalize_text(question)

    all_records = get_spreadsheet_records(
        document_id,
        vector_store
    )

    # -----------------------------------------------------
    # A. TOTAL EXPENSES
    # -----------------------------------------------------

    if any(word in normalized_question.split() for word in [
        "expense", "expenses", "spending", "spent"
    ]):

        selected = select_sheet(
            sheets,
            question,
            preferred_word="expense"
        )

        if selected is None:
            for sheet in sheets:
                amount_column = find_column(
                    sheet["dataframe"],
                    "amount"
                )

                if amount_column is not None:
                    selected = sheet
                    break

        if selected is None:
            raise ValueError(
                "Could not identify an expenses worksheet."
            )

        dataframe = selected["dataframe"]

        amount_column = find_column(
            dataframe,
            "amount"
        )

        if amount_column is None:
            raise ValueError(
                "No expense amount column was found."
            )

        result = calculate_total(
            dataframe,
            amount_column,
            "expenses",
            selected["records"],
            selected["sheet_name"]
        )

    # -----------------------------------------------------
    # B. HIGHEST-REVENUE PRODUCT
    # -----------------------------------------------------

    elif (
        any(word in normalized_question for word in [
            "highest", "most", "top", "best"
        ])
        and any(word in normalized_question for word in [
            "product", "item"
        ])
    ):

        selected = select_sheet(
            sheets,
            question,
            preferred_word="sales"
        )

        if selected is None:
            raise ValueError(
                "Could not identify the sales worksheet."
            )

        dataframe = selected["dataframe"]

        product_column = find_column(
            dataframe,
            "product"
        )

        revenue_column = find_column(
            dataframe,
            "revenue"
        )

        if product_column is None or revenue_column is None:
            raise ValueError(
                "Product or revenue column was not found."
            )

        result = calculate_highest_group(
            dataframe,
            product_column,
            revenue_column,
            "product",
            "revenue",
            selected["records"],
            selected["sheet_name"]
        )

    # -----------------------------------------------------
    # C. HIGHEST-REVENUE CATEGORY
    # -----------------------------------------------------

    elif (
        any(word in normalized_question for word in [
            "highest", "most", "top", "best"
        ])
        and "categor" in normalized_question
    ):

        selected = select_sheet(
            sheets,
            question,
            preferred_word="sales"
        )

        if selected is None:
            raise ValueError(
                "Could not identify the sales worksheet."
            )

        dataframe = selected["dataframe"]

        category_column = find_column(
            dataframe,
            "category"
        )

        revenue_column = find_column(
            dataframe,
            "revenue"
        )

        if category_column is None or revenue_column is None:
            raise ValueError(
                "Category or revenue column was not found."
            )

        result = calculate_highest_group(
            dataframe,
            category_column,
            revenue_column,
            "category",
            "revenue",
            selected["records"],
            selected["sheet_name"]
        )

    # -----------------------------------------------------
    # D. CATEGORY-SPECIFIC TOTAL REVENUE
    # -----------------------------------------------------

    elif (
        any(word in normalized_question.split() for word in [
            "total", "sum", "overall"
        ])
        and any(word in normalized_question.split() for word in [
            "revenue", "sales"
        ])
    ):

        selected = select_sheet(
            sheets,
            question,
            preferred_word="sales"
        )

        if selected is None:
            raise ValueError(
                "Could not identify the sales worksheet."
            )

        dataframe = selected["dataframe"]

        category_column = find_column(
            dataframe,
            "category"
        )

        revenue_column = find_column(
            dataframe,
            "revenue"
        )

        if category_column is not None:
            category_value = find_category_in_question(
                question,
                dataframe,
                category_column
            )
        else:
            category_value = None

        if category_value is not None:
            result = calculate_category_total(
                dataframe,
                category_column,
                revenue_column,
                category_value,
                selected["records"],
                selected["sheet_name"]
            )

        else:
            if revenue_column is None:
                raise ValueError(
                    "Revenue column was not found."
                )

            result = calculate_total(
                dataframe,
                revenue_column,
                "sales revenue",
                selected["records"],
                selected["sheet_name"]
            )

    # -----------------------------------------------------
    # E. AVERAGE CALCULATION
    # -----------------------------------------------------

    elif any(word in normalized_question for word in [
        "average", "mean"
    ]):

        selected = select_sheet(
            sheets,
            question,
            preferred_word="sales"
        )

        if selected is None:
            raise ValueError(
                "Could not identify the relevant worksheet."
            )

        dataframe = selected["dataframe"]

        if any(word in normalized_question for word in [
            "price", "selling"
        ]):

            column = find_column(
                dataframe,
                "unit_price"
            )

            label = "unit price"

        elif "quantity" in normalized_question:
            column = find_column(
                dataframe,
                "quantity"
            )

            label = "quantity"

        elif "revenue" in normalized_question:
            column = find_column(
                dataframe,
                "revenue"
            )

            label = "revenue"

        else:
            raise ValueError(
                "Please specify which column you want to average."
            )

        if column is None:
            raise ValueError(
                "The requested numerical column was not found."
            )

        result = calculate_average(
            dataframe,
            column,
            label,
            selected["records"],
            selected["sheet_name"]
        )

    # -----------------------------------------------------
    # F. UNSUPPORTED QUESTION
    # -----------------------------------------------------

    else:
        raise ValueError(
            "I could not identify the requested spreadsheet "
            "calculation. Try asking about total revenue, "
            "highest-revenue product, total expenses, "
            "highest-revenue category, or average unit price."
        )

    # -----------------------------------------------------
    # G. STANDARD RESPONSE
    # -----------------------------------------------------

    return {
        "question": question,
        "document_id": document_id,
        "filename": filename,
        "answer": result["answer"],
        "calculation": result["calculation"],
        "sources": result["sources"],
        "method": "pandas_structured_calculation"
    }
