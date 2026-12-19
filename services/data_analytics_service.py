
import math
import pandas as pd


# =========================================================
# 1. JSON-SAFE VALUE CONVERSION
# =========================================================

def make_json_safe(value):
    """
    Convert Pandas and NumPy values into JSON-safe values.
    """

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


# =========================================================
# 2. PREPARE DATAFRAME
# =========================================================

def prepare_dataframe(dataframe):
    """
    Normalize blank cells and infer numerical columns.

    Empty strings and whitespace-only strings are treated
    as missing values for analytics.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame.")

    dataframe = dataframe.copy()

    # Convert blank and whitespace-only strings to missing values.
    dataframe = dataframe.replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )

    # Infer numerical columns even if some cells are missing.
    for column in dataframe.columns:

        if (
            pd.api.types.is_object_dtype(dataframe[column])
            or pd.api.types.is_string_dtype(dataframe[column])
        ):

            non_missing = dataframe[column].dropna()

            if len(non_missing) == 0:
                continue

            converted = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            )

            if converted.notna().sum() == len(non_missing):
                dataframe[column] = converted

    return dataframe


# =========================================================
# 3. COLUMN PROFILING
# =========================================================

def profile_column(series):
    """
    Generate statistics and information for one column.
    """

    total_rows = len(series)
    missing_count = int(series.isna().sum())

    result = {
        "data_type": str(series.dtype),
        "total_values": total_rows,
        "missing_values": missing_count,
        "missing_percentage": (
            round((missing_count / total_rows) * 100, 2)
            if total_rows > 0 else 0
        ),
        "unique_values": int(series.nunique(dropna=True))
    }

    # Numerical columns
    if pd.api.types.is_numeric_dtype(series):

        numeric_series = pd.to_numeric(
            series,
            errors="coerce"
        )

        result["column_type"] = "numerical"

        result["statistics"] = {
            "sum": make_json_safe(numeric_series.sum()),
            "mean": make_json_safe(numeric_series.mean()),
            "median": make_json_safe(numeric_series.median()),
            "minimum": make_json_safe(numeric_series.min()),
            "maximum": make_json_safe(numeric_series.max()),
            "standard_deviation": make_json_safe(
                numeric_series.std()
            )
        }

    # Date columns
    elif pd.api.types.is_datetime64_any_dtype(series):

        result["column_type"] = "datetime"

        result["statistics"] = {
            "earliest": make_json_safe(series.min()),
            "latest": make_json_safe(series.max())
        }

    # Text and categorical columns
    else:

        result["column_type"] = "categorical"

        value_counts = (
            series.dropna()
            .value_counts()
            .head(5)
        )

        result["most_frequent_values"] = [
            {
                "value": make_json_safe(value),
                "count": int(count)
            }
            for value, count in value_counts.items()
        ]

    return result


# =========================================================
# 4. PROFILE A DATAFRAME
# =========================================================

def profile_dataframe(dataframe):
    """
    Generate a complete profile for a Pandas DataFrame.
    """

    dataframe = prepare_dataframe(dataframe)

    total_rows = len(dataframe)
    total_columns = len(dataframe.columns)

    column_profiles = {}

    for column in dataframe.columns:

        column_profiles[str(column)] = profile_column(
            dataframe[column]
        )

    duplicate_rows = int(
        dataframe.duplicated().sum()
    )

    numerical_columns = [
        str(column)
        for column in dataframe.columns
        if pd.api.types.is_numeric_dtype(dataframe[column])
    ]

    categorical_columns = [
        str(column)
        for column in dataframe.columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
        and not pd.api.types.is_datetime64_any_dtype(dataframe[column])
    ]

    total_missing = int(
        dataframe.isna().sum().sum()
    )

    total_cells = total_rows * total_columns

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "total_cells": total_cells,
        "duplicate_rows": duplicate_rows,
        "missing_cells": total_missing,
        "missing_percentage": (
            round((total_missing / total_cells) * 100, 2)
            if total_cells > 0 else 0
        ),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "column_profiles": column_profiles
    }


# =========================================================
# 5. RETRIEVE STRUCTURED SPREADSHEET RECORDS
# =========================================================

def get_spreadsheet_records(document_id, vector_store):
    """
    Retrieve structured spreadsheet rows from FAISS metadata.
    """

    if not document_id:
        raise ValueError("Document ID is required.")

    if not hasattr(vector_store, "metadata"):
        raise ValueError("Invalid vector store.")

    records = [
        item
        for item in vector_store.metadata
        if item.get("document_id") == document_id
        and item.get("content_type") == "spreadsheet_row"
        and isinstance(item.get("structured_data"), dict)
    ]

    if not records:
        raise ValueError(
            "No structured spreadsheet data found for this document."
        )

    records.sort(
        key=lambda item: (
            str(item.get("source", {}).get("sheet_name") or ""),
            item.get("source", {}).get("row_number", 0)
        )
    )

    return records


# =========================================================
# 6. AUTOMATIC SPREADSHEET PROFILING
# =========================================================

def profile_spreadsheet(document_id, vector_store):
    """
    Generate automatic analytics for Excel or CSV documents.

    Excel:
        Profiles every worksheet separately.

    CSV:
        Profiles its single table.
    """

    records = get_spreadsheet_records(
        document_id,
        vector_store
    )

    filename = records[0].get(
        "filename",
        "Unknown document"
    )

    grouped_records = {}

    for record in records:

        sheet_name = record.get(
            "source", {}
        ).get("sheet_name")

        if sheet_name not in grouped_records:
            grouped_records[sheet_name] = []

        grouped_records[sheet_name].append(
            record["structured_data"]
        )

    sheets = []

    for sheet_name, rows in grouped_records.items():

        dataframe = pd.DataFrame(rows)

        sheet_profile = profile_dataframe(
            dataframe
        )

        sheets.append({
            "sheet_name": (
                sheet_name
                if sheet_name is not None
                else "CSV Data"
            ),
            "profile": sheet_profile
        })

    return {
        "document_id": document_id,
        "filename": filename,
        "total_sheets": len(sheets),
        "total_rows": sum(
            sheet["profile"]["total_rows"]
            for sheet in sheets
        ),
        "sheets": sheets
    }
