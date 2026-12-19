import pandas as pd
from io import BytesIO


def extract_excel_data(file_bytes, filename):
    """
    Extract structured data from all sheets of an Excel file.
    """

    # Convert bytes into an in-memory file
    excel_stream = BytesIO(file_bytes)

    # Read all sheets from the Excel workbook
    workbook = pd.read_excel(
        excel_stream,
        sheet_name=None
    )

    extracted_sheets = []

    # Process each worksheet
    for sheet_name, dataframe in workbook.items():

        # Convert the worksheet into a dictionary
        sheet_data = dataframe.fillna("").to_dict(
            orient="records"
        )

        # Create a text representation of the worksheet
        sheet_text = dataframe.fillna("").to_string(
            index=False
        )

        extracted_sheets.append({
            "filename": filename,
            "sheet_name": sheet_name,
            "columns": list(dataframe.columns),
            "row_count": len(dataframe),
            "data": sheet_data,
            "text": sheet_text
        })

    return extracted_sheets