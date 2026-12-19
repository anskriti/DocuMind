
import pandas as pd
from io import BytesIO


def extract_csv_data(file_bytes, filename):
    """
    Extract structured data from a CSV file.
    """

    # Convert bytes into a file-like object
    csv_stream = BytesIO(file_bytes)

    # Read the CSV file
    dataframe = pd.read_csv(
    csv_stream,
    sep=None,
    engine="python"
)

    # Handle missing values
    dataframe = dataframe.fillna("")

    # Convert rows into dictionaries
    csv_data = dataframe.to_dict(orient="records")

    # Convert the table into readable text
    csv_text = dataframe.to_string(index=False)

    # Store extracted information
    extracted_content = [{
        "filename": filename,
        "columns": list(dataframe.columns),
        "row_count": len(dataframe),
        "data": csv_data,
        "text": csv_text
    }]

    return extracted_content
