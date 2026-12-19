from document_processing.excel_parser import extract_excel_data

file_path = "data/uploads/sample.xlsx"

with open(file_path, "rb") as file:
    excel_bytes = file.read()

result = extract_excel_data(
    excel_bytes,
    "sample.xlsx"
)

for sheet in result:
    print("\nSheet:", sheet["sheet_name"])
    print("Columns:", sheet["columns"])
    print("Rows:", sheet["row_count"])
    print("Data:", sheet["data"])