
import uuid
import requests
import streamlit as st
import pandas as pd


# --------------------------------------------------
# BACKEND CONFIGURATION
# --------------------------------------------------

BACKEND_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# SESSION INITIALIZATION
# --------------------------------------------------

def initialize_session():

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    if "uploaded_documents" not in st.session_state:
        st.session_state.uploaded_documents = []

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "summaries" not in st.session_state:
        st.session_state.summaries = {}

    if "understandings" not in st.session_state:
        st.session_state.understandings = {}

    if "comparison_result" not in st.session_state:
        st.session_state.comparison_result = None

    if "analytics_results" not in st.session_state:
        st.session_state.analytics_results = {}

    # Separate question history for each spreadsheet
    if "spreadsheet_chat_history" not in st.session_state:
        st.session_state.spreadsheet_chat_history = {}


# --------------------------------------------------
# BACKEND HEALTH CHECK
# --------------------------------------------------

def check_backend():

    try:
        response = requests.get(
            f"{BACKEND_URL}/health",
            timeout=5
        )

        return response.status_code == 200

    except requests.exceptions.RequestException:
        return False


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

def upload_documents(uploaded_files):

    files = []

    for file in uploaded_files:

        files.append(
            (
                "files",
                (
                    file.name,
                    file.getvalue(),
                    file.type or "application/octet-stream"
                )
            )
        )

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/documents",
        files=files,
        timeout=300
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# GENERAL QUESTION ANSWERING
# --------------------------------------------------

def ask_question(question):

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/questions",
        json={"question": question},
        timeout=120
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# SPREADSHEET QUESTION ANSWERING
# --------------------------------------------------

def ask_spreadsheet_question(document_id, question):

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/documents/"
        f"{document_id}/questions",
        json={
            "question": question
        },
        timeout=120
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# DOCUMENT SUMMARIZATION
# --------------------------------------------------

def summarize_document(document_id):

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/documents/"
        f"{document_id}/summary",
        timeout=180
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# DOCUMENT UNDERSTANDING
# --------------------------------------------------

def understand_document(document_id):

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/documents/"
        f"{document_id}/understanding",
        timeout=300
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# MULTI-DOCUMENT COMPARISON
# --------------------------------------------------

def compare_documents(document_ids):

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/compare",
        json={
            "document_ids": document_ids
        },
        timeout=300
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# SPREADSHEET ANALYTICS
# --------------------------------------------------

def analyze_spreadsheet(document_id):

    response = requests.post(
        f"{BACKEND_URL}/sessions/"
        f"{st.session_state.session_id}/documents/"
        f"{document_id}/analytics",
        timeout=180
    )

    if response.status_code == 200:
        return response.json()

    raise Exception(response.text)


# --------------------------------------------------
# DISPLAY SPREADSHEET ANSWER
# --------------------------------------------------

def display_spreadsheet_answer(result):

    st.markdown("**Answer**")

    st.success(result.get("answer", "No answer returned."))

    calculation = result.get("calculation", {})

    if calculation:

        with st.expander("🧮 View Calculation Details"):

            st.json(calculation)

    sources = result.get("sources", [])

    if sources:

        with st.expander("📑 View Source Rows"):

            source_dataframe = pd.DataFrame(sources)

            preferred_columns = [
                "filename",
                "sheet_name",
                "row_number"
            ]

            available_columns = [
                column
                for column in preferred_columns
                if column in source_dataframe.columns
            ]

            if available_columns:

                st.dataframe(
                    source_dataframe[available_columns],
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.dataframe(
                    source_dataframe,
                    use_container_width=True,
                    hide_index=True
                )

    st.caption(
        f"Calculation method: "
        f"{result.get('method', 'Not specified')}"
    )


# --------------------------------------------------
# DISPLAY SPREADSHEET QUESTION HISTORY
# --------------------------------------------------

def display_spreadsheet_chat(document_id):

    history = st.session_state.spreadsheet_chat_history.get(
        document_id,
        []
    )

    for message in history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("result"):

                display_spreadsheet_answer(
                    message["result"]
                )


# --------------------------------------------------
# DISPLAY NUMERICAL STATISTICS
# --------------------------------------------------

def display_numerical_statistics(column_name, statistics):

    st.markdown(f"**{column_name}**")

    metric_names = [
        ("Sum", "sum"),
        ("Mean", "mean"),
        ("Median", "median"),
        ("Minimum", "minimum"),
        ("Maximum", "maximum"),
        ("Standard Deviation", "standard_deviation")
    ]

    available_metrics = [
        (label, statistics[key])
        for label, key in metric_names
        if key in statistics
    ]

    for start in range(0, len(available_metrics), 3):

        metric_columns = st.columns(3)

        for index, (label, value) in enumerate(
            available_metrics[start:start + 3]
        ):

            metric_columns[index].metric(
                label,
                f"{value:,.2f}" if isinstance(value, (int, float))
                else str(value)
            )


# --------------------------------------------------
# DISPLAY CATEGORICAL DISTRIBUTION
# --------------------------------------------------

def display_categorical_distribution(column_name, profile):

    st.markdown(f"**{column_name}**")

    values = profile.get("most_frequent_values", [])

    if not values:
        st.info("No categorical values available.")
        return

    chart_data = pd.DataFrame(
        {
            "Count": [
                item["count"]
                for item in values
            ]
        },
        index=[
            str(item["value"])
            for item in values
        ]
    )

    st.bar_chart(chart_data)

    with st.expander(f"View {column_name} frequency details"):

        st.dataframe(
            pd.DataFrame(values),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# DISPLAY SPREADSHEET ANALYTICS
# --------------------------------------------------

def display_spreadsheet_analytics(result):

    st.success("Spreadsheet analytics generated successfully!")

    st.subheader("📊 Spreadsheet Overview")

    overview_columns = st.columns(3)

    overview_columns[0].metric(
        "Total Sheets",
        result.get("total_sheets", 0)
    )

    overview_columns[1].metric(
        "Total Data Rows",
        result.get("total_rows", 0)
    )

    overview_columns[2].metric(
        "Document",
        result.get("filename", "Spreadsheet")
    )

    st.divider()

    st.subheader("📑 Sheet-wise Analysis")

    for sheet in result.get("sheets", []):

        sheet_name = sheet.get("sheet_name", "Unnamed Sheet")
        profile = sheet.get("profile", {})

        with st.expander(
            f"📄 {sheet_name}",
            expanded=True
        ):

            # SHEET OVERVIEW

            st.markdown("#### Sheet Overview")

            sheet_columns = st.columns(4)

            sheet_columns[0].metric(
                "Rows",
                profile.get("total_rows", 0)
            )

            sheet_columns[1].metric(
                "Columns",
                profile.get("total_columns", 0)
            )

            sheet_columns[2].metric(
                "Missing Cells",
                profile.get("missing_cells", 0)
            )

            sheet_columns[3].metric(
                "Duplicate Rows",
                profile.get("duplicate_rows", 0)
            )

            st.caption(
                f"Missing data percentage: "
                f"{profile.get('missing_percentage', 0)}%"
            )

            st.divider()

            # NUMERICAL COLUMNS

            st.markdown("#### 🔢 Numerical Column Analysis")

            numerical_columns = profile.get(
                "numerical_columns", []
            )

            column_profiles = profile.get(
                "column_profiles", {}
            )

            if numerical_columns:

                for column_name in numerical_columns:

                    column_profile = column_profiles.get(
                        column_name, {}
                    )

                    statistics = column_profile.get(
                        "statistics", {}
                    )

                    display_numerical_statistics(
                        column_name,
                        statistics
                    )

                    st.caption(
                        f"Unique values: "
                        f"{column_profile.get('unique_values', 0)}"
                    )

                    st.divider()

            else:

                st.info("No numerical columns found.")

            # CATEGORICAL COLUMNS

            st.markdown("#### 🏷️ Categorical Column Analysis")

            categorical_columns = profile.get(
                "categorical_columns", []
            )

            if categorical_columns:

                for column_name in categorical_columns:

                    column_profile = column_profiles.get(
                        column_name, {}
                    )

                    display_categorical_distribution(
                        column_name,
                        column_profile
                    )

            else:

                st.info("No categorical columns found.")

            # DATA QUALITY

            st.divider()

            st.markdown("#### 🧹 Data Quality Report")

            quality_columns = st.columns(3)

            quality_columns[0].metric(
                "Total Cells",
                profile.get("total_cells", 0)
            )

            quality_columns[1].metric(
                "Missing Cells",
                profile.get("missing_cells", 0)
            )

            quality_columns[2].metric(
                "Duplicate Rows",
                profile.get("duplicate_rows", 0)
            )

            if (
                profile.get("missing_cells", 0) == 0
                and profile.get("duplicate_rows", 0) == 0
            ):

                st.success(
                    "No missing cells or duplicate rows detected."
                )

            else:

                st.warning(
                    "Potential data quality issues were detected. "
                    "Review the missing values and duplicate rows."
                )


# --------------------------------------------------
# MAIN STREAMLIT APPLICATION
# --------------------------------------------------

def render_app():

    st.set_page_config(
        page_title="DocuMind",
        page_icon="📚",
        layout="wide"
    )

    initialize_session()

    # --------------------------------------------------
    # APPLICATION HEADER
    # --------------------------------------------------

    st.title("📚 DocuMind")

    st.subheader(
        "AI-Powered Document Intelligence Assistant"
    )

    st.write(
        "Upload your documents and interact with "
        "them using natural language."
    )

    # --------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------

    st.sidebar.header("System Status")

    if check_backend():
        st.sidebar.success("Backend Connected")
    else:
        st.sidebar.error("Backend Offline")

    st.sidebar.markdown("### Session Information")

    st.sidebar.code(
        st.session_state.session_id,
        language=None
    )

    st.sidebar.caption("Complete Session ID")

    st.sidebar.divider()

    st.sidebar.markdown(
        """
        **Supported Formats**

        - PDF
        - DOCX
        - XLSX
        - CSV
        - TXT
        """
    )

    # --------------------------------------------------
    # DOCUMENT UPLOAD
    # --------------------------------------------------

    st.divider()

    st.header("📂 Upload Your Documents")

    uploaded_files = st.file_uploader(
        "Choose your documents",
        type=["pdf", "docx", "xlsx", "csv", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        disabled=not uploaded_files,
        use_container_width=True
    ):

        try:

            with st.spinner("Processing documents..."):

                result = upload_documents(uploaded_files)

            new_documents = result.get(
                "processed_documents", []
            )

            existing_ids = {
                document["document_id"]
                for document in st.session_state.uploaded_documents
            }

            for document in new_documents:

                if document["document_id"] not in existing_ids:

                    st.session_state.uploaded_documents.append(
                        document
                    )

                    existing_ids.add(document["document_id"])

            st.success(
                f"Successfully processed "
                f"{result['total_files']} document(s)!"
            )

            st.write(
                f"Total chunks: {result['total_chunks']}"
            )

            st.rerun()

        except Exception as error:

            st.error(f"Upload failed: {error}")

    # --------------------------------------------------
    # DOCUMENT DASHBOARD
    # --------------------------------------------------

    st.divider()

    st.header("📑 Your Documents")

    if not st.session_state.uploaded_documents:

        st.info("Upload documents to get started.")

    else:

        for index, document in enumerate(
            st.session_state.uploaded_documents
        ):

            document_id = document["document_id"]
            filename = document.get("filename", "Unknown Document")

            file_extension = filename.lower().rsplit(".", 1)[-1]

            is_spreadsheet = file_extension in ["xlsx", "csv"]

            with st.container(border=True):

                st.markdown(
                    f"**📄 {filename}**"
                )

                st.caption(
                    f"Document ID: {document_id}"
                )

                if is_spreadsheet:

                    col1, col2, col3 = st.columns(3)

                else:

                    col1, col2 = st.columns(2)
                    col3 = None

                # SUMMARY BUTTON

                with col1:

                    if st.button(
                        "📝 Summarize Document",
                        key=f"summary_{document_id}",
                        use_container_width=True
                    ):

                        try:

                            with st.spinner(
                                "Generating document summary..."
                            ):

                                result = summarize_document(
                                    document_id
                                )

                            st.session_state.summaries[
                                document_id
                            ] = result["summary"]

                            st.success(
                                "Document summary generated!"
                            )

                        except Exception as error:

                            st.error(
                                f"Summarization failed: {error}"
                            )

                # UNDERSTANDING BUTTON

                with col2:

                    if st.button(
                        "🧠 Understand Document",
                        key=f"understanding_{document_id}",
                        use_container_width=True
                    ):

                        try:

                            with st.spinner(
                                "Analyzing document..."
                            ):

                                result = understand_document(
                                    document_id
                                )

                            st.session_state.understandings[
                                document_id
                            ] = result["understanding"]

                            st.success(
                                "Document understanding generated!"
                            )

                        except Exception as error:

                            st.error(
                                f"Document understanding failed: {error}"
                            )

                # SPREADSHEET ANALYTICS BUTTON

                if is_spreadsheet:

                    with col3:

                        if st.button(
                            "📊 Analyze Spreadsheet",
                            key=f"analytics_{document_id}",
                            use_container_width=True
                        ):

                            try:

                                with st.spinner(
                                    "Analyzing spreadsheet data..."
                                ):

                                    result = analyze_spreadsheet(
                                        document_id
                                    )

                                st.session_state.analytics_results[
                                    document_id
                                ] = result

                                st.success(
                                    "Spreadsheet analysis completed!"
                                )

                            except Exception as error:

                                st.error(
                                    f"Spreadsheet analysis failed: {error}"
                                )

                # DISPLAY SUMMARY

                if document_id in st.session_state.summaries:

                    with st.expander(
                        "📋 View Document Summary"
                    ):

                        st.markdown(
                            st.session_state.summaries[
                                document_id
                            ]
                        )

                # DISPLAY UNDERSTANDING

                if document_id in st.session_state.understandings:

                    with st.expander(
                        "🧠 View Document Understanding Report"
                    ):

                        st.markdown(
                            st.session_state.understandings[
                                document_id
                            ]
                        )

                # DISPLAY SPREADSHEET ANALYTICS

                if document_id in st.session_state.analytics_results:

                    with st.expander(
                        "📊 View Spreadsheet Analytics",
                        expanded=True
                    ):

                        display_spreadsheet_analytics(
                            st.session_state.analytics_results[
                                document_id
                            ]
                        )

                # --------------------------------------------------
                # SPREADSHEET QUESTION ANSWERING
                # --------------------------------------------------

                if is_spreadsheet:

                    st.divider()

                    st.markdown("### 💬 Ask This Spreadsheet")

                    st.caption(
                        "Ask numerical questions about this spreadsheet. "
                        "DocuMind uses Pandas to calculate answers directly "
                        "from the spreadsheet data."
                    )

                    form_key = f"spreadsheet_question_form_{document_id}"

                    with st.form(key=form_key):

                        spreadsheet_question = st.text_input(
                            "Your question",
                            placeholder=(
                                "Example: What is the total sales revenue?"
                            ),
                            key=f"spreadsheet_input_{document_id}"
                        )

                        submitted = st.form_submit_button(
                            "🔍 Ask Spreadsheet",
                            use_container_width=True
                        )

                    if submitted:

                        if not spreadsheet_question.strip():

                            st.warning(
                                "Please enter a question first."
                            )

                        else:

                            history = (
                                st.session_state
                                .spreadsheet_chat_history
                                .setdefault(document_id, [])
                            )

                            history.append({
                                "role": "user",
                                "content": spreadsheet_question
                            })

                            try:

                                with st.spinner(
                                    "Calculating answer from spreadsheet data..."
                                ):

                                    result = ask_spreadsheet_question(
                                        document_id,
                                        spreadsheet_question
                                    )

                                history.append({
                                    "role": "assistant",
                                    "content": result.get(
                                        "answer",
                                        "No answer returned."
                                    ),
                                    "result": result
                                })

                            except Exception as error:

                                history.append({
                                    "role": "assistant",
                                    "content": f"Question failed: {error}"
                                })

                    # DISPLAY SPREADSHEET CHAT HISTORY

                    display_spreadsheet_chat(document_id)

    # --------------------------------------------------
    # MULTI-DOCUMENT COMPARISON
    # --------------------------------------------------

    st.divider()

    st.header("⚖️ Compare Multiple Documents")

    st.write(
        "Select two or more uploaded documents to generate "
        "an AI-powered comparison report."
    )

    if len(st.session_state.uploaded_documents) < 2:

        st.info(
            "Upload at least two documents to use comparison."
        )

    else:

        document_options = {}

        for index, document in enumerate(
            st.session_state.uploaded_documents
        ):

            label = (
                f"{document['filename']} "
                f"({document['document_id'][:8]})"
            )

            document_options[label] = document["document_id"]

        selected_labels = st.multiselect(
            "Select documents to compare",
            options=list(document_options.keys()),
            max_selections=5,
            placeholder="Choose at least two documents"
        )

        if st.button(
            "⚖️ Compare Selected Documents",
            disabled=len(selected_labels) < 2,
            use_container_width=True
        ):

            selected_ids = [
                document_options[label]
                for label in selected_labels
            ]

            try:

                with st.spinner(
                    "Comparing documents using Gemini AI..."
                ):

                    result = compare_documents(selected_ids)

                st.session_state.comparison_result = result

                st.success(
                    "Document comparison completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Comparison failed: {error}"
                )

        # DISPLAY COMPARISON REPORT

        comparison_result = st.session_state.comparison_result

        if comparison_result:

            st.subheader("📊 Comparison Report")

            st.caption(
                f"Documents compared: "
                f"{comparison_result['total_documents']}"
            )

            for document in comparison_result["documents"]:

                st.write(
                    f"📄 {document['filename']} "
                    f"({document['total_chunks']} chunks)"
                )

            st.divider()

            st.markdown(
                comparison_result["comparison"]
            )

    # --------------------------------------------------
    # GENERAL DOCUMENT QUESTION ANSWERING
    # --------------------------------------------------

    st.divider()

    st.header("💬 Ask Your Documents")

    st.caption(
        "Use this section for questions across your uploaded "
        "PDF, DOCX, TXT and other documents."
    )

    if not st.session_state.uploaded_documents:

        st.info(
            "Upload and process documents before asking questions."
        )

    else:

        # DISPLAY CHAT HISTORY

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message.get("sources"):

                    with st.expander("View Sources"):

                        for source in message["sources"]:

                            st.write(
                                f"📄 {source['citation']}"
                            )

                            if source.get("relevance_score") is not None:

                                st.caption(
                                    f"Relevance: "
                                    f"{source['relevance_score']:.3f}"
                                )

        # CHAT INPUT

        question = st.chat_input(
            "Ask something about your documents..."
        )

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("Thinking..."):

                        result = ask_question(question)

                    answer = result["answer"]

                    st.markdown(answer)

                    sources = result.get(
                        "formatted_sources", []
                    )

                    if sources:

                        with st.expander("View Sources"):

                            for source in sources:

                                st.write(
                                    f"📄 {source['citation']}"
                                )

                                if source.get("relevance_score") is not None:

                                    st.caption(
                                        f"Relevance: "
                                        f"{source['relevance_score']:.3f}"
                                    )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    st.error(
                        f"Question failed: {error}"
                    )


if __name__ == "__main__":
    render_app()
