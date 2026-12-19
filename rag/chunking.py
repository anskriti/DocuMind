
from rag.embeddings import load_embedding_model


# =========================================================
# 1. WORD-BASED TEXT CHUNKING
# =========================================================

def split_text_into_chunks(
    text,
    chunk_size=400,
    chunk_overlap=50
):
    """
    Split text into chunks based on word count.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative "
            "and smaller than chunk size."
        )

    words = text.split()

    chunks = []
    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break

        start = end - chunk_overlap

    return chunks


# =========================================================
# 2. TOKEN-BASED TEXT CHUNKING
# =========================================================

def split_text_into_token_chunks(
    text,
    model,
    chunk_overlap=50
):
    """
    Split text according to the embedding model's
    maximum token limit.

    Uses tokenizer offsets to preserve original text,
    including capitalization and punctuation.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        return []

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    tokenizer = model.tokenizer
    max_length = model.max_seq_length

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    max_content_tokens = max_length - special_tokens

    if max_content_tokens <= 0:
        raise ValueError(
            "Model token limit is too small."
        )

    if chunk_overlap >= max_content_tokens:
        raise ValueError(
            "Chunk overlap must be smaller than "
            "the available token limit."
        )

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    if not token_ids:
        return []

    # Return the original string unchanged when it fits.
    if len(token_ids) <= max_content_tokens:
        return [text]

    chunks = []
    start = 0

    while start < len(token_ids):

        end = min(
            start + max_content_tokens,
            len(token_ids)
        )

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk_text = text[char_start:char_end]

        if chunk_text.strip():

            chunk_tokens = tokenizer(
                chunk_text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )["input_ids"]

            if len(chunk_tokens) > max_length:
                raise ValueError(
                    "Generated chunk exceeds the model "
                    "token limit."
                )

            chunks.append(chunk_text)

        if end == len(token_ids):
            break

        start = end - chunk_overlap

    return chunks


# =========================================================
# 3. CREATE STANDARDIZED CHUNK
# =========================================================

def _create_chunk(
    record,
    chunk_text,
    chunk_number,
    source=None
):
    """
    Create a standardized chunk record.

    Preserves:
    - document ID
    - filename
    - chunk ID
    - chunk index
    - content type
    - source metadata
    - structured spreadsheet data
    """

    chunk = {
        "document_id": record["document_id"],
        "filename": record["filename"],

        "chunk_id": (
            f"{record['document_id']}_chunk_{chunk_number}"
        ),

        "chunk_index": chunk_number,

        "content_type": record.get(
            "content_type",
            "text"
        ),

        "text": chunk_text,

        "source": (
            source
            if source is not None
            else record.get("source", {})
        )
    }

    if "structured_data" in record:
        chunk["structured_data"] = record["structured_data"]

    return chunk


# =========================================================
# 4. SPLIT INDIVIDUAL RECORD
# =========================================================

def _split_record(
    record,
    model,
    chunk_number,
    chunk_overlap=50
):
    """
    Split one normalized record into token-limited chunks.
    """

    text = record.get("text", "")

    text_chunks = split_text_into_token_chunks(
        text,
        model,
        chunk_overlap=chunk_overlap
    )

    results = []

    for chunk_text in text_chunks:

        results.append(
            _create_chunk(
                record=record,
                chunk_text=chunk_text,
                chunk_number=chunk_number
            )
        )

        chunk_number += 1

    return results, chunk_number


# =========================================================
# 5. GROUP DOCX PARAGRAPHS
# =========================================================

def _create_paragraph_group(
    records,
    model,
    chunk_number,
    chunk_overlap=50
):
    """
    Combine short DOCX paragraphs into larger chunks.

    Preserve original paragraph text and paragraph numbers.
    """

    if not records:
        return [], chunk_number

    combined_text = "\n".join(
        record["text"]
        for record in records
    )

    paragraph_numbers = [
        record.get("source", {}).get("paragraph_number")
        for record in records
    ]

    segments = [
        {
            "paragraph_number": record.get(
                "source", {}
            ).get("paragraph_number"),

            "text": record["text"]
        }
        for record in records
    ]

    source = {
        "paragraph_numbers": paragraph_numbers,
        "segments": segments
    }

    text_chunks = split_text_into_token_chunks(
        combined_text,
        model,
        chunk_overlap=chunk_overlap
    )

    results = []

    base_record = records[0]

    for chunk_text in text_chunks:

        results.append(
            _create_chunk(
                record=base_record,
                chunk_text=chunk_text,
                chunk_number=chunk_number,
                source=source
            )
        )

        chunk_number += 1

    return results, chunk_number


# =========================================================
# 6. MAIN DOCUMENT CHUNKING PIPELINE
# =========================================================

def chunk_documents(
    normalized_records,
    chunk_size=400,
    chunk_overlap=50
):
    """
    Convert normalized records into token-limited chunks.

    Supported formats:
    - PDF
    - DOCX
    - XLSX
    - CSV
    - TXT

    Preserves source metadata and structured spreadsheet data.
    """

    if not isinstance(normalized_records, list):
        raise TypeError(
            "normalized_records must be a list."
        )

    if not normalized_records:
        return []

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative "
            "and smaller than chunk size."
        )

    # Load the embedding model once.
    model = load_embedding_model()

    all_chunks = []

    # Maintain independent numbering for each document.
    document_counters = {}

    # Buffer short DOCX paragraphs.
    paragraph_buffer = []

    def get_next_chunk_number(document_id):

        current_number = document_counters.get(
            document_id,
            1
        )

        return current_number

    def update_chunk_counter(document_id, next_number):

        document_counters[document_id] = next_number

    def flush_paragraph_buffer():
        """
        Process buffered DOCX paragraphs.
        """

        nonlocal paragraph_buffer

        if not paragraph_buffer:
            return

        document_id = paragraph_buffer[0]["document_id"]

        chunk_number = get_next_chunk_number(
            document_id
        )

        chunks, next_number = _create_paragraph_group(
            paragraph_buffer,
            model,
            chunk_number,
            chunk_overlap=chunk_overlap
        )

        all_chunks.extend(chunks)

        update_chunk_counter(
            document_id,
            next_number
        )

        paragraph_buffer = []

    # Process every normalized record.
    for record in normalized_records:

        document_id = record.get("document_id")
        filename = record.get("filename")
        text = record.get("text", "")

        content_type = record.get(
            "content_type",
            "text"
        )

        if not document_id:
            raise ValueError(
                "Every record must have a document_id."
            )

        if not filename:
            raise ValueError(
                "Every record must have a filename."
            )

        if not isinstance(text, str):
            raise TypeError(
                f"Text must be a string in {filename}."
            )

        if not text.strip():
            continue

        # -------------------------------------------------
        # DOCX PARAGRAPHS
        # -------------------------------------------------

        if content_type == "paragraph":

            # Never combine paragraphs from different files.
            if (
                paragraph_buffer
                and paragraph_buffer[0]["document_id"] != document_id
            ):
                flush_paragraph_buffer()

            current_word_count = sum(
                len(item["text"].split())
                for item in paragraph_buffer
            )

            new_word_count = len(text.split())

            # Handle an oversized paragraph independently.
            if new_word_count > chunk_size:

                flush_paragraph_buffer()

                chunk_number = get_next_chunk_number(
                    document_id
                )

                chunks, next_number = _split_record(
                    record,
                    model,
                    chunk_number,
                    chunk_overlap=chunk_overlap
                )

                all_chunks.extend(chunks)

                update_chunk_counter(
                    document_id,
                    next_number
                )

                continue

            # Flush the group when it reaches the word limit.
            if (
                paragraph_buffer
                and current_word_count + new_word_count > chunk_size
            ):
                flush_paragraph_buffer()

            paragraph_buffer.append(record)

            continue

        # -------------------------------------------------
        # OTHER DOCUMENT CONTENT
        # -------------------------------------------------

        flush_paragraph_buffer()

        chunk_number = get_next_chunk_number(
            document_id
        )

        chunks, next_number = _split_record(
            record,
            model,
            chunk_number,
            chunk_overlap=chunk_overlap
        )

        all_chunks.extend(chunks)

        update_chunk_counter(
            document_id,
            next_number
        )

    # Process remaining DOCX paragraphs.
    flush_paragraph_buffer()

    return all_chunks
