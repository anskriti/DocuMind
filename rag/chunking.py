
# =========================================================
# DOCUMIND - PROVIDER-INDEPENDENT DOCUMENT CHUNKING
# =========================================================

DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50

# Conservative character limit for embedding input.
# This is a safety heuristic, NOT an exact token count.
DEFAULT_MAX_CHARS = 6000


# =========================================================
# 1. WORD-BASED TEXT CHUNKING
# =========================================================

def split_text_into_chunks(
    text,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP
):
    """
    Split text into overlapping word-based chunks.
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

        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - chunk_overlap

    return chunks


# =========================================================
# 2. PROVIDER-INDEPENDENT SAFE CHUNKING
# =========================================================

def split_text_into_token_chunks(
    text,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    max_chars=DEFAULT_MAX_CHARS
):
    """
    Split text into conservative chunks without requiring
    a local embedding model or tokenizer.

    Uses:
    - Word count limit
    - Character count safety limit

    The function name is retained for compatibility.
    Character and word limits are not exact token counts.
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

    if max_chars <= 0:
        raise ValueError("Maximum characters must be positive.")

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):

        end = start
        current_length = 0

        while end < len(words) and end - start < chunk_size:

            word_length = len(words[end])

            additional_length = (
                word_length if end == start
                else word_length + 1
            )

            if current_length + additional_length > max_chars:
                break

            current_length += additional_length
            end += 1

        # Handle an exceptionally long individual word.
        if end == start:
            word = words[start]

            chunks.append(word[:max_chars])

            if len(word) > max_chars:
                remaining = word[max_chars:]

                # Preserve the remaining text as additional chunks.
                while remaining:
                    chunks.append(remaining[:max_chars])
                    remaining = remaining[max_chars:]

            start += 1
            continue

        chunk_text = " ".join(words[start:end])

        if chunk_text.strip():
            chunks.append(chunk_text)

        if end == len(words):
            break

        start = max(start + 1, end - chunk_overlap)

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
    chunk_number,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP
):
    """
    Split one normalized record into safe chunks.
    """

    text = record.get("text", "")

    text_chunks = split_text_into_token_chunks(
        text,
        chunk_size=chunk_size,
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
    chunk_number,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP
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
        chunk_size=chunk_size,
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
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP
):
    """
    Convert normalized records into safe chunks.

    Supported formats:
    - PDF
    - DOCX
    - XLSX
    - CSV
    - TXT

    Preserves source metadata and structured spreadsheet data.
    Does not load any local embedding model.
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

    all_chunks = []

    document_counters = {}

    paragraph_buffer = []

    def get_next_chunk_number(document_id):

        return document_counters.get(document_id, 1)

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

        chunk_number = get_next_chunk_number(document_id)

        chunks, next_number = _create_paragraph_group(
            paragraph_buffer,
            chunk_number,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        all_chunks.extend(chunks)

        update_chunk_counter(
            document_id,
            next_number
        )

        paragraph_buffer = []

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

            if new_word_count > chunk_size:

                flush_paragraph_buffer()

                chunk_number = get_next_chunk_number(
                    document_id
                )

                chunks, next_number = _split_record(
                    record,
                    chunk_number,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )

                all_chunks.extend(chunks)

                update_chunk_counter(
                    document_id,
                    next_number
                )

                continue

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

        chunk_number = get_next_chunk_number(document_id)

        chunks, next_number = _split_record(
            record,
            chunk_number,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        all_chunks.extend(chunks)

        update_chunk_counter(
            document_id,
            next_number
        )

    flush_paragraph_buffer()

    return all_chunks
