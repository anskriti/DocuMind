
import numpy as np
from google.genai import types

from services.llm_service import get_gemini_client


# Gemini embedding configuration
MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

BATCH_SIZE = 8


def validate_text_length(text):
    """
    Validate input before sending it to Gemini.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")


def _generate_embeddings_batch(texts, task_type):
    """
    Generate embeddings using the Gemini Developer API.
    """

    client = get_gemini_client()

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    if not response.embeddings:
        raise RuntimeError("Gemini returned no embeddings.")

    embeddings = np.asarray(
        [item.values for item in response.embeddings],
        dtype=np.float32
    )

    if embeddings.shape != (
        len(texts),
        EMBEDDING_DIMENSION
    ):
        raise RuntimeError(
            "Unexpected embedding dimensions. "
            f"Expected ({len(texts)}, {EMBEDDING_DIMENSION}), "
            f"received {embeddings.shape}."
        )

    # Normalize vectors for FAISS inner-product similarity.
    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):
        raise RuntimeError(
            "Gemini returned a zero-length embedding."
        )

    embeddings = embeddings / norms

    return embeddings


def generate_embedding(text):
    """
    Generate one embedding for a search query.
    """

    validate_text_length(text)

    embeddings = _generate_embeddings_batch(
        [text],
        QUERY_TASK
    )

    return embeddings[0]


def generate_embeddings(texts):
    """
    Generate embeddings for multiple document chunks.
    """

    if not isinstance(texts, list):
        raise TypeError("Input must be a list of strings.")

    if not texts:
        raise ValueError(
            "The text list cannot be empty."
        )

    for text in texts:
        validate_text_length(text)

    all_embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        batch_embeddings = _generate_embeddings_batch(
            batch,
            DOCUMENT_TASK
        )

        all_embeddings.append(batch_embeddings)

    return np.vstack(all_embeddings)
