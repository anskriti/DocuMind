
import numpy as np


def calculate_cosine_similarity(
    query_embedding,
    document_embeddings
):
    """
    Compare one query embedding against multiple
    document embeddings using cosine similarity.
    """

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    document_embeddings = np.asarray(
        document_embeddings,
        dtype=np.float32
    )

    # Validate input dimensions
    if query_embedding.ndim != 1:
        raise ValueError(
            "Query embedding must be a 1D vector."
        )

    if document_embeddings.ndim != 2:
        raise ValueError(
            "Document embeddings must be a 2D array."
        )

    if query_embedding.shape[0] != document_embeddings.shape[1]:
        raise ValueError(
            "Query and document embeddings must have "
            "the same dimensions."
        )

    # Calculate dot products
    dot_products = np.dot(
        document_embeddings,
        query_embedding
    )

    # Calculate vector magnitudes
    query_norm = np.linalg.norm(query_embedding)

    document_norms = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    # Avoid division by zero
    denominators = query_norm * document_norms

    if query_norm == 0 or np.any(document_norms == 0):
        raise ValueError(
            "Embedding vectors cannot have zero magnitude."
        )

    # Calculate cosine similarity
    similarity_scores = dot_products / denominators

    return similarity_scores
