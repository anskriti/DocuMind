
from functools import lru_cache

from sentence_transformers import SentenceTransformer


# Model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "cpu"


@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE
    )

    return model


def validate_text_length(text, model):
    """
    Check whether text exceeds the model's token limit.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    tokens = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    if len(tokens) > model.max_seq_length:
        raise ValueError(
            f"Text contains {len(tokens)} tokens, but the model "
            f"supports only {model.max_seq_length}. "
            "Split the text into smaller chunks."
        )


def generate_embedding(text):
    """
    Generate an embedding for one text.
    """

    model = load_embedding_model()

    validate_text_length(text, model)

    embedding = model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding


def generate_embeddings(texts):
    """
    Generate embeddings for multiple texts.
    """

    if not isinstance(texts, list):
        raise TypeError("Input must be a list of strings.")

    if not texts:
        raise ValueError("The text list cannot be empty.")

    model = load_embedding_model()

    for text in texts:
        validate_text_length(text, model)

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings
