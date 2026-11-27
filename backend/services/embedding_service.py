
from functools import lru_cache

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


@lru_cache(maxsize=1)
def get_model():
    """
    Load the model once and reuse it.
    Runs locally on the CPU.
    """
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate document embeddings locally.
    """

    if not texts:
        return []

    if any(not isinstance(text, str) or not text.strip()
           for text in texts):
        raise ValueError("All texts must be non-empty strings.")

    model = get_model()

    # Prevent silent truncation of long passages.
    for index, text in enumerate(texts):
        token_length = len(
            model.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False
            )
        )

        if token_length > model.max_seq_length:
            raise ValueError(
                f"Text {index} contains {token_length} "
                f"model tokens, exceeding the limit "
                f"of {model.max_seq_length}. "
                "Use smaller chunks."
            )

    vectors = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return vectors.tolist()


def generate_query_embedding(question: str) -> list[float]:
    """
    Generate a local embedding for an employee question.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    # BGE recommends an instruction prefix for
    # short-to-passage retrieval queries.
    query_text = QUERY_PREFIX + question

    return generate_embeddings([query_text])[0]
