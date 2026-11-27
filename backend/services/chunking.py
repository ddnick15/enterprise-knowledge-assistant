
import hashlib
import re
import tiktoken


ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return the number of tokens in a string."""
    return len(ENCODING.encode(text))


def make_chunk(
    text: str,
    metadata: dict,
    chunk_index: int,
    strategy: str
) -> dict:
    """Create a chunk while preserving document metadata."""

    source = metadata.get("source", "unknown")
    page = metadata.get("page_number")

    # Stable ID: same document, page, strategy and chunk
    # will generate the same ID.
    identity = f"{source}|{page}|{strategy}|{chunk_index}|{text}"
    chunk_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:20]

    return {
        "chunk_id": chunk_id,
        "text": text,
        "token_count": count_tokens(text),
        "metadata": {
            **metadata,
            "chunk_index": chunk_index,
            "strategy": strategy
        }
    }


def fixed_size_chunking(
    text: str,
    metadata: dict,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[dict]:
    """
    Split text into fixed-size token windows.

    Example:
      chunk_size = 500
      overlap = 50
      step = 450
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "overlap must be >= 0 and less than chunk_size"
        )

    tokens = ENCODING.encode(text)

    if not tokens:
        return []

    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(tokens), step):
        end = min(start + chunk_size, len(tokens))

        chunk_text = ENCODING.decode(tokens[start:end])

        chunks.append(
            make_chunk(
                text=chunk_text,
                metadata=metadata,
                chunk_index=len(chunks),
                strategy="fixed"
            )
        )

        if end == len(tokens):
            break

    return chunks


def split_into_sentences(text: str) -> list[str]:
    """
    Basic sentence-aware splitting.

    Treat paragraph breaks as boundaries too.
    This is intentionally lightweight, not a
    complete linguistic sentence tokenizer.
    """

    parts = re.split(
        r"(?<=[.!?])\s+|\n+",
        text.strip()
    )

    return [part.strip() for part in parts if part.strip()]


def sentence_chunking(
    text: str,
    metadata: dict,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[dict]:
    """
    Group sentences without exceeding chunk_size.

    overlap is a token budget used to carry
    complete trailing sentences into the next chunk.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "overlap must be >= 0 and less than chunk_size"
        )

    sentences = split_into_sentences(text)

    if not sentences:
        return []

    # Break unusually long sentences using fixed-size
    # chunking. This enforces the token-size limit.
    units = []

    for sentence in sentences:
        if count_tokens(sentence) <= chunk_size:
            units.append(sentence)
        else:
            fragments = fixed_size_chunking(
                sentence,
                metadata,
                chunk_size=chunk_size,
                overlap=0
            )
            units.extend(
                fragment["text"] for fragment in fragments
            )

    chunks = []
    current = []
    index = 0

    while index < len(units):
        unit = units[index]
        candidate = " ".join(current + [unit])

        if count_tokens(candidate) <= chunk_size:
            current.append(unit)
            index += 1
            continue

        if not current:
            # Defensive fallback
            current = [unit]
            index += 1

        chunks.append(
            make_chunk(
                text=" ".join(current),
                metadata=metadata,
                chunk_index=len(chunks),
                strategy="sentence"
            )
        )

        # Retain trailing complete units within
        # the requested overlap budget.
        carry = []

        for previous in reversed(current):
            candidate_carry = [previous] + carry

            if count_tokens(" ".join(candidate_carry)) > overlap:
                break

            carry = candidate_carry

        # Avoid overlap consuming the entire next chunk.
        while carry and count_tokens(
            " ".join(carry + [unit])
        ) > chunk_size:
            carry.pop(0)

        current = carry

    if current:
        final_text = " ".join(current)

        # Avoid emitting an overlap-only final chunk.
        if not chunks or final_text != chunks[-1]["text"]:
            chunks.append(
                make_chunk(
                    text=final_text,
                    metadata=metadata,
                    chunk_index=len(chunks),
                    strategy="sentence"
                )
            )

    return chunks
