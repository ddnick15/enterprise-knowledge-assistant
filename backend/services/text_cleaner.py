import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Clean extracted document text without changing its meaning.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace non-breaking spaces with regular spaces
    text = text.replace("\u00a0", " ")

    # Remove invisible soft hyphen characters
    text = text.replace("\u00ad", "")

    # Join words split by a hyphen at a line break
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)

    # Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning and end of each line
    text = "\n".join(
        line.strip() for line in text.split("\n")
    )

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
