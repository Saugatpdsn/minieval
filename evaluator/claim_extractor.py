
import re


def extract_claims(text: str) -> list[str]:
    """
    Split a generated answer into individual sentence-level claims.
    """

    if not text or not text.strip():
        return []

    # Split on sentence-ending punctuation.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    claims = []

    for sentence in sentences:
        sentence = sentence.strip()

        # Remove surrounding punctuation and ignore empty sentences.
        sentence = sentence.strip(" .!?")

        if sentence:
            claims.append(sentence)

    return claims
