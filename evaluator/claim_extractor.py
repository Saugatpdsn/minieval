
import re


FACT_VERBS = (
    "created",
    "invented",
    "developed",
    "released",
    "launched",
    "introduced",
    "completed",
    "painted",
    "located",
)


def split_compound_claim(sentence: str) -> list[str]:
    """
    Split selected compound factual statements.

    Example:
        Python was created by Guido van Rossum and released in 1991.

    Becomes:
        Python was created by Guido van Rossum
        Python was released in 1991
    """

    sentence = sentence.strip().rstrip(" .!?")

    if not sentence:
        return []

    verbs = "|".join(FACT_VERBS)

    pattern = re.compile(
        rf"^(?P<subject>.+?)\s+was\s+"
        rf"(?P<first_predicate>.+?)\s+and\s+"
        rf"(?P<second_verb>{verbs})\s+"
        rf"(?P<second_complement>.+)$",
        re.IGNORECASE,
    )

    match = pattern.match(sentence)

    if match:
        subject = match.group("subject").strip()
        first_predicate = match.group("first_predicate").strip()
        second_verb = match.group("second_verb").strip()
        second_complement = match.group("second_complement").strip()

        return [
            f"{subject} was {first_predicate}",
            f"{subject} was {second_verb} {second_complement}",
        ]

    # Handle:
    # Eiffel Tower is located in Paris and was completed in 1889.
    location_pattern = re.compile(
        r"^(?P<subject>.+?)\s+"
        r"(?P<first_predicate>is\s+located\s+in\s+.+?)\s+and\s+"
        r"was\s+(?P<second_predicate>completed\s+in\s+.+)$",
        re.IGNORECASE,
    )

    match = location_pattern.match(sentence)

    if match:
        subject = match.group("subject").strip()

        return [
            f"{subject} {match.group('first_predicate').strip()}",
            f"{subject} was {match.group('second_predicate').strip()}",
        ]

    return [sentence]


def extract_claims(text: str) -> list[str]:
    """
    Extract sentence-level claims and split supported compound patterns.

    This is a lightweight sentence splitter, not a full NLP parser.
    """

    if not text or not text.strip():
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    claims = []

    for sentence in sentences:
        sentence = sentence.strip().strip(" .!?")

        if not sentence:
            continue

        claims.extend(split_compound_claim(sentence))

    return claims
