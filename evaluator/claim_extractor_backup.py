
import re


# Verbs supported by the current fact extractor.
FACT_VERBS = (
    "created",
    "invented",
    "developed",
    "released",
    "launched",
    "introduced",
)


def split_compound_claim(sentence: str) -> list[str]:
    """
    Split common compound factual statements into separate claims.

    Example:
    Python was created by Guido van Rossum and released in 1991.

    Becomes:
    Python was created by Guido van Rossum
    Python was released in 1991
    """

    sentence = sentence.strip().rstrip(" .!?")

    verbs = "|".join(FACT_VERBS)

    pattern = re.compile(
        rf"^(?P<subject>.+?)\s+was\s+"
        rf"(?P<first_predicate>.+?)\s+and\s+"
        rf"(?P<second_verb>{verbs})\s+"
        rf"(?P<second_complement>.+)$",
        re.IGNORECASE,
    )

    match = pattern.match(sentence)

    if not match:
        return [sentence] if sentence else []

    subject = match.group("subject").strip()
    first_predicate = match.group("first_predicate").strip()
    second_verb = match.group("second_verb").strip()
    second_complement = match.group("second_complement").strip()

    first_claim = f"{subject} was {first_predicate}"
    second_claim = f"{subject} was {second_verb} {second_complement}"

    return [first_claim, second_claim]


def extract_claims(text: str) -> list[str]:
    """
    Extract sentence-level claims and split supported compound patterns.
    """

    if not text or not text.strip():
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    claims = []

    for sentence in sentences:
        sentence = sentence.strip().strip(" .!?")

        if not sentence:
            continue

        atomic_claims = split_compound_claim(sentence)
        claims.extend(atomic_claims)

    return claims
