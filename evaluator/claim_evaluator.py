
import re

from evaluator.semantic import semantic_similarity
from evaluator.claim_extractor import extract_claims


# Extract simple subject-relation-object facts.
FACT_PATTERN = re.compile(
    r"^\s*"
    r"(?P<subject>[A-Z][A-Za-z0-9+#.-]*(?:\s+[A-Z][A-Za-z0-9+#.-]*)*)"
    r"\s+(?i:was|is)\s+"
    r"(?:(?i:first)\s+)?"
    r"(?P<verb>(?i:created|invented|developed|released|launched|introduced))"
    r"\s+(?P<prep>(?i:by|in))\s+"
    r"(?P<object>[^.!?,;]+?)"
    r"\s*$"
)


def normalize_value(value: str) -> str:
    """Normalize extracted fact values."""

    return re.sub(r"\s+", " ", value.strip()).lower()


def extract_relation_facts(text: str) -> dict:
    """
    Extract facts sentence by sentence.

    Example:
    Python was created by Guido van Rossum.

    ('python', 'created_by') -> 'guido van rossum'
    """

    facts = {}

    sentences = extract_claims(text)

    for sentence in sentences:
        match = FACT_PATTERN.match(sentence)

        if not match:
            continue

        subject = normalize_value(match.group("subject"))
        verb = match.group("verb").lower()
        prep = match.group("prep").lower()
        obj = normalize_value(match.group("object"))

        if verb in {"created", "invented", "developed"} and prep == "by":
            relation = "created_by"

        elif verb in {"released", "launched", "introduced"} and prep == "in":
            relation = "released_in"

        else:
            continue

        facts[(subject, relation)] = obj

    return facts


def check_fact_contradiction(claim: str, context: str):
    """
    Check whether a claim conflicts with a context fact
    about the same subject and relation.
    """

    claim_facts = extract_relation_facts(claim)
    context_facts = extract_relation_facts(context)

    for fact_key, claim_value in claim_facts.items():

        context_value = context_facts.get(fact_key)

        if context_value is not None and claim_value != context_value:

            subject, relation = fact_key

            return True, (
                f"Fact mismatch: {subject} has relation '{relation}'. "
                f"Claim says '{claim_value}', "
                f"but context says '{context_value}'."
            )

    return False, None


def evaluate_claim(claim: str, context: str) -> dict:
    """Evaluate one claim against the supplied context."""

    if not claim.strip() or not context.strip():
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": "Claim or context is empty."
        }

    # Step 1: Check subject-relation-object contradictions.
    contradiction, reason = check_fact_contradiction(
        claim, context
    )

    if contradiction:
        return {
            "claim": claim,
            "status": "contradicted",
            "similarity": 0.0,
            "reason": reason
        }

    # Step 2: Compare claim with individual context sentences.
    context_sentences = extract_claims(context)

    similarities = [
        semantic_similarity(claim, sentence)
        for sentence in context_sentences
    ]

    best_similarity = max(similarities, default=0.0)

    # Initial heuristic threshold; calibrate with a larger dataset.
    if best_similarity >= 0.82:
        status = "supported"
        reason = "High semantic similarity with a context sentence."
    else:
        status = "insufficient_evidence"
        reason = "The context does not provide enough matching evidence."

    return {
        "claim": claim,
        "status": status,
        "similarity": best_similarity,
        "reason": reason
    }


def evaluate_answer(generated_answer: str, context: str) -> dict:
    """Extract and evaluate all claims in a generated answer."""

    claims = extract_claims(generated_answer)

    results = [
        evaluate_claim(claim, context)
        for claim in claims
    ]

    total = len(results)

    supported = sum(
        result["status"] == "supported" for result in results
    )

    contradicted = sum(
        result["status"] == "contradicted" for result in results
    )

    insufficient = sum(
        result["status"] == "insufficient_evidence"
        for result in results
    )

    unsupported = contradicted + insufficient

    return {
        "total_claims": total,
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "insufficient_evidence_claims": insufficient,
        "unsupported_claim_ratio": (
            round(unsupported / total, 4) if total else 0.0
        ),
        "claim_results": results
    }
