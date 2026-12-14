
import re

from evaluator.semantic import semantic_similarity
from evaluator.claim_extractor import extract_claims


# Recognize selected subject-relation-object facts.
FACT_PATTERN = re.compile(
    r"^\s*"
    r"(?P<subject>[A-Z][A-Za-z0-9+#.-]*(?:\s+[A-Z][A-Za-z0-9+#.-]*)*)"
    r"\s+was\s+"
    r"(?P<negation>not\s+)?"
    r"(?:(?i:first)\s+)?"
    r"(?P<verb>(?i:created|invented|developed|released|launched|introduced))"
    r"\s+(?P<prep>(?i:by|in))\s+"
    r"(?P<object>[^.!?,;]+?)"
    r"\s*$",
    re.IGNORECASE,
)


# Recognize a small set of opposing descriptive attributes.
ATTRIBUTE_PATTERN = re.compile(
    r"^\s*(?P<subject>[A-Z][A-Za-z0-9+#.-]*)"
    r"\s+is\s+(?P<negation>not\s+)?"
    r"(?:a\s+)?(?P<attribute>high-level|low-level)"
    r"\b",
    re.IGNORECASE,
)


OPPOSITE_ATTRIBUTES = {
    "high-level": "low-level",
    "low-level": "high-level",
}


def normalize_value(value: str) -> str:
    """Normalize extracted fact values."""
    return re.sub(r"\s+", " ", value.strip()).lower()



def extract_relation_facts(text: str) -> dict:
    """
    Extract all selected subject-relation-object facts.

    Multiple values for the same subject and relation
    are preserved so conflicting evidence can be detected.
    """

    facts = {}

    for sentence in extract_claims(text):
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

        fact_key = (subject, relation)

        facts.setdefault(fact_key, []).append({
            "value": obj,
            "negated": bool(match.group("negation")),
        })

    return facts


    for sentence in extract_claims(text):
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

        facts[(subject, relation)] = {
            "value": obj,
            "negated": bool(match.group("negation")),
        }

    return facts


def extract_attributes(text: str) -> dict:
    """Extract selected descriptive attributes."""

    attributes = {}

    for sentence in extract_claims(text):
        match = ATTRIBUTE_PATTERN.match(sentence)

        if not match:
            continue

        subject = normalize_value(match.group("subject"))
        attribute = normalize_value(match.group("attribute"))

        if match.group("negation"):
            attribute = f"not_{attribute}"

        attributes[subject] = attribute

    return attributes



def check_fact_contradiction(claim: str, context: str):
    """
    Check whether the claim conflicts with any context fact.
    """

    claim_facts = extract_relation_facts(claim)
    context_facts = extract_relation_facts(context)

    for fact_key, claim_fact_list in claim_facts.items():

        context_fact_list = context_facts.get(fact_key, [])

        if not context_fact_list:
            continue

        subject, relation = fact_key

        for claim_fact in claim_fact_list:

            for context_fact in context_fact_list:

                if claim_fact["value"] != context_fact["value"]:
                    return True, (
                        f"Fact mismatch: {subject} has relation "
                        f"'{relation}'. Claim says "
                        f"'{claim_fact['value']}', but context says "
                        f"'{context_fact['value']}'."
                    )

                if claim_fact["negated"] != context_fact["negated"]:
                    return True, (
                        f"Negation conflict for {subject} "
                        f"and relation '{relation}'."
                    )

    return False, None



def check_conflicting_evidence(claim: str, context: str):
    """
    Detect multiple conflicting values in the context
    for a fact expressed by the claim.
    """

    claim_facts = extract_relation_facts(claim)
    context_facts = extract_relation_facts(context)

    for fact_key in claim_facts:

        context_fact_list = context_facts.get(fact_key, [])

        if len(context_fact_list) < 2:
            continue

        values = {
            (fact["value"], fact["negated"])
            for fact in context_fact_list
        }

        if len(values) > 1:
            return True, (
                f"Conflicting context evidence for "
                f"{fact_key[0]} and relation '{fact_key[1]}'. "
                f"The context contains multiple different values."
            )

    return False, None



def check_attribute_contradiction(claim: str, context: str):
    """Check selected opposing attributes such as high-level/low-level."""

    claim_attributes = extract_attributes(claim)
    context_attributes = extract_attributes(context)

    for subject, claim_attribute in claim_attributes.items():
        context_attribute = context_attributes.get(subject)

        if context_attribute is None:
            continue

        opposite = OPPOSITE_ATTRIBUTES.get(context_attribute)

        if claim_attribute == opposite:
            return True, (
                f"Attribute contradiction: claim describes {subject} "
                f"as '{claim_attribute}', but context says "
                f"'{context_attribute}'."
            )

        # Handle explicit negation of the same attribute.
        if claim_attribute == f"not_{context_attribute}":
            return True, (
                f"Attribute negation conflict for {subject}: "
                f"claim negates '{context_attribute}', "
                f"which the context asserts."
            )

        if context_attribute == f"not_{claim_attribute}":
            return True, (
                f"Attribute negation conflict for {subject}: "
                f"context negates '{claim_attribute}', "
                f"which the claim asserts."
            )

    return False, None


def _evaluate_atomic_claim(claim: str, context: str) -> dict:
    """Evaluate one atomic claim without splitting it again."""

    if not claim.strip() or not context.strip():
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": "Claim or context is empty.",
        }

    # 1. Check whether the context itself contains conflicting facts.
    conflicting, reason = check_conflicting_evidence(claim, context)

    if conflicting:
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": reason,
        }

    # 2. Check subject-relation-object contradictions.
    contradiction, reason = check_fact_contradiction(claim, context)

    if contradiction:
        return {
            "claim": claim,
            "status": "contradicted",
            "similarity": 0.0,
            "reason": reason,
        }

    # 3. Compare against individual context sentences.
    context_sentences = extract_claims(context)

    similarities = [
        semantic_similarity(claim, sentence)
        for sentence in context_sentences
    ]

    best_similarity = max(similarities, default=0.0)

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
        "reason": reason,
    }


def evaluate_claim(claim: str, context: str) -> dict:
    """
    Evaluate a claim.

    If it contains multiple atomic claims, evaluate each independently
    and aggregate their results.
    """

    atomic_claims = extract_claims(claim)

    if not atomic_claims:
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": "No claims could be extracted.",
        }

    if len(atomic_claims) == 1:
        return _evaluate_atomic_claim(atomic_claims[0], context)

    subclaim_results = [
        _evaluate_atomic_claim(atomic_claim, context)
        for atomic_claim in atomic_claims
    ]

    statuses = [result["status"] for result in subclaim_results]

    if "contradicted" in statuses:
        overall_status = "contradicted"
        reason = "At least one atomic claim contradicts the context."

    elif "insufficient_evidence" in statuses:
        overall_status = "insufficient_evidence"
        reason = "At least one atomic claim lacks sufficient evidence."

    else:
        overall_status = "supported"
        reason = "All atomic claims are supported by the context."

    average_similarity = sum(
        result["similarity"] for result in subclaim_results
    ) / len(subclaim_results)

    return {
        "claim": claim,
        "status": overall_status,
        "similarity": round(average_similarity, 4),
        "reason": reason,
        "subclaim_results": subclaim_results,
    }


def evaluate_answer(generated_answer: str, context: str) -> dict:
    """Extract and evaluate all atomic claims in an answer."""

    claims = extract_claims(generated_answer)

    results = [
        _evaluate_atomic_claim(claim, context)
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
        "claim_results": results,
    }
