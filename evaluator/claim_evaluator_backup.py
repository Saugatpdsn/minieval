
import re

from evaluator.semantic import semantic_similarity
from evaluator.claim_extractor import extract_claims


# ============================================================
# 1. FACT EXTRACTION PATTERNS
# ============================================================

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

# Recognize selected active-voice facts.
ACTIVE_FACT_PATTERN = re.compile(
    r"^\s*"
    r"(?P<person>[A-Z][A-Za-z0-9+#.-]*(?:\s+[A-Z][A-Za-z0-9+#.-]*)*)"
    r"\s+"
    r"(?P<verb>created|invented|developed)"
    r"\s+"
    r"(?P<subject>[A-Z][A-Za-z0-9+#.-]*)"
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


# ============================================================
# 2. NORMALIZATION
# ============================================================

def normalize_value(value: str) -> str:
    """Normalize extracted fact values."""

    return re.sub(r"\s+", " ", value.strip()).lower()


def extract_numeric_values(text: str) -> set[str]:
    """
    Extract numbers with their adjacent units or descriptors.

    Examples:
        16 GB       -> 16 gb
        1000 examples -> 1000 examples
        1991        -> 1991
    """

    pattern = re.compile(
        r"\b\d[\d,]*(?:\.\d+)?"
        r"(?:\s+(?:gb|mb|kb|tb|bytes|examples|"
        r"records|tokens|parameters|years|months))?\b",
        re.IGNORECASE
    )

    values = set()

    for match in pattern.finditer(text):
        value = normalize_value(match.group())
        value = re.sub(r",", "", value)
        values.add(value)

    return values


def check_numeric_evidence(claim: str, context: str):
    """
    Check whether numerical details in a claim
    are actually present in the context.

    Missing numerical evidence produces insufficient evidence,
    not automatically contradicted.
    """

    claim_values = extract_numeric_values(claim)
    context_values = extract_numeric_values(context)

    missing_values = claim_values - context_values

    if missing_values:
        return True, (
            f"Unsupported numerical detail(s): "
            f"{', '.join(sorted(missing_values))}. "
            f"The context does not establish these values."
        )

    return False, None


# ============================================================
# 3. FACT CANDIDATE SENTENCE EXTRACTION
# ============================================================

def get_fact_candidate_sentences(text: str) -> list[str]:
    """
    Remove reporting introductions before extracting facts.

    Example:
    'Another record states that Python was created by James'
    becomes:
    'Python was created by James'
    """

    candidates = []

    for sentence in extract_claims(text):

        match = re.search(
            r"\b(?:states?|reports?|says?)\s+that\s+(.+)$",
            sentence,
            re.IGNORECASE
        )

        if match:
            candidates.append(match.group(1).strip())
        else:
            candidates.append(sentence)

    return candidates


# ============================================================
# 4. RELATION FACT EXTRACTION
# ============================================================


def extract_relation_facts(text: str) -> dict:
    """
    Extract selected subject-relation-object facts.

    Supports:
    1. Passive voice:
       Python was created by Guido van Rossum.

    2. Active voice:
       Guido van Rossum created Python.

    Multiple values are preserved for conflict detection.
    """

    facts = {}

    for sentence in get_fact_candidate_sentences(text):

        # --------------------------------------------
        # First: Try passive-voice extraction.
        # --------------------------------------------

        match = FACT_PATTERN.match(sentence)

        if match:

            subject = normalize_value(match.group("subject"))
            verb = match.group("verb").lower()
            prep = match.group("prep").lower()
            obj = normalize_value(match.group("object"))

            # Remove an additional creation-year detail from the creator value.
            # Example: "Guido van Rossum in 1991" -> "Guido van Rossum"
            if verb in {"created", "invented", "developed"} and prep == "by":
                obj = re.sub(
                    r"\s+in\s+\d{4}$",
                    "",
                    obj
                ).strip()
            negated = bool(match.group("negation"))

            if verb in {"created", "invented", "developed"} and prep == "by":
                relation = "created_by"

            elif verb in {"released", "launched", "introduced"} and prep == "in":
                relation = "released_in"

            else:
                continue

        else:

            # ----------------------------------------
            # Second: Try active-voice extraction.
            # ----------------------------------------

            match = ACTIVE_FACT_PATTERN.match(sentence)

            if not match:
                continue

            person = normalize_value(match.group("person"))
            subject = normalize_value(match.group("subject"))
            verb = match.group("verb").lower()

            if verb not in {"created", "invented", "developed"}:
                continue

            relation = "created_by"
            obj = person
            negated = False

        # --------------------------------------------
        # Store normalized fact.
        # --------------------------------------------

        fact_key = (subject, relation)

        facts.setdefault(fact_key, []).append({
            "value": obj,
            "negated": negated,
        })

    return facts



# ============================================================
# 5. ATTRIBUTE EXTRACTION
# ============================================================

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


# ============================================================
# 6. FACT CONTRADICTION DETECTION
# ============================================================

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


# ============================================================
# 7. CONFLICTING EVIDENCE DETECTION
# ============================================================

def check_conflicting_evidence(claim: str, context: str):
    """
    Detect multiple conflicting values in the context
    for a fact expressed by the claim.

    Example:
    Context:
        Python was created by Guido.
        Python was created by James.

    Result:
        Insufficient evidence because the context conflicts.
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


# ============================================================
# 8. ATTRIBUTE CONTRADICTION DETECTION
# ============================================================

def check_attribute_contradiction(claim: str, context: str):
    """
    Check selected opposing attributes such as
    high-level and low-level.
    """

    claim_attributes = extract_attributes(claim)
    context_attributes = extract_attributes(context)

    for subject, claim_attribute in claim_attributes.items():

        context_attribute = context_attributes.get(subject)

        if context_attribute is None:
            continue

        opposite = OPPOSITE_ATTRIBUTES.get(context_attribute)

        # Check opposing attributes.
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


# ============================================================
# 9. ATOMIC CLAIM EVALUATION
# ============================================================

def _evaluate_atomic_claim(claim: str, context: str) -> dict:
    """
    Evaluate one atomic claim without splitting it again.

    Evaluation order:
    1. Empty input check.
    2. Conflicting evidence detection.
    3. Fact contradiction detection.
    4. Attribute contradiction detection.
    5. Semantic similarity fallback.
    """

    if not claim.strip() or not context.strip():

        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": "Claim or context is empty.",
        }

    # --------------------------------------------------------
    # 1. Check whether the context itself contains conflicts.
    # --------------------------------------------------------

    conflicting, reason = check_conflicting_evidence(
        claim,
        context
    )

    if conflicting:

        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": reason,
        }

    # --------------------------------------------------------
    # 2. Check subject-relation-object contradictions.
    # --------------------------------------------------------

    contradiction, reason = check_fact_contradiction(
        claim,
        context
    )

    if contradiction:

        return {
            "claim": claim,
            "status": "contradicted",
            "similarity": 0.0,
            "reason": reason,
        }


    # 3. Check unsupported numerical details.
    numeric_missing, reason = check_numeric_evidence(
        claim,
        context
    )

    if numeric_missing:
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": reason,
        }

    # --------------------------------------------------------
    # 3. Check descriptive attribute contradictions.
    # --------------------------------------------------------

    contradiction, reason = check_attribute_contradiction(
        claim,
        context
    )

    if contradiction:

        return {
            "claim": claim,
            "status": "contradicted",
            "similarity": 0.0,
            "reason": reason,
        }


    # --------------------------------------------------------
    # 4. Detect ambiguous repeated negation.
    # --------------------------------------------------------

    if re.search(r"\bnot\s+not\b", claim, re.IGNORECASE):

        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": (
                "Repeated negation detected. "
                "The claim requires more precise interpretation."
            ),
        }

    # --------------------------------------------------------
    # 5. Check interpreted vs compiled attributes.
    # --------------------------------------------------------

    language_attribute_pattern = re.compile(
        r"\b(?P<subject>[a-z][a-z0-9_-]*)\s+is\s+"
        r"(?:an?\s+)?(?P<attribute>interpreted|compiled)\b",
        re.IGNORECASE,
    )

    claim_attribute = language_attribute_pattern.search(claim)
    context_attributes = language_attribute_pattern.findall(context)

    if claim_attribute:

        claim_subject = claim_attribute.group("subject").lower()
        claim_attribute_value = claim_attribute.group("attribute").lower()

        for context_subject, context_attribute in context_attributes:

            if (
                context_subject.lower() == claim_subject
                and context_attribute.lower() != claim_attribute_value
            ):

                return {
                    "claim": claim,
                    "status": "insufficient_evidence",
                    "similarity": 0.0,
                    "reason": (
                        f"The context describes {claim_subject} as "
                        f"{context_attribute}, but does not establish "
                        f"the claim's {claim_attribute_value} attribute."
                    ),
                }

    # --------------------------------------------------------
    # 4. Compare against individual context sentences.
    # --------------------------------------------------------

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


# ============================================================
# 10. COMPLETE CLAIM EVALUATION
# ============================================================

def evaluate_claim(claim: str, context: str) -> dict:
    """
    Evaluate a claim.

    If it contains multiple atomic claims, evaluate each
    independently and aggregate their results.
    """

    atomic_claims = extract_claims(claim)

    if not atomic_claims:

        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "similarity": 0.0,
            "reason": "No claims could be extracted.",
        }

    # Single atomic claim.
    if len(atomic_claims) == 1:

        return _evaluate_atomic_claim(
            atomic_claims[0],
            context
        )

    # Multiple atomic claims.
    subclaim_results = [
        _evaluate_atomic_claim(atomic_claim, context)
        for atomic_claim in atomic_claims
    ]

    statuses = [
        result["status"]
        for result in subclaim_results
    ]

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
        result["similarity"]
        for result in subclaim_results
    ) / len(subclaim_results)

    return {
        "claim": claim,
        "status": overall_status,
        "similarity": round(average_similarity, 4),
        "reason": reason,
        "subclaim_results": subclaim_results,
    }


# ============================================================
# 11. COMPLETE ANSWER EVALUATION
# ============================================================

def evaluate_answer(generated_answer: str, context: str) -> dict:
    """Extract and evaluate all atomic claims in an answer."""

    claims = extract_claims(generated_answer)

    results = [
        _evaluate_atomic_claim(claim, context)
        for claim in claims
    ]

    total = len(results)

    supported = sum(
        result["status"] == "supported"
        for result in results
    )

    contradicted = sum(
        result["status"] == "contradicted"
        for result in results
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
