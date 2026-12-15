
import re

from evaluator.semantic import semantic_similarity
from evaluator.claim_extractor import extract_claims


# ============================================================
# 1. NORMALIZATION
# ============================================================

NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

NUMBER_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(NUMBER_WORDS) + r")\b",
    re.IGNORECASE,
)


def normalize_value(value: str) -> str:
    """Normalize extracted values for comparison."""

    value = value.strip().lower()
    value = re.sub(r"[.!?,;:]+$", "", value)
    value = re.sub(r"\s+", " ", value)

    value = NUMBER_WORD_PATTERN.sub(
        lambda match: NUMBER_WORDS[match.group(0).lower()],
        value,
    )

    value = re.sub(r"\b(a|an)\s+", "", value)

    return value.strip()


# ============================================================
# 2. NUMERICAL EVIDENCE
# ============================================================

NUMERIC_PATTERN = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:gb|mb|kb|tb|bytes?|examples|records|tokens|"
    r"parameters|years|months|kg|g|km|m|cm|mm|"
    r"degrees?\s+celsius|degrees?\s+fahrenheit))?\b",
    re.IGNORECASE,
)


def extract_numeric_values(text: str) -> set[str]:
    """Extract normalized numerical values and adjacent units."""

    values = set()

    normalized_text = NUMBER_WORD_PATTERN.sub(
        lambda match: NUMBER_WORDS[match.group(0).lower()],
        text,
    )

    for match in NUMERIC_PATTERN.finditer(normalized_text):
        value = normalize_value(match.group())
        value = value.replace(",", "")
        values.add(value)

    return values


def check_numeric_evidence(claim: str, context: str):
    """
    Check whether numerical details in a claim appear in context.

    This is a fallback check. Relation-specific numerical
    contradictions are handled by the fact extractor.
    """

    claim_values = extract_numeric_values(claim)
    context_values = extract_numeric_values(context)

    missing_values = claim_values - context_values

    if missing_values:
        return True, (
            "Unsupported numerical detail(s): "
            f"{', '.join(sorted(missing_values))}. "
            "The context does not establish these values."
        )

    return False, None


# ============================================================
# 3. FACT CANDIDATE SENTENCES
# ============================================================

def get_fact_candidate_sentences(text: str) -> list[str]:
    """
    Remove common reporting introductions.

    Example:
        Another record states that Python was created by Guido.
    """

    candidates = []

    for sentence in extract_claims(text):

        match = re.search(
            r"\b(?:states?|reports?|says?|claims?)\s+that\s+(.+)$",
            sentence,
            re.IGNORECASE,
        )

        if match:
            candidates.append(match.group(1).strip())
        else:
            candidates.append(sentence)

    return candidates


# ============================================================
# 4. FACT EXTRACTION HELPERS
# ============================================================

def _store_fact(
    facts: dict,
    subject: str,
    relation: str,
    value: str,
    negated: bool = False,
):
    """Store a normalized subject-relation-value fact."""

    subject = normalize_value(subject)
    relation = normalize_value(relation)
    value = normalize_value(value)

    if not subject or not relation or not value:
        return

    fact_key = (subject, relation)

    facts.setdefault(fact_key, []).append({
        "value": value,
        "negated": negated,
    })


def _clean_object(value: str) -> str:
    """Remove trailing punctuation and normalize an extracted object."""

    value = value.strip().strip(" .!?;,")
    return normalize_value(value)


# ============================================================
# 5. RELATION FACT EXTRACTION
# ============================================================

def extract_relation_facts(text: str) -> dict:
    """
    Extract selected subject-relation-object facts.

    Supported structures include:

    Passive:
        Python was created by Guido van Rossum.
        Mona Lisa was painted by Leonardo da Vinci.
        Eiffel Tower was completed in 1889.

    Location:
        Eiffel Tower is located in Paris.

    Active:
        Earth revolves around the Sun.
        Sound requires a medium.
        Device weighs 2 kg.

    Descriptive:
        Whale is a mammal.
        Earth is flat.
        Gold has chemical symbol Au.
        Triangle has four sides.

    Capital:
        Canberra is the capital of Australia.
        Capital of Australia is Canberra.

    Multiple values are preserved for conflict detection.
    """

    facts = {}

    for sentence in get_fact_candidate_sentences(text):

        sentence = sentence.strip().rstrip(" .!?")

        if not sentence:
            continue

        matched = False

        # ----------------------------------------------------
        # A. Passive voice
        # ----------------------------------------------------

        passive_pattern = re.compile(
            r"^(?P<subject>.+?)\s+was\s+"
            r"(?P<negation>not\s+)?"
            r"(?P<verb>created|invented|developed|painted|"
            r"released|launched|introduced|completed)\s+"
            r"(?P<prep>by|in)\s+"
            r"(?P<object>.+)$",
            re.IGNORECASE,
        )

        match = passive_pattern.match(sentence)

        if match:
            subject = match.group("subject")
            verb = match.group("verb").lower()
            prep = match.group("prep").lower()
            obj = _clean_object(match.group("object"))
            negated = bool(match.group("negation"))

            if prep == "by" and verb in {
                "created", "invented", "developed", "painted"
            }:
                relation = f"{verb}_by"

            elif prep == "in" and verb in {
                "released", "launched", "introduced", "completed"
            }:
                relation = f"{verb}_in"

            else:
                relation = None

            if relation:
                # Do not include a trailing creation year in creator name.
                if relation in {
                    "created_by", "invented_by", "developed_by"
                }:
                    obj = re.sub(r"\s+in\s+\d{4}$", "", obj)

                _store_fact(
                    facts, subject, relation, obj, negated
                )
                matched = True

        if matched:
            continue

        # ----------------------------------------------------
        # B. Location
        # ----------------------------------------------------

        location_pattern = re.compile(
            r"^(?P<subject>.+?)\s+"
            r"(?P<negation>is\s+not|is|was\s+not|was)\s+"
            r"located\s+in\s+(?P<object>.+)$",
            re.IGNORECASE,
        )

        match = location_pattern.match(sentence)

        if match:
            _store_fact(
                facts,
                match.group("subject"),
                "located_in",
                match.group("object"),
                "not" in match.group("negation").lower(),
            )
            continue

        # ----------------------------------------------------
        # C. Capital relationships
        # ----------------------------------------------------

        capital_pattern = re.compile(
            r"^(?P<city>.+?)\s+is\s+"
            r"(?P<negation>not\s+)?"
            r"the\s+capital\s+of\s+(?P<country>.+)$",
            re.IGNORECASE,
        )

        match = capital_pattern.match(sentence)

        if match:
            _store_fact(
                facts,
                match.group("country"),
                "capital",
                match.group("city"),
                bool(match.group("negation")),
            )
            continue

        reverse_capital_pattern = re.compile(
            r"^capital\s+of\s+(?P<country>.+?)\s+"
            r"is\s+(?P<city>.+)$",
            re.IGNORECASE,
        )

        match = reverse_capital_pattern.match(sentence)

        if match:
            _store_fact(
                facts,
                match.group("country"),
                "capital",
                match.group("city"),
            )
            continue

        # ----------------------------------------------------
        # D. Chemical symbol
        # ----------------------------------------------------

        symbol_pattern = re.compile(
            r"^(?P<subject>.+?)\s+"
            r"has\s+(?P<negation>no\s+)?"
            r"chemical\s+symbol\s+(?P<object>[A-Za-z]{1,3})$",
            re.IGNORECASE,
        )

        match = symbol_pattern.match(sentence)

        if match:
            _store_fact(
                facts,
                match.group("subject"),
                "chemical_symbol",
                match.group("object"),
                bool(match.group("negation")),
            )
            continue

        # ----------------------------------------------------
        # E. Generic copula: X is (not) a Y
        # ----------------------------------------------------

        copula_pattern = re.compile(
            r"^(?P<subject>.+?)\s+"
            r"(?P<negation>is\s+not|is|are\s+not|are|"
            r"was\s+not|was|were\s+not|were)\s+"
            r"(?P<object>.+)$",
            re.IGNORECASE,
        )

        match = copula_pattern.match(sentence)

        if match:
            subject = match.group("subject")
            object_value = match.group("object").strip()
            negated = "not" in match.group("negation").lower()

            object_value = re.sub(
                r"^(?:a|an|the)\s+",
                "",
                object_value,
                flags=re.IGNORECASE,
            )

            _store_fact(
                facts,
                subject,
                "is",
                object_value,
                negated,
            )
            continue

        # ----------------------------------------------------
        # F. Active relation templates
        # ----------------------------------------------------

        active_patterns = [
            (
                r"^(?P<subject>.+?)\s+"
                r"(?P<negation>does\s+not|do\s+not|"
                r"did\s+not|does|do|did)\s+"
                r"(?P<verb>revolve\s+around|orbit|"
                r"require|contain|weigh|create|invent|develop)"
                r"\s+(?P<object>.+)$",
                "active",
            ),
            (
                r"^(?P<subject>.+?)\s+"
                r"(?P<negation>not\s+)?"
                r"(?P<verb>revolves\s+around|orbits|"
                r"requires|contains|weighs|creates|invents|develops)"
                r"\s+(?P<object>.+)$",
                "simple",
            ),
            (
                r"^(?P<subject>.+?)\s+"
                r"(?P<negation>does\s+not|do\s+not|"
                r"does|do)\s+live\s+"
                r"(?P<object>.+)$",
                "live",
            ),
        ]

        for pattern_text, pattern_type in active_patterns:
            match = re.match(pattern_text, sentence, re.IGNORECASE)

            if not match:
                continue

            subject = match.group("subject")
            object_value = match.group("object")
            verb = match.groupdict().get("verb", "")

            negation = match.group("negation") or ""
            negated = "not" in negation.lower()

            if pattern_type == "live":
                relation = "live"
            else:
                verb = verb.lower()
                verb = re.sub(r"s$", "", verb) if verb.endswith("s") else verb

                if verb in {"revolve around", "revolves around"}:
                    relation = "orbit"
                elif verb == "orbit":
                    relation = "orbit"
                elif verb == "require":
                    relation = "require"
                elif verb == "contain":
                    relation = "contain"
                elif verb == "weigh":
                    relation = "weigh"
                elif verb == "create":
                    relation = "created_by"
                    subject, object_value = object_value, subject
                elif verb == "invent":
                    relation = "invented_by"
                    subject, object_value = object_value, subject
                elif verb == "develop":
                    relation = "developed_by"
                    subject, object_value = object_value, subject
                else:
                    relation = verb

            _store_fact(
                facts,
                subject,
                relation,
                object_value,
                negated,
            )
            matched = True
            break

        if matched:
            continue

        # ----------------------------------------------------
        # G. Has a number of something
        # ----------------------------------------------------

        has_pattern = re.compile(
            r"^(?P<subject>.+?)\s+has\s+"
            r"(?P<negation>no\s+)?"
            r"(?P<object>\d[\d,]*\s+.+)$",
            re.IGNORECASE,
        )

        match = has_pattern.match(sentence)

        if match:
            object_value = match.group("object")
            relation = "has"

            if re.search(r"\bsides?\b", object_value, re.IGNORECASE):
                relation = "has_sides"

            _store_fact(
                facts,
                match.group("subject"),
                relation,
                object_value,
                bool(match.group("negation")),
            )

    return facts


# ============================================================
# 6. ATTRIBUTE EXTRACTION
# ============================================================

ATTRIBUTE_PATTERN = re.compile(
    r"^\s*(?P<subject>[A-Za-z][A-Za-z0-9+#.-]*)"
    r"\s+is\s+(?P<negation>not\s+)?"
    r"(?:a\s+)?(?P<attribute>high-level|low-level)\b",
    re.IGNORECASE,
)

OPPOSITE_ATTRIBUTES = {
    "high-level": "low-level",
    "low-level": "high-level",
}


def extract_attributes(text: str) -> dict:
    """Extract selected high-level and low-level attributes."""

    attributes = {}

    for sentence in extract_claims(text):
        match = ATTRIBUTE_PATTERN.match(sentence)

        if not match:
            continue

        subject = normalize_value(match.group("subject"))
        attribute = normalize_value(match.group("attribute"))

        if match.group("negation"):
            attribute = f"not_{attribute}"

        attributes.setdefault(subject, []).append(attribute)

    return attributes


# ============================================================
# 7. FACT CONTRADICTION DETECTION
# ============================================================

def check_fact_contradiction(claim: str, context: str):
    """Check whether an extracted claim fact conflicts with context."""

    claim_facts = extract_relation_facts(claim)
    context_facts = extract_relation_facts(context)

    for fact_key, claim_fact_list in claim_facts.items():
        context_fact_list = context_facts.get(fact_key, [])

        if not context_fact_list:
            continue

        subject, relation = fact_key

        for claim_fact in claim_fact_list:
            for context_fact in context_fact_list:

                if (
                    claim_fact["value"] != context_fact["value"]
                    or claim_fact["negated"] != context_fact["negated"]
                ):
                    return True, (
                        f"Fact mismatch: {subject} has relation "
                        f"'{relation}'. Claim says "
                        f"'{claim_fact['value']}', but context says "
                        f"'{context_fact['value']}'."
                    )

    return False, None


# ============================================================
# 8. CONFLICTING EVIDENCE DETECTION
# ============================================================

def check_conflicting_evidence(claim: str, context: str):
    """Detect multiple distinct values for a claimed fact."""

    claim_facts = extract_relation_facts(claim)
    context_facts = extract_relation_facts(context)

    for fact_key in claim_facts:
        context_fact_list = context_facts.get(fact_key, [])

        values = {
            (fact["value"], fact["negated"])
            for fact in context_fact_list
        }

        if len(values) > 1:
            return True, (
                f"Conflicting context evidence for "
                f"{fact_key[0]} and relation '{fact_key[1]}'. "
                "The context contains multiple different values."
            )

    return False, None


# ============================================================
# 9. ATTRIBUTE CONTRADICTION DETECTION
# ============================================================

def check_attribute_contradiction(claim: str, context: str):
    """Check selected opposing descriptive attributes."""

    claim_attributes = extract_attributes(claim)
    context_attributes = extract_attributes(context)

    for subject, claim_values in claim_attributes.items():
        context_values = context_attributes.get(subject, [])

        for claim_attribute in claim_values:
            for context_attribute in context_values:

                opposite = OPPOSITE_ATTRIBUTES.get(context_attribute)

                if claim_attribute == opposite:
                    return True, (
                        f"Attribute contradiction: claim describes "
                        f"{subject} as '{claim_attribute}', but context "
                        f"says '{context_attribute}'."
                    )

                if claim_attribute == f"not_{context_attribute}":
                    return True, (
                        f"Attribute negation conflict for {subject}."
                    )

                if context_attribute == f"not_{claim_attribute}":
                    return True, (
                        f"Attribute negation conflict for {subject}."
                    )

    return False, None


# ============================================================
# 10. ATOMIC CLAIM EVALUATION
# ============================================================

def _result(claim, status, similarity, reason):
    return {
        "claim": claim,
        "status": status,
        "similarity": similarity,
        "reason": reason,
    }


def _evaluate_atomic_claim(claim: str, context: str) -> dict:
    """Evaluate one atomic claim."""

    if not claim.strip() or not context.strip():
        return _result(
            claim,
            "insufficient_evidence",
            0.0,
            "Claim or context is empty.",
        )

    # Repeated negation is ambiguous.
    if re.search(r"\bnot\s+not\b", claim, re.IGNORECASE):
        return _result(
            claim,
            "insufficient_evidence",
            0.0,
            "Repeated negation detected. The claim requires "
            "more precise interpretation.",
        )

    # 1. Context conflict.
    conflicting, reason = check_conflicting_evidence(claim, context)

    if conflicting:
        return _result(
            claim,
            "insufficient_evidence",
            0.0,
            reason,
        )

    # 2. Structured fact contradiction.
    contradiction, reason = check_fact_contradiction(claim, context)

    if contradiction:
        return _result(
            claim,
            "contradicted",
            0.0,
            reason,
        )

    # 3. Selected attribute contradiction.
    contradiction, reason = check_attribute_contradiction(
        claim, context
    )

    if contradiction:
        return _result(
            claim,
            "contradicted",
            0.0,
            reason,
        )

    # 4. Unsupported numeric detail.
    numeric_missing, reason = check_numeric_evidence(claim, context)

    if numeric_missing:
        return _result(
            claim,
            "insufficient_evidence",
            0.0,
            reason,
        )

    # 5. Semantic comparison against individual context sentences.
    context_sentences = extract_claims(context)

    similarities = [
        semantic_similarity(claim, sentence)
        for sentence in context_sentences
    ]

    best_similarity = max(similarities, default=0.0)

    if best_similarity >= 0.82:
        return _result(
            claim,
            "supported",
            best_similarity,
            "High semantic similarity with a context sentence. "
            "No contradiction was detected by the implemented rules.",
        )

    return _result(
        claim,
        "insufficient_evidence",
        best_similarity,
        "The context does not provide enough matching evidence.",
    )


# ============================================================
# 11. COMPLETE CLAIM EVALUATION
# ============================================================

def evaluate_claim(claim: str, context: str) -> dict:
    """
    Evaluate a claim.

    Compound claims are evaluated independently and aggregated.
    """

    atomic_claims = extract_claims(claim)

    if not atomic_claims:
        return _result(
            claim,
            "insufficient_evidence",
            0.0,
            "No claims could be extracted.",
        )

    if len(atomic_claims) == 1:
        return _evaluate_atomic_claim(atomic_claims[0], context)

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
        result["similarity"] for result in subclaim_results
    ) / len(subclaim_results)

    return {
        "claim": claim,
        "status": overall_status,
        "similarity": round(average_similarity, 4),
        "reason": reason,
        "subclaim_results": subclaim_results,
    }


# ============================================================
# 12. COMPLETE ANSWER EVALUATION
# ============================================================

def evaluate_answer(generated_answer: str, context: str) -> dict:
    """Extract and evaluate all claims in a generated answer."""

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
