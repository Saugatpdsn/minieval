
import re
from evaluator.correctness import get_keywords


def extract_claims(text: str) -> list:
    """Split generated answer into sentence-level claims."""
    claims = re.split(r"(?<=[.!?])\s+", text.strip())
    return [claim.strip() for claim in claims if claim.strip()]


def evaluate_claim(claim: str, context: str) -> dict:
    """Evaluate one claim using lexical and numeric evidence."""

    claim_keywords = get_keywords(claim)
    context_keywords = get_keywords(context)

    if not claim_keywords:
        return {
            "claim": claim,
            "support_score": 0.0,
            "is_supported": False,
            "reason": "No meaningful claim keywords"
        }

    overlap = claim_keywords.intersection(context_keywords)

    keyword_coverage = len(overlap) / len(claim_keywords)

    # Check whether numbers in the claim exist in the context.
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim))
    context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context))

    numbers_match = claim_numbers.issubset(context_numbers)

    # A conservative lexical support threshold.
    is_supported = keyword_coverage >= 0.60 and numbers_match

    return {
        "claim": claim,
        "keyword_coverage": round(keyword_coverage, 4),
        "numbers_match": numbers_match,
        "support_score": round(keyword_coverage, 4),
        "is_supported": is_supported,
        "reason": (
            "Supported by lexical evidence"
            if is_supported
            else "Insufficient lexical or numeric evidence"
        )
    }


def evaluate_hallucination(context: str, generated: str) -> dict:
    """Evaluate unsupported claims in generated answer."""

    claims = extract_claims(generated)

    if not claims:
        return {
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "hallucination_score": 0.0,
            "unsupported_claim_ratio": 0.0,
            "claim_details": []
        }

    claim_results = [
        evaluate_claim(claim, context)
        for claim in claims
    ]

    supported = sum(
        result["is_supported"]
        for result in claim_results
    )

    unsupported = len(claim_results) - supported

    unsupported_ratio = unsupported / len(claim_results)

    return {
        "total_claims": len(claim_results),
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "hallucination_score": round(1 - unsupported_ratio, 4),
        "unsupported_claim_ratio": round(unsupported_ratio, 4),
        "claim_details": claim_results
    }
