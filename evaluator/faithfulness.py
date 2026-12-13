
from evaluator.correctness import get_keywords


def evaluate_faithfulness(context: str, generated: str) -> dict:
    """
    Basic keyword-based faithfulness evaluator.

    Measures the proportion of generated answer keywords
    that are present in the context.
    
    This is a lexical heuristic, not factual verification.
    """

    context_keywords = get_keywords(context)
    generated_keywords = get_keywords(generated)

    if not generated_keywords:
        score = 1.0 if not context_keywords else 0.0
        return {
            "supported_keywords": 0,
            "total_keywords": 0,
            "faithfulness_score": score
        }

    supported = generated_keywords.intersection(context_keywords)

    score = len(supported) / len(generated_keywords)

    return {
        "supported_keywords": len(supported),
        "total_keywords": len(generated_keywords),
        "faithfulness_score": round(score, 4)
    }
