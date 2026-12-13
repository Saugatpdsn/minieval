
from evaluator.semantic import semantic_similarity


def evaluate_relevancy(question: str, generated: str) -> dict:
    """Evaluate semantic relevance between question and answer."""

    score = semantic_similarity(question, generated)

    return {
        "relevancy_score": score
    }
