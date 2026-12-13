
from evaluator.semantic import semantic_similarity
import re


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "of", "in", "on", "at", "to", "for", "and",
    "or", "with", "by", "it", "this", "that"
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())


def get_keywords(text: str) -> set:
    tokens = normalize_text(text).split()

    return {
        word for word in tokens
        if word not in STOPWORDS and len(word) > 1
    }


def exact_match(reference: str, generated: str) -> float:
    ref = normalize_text(reference)
    gen = normalize_text(generated)

    if not ref:
        return float(not gen)

    return float(ref == gen)


def keyword_f1(reference: str, generated: str) -> dict:
    ref_keywords = get_keywords(reference)
    gen_keywords = get_keywords(generated)

    if not ref_keywords and not gen_keywords:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    if not ref_keywords or not gen_keywords:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    common = ref_keywords.intersection(gen_keywords)

    precision = len(common) / len(gen_keywords)
    recall = len(common) / len(ref_keywords)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4)
    }


def evaluate_correctness(reference: str, generated: str) -> dict:

    exact = exact_match(reference, generated)
    keyword = keyword_f1(reference, generated)

    semantic = semantic_similarity(reference, generated)

    final_score = (
        0.20 * exact
        + 0.20 * keyword["f1"]
        + 0.60 * semantic
    )

    return {
        "exact_match": round(exact, 4),
        "keyword_precision": keyword["precision"],
        "keyword_recall": keyword["recall"],
        "keyword_f1": keyword["f1"],
        "semantic_similarity": semantic,
        "correctness_score": round(final_score, 4)
    }
