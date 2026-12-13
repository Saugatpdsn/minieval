
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def evaluate_relevancy(question: str, generated: str) -> dict:
    """
    Evaluate how relevant a generated answer is to the question.

    Uses TF-IDF cosine similarity as a baseline.
    """

    if not question.strip() or not generated.strip():
        return {"relevancy_score": 0.0}

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    try:
        vectors = vectorizer.fit_transform(
            [question, generated]
        )

        score = cosine_similarity(
            vectors[0], vectors[1]
        )[0][0]

        return {
            "relevancy_score": round(float(score), 4)
        }

    except ValueError:
        return {"relevancy_score": 0.0}
