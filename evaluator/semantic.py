
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model():
    """Load the embedding model once and reuse it."""
    print(f"Loading embedding model: {MODEL_NAME}")
    return SentenceTransformer(MODEL_NAME)


def semantic_similarity(text_a: str, text_b: str) -> float:
    """Calculate cosine similarity between sentence embeddings."""

    if not text_a.strip() or not text_b.strip():
        return 0.0

    model = get_model()

    embeddings = model.encode(
        [text_a, text_b],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    similarity = float(np.dot(embeddings[0], embeddings[1]))

    # Keep the score within the range [0, 1].
    similarity = max(0.0, min(1.0, similarity))

    return round(similarity, 4)
