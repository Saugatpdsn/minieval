
from evaluator.semantic import semantic_similarity

pairs = [
    (
        "Python was created by Guido van Rossum.",
        "Guido van Rossum developed Python."
    ),
    (
        "Python is a programming language.",
        "Python is a high-level programming language."
    ),
    (
        "Python was created by Guido van Rossum.",
        "Python was created by James Gosling."
    )
]

for a, b in pairs:
    score = semantic_similarity(a, b)

    print(f"\nSentence A: {a}")
    print(f"Sentence B: {b}")
    print(f"Semantic Similarity: {score}")
