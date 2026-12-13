
from evaluator.claim_evaluator import evaluate_answer


test_cases = [
    {
        "name": "Correct creator",
        "context": "Python was created by Guido van Rossum.",
        "answer": "Python was created by Guido van Rossum."
    },
    {
        "name": "Incorrect creator",
        "context": "Python was created by Guido van Rossum.",
        "answer": "Python was created by James Gosling."
    },
    {
        "name": "Correct release year",
        "context": "Python was first released in 1991.",
        "answer": "Python was first released in 1991."
    },
    {
        "name": "Incorrect release year",
        "context": "Python was first released in 1991.",
        "answer": "Python was first released in 1995."
    },
    {
        "name": "Insufficient evidence",
        "context": "Python is a high-level programming language.",
        "answer": "Python supports quantum computing."
    },
    {
        "name": "Unrelated entity in context",
        "context": (
            "Python was created by Guido van Rossum. "
            "Java was created by James Gosling."
        ),
        "answer": "Python was created by James Gosling."
    }
]


for test in test_cases:
    result = evaluate_answer(
        generated_answer=test["answer"],
        context=test["context"]
    )

    print("\n" + "=" * 55)
    print(f"TEST: {test['name']}")
    print(f"Answer: {test['answer']}")
    print(f"Classification: {result['claim_results'][0]['status']}")
    print(f"Reason: {result['claim_results'][0]['reason']}")
