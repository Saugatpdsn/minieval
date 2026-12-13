
import json
import pandas as pd

from evaluator.correctness import evaluate_correctness


def main():
    with open(
        "data/evaluation_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    results = []

    for item in dataset:
        scores = evaluate_correctness(
            reference=item["reference_answer"],
            generated=item["generated_answer"]
        )

        results.append({
            "id": item["id"],
            "question": item["question"],
            **scores
        })

    df = pd.DataFrame(results)

    print("\n========== CORRECTNESS EVALUATION ==========\n")
    print(df.to_string(index=False))

    print("\n========== AVERAGE SCORES ==========\n")

    score_columns = [
        "exact_match",
        "keyword_f1",
        "lexical_similarity",
        "correctness_score"
    ]

    print(df[score_columns].mean().round(4))

    df.to_csv(
        "reports/correctness_results.csv",
        index=False
    )

    print("\nResults saved to reports/correctness_results.csv")


if __name__ == "__main__":
    main()
