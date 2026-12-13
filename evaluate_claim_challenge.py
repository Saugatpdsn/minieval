
import json

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from evaluator.claim_evaluator import evaluate_claim


DATASET_PATH = "data/claim_challenge.json"

LABELS = [
    "supported",
    "contradicted",
    "insufficient_evidence"
]


def main():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    actual_labels = []
    predicted_labels = []
    results = []

    for item in dataset:

        evaluation = evaluate_claim(
            claim=item["claim"],
            context=item["context"]
        )

        actual = item["expected"]
        predicted = evaluation["status"]

        actual_labels.append(actual)
        predicted_labels.append(predicted)

        results.append({
            "id": item["id"],
            "claim": item["claim"],
            "expected": actual,
            "predicted": predicted,
            "correct": actual == predicted,
            "similarity": evaluation["similarity"]
        })

    df = pd.DataFrame(results)

    print("\n========== CLAIM BENCHMARK RESULTS ==========")
    print(df.to_string(index=False))

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    print("\n========== ACCURACY ==========")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=LABELS,
            zero_division=0
        )
    )

    print("\n========== CONFUSION MATRIX ==========")

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    print(matrix_df)

    df.to_csv(
        "reports/claim_benchmark_results.csv",
        index=False
    )

    print("\nBenchmark report saved successfully!")


if __name__ == "__main__":
    main()
