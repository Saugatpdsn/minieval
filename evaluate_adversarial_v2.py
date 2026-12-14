
import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from evaluator.claim_evaluator import evaluate_claim


DATASET_PATH = Path("data/claim_adversarial_v2.json")
REPORT_PATH = Path("reports/claim_adversarial_v2_results.csv")

LABELS = [
    "supported",
    "contradicted",
    "insufficient_evidence"
]


def main():

    # Load adversarial dataset
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    actual_labels = []
    predicted_labels = []
    results = []

    print("\nLoading adversarial benchmark...")
    print(f"Total test cases: {len(dataset)}")

    # Evaluate every claim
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
            "category": item["category"],
            "claim": item["claim"],
            "expected": actual,
            "predicted": predicted,
            "correct": actual == predicted,
            "similarity": evaluation.get("similarity")
        })

    df = pd.DataFrame(results)

    # Overall results
    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    print("\n========== ADVERSARIAL V2 RESULTS ==========")
    print(df.to_string(index=False))

    print("\n========== OVERALL ACCURACY ==========")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Correct predictions: {df['correct'].sum()}/{len(df)}")
    print(f"Failed predictions: {(~df['correct']).sum()}")

    # Classification report
    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=LABELS,
            zero_division=0
        )
    )

    # Confusion matrix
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

    # Category-level performance
    print("\n========== CATEGORY PERFORMANCE ==========")

    category_results = (
        df.groupby("category")
        .agg(
            total_cases=("correct", "count"),
            correct_cases=("correct", "sum"),
            accuracy=("correct", "mean")
        )
        .round(4)
    )

    print(category_results)

    # Show failed cases for analysis
    failures = df[df["correct"] == False]

    print("\n========== FAILED CASES ==========")

    if failures.empty:
        print("No failed cases.")
    else:
        print(
            failures[
                [
                    "id",
                    "category",
                    "claim",
                    "expected",
                    "predicted"
                ]
            ].to_string(index=False)
        )

    # Save report separately
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
