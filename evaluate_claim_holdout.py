
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from evaluator.claim_evaluator import evaluate_claim


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/claim_holdout.json")
REPORT_PATH = Path("reports/claim_holdout_results.csv")

LABELS = [
    "supported",
    "contradicted",
    "insufficient_evidence",
]


# --------------------------------------------------
# Load benchmark
# --------------------------------------------------

def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Dataset must contain a JSON list.")

    required_fields = {
        "id",
        "category",
        "context",
        "claim",
        "expected",
    }

    for item in dataset:
        missing = required_fields - item.keys()

        if missing:
            raise ValueError(
                f"{item.get('id', 'Unknown')} is missing: {missing}"
            )

        if item["expected"] not in LABELS:
            raise ValueError(
                f"Invalid expected label in {item['id']}"
            )

    return dataset


# --------------------------------------------------
# Evaluate every claim
# --------------------------------------------------

def run_evaluation(dataset):
    results = []

    for item in dataset:

        prediction = evaluate_claim(
            item["claim"],
            item["context"],
        )

        predicted_label = prediction["status"]

        results.append({
            "id": item["id"],
            "category": item["category"],
            "context": item["context"],
            "claim": item["claim"],
            "expected": item["expected"],
            "predicted": predicted_label,
            "correct": item["expected"] == predicted_label,
            "similarity": prediction.get("similarity", 0.0),
            "reason": prediction.get("reason", ""),
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# Display overall metrics
# --------------------------------------------------

def display_metrics(results):

    y_true = results["expected"]
    y_pred = results["predicted"]

    accuracy = accuracy_score(y_true, y_pred)

    print("\n========== HOLDOUT RESULTS ==========")

    print(f"Total cases: {len(results)}")
    print(f"Correct predictions: {results['correct'].sum()}")
    print(f"Failed predictions: {(~results['correct']).sum()}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0,
        )
    )

    print("\n========== CONFUSION MATRIX ==========")

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    )

    print(matrix_df)


# --------------------------------------------------
# Category-wise performance
# --------------------------------------------------

def display_category_performance(results):

    print("\n========== CATEGORY PERFORMANCE ==========")

    category_results = (
        results.groupby("category")
        .agg(
            total_cases=("correct", "count"),
            correct_cases=("correct", "sum"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )

    print(category_results.to_string(index=False))


# --------------------------------------------------
# Error analysis
# --------------------------------------------------

def display_errors(results):

    failed = results[~results["correct"]]

    print("\n========== FAILED CASES ==========")

    if failed.empty:
        print("No failed cases.")
    else:
        print(
            failed[
                [
                    "id",
                    "category",
                    "expected",
                    "predicted",
                    "claim",
                    "reason",
                ]
            ].to_string(index=False)
        )

    # Especially important: unsupported claims predicted as supported.
    false_supported = results[
        (results["expected"] != "supported")
        & (results["predicted"] == "supported")
    ]

    print("\n========== FALSE-SUPPORTED CASES ==========")

    if false_supported.empty:
        print("No false-supported cases.")
    else:
        print(
            false_supported[
                [
                    "id",
                    "category",
                    "expected",
                    "predicted",
                    "claim",
                    "reason",
                ]
            ].to_string(index=False)
        )


# --------------------------------------------------
# Save report
# --------------------------------------------------

def save_report(results):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nReport saved to: {REPORT_PATH}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading independent holdout benchmark...")

    dataset = load_dataset()

    print(f"Total test cases: {len(dataset)}")

    print("\nRunning claim-level evaluation...")

    results = run_evaluation(dataset)

    display_metrics(results)
    display_category_performance(results)
    display_errors(results)
    save_report(results)


if __name__ == "__main__":
    main()
