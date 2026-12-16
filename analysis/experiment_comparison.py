
import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.evaluation_engine import (
    evaluate_dataset,
    generate_summary,
    save_reports,
)


METRICS = [
    "correctness_score",
    "faithfulness_score",
    "relevancy_score",
    "hallucination_score",
]

TOLERANCE = 0.0001


def load_dataset(path: str) -> list:
    """Load a dataset and validate its structure."""

    with open(path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError(f"{path} must contain a JSON list.")

    ids = [item.get("id") for item in dataset]

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate record IDs found in {path}.")

    return dataset


def validate_comparable_datasets(
    dataset_a: list,
    dataset_b: list
) -> None:
    """Ensure both experiments use identical evaluation examples."""

    if not dataset_a or not dataset_b:
        raise ValueError("Both datasets must contain records.")

    records_a = {item["id"]: item for item in dataset_a}
    records_b = {item["id"]: item for item in dataset_b}

    if set(records_a) != set(records_b):
        raise ValueError(
            "Experiment datasets must contain identical record IDs."
        )

    comparison_fields = [
        "question",
        "context",
        "reference_answer",
    ]

    for record_id in records_a:
        for field in comparison_fields:
            if records_a[record_id].get(field) != records_b[record_id].get(field):
                raise ValueError(
                    f"Dataset mismatch: record {record_id}, field '{field}'."
                )


def run_experiment(
    dataset_path: str,
    experiment_name: str
) -> tuple:
    """Evaluate a dataset and save its individual reports."""

    print(f"\nRunning {experiment_name}...")

    df, errors = evaluate_dataset(
        dataset_path,
        return_errors=True
    )

    dataset = load_dataset(dataset_path)

    summary = generate_summary(
        df,
        total_examples=len(dataset),
        failed_examples=len(errors)
    )

    report_dir = (
        Path("reports")
        / "experiments"
        / experiment_name
    )

    save_reports(
        df,
        summary,
        errors,
        report_dir=str(report_dir)
    )

    print(f"{experiment_name} completed.")
    print(f"Evaluated examples: {len(df)}")
    print(f"Failed examples: {len(errors)}")

    return df, summary


def classify_difference(
    difference: float,
    lower_is_better: bool = False
) -> str:
    """Classify a numerical difference as improved, declined, or unchanged."""

    if lower_is_better:
        difference = -difference

    if difference > TOLERANCE:
        return "improved"

    if difference < -TOLERANCE:
        return "declined"

    return "unchanged"


def classify_example(
    improved: list,
    regressed: list
) -> str:
    """Classify an example without hiding metric trade-offs."""

    if improved and regressed:
        return "mixed"

    if improved:
        return "improved"

    if regressed:
        return "regressed"

    return "unchanged"


def compare_experiments(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    name_a: str,
    name_b: str
) -> dict:
    """Compare aggregate scores, unsupported claims, and individual examples."""

    if df_a.empty or df_b.empty:
        raise ValueError(
            "Both experiments must have evaluated records."
        )

    required_columns = ["id", "question", "unsupported_claims"] + METRICS

    for column in required_columns:
        if column not in df_a.columns or column not in df_b.columns:
            raise ValueError(
                f"Missing required evaluation column: {column}"
            )

    if df_a["id"].duplicated().any() or df_b["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in evaluation results.")

    results_a = df_a.set_index("id")
    results_b = df_b.set_index("id")

    if set(results_a.index) != set(results_b.index):
        raise ValueError(
            "Evaluation results must contain matching record IDs."
        )

    # --------------------------------------------------
    # 1. AGGREGATE METRIC COMPARISON
    # --------------------------------------------------

    metric_comparison = {}

    for metric in METRICS:
        score_a = float(results_a[metric].mean())
        score_b = float(results_b[metric].mean())

        difference = score_b - score_a

        metric_comparison[metric] = {
            name_a: round(score_a, 4),
            name_b: round(score_b, 4),
            "difference": round(difference, 4),
            "outcome": classify_difference(difference),
        }

    # --------------------------------------------------
    # 2. UNSUPPORTED CLAIM COMPARISON
    # --------------------------------------------------

    unsupported_a = int(results_a["unsupported_claims"].sum())
    unsupported_b = int(results_b["unsupported_claims"].sum())

    unsupported_difference = unsupported_b - unsupported_a

    unsupported_claim_comparison = {
        name_a: unsupported_a,
        name_b: unsupported_b,
        "difference": unsupported_difference,
        "outcome": classify_difference(
            unsupported_difference,
            lower_is_better=True
        ),
    }

    # --------------------------------------------------
    # 3. INDIVIDUAL EXAMPLE COMPARISON
    # --------------------------------------------------

    example_comparison = []

    for record_id in sorted(results_a.index):
        row_a = results_a.loc[record_id]
        row_b = results_b.loc[record_id]

        improved = []
        regressed = []
        unchanged = []

        score_differences = {}

        for metric in METRICS:
            difference = float(row_b[metric] - row_a[metric])

            score_differences[metric] = round(difference, 4)

            outcome = classify_difference(difference)

            if outcome == "improved":
                improved.append(metric)
            elif outcome == "declined":
                regressed.append(metric)
            else:
                unchanged.append(metric)

        # Compare unsupported claim counts.
        claims_a = int(row_a["unsupported_claims"])
        claims_b = int(row_b["unsupported_claims"])

        claims_difference = claims_b - claims_a

        claims_outcome = classify_difference(
            claims_difference,
            lower_is_better=True
        )

        if claims_outcome == "improved":
            improved.append("unsupported_claims")
        elif claims_outcome == "declined":
            regressed.append("unsupported_claims")
        else:
            unchanged.append("unsupported_claims")

        example_outcome = classify_example(
            improved,
            regressed
        )

        example_comparison.append({
            "id": record_id,
            "question": row_a["question"],
            "outcome": example_outcome,
            "improved_metrics": improved,
            "regressed_metrics": regressed,
            "unchanged_metrics": unchanged,
            "score_differences": score_differences,
            "unsupported_claims": {
                name_a: claims_a,
                name_b: claims_b,
                "difference": claims_difference,
                "outcome": claims_outcome,
            },
        })

    # --------------------------------------------------
    # 4. EXAMPLE OUTCOME SUMMARY
    # --------------------------------------------------

    outcome_counts = {
        "improved": 0,
        "regressed": 0,
        "mixed": 0,
        "unchanged": 0,
    }

    for example in example_comparison:
        outcome_counts[example["outcome"]] += 1

    return {
        "experiment_a": name_a,
        "experiment_b": name_b,
        "total_examples_compared": len(example_comparison),
        "metric_comparison": metric_comparison,
        "unsupported_claim_comparison": unsupported_claim_comparison,
        "example_outcome_counts": outcome_counts,
        "example_comparison": example_comparison,
    }


def save_comparison(
    comparison: dict,
    output_dir: str = "reports"
) -> None:
    """Save experiment comparison reports."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(
        output_path / "experiment_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            comparison,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save aggregate metric comparison.
    metric_rows = []

    for metric, values in comparison["metric_comparison"].items():
        metric_rows.append({
            "metric": metric,
            comparison["experiment_a"]: values[comparison["experiment_a"]],
            comparison["experiment_b"]: values[comparison["experiment_b"]],
            "difference": values["difference"],
            "outcome": values["outcome"],
        })

    # Include unsupported claim counts in the same CSV.
    claims = comparison["unsupported_claim_comparison"]

    metric_rows.append({
        "metric": "unsupported_claims",
        comparison["experiment_a"]: claims[comparison["experiment_a"]],
        comparison["experiment_b"]: claims[comparison["experiment_b"]],
        "difference": claims["difference"],
        "outcome": claims["outcome"],
    })

    pd.DataFrame(metric_rows).to_csv(
        output_path / "experiment_comparison.csv",
        index=False
    )

    # Save per-example comparison.
    pd.DataFrame(
        comparison["example_comparison"]
    ).to_json(
        output_path / "example_comparison.json",
        orient="records",
        indent=4,
        force_ascii=False
    )


def main():

    parser = argparse.ArgumentParser(
        description="Compare two MiniEval experiments."
    )

    parser.add_argument(
        "--experiment-a",
        required=True,
        help="Path to the first evaluation dataset."
    )

    parser.add_argument(
        "--experiment-b",
        required=True,
        help="Path to the second evaluation dataset."
    )

    parser.add_argument(
        "--name-a",
        default="Experiment_A"
    )

    parser.add_argument(
        "--name-b",
        default="Experiment_B"
    )

    args = parser.parse_args()

    dataset_a = load_dataset(args.experiment_a)
    dataset_b = load_dataset(args.experiment_b)

    validate_comparable_datasets(dataset_a, dataset_b)

    df_a, _ = run_experiment(
        args.experiment_a,
        args.name_a
    )

    df_b, _ = run_experiment(
        args.experiment_b,
        args.name_b
    )

    comparison = compare_experiments(
        df_a,
        df_b,
        args.name_a,
        args.name_b
    )

    save_comparison(comparison)

    print("\n========== EXPERIMENT COMPARISON ==========\n")

    for metric, values in comparison["metric_comparison"].items():
        print(f"\n{metric}")
        print(f"  {args.name_a}: {values[args.name_a]:.4f}")
        print(f"  {args.name_b}: {values[args.name_b]:.4f}")
        print(f"  Difference: {values['difference']:+.4f}")
        print(f"  Outcome: {values['outcome']}")

    claims = comparison["unsupported_claim_comparison"]

    print("\nUnsupported claims")
    print(f"  {args.name_a}: {claims[args.name_a]}")
    print(f"  {args.name_b}: {claims[args.name_b]}")
    print(f"  Difference: {claims['difference']:+d}")
    print(f"  Outcome: {claims['outcome']}")

    print("\nExample outcome summary")

    for outcome, count in comparison["example_outcome_counts"].items():
        print(f"  {outcome.capitalize()}: {count}")

    print("\nReports saved successfully!")


if __name__ == "__main__":
    main()
