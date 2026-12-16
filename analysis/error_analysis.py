
import json
from pathlib import Path

import pandas as pd


METRIC_THRESHOLDS = {
    "correctness_score": 0.60,
    "faithfulness_score": 0.60,
    "relevancy_score": 0.60,
    "hallucination_score": 0.60
}


def load_results(report_path: str) -> pd.DataFrame:
    """Load detailed evaluation results."""

    path = Path(report_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError(
            "Detailed report must contain a JSON list."
        )

    return pd.DataFrame(results)


def analyze_errors(df: pd.DataFrame) -> dict:
    """Identify low-scoring examples and unsupported claims."""

    required_columns = [
        "id",
        "question",
        "correctness_score",
        "faithfulness_score",
        "relevancy_score",
        "hallucination_score",
        "claim_details"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing report columns: {missing}"
        )

    low_score_examples = []
    unsupported_claims = []
    metric_failure_counts = {
        metric: 0 for metric in METRIC_THRESHOLDS
    }

    for _, row in df.iterrows():

        failed_metrics = []

        for metric, threshold in METRIC_THRESHOLDS.items():

            score = row[metric]

            if pd.isna(score):
                continue

            if score < threshold:
                failed_metrics.append({
                    "metric": metric,
                    "score": round(float(score), 4),
                    "threshold": threshold
                })

                metric_failure_counts[metric] += 1

        if failed_metrics:
            low_score_examples.append({
                "id": row["id"],
                "question": row["question"],
                "failed_metrics": failed_metrics
            })

        claims = row["claim_details"]

        if isinstance(claims, str):
            claims = json.loads(claims)

        if isinstance(claims, list):
            for claim in claims:

                if not claim.get("is_supported", False):
                    unsupported_claims.append({
                        "id": row["id"],
                        "question": row["question"],
                        "claim": claim.get("claim"),
                        "reason": claim.get("reason")
                    })

    return {
        "total_examples": len(df),
        "examples_with_low_scores": len(low_score_examples),
        "total_unsupported_claims": len(unsupported_claims),
        "metric_failure_counts": metric_failure_counts,
        "low_score_examples": low_score_examples,
        "unsupported_claims": unsupported_claims
    }


def save_analysis(
    analysis: dict,
    output_dir: str = "reports"
) -> None:
    """Save error analysis as JSON and CSV."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(
        output_path / "error_analysis.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            analysis,
            file,
            indent=4,
            ensure_ascii=False
        )

    failures = []

    for example in analysis["low_score_examples"]:
        for failure in example["failed_metrics"]:
            failures.append({
                "id": example["id"],
                "question": example["question"],
                **failure
            })

    pd.DataFrame(failures).to_csv(
        output_path / "error_analysis.csv",
        index=False
    )


if __name__ == "__main__":

    report_path = "reports/minieval_detailed_results.json"

    df = load_results(report_path)

    analysis = analyze_errors(df)

    save_analysis(analysis)

    print("\n========== MINIEVAL ERROR ANALYSIS ==========\n")

    print("Total examples:", analysis["total_examples"])

    print(
        "Examples with low scores:",
        analysis["examples_with_low_scores"]
    )

    print(
        "Unsupported claims:",
        analysis["total_unsupported_claims"]
    )

    print("\nMetric failure counts:")

    for metric, count in analysis["metric_failure_counts"].items():
        print(f"{metric}: {count}")

    print("\nReports saved successfully!")
