
import json
from pathlib import Path

import pandas as pd

from evaluator.correctness import evaluate_correctness
from evaluator.faithfulness import evaluate_faithfulness
from evaluator.relevancy import evaluate_relevancy
from evaluator.hallucination import evaluate_hallucination


REQUIRED_FIELDS = [
    "id",
    "question",
    "context",
    "reference_answer",
    "generated_answer"
]

METRIC_COLUMNS = [
    "correctness_score",
    "faithfulness_score",
    "relevancy_score",
    "hallucination_score"
]


def validate_record(item: dict) -> None:
    """Validate the structure and types of one dataset record."""

    if not isinstance(item, dict):
        raise ValueError("Record must be a JSON object.")

    missing_fields = [
        field for field in REQUIRED_FIELDS
        if field not in item
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}"
        )

    text_fields = [
        "question",
        "context",
        "reference_answer",
        "generated_answer"
    ]

    for field in text_fields:
        if not isinstance(item[field], str):
            raise ValueError(
                f"Field '{field}' must be a string."
            )


def evaluate_record(item: dict) -> dict:
    """Run all evaluation metrics on one record."""

    correctness = evaluate_correctness(
        item["reference_answer"],
        item["generated_answer"]
    )

    faithfulness = evaluate_faithfulness(
        item["context"],
        item["generated_answer"]
    )

    relevancy = evaluate_relevancy(
        item["question"],
        item["generated_answer"]
    )

    hallucination = evaluate_hallucination(
        item["context"],
        item["generated_answer"]
    )

    return {
        "id": item["id"],
        "question": item["question"],
        "reference_answer": item["reference_answer"],
        "generated_answer": item["generated_answer"],

        # Correctness
        "exact_match": correctness["exact_match"],
        "keyword_precision": correctness["keyword_precision"],
        "keyword_recall": correctness["keyword_recall"],
        "keyword_f1": correctness["keyword_f1"],
        "semantic_similarity": correctness["semantic_similarity"],
        "correctness_score": correctness["correctness_score"],

        # Faithfulness
        "faithfulness_score": faithfulness["faithfulness_score"],
        "supported_keywords": faithfulness["supported_keywords"],
        "total_keywords": faithfulness["total_keywords"],

        # Relevancy
        "relevancy_score": relevancy["relevancy_score"],

        # Hallucination
        "hallucination_score": hallucination["hallucination_score"],
        "unsupported_claim_ratio": hallucination["unsupported_claim_ratio"],
        "total_claims": hallucination["total_claims"],
        "supported_claims": hallucination["supported_claims"],
        "unsupported_claims": hallucination["unsupported_claims"],
        "claim_details": hallucination["claim_details"]
    }


def evaluate_dataset(
    dataset_path: str,
    return_errors: bool = False
):
    """
    Evaluate a JSON dataset.

    By default, returns a DataFrame to preserve compatibility
    with the previous evaluation engine.

    Set return_errors=True to also receive record-level errors.
    """

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Dataset must contain a JSON list.")

    results = []
    errors = []

    for index, item in enumerate(dataset):

        record_id = (
            item.get("id", index + 1)
            if isinstance(item, dict)
            else index + 1
        )

        try:
            validate_record(item)

            result = evaluate_record(item)
            results.append(result)

        except Exception as error:
            errors.append({
                "record_index": index,
                "record_id": record_id,
                "error_type": type(error).__name__,
                "error_message": str(error)
            })

    df = pd.DataFrame(results)

    if return_errors:
        return df, errors

    return df


def generate_summary(
    df: pd.DataFrame,
    total_examples: int = None,
    failed_examples: int = 0
) -> dict:
    """Calculate aggregate evaluation statistics."""

    summary = {
        "total_examples": (
            total_examples if total_examples is not None else len(df)
        ),
        "evaluated_examples": len(df),
        "failed_examples": failed_examples
    }

    for metric in METRIC_COLUMNS:
        if df.empty:
            summary[metric] = None
        else:
            summary[metric] = round(
                float(df[metric].mean()),
                4
            )

    return summary


def save_reports(
    df: pd.DataFrame,
    summary: dict,
    errors: list,
    report_dir: str = "reports"
) -> None:
    """Save CSV and JSON evaluation reports."""

    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Detailed CSV report
    df.to_csv(
        output_dir / "minieval_results.csv",
        index=False
    )

    # Detailed JSON report
    detailed_results = json.loads(
        df.to_json(
            orient="records",
            force_ascii=False
        )
    )

    with open(
        output_dir / "minieval_detailed_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            detailed_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Aggregate summary
    with open(
        output_dir / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Record-level errors
    with open(
        output_dir / "evaluation_errors.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            errors,
            file,
            indent=4,
            ensure_ascii=False
        )


if __name__ == "__main__":

    dataset_path = "data/evaluation_dataset.json"

    df, errors = evaluate_dataset(
        dataset_path,
        return_errors=True
    )

    total_examples = len(
        json.load(open(dataset_path, "r", encoding="utf-8"))
    )

    summary = generate_summary(
        df,
        total_examples=total_examples,
        failed_examples=len(errors)
    )

    print("\n========== MINIEVAL RESULTS ==========\n")

    if not df.empty:
        print(df[
            ["id"] + METRIC_COLUMNS
        ].to_string(index=False))
    else:
        print("No records were successfully evaluated.")

    print("\n========== EVALUATION SUMMARY ==========\n")

    for metric, score in summary.items():
        print(f"{metric}: {score}")

    if errors:
        print("\n========== RECORD ERRORS ==========\n")

        for error in errors:
            print(error)

    save_reports(df, summary, errors)

    print("\nReports successfully generated!")
