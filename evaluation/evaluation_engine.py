
import json
import pandas as pd

from evaluator.correctness import evaluate_correctness
from evaluator.faithfulness import evaluate_faithfulness
from evaluator.relevancy import evaluate_relevancy
from evaluator.hallucination import evaluate_hallucination


def evaluate_dataset(dataset_path: str) -> pd.DataFrame:

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    for item in dataset:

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

        results.append({
            "id": item["id"],
            "question": item["question"],

            "correctness_score":
                correctness["correctness_score"],

            "faithfulness_score":
                faithfulness["faithfulness_score"],

            "relevancy_score":
                relevancy["relevancy_score"],

            "hallucination_score":
                hallucination["hallucination_score"],

            "unsupported_claim_ratio":
                hallucination["unsupported_claim_ratio"]
        })

    return pd.DataFrame(results)


def generate_summary(df: pd.DataFrame) -> dict:

    metrics = [
        "correctness_score",
        "faithfulness_score",
        "relevancy_score",
        "hallucination_score"
    ]

    return {
        metric: round(float(df[metric].mean()), 4)
        for metric in metrics
    }


if __name__ == "__main__":

    df = evaluate_dataset("data/evaluation_dataset.json")

    print("\n========== MINIEVAL RESULTS ==========\n")
    print(df.to_string(index=False))

    summary = generate_summary(df)

    print("\n========== EVALUATION SUMMARY ==========\n")

    for metric, score in summary.items():
        print(f"{metric}: {score:.4f}")

    df.to_csv(
        "reports/minieval_results.csv",
        index=False
    )

    with open(
        "reports/evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nReports successfully generated!")
