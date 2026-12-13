
import json
import pandas as pd

from evaluator.relevancy import evaluate_relevancy


def main():
    with open(
        "data/evaluation_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    results = []

    for item in dataset:
        scores = evaluate_relevancy(
            question=item["question"],
            generated=item["generated_answer"]
        )

        results.append({
            "id": item["id"],
            "question": item["question"],
            **scores
        })

    df = pd.DataFrame(results)

    print("\n========== ANSWER RELEVANCY EVALUATION ==========\n")
    print(df.to_string(index=False))

    print("\n========== AVERAGE RELEVANCY ==========\n")
    print(df["relevancy_score"].mean().round(4))

    df.to_csv(
        "reports/relevancy_results.csv",
        index=False
    )

    print("\nResults saved to reports/relevancy_results.csv")


if __name__ == "__main__":
    main()
