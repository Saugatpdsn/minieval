
import json
import pandas as pd

from evaluator.faithfulness import evaluate_faithfulness


def main():
    with open(
        "data/evaluation_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    results = []

    for item in dataset:
        scores = evaluate_faithfulness(
            context=item["context"],
            generated=item["generated_answer"]
        )

        results.append({
            "id": item["id"],
            "question": item["question"],
            **scores
        })

    df = pd.DataFrame(results)

    print("\n========== FAITHFULNESS EVALUATION ==========\n")
    print(df.to_string(index=False))

    print("\n========== AVERAGE FAITHFULNESS ==========\n")
    print(df["faithfulness_score"].mean())

    df.to_csv(
        "reports/faithfulness_results.csv",
        index=False
    )

    print("\nResults saved to reports/faithfulness_results.csv")


if __name__ == "__main__":
    main()
