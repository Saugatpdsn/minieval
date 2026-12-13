
import json
import pandas as pd

from evaluator.hallucination import evaluate_hallucination


def main():
    with open(
        "data/evaluation_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    results = []

    for item in dataset:
        scores = evaluate_hallucination(
            context=item["context"],
            generated=item["generated_answer"]
        )

        results.append({
            "id": item["id"],
            "question": item["question"],
            "total_claims": scores["total_claims"],
            "supported_claims": scores["supported_claims"],
            "unsupported_claims": scores["unsupported_claims"],
            "hallucination_score": scores["hallucination_score"],
            "unsupported_claim_ratio": scores["unsupported_claim_ratio"]
        })

        print(f"\nTest Case {item['id']}: {item['question']}")

        for claim in scores["claim_details"]:
            print(f"Claim: {claim['claim']}")
            print(f"Supported: {claim['is_supported']}")
            print(f"Reason: {claim['reason']}")

    df = pd.DataFrame(results)

    print("\n========== HALLUCINATION EVALUATION ==========\n")
    print(df.to_string(index=False))

    print("\n========== AVERAGE SCORES ==========\n")
    print(df[[
        "hallucination_score",
        "unsupported_claim_ratio"
    ]].mean().round(4))

    df.to_csv(
        "reports/hallucination_results.csv",
        index=False
    )

    print("\nResults saved to reports/hallucination_results.csv")


if __name__ == "__main__":
    main()
