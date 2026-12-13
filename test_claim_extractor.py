
from evaluator.claim_extractor import extract_claims


test_cases = [
    "Python was created by Guido van Rossum.",

    "Python was created by Guido van Rossum and released in 1991.",

    "Python was released in 1991 and created in 1995.",

    "Python was created by Guido van Rossum. Python was first released in 1991.",

    "Python is a high-level interpreted programming language.",
]


for index, text in enumerate(test_cases, start=1):
    print(f"\nTest {index}")
    print("Original:", text)

    claims = extract_claims(text)

    for claim_index, claim in enumerate(claims, start=1):
        print(f"  Claim {claim_index}: {claim}")
