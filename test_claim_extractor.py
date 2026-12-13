
from evaluator.claim_extractor import extract_claims

answer = """
Python was created by James Gosling.
It was first released in 1991.
Python is a high-level programming language.
"""

claims = extract_claims(answer)

print("\n========== EXTRACTED CLAIMS ==========")

for index, claim in enumerate(claims, start=1):
    print(f"Claim {index}: {claim}")

print(f"\nTotal claims: {len(claims)}")
