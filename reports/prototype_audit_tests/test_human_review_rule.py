THRESHOLD = 0.595599

def review_rule(confidence, predicted_class, num_passes):
    if num_passes == 10:
        return (
            confidence < THRESHOLD
            or predicted_class == "STR"
        )
    else:
        return predicted_class == "STR"


tests = [
    ("10-pass: below threshold", 0.595598, "ADI", 10, True),
    ("10-pass: exactly threshold", 0.595599, "ADI", 10, False),
    ("10-pass: above threshold", 0.595600, "ADI", 10, False),
    ("10-pass: STR with high confidence", 0.99, "STR", 10, True),
    ("10-pass: STR with low confidence", 0.40, "STR", 10, True),
    ("5-pass: low confidence non-STR", 0.40, "ADI", 5, False),
    ("20-pass: low confidence non-STR", 0.40, "MUC", 20, False),
    ("20-pass: STR with high confidence", 0.99, "STR", 20, True),
]

print("===== HUMAN REVIEW RULE AUDIT =====")

passed = 0

for name, confidence, predicted_class, passes, expected in tests:
    actual = review_rule(confidence, predicted_class, passes)
    status = actual == expected

    if status:
        passed += 1

    print(
        f"{name}: "
        f"Expected={expected}, "
        f"Actual={actual}, "
        f"{'PASS' if status else 'FAIL'}"
    )

print("\nTotal tests:", len(tests))
print("Passed:", passed)
print("Failed:", len(tests) - passed)
print("Overall:", "PASS" if passed == len(tests) else "FAIL")

print("===== AUDIT COMPLETE =====")
