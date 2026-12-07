from pathlib import Path

source = Path("app/main.py").read_text(encoding="utf-8")

checks = {
    "10-pass threshold": "uncertainty[\"confidence\"] < 0.595599" in source,
    "STR override for 10-pass": "uncertainty[\"predicted_class\"] == \"STR\"" in source,
    "5/20-pass branch": "if num_passes == 10:" in source,
    "Human review warning": "Human review recommended." in source,
    "No review disclaimer": "This does not establish that the prediction is correct." in source,
    "Provisional rule disclaimer": "not a clinically validated decision threshold." in source,
}

print("===== STREAMLIT SOURCE REGRESSION AUDIT =====")

passed = 0

for name, result in checks.items():
    print(f"{name}: {'PASS' if result else 'FAIL'}")
    passed += result

print("\nTotal:", len(checks))
print("Passed:", passed)
print("Failed:", len(checks) - passed)
print("Overall:", "PASS" if passed == len(checks) else "FAIL")
