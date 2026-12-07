import json
import subprocess
from pathlib import Path

print("===== PREVIOUS NOTEBOOK CONTENT =====")

result = subprocess.run(
    ["git", "show", "HEAD:notebooks/Untitled.ipynb"],
    capture_output=True,
    text=True,
    encoding="utf-8"
)

if result.returncode != 0:
    print("Could not retrieve previous notebook.")
    print(result.stderr)
else:
    notebook = json.loads(result.stdout)

    for index, cell in enumerate(notebook.get("cells", []), start=1):
        print(f"\n--- CELL {index} ({cell.get('cell_type')}) ---")
        source = "".join(cell.get("source", []))
        print(source[:1500])

print("\n===== PROJECT FILE INVENTORY =====")

for folder in ["app", "notebooks", "reports"]:
    path = Path(folder)
    files = list(path.rglob("*")) if path.exists() else []
    files = [f for f in files if f.is_file()]

    print(f"{folder}: {len(files)} files")

    for file in files:
        if file.stat().st_size > 10 * 1024 * 1024:
            size = file.stat().st_size / (1024 * 1024)
            print(f"  Large file: {file} ({size:.2f} MB)")

print("\n===== INVENTORY COMPLETE =====")
