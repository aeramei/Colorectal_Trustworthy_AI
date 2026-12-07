import json
from pathlib import Path

print("===== NOTEBOOK CONTENT AUDIT =====")

for path in sorted(Path("notebooks").glob("*.ipynb")):
    notebook = json.loads(path.read_text(encoding="utf-8"))

    cells = notebook.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]

    output_count = 0
    output_bytes = 0
    execution_count = 0

    for cell in code_cells:
        outputs = cell.get("outputs", [])
        output_count += len(outputs)

        if cell.get("execution_count") is not None:
            execution_count += 1

        for output in outputs:
            data = output.get("data", {})
            for mime, content in data.items():
                if isinstance(content, list):
                    output_bytes += sum(len(str(x)) for x in content)
                else:
                    output_bytes += len(str(content))

    print(f"\nNotebook: {path.name}")
    print("File size MB:", round(path.stat().st_size / (1024 * 1024), 2))
    print("Total cells:", len(cells))
    print("Code cells:", len(code_cells))
    print("Executed code cells:", execution_count)
    print("Output blocks:", output_count)
    print("Estimated output data KB:", round(output_bytes / 1024, 2))

print("\n===== AUDIT COMPLETE =====")
