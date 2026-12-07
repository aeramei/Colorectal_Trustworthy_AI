import ast
from pathlib import Path

files = [
    Path("app/main.py"),
    Path("app/utils/model_utils.py"),
    Path("app/utils/gradcam_utils.py"),
]

print("===== FINAL SYNTAX AUDIT =====")

for path in files:
    try:
        source = path.read_text(encoding="utf-8")
        ast.parse(source)
        print(path, "| PASS")
    except Exception as error:
        print(path, "| FAIL:", error)

print("\n===== MODULE IMPORT AUDIT =====")

try:
    from app.utils.model_utils import (
        load_resnet50,
        load_mc_dropout_model,
        predict_image,
        predict_with_mc_dropout,
    )

    from app.utils.gradcam_utils import generate_gradcam

    print("Model utility imports: PASS")
    print("Grad-CAM utility imports: PASS")

except Exception as error:
    print("Import failure:", error)

print("\n===== AUDIT COMPLETE =====")
