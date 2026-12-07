import numpy as np
from pathlib import Path
from PIL import Image

from app.utils.gradcam_utils import generate_gradcam

image_path = next(Path("data").rglob("*.png"))
image = Image.open(image_path).convert("RGB")

result = generate_gradcam(image)

heatmap = np.asarray(result["heatmap"])

print("===== GRAD-CAM OUTPUT INTEGRITY AUDIT =====")
print("Image:", image_path.name)
print("Returned keys:", sorted(result.keys()))
print("Heatmap shape:", heatmap.shape)
print("Predicted class:", result["predicted_class"])
print("Target class:", result["target_class"])
print("Confidence:", result["confidence"])
print("All finite:", np.isfinite(heatmap).all())
print("Minimum:", heatmap.min())
print("Maximum:", heatmap.max())
print("Output range valid:", heatmap.min() >= 0 and heatmap.max() <= 1)
print("Correct dimensions:", heatmap.shape == (224, 224))

print("\n===== AUDIT COMPLETE =====")
