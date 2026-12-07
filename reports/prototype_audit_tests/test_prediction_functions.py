from pathlib import Path
from PIL import Image

from app.utils.model_utils import (
    predict_image,
    predict_with_mc_dropout
)

image_path = next(Path("data").rglob("*.png"))
image = Image.open(image_path).convert("RGB")

print("===== APPLICATION PREDICTION FUNCTION AUDIT =====")

det = predict_image(image)

print("\nDeterministic prediction:")
print("Returned keys:", sorted(det.keys()))
print("Predicted class:", det["predicted_class"])
print("Confidence:", det["confidence"])
print("Probability count:", len(det["probabilities"]))

mc = predict_with_mc_dropout(image, num_passes=10)

print("\nMC Dropout prediction:")
print("Returned keys:", sorted(mc.keys()))
print("Predicted class:", mc["predicted_class"])
print("Confidence:", mc["confidence"])
print("Probability count:", len(mc["probabilities"]))
print("Predictive entropy:", mc["predictive_entropy"])
print("Expected entropy:", mc["expected_entropy"])
print("Mutual information:", mc["mutual_information"])
print("Mean prediction variance:", mc["mean_prediction_variance"])

print("\n===== AUDIT COMPLETE =====")
