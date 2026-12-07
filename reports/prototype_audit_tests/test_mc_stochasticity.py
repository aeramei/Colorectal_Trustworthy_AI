import torch
from pathlib import Path
from PIL import Image

from app.utils.model_utils import (
    load_mc_dropout_model,
    preprocess_image
)

image_dir = Path("data")

candidates = list(image_dir.rglob("*.png"))

if not candidates:
    raise FileNotFoundError("No PNG image found under data/")

image_path = candidates[0]

image = Image.open(image_path).convert("RGB")
tensor = preprocess_image(image)

model = load_mc_dropout_model()
model.eval()

for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
        module.train()

predictions = []

with torch.no_grad():
    for _ in range(10):
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        predictions.append(probabilities.squeeze(0))

predictions = torch.stack(predictions)

variation = predictions.std(dim=0, unbiased=False).mean().item()
different = not torch.allclose(
    predictions[0],
    predictions[-1],
    atol=1e-8,
    rtol=1e-6
)

print("===== MC DROPOUT STOCHASTICITY AUDIT =====")
print("Image:", image_path.name)
print("Prediction passes:", len(predictions))
print("Probability shape:", tuple(predictions.shape))
print("Mean probability standard deviation:", variation)
print("First and last predictions differ:", different)
print("Stochastic behaviour:", variation > 0)
print("===== AUDIT COMPLETE =====")
