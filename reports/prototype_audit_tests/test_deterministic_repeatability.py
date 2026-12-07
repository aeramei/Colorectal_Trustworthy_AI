import torch
from pathlib import Path
from PIL import Image

from app.utils.model_utils import (
    load_resnet50,
    preprocess_image
)

image_path = next(Path("data").rglob("*.png"))
image = Image.open(image_path).convert("RGB")
tensor = preprocess_image(image)

model = load_resnet50()
model.eval()

outputs = []

with torch.no_grad():
    for _ in range(5):
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        outputs.append(probabilities.squeeze(0))

outputs = torch.stack(outputs)

max_difference = (
    outputs - outputs[0]
).abs().max().item()

identical = torch.allclose(
    outputs,
    outputs[0].unsqueeze(0).expand_as(outputs),
    atol=1e-7,
    rtol=1e-6
)

print("===== DETERMINISTIC REPEATABILITY AUDIT =====")
print("Image:", image_path.name)
print("Inference runs:", len(outputs))
print("Output shape:", tuple(outputs.shape))
print("Maximum probability difference:", max_difference)
print("Identical outputs:", identical)
print("Repeatability:", "PASS" if identical else "FAIL")
print("===== AUDIT COMPLETE =====")
