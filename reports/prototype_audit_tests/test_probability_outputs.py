import torch
from pathlib import Path
from PIL import Image

from app.utils.model_utils import (
    load_resnet50,
    load_mc_dropout_model,
    preprocess_image
)

image_path = next(Path("data").rglob("*.png"))
image = Image.open(image_path).convert("RGB")
tensor = preprocess_image(image)

models = {
    "ResNet50": load_resnet50(),
    "MC Dropout": load_mc_dropout_model()
}

print("===== PROBABILITY OUTPUT AUDIT =====")

for name, model in models.items():
    model.eval()

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)

    p = probabilities.squeeze(0)

    valid = (
        p.numel() == 9
        and torch.isfinite(p).all().item()
        and (p >= 0).all().item()
        and (p <= 1).all().item()
        and abs(p.sum().item() - 1.0) < 1e-6
    )

    print(f"\nModel: {name}")
    print("Number of classes:", p.numel())
    print("Probability sum:", p.sum().item())
    print("Minimum probability:", p.min().item())
    print("Maximum probability:", p.max().item())
    print("All finite:", torch.isfinite(p).all().item())
    print("Probability validation:", "PASS" if valid else "FAIL")

print("\n===== AUDIT COMPLETE =====")
