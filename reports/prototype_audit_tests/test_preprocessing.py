from PIL import Image
import torch
from pathlib import Path
from app.utils.model_utils import preprocess_image

p = Path("reports/prototype_audit_tests")

images = [
    "grayscale_test.png",
    "rgba_test.png",
    "nonsquare_test.png"
]

print("===== PREPROCESSING CONSISTENCY TEST =====")

for name in images:
    image = Image.open(p / name)

    tensor1 = preprocess_image(image)
    tensor2 = preprocess_image(image)

    same = torch.equal(tensor1, tensor2)
    finite = torch.isfinite(tensor1).all().item()
    correct_shape = tuple(tensor1.shape) == (1, 3, 224, 224)

    print(f"\nImage: {name}")
    print("Shape:", tuple(tensor1.shape))
    print("Repeat identical:", same)
    print("Finite values:", finite)
    print("Correct shape:", correct_shape)

print("\n===== TEST COMPLETE =====")
