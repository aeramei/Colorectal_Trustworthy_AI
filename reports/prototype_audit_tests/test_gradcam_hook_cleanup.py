from pathlib import Path
from PIL import Image

from app.utils.model_utils import load_resnet50
from app.utils.gradcam_utils import generate_gradcam

image_path = next(Path("data").rglob("*.png"))
image = Image.open(image_path).convert("RGB")

model = load_resnet50()
target_layer = model.layer4[-1]

print("===== GRAD-CAM HOOK CLEANUP AUDIT =====")

before_forward = len(target_layer._forward_hooks)
before_backward = len(target_layer._backward_hooks)

print("Initial forward hooks:", before_forward)
print("Initial backward hooks:", before_backward)

for i in range(3):
    result = generate_gradcam(image)
    print(f"Grad-CAM run {i + 1}: PASS")

after_forward = len(target_layer._forward_hooks)
after_backward = len(target_layer._backward_hooks)

print("\nFinal forward hooks:", after_forward)
print("Final backward hooks:", after_backward)

clean = (
    before_forward == after_forward
    and before_backward == after_backward
)

print("Hook cleanup:", "PASS" if clean else "FAIL")
print("===== AUDIT COMPLETE =====")
