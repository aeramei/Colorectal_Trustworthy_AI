from app.utils.model_utils import (
    load_resnet50,
    load_mc_dropout_model
)

print("===== STRICT MODEL LOADING AUDIT =====")

model1 = load_resnet50()
print("ResNet50:", type(model1).__name__, "| PASS")

model2 = load_mc_dropout_model()
print("MC Dropout:", type(model2).__name__, "| PASS")

print("\nBoth models loaded successfully.")
print("===== AUDIT COMPLETE =====")
