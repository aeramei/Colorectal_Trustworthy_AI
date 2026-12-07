import torch
import torch.nn as nn

from app.utils.model_utils import (
    load_resnet50,
    load_mc_dropout_model
)

print("===== MODEL MODE AUDIT =====")

model = load_resnet50()

print("\nResNet50:")
print("Model training mode:", model.training)
print("Expected: False")

mc_model = load_mc_dropout_model()

mc_model.eval()

for module in mc_model.modules():
    if isinstance(module, nn.Dropout):
        module.train()

dropout_layers = [
    module for module in mc_model.modules()
    if isinstance(module, nn.Dropout)
]

batchnorm_layers = [
    module for module in mc_model.modules()
    if isinstance(module, nn.BatchNorm2d)
]

print("\nMC Dropout:")
print("Model training mode:", mc_model.training)
print("Dropout layers:", len(dropout_layers))
print("Active dropout layers:", sum(m.training for m in dropout_layers))
print("BatchNorm layers:", len(batchnorm_layers))
print("BatchNorm evaluation mode:", all(not m.training for m in batchnorm_layers))

print("\n===== AUDIT COMPLETE =====")
