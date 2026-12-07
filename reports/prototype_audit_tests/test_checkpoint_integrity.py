import torch
from pathlib import Path

files = [
    Path("models/checkpoints/resnet50_epoch5.pth"),
    Path("models/checkpoints/resnet50_mc_dropout_epoch1.pth")
]

print("===== CHECKPOINT INTEGRITY AUDIT =====")

for path in files:
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    state = checkpoint["model_state_dict"]

    total_params = 0
    invalid_tensors = []

    for name, tensor in state.items():
        if isinstance(tensor, torch.Tensor):
            total_params += tensor.numel()

            if not torch.isfinite(tensor).all().item():
                invalid_tensors.append(name)

    print(f"\nCheckpoint: {path.name}")
    print("State dictionary:", "PASS" if state else "FAIL")
    print("Parameter count:", total_params)
    print("Tensor count:", len(state))
    print("Non-finite tensors:", len(invalid_tensors))
    print("Finite values:", len(invalid_tensors) == 0)

print("\n===== AUDIT COMPLETE =====")
