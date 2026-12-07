
import numpy as np
import torch
import torch.nn.functional as F

from app.utils.model_utils import (
    load_resnet50,
    preprocess_image,
    CLASS_NAMES
)


def generate_gradcam(image, target_class=None):

    model = load_resnet50()
    model.eval()

    activations = []
    gradients = []

    target_layer = model.layer4[-1]

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:
        input_tensor = preprocess_image(image)
        input_tensor.requires_grad_(True)

        model.zero_grad(set_to_none=True)

        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)

        predicted_index = int(
            probabilities.argmax(dim=1).item()
        )

        if target_class is None:
            target_index = predicted_index
        else:
            target_index = CLASS_NAMES.index(target_class)

        score = logits[0, target_index]
        score.backward()

        feature_maps = activations[0].detach()
        gradient_maps = gradients[0].detach()

        weights = gradient_maps.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * feature_maps).sum(dim=1)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return {
            "heatmap": cam,
            "predicted_class": CLASS_NAMES[predicted_index],
            "target_class": CLASS_NAMES[target_index],
            "confidence": float(
                probabilities[0, predicted_index].item()
            )
        }

    finally:
        forward_handle.remove()
        backward_handle.remove()
