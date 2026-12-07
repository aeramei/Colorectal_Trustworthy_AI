
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st

from PIL import Image
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = (
    PROJECT_ROOT / "models" / "checkpoints"
)

CLASS_NAMES = [
    "ADI", "BACK", "DEB", "LYM", "MUC",
    "MUS", "NORM", "STR", "TUM"
]

DEVICE = torch.device("cpu")

IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@st.cache_resource
def load_resnet50():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    checkpoint_path = (
        CHECKPOINT_DIR / "resnet50_epoch5.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model


@st.cache_resource
def load_mc_dropout_model():

    model = models.resnet50(weights=None)

    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(
            model.fc.in_features,
            len(CLASS_NAMES)
        )
    )

    checkpoint_path = (
        CHECKPOINT_DIR /
        "resnet50_mc_dropout_epoch1.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model


def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    tensor = IMAGE_TRANSFORM(image)
    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


def predict_image(image):

    model = load_resnet50()
    input_tensor = preprocess_image(image)

    with torch.no_grad():

        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)

    probabilities = probabilities.cpu().numpy()[0]

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": probabilities
    }


def predict_with_mc_dropout(image, num_passes=10):

    model = load_mc_dropout_model()

    # Keep BatchNorm layers in evaluation mode.
    model.eval()

    # Activate Dropout layers only.
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()

    input_tensor = preprocess_image(image)

    predictions = []

    with torch.no_grad():

        for _ in range(num_passes):

            logits = model(input_tensor)
            probabilities = F.softmax(logits, dim=1)

            predictions.append(
                probabilities.cpu().numpy()[0]
            )

    predictions = np.array(predictions)

    mean_probabilities = predictions.mean(axis=0)

    predicted_index = int(
        np.argmax(mean_probabilities)
    )

    epsilon = 1e-10

    predictive_entropy = -np.sum(
        mean_probabilities *
        np.log(mean_probabilities + epsilon)
    )

    individual_entropies = -np.sum(
        predictions *
        np.log(predictions + epsilon),
        axis=1
    )

    expected_entropy = float(
        individual_entropies.mean()
    )

    mutual_information = float(
        predictive_entropy - expected_entropy
    )

    mean_prediction_variance = float(
        predictions.var(axis=0).mean()
    )

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(mean_probabilities[predicted_index]),
        "probabilities": mean_probabilities,
        "predictive_entropy": float(predictive_entropy),
        "expected_entropy": expected_entropy,
        "mutual_information": max(0.0, mutual_information),
        "mean_prediction_variance": mean_prediction_variance
    }
