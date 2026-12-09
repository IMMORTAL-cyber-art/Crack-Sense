# =============================================================================
# src/classification/predict.py
#
# Purpose:
#   Single-image inference module for CrackSense classification.
#   Follows the identical mathematical pipeline as ConcreteCrackDataset:
#     OpenCV BGR -> RGB -> resize(224, 224, INTER_AREA) -> float32/255.0 ->
#     ImageNet normalization -> tensor -> Softmax.
#
# Notes on Confidence:
#   - Returns softmax probability labeled explicitly as "confidence score".
#   - Does not guarantee ground truth.
#   - Supports device mapping (CPU on Windows, GPU on Colab).
# =============================================================================

from pathlib import Path
import cv2
import numpy as np
import torch

from src.classification.model import get_model
from src.classification.preprocessing import load_image, resize_image

# Preprocessing normalization parameters (must match training exactly)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_SIZE = (224, 224)

LABEL_TO_CLASS = {
    0: "Non-cracked",
    1: "Cracked"
}


def load_model_checkpoint(checkpoint_path: str | Path) -> tuple[torch.nn.Module, str, torch.device]:
    """
    Load model weights with cross-platform map_location support.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    arch = ckpt.get("architecture", "resnet50")
    model = get_model(arch, pretrained=False, num_classes=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, arch, device


def preprocess_single_image(image_path: str | Path) -> torch.Tensor:
    """
    Preprocess an image file following the exact pipeline of ConcreteCrackDataset:
    1. Load image and convert BGR -> RGB
    2. Resize to 224 x 224 using INTER_AREA
    3. Scale to [0.0, 1.0] (float32)
    4. ImageNet normalization: (x - mean) / std
    5. Transpose H x W x C -> 1 x C x H x W tensor
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    # Use existing preprocessing.py functions
    rgb = load_image(path)
    resized = resize_image(rgb, IMAGE_SIZE)

    # Scale and normalize
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - MEAN) / STD

    # Transpose to C x H x W and add batch dimension (1, C, H, W)
    chw = np.transpose(normalized, (2, 0, 1)).copy()
    tensor = torch.from_numpy(chw).unsqueeze(0)
    return tensor


def predict_image(image_path: str | Path, checkpoint_path: str | Path) -> dict:
    """
    Execute single-image crack prediction.
    
    Returns:
        dict containing:
            - predicted_class: "Cracked" or "Non-cracked"
            - predicted_label: 1 or 0
            - confidence_score: float (0.0 to 1.0)
            - probabilities: dict of per-class probabilities
            - disclaimer: Note on model interpretation
    """
    model, arch, device = load_model_checkpoint(checkpoint_path)
    tensor = preprocess_single_image(image_path).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_label = int(np.argmax(probs))
    pred_class = LABEL_TO_CLASS[pred_label]
    confidence = float(probs[pred_label])

    return {
        "image_path": str(image_path),
        "architecture": arch,
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "confidence_score": confidence,
        "probabilities": {
            "Non-cracked": float(probs[0]),
            "Cracked": float(probs[1])
        },
        "disclaimer": (
            "Confidence score represents model softmax probability output, "
            "not an absolute guarantee of structural ground truth."
        )
    }
