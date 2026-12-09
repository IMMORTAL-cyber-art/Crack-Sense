
from functools import lru_cache
import gc
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.classification.model import get_model
from src.config import load_settings, resolve_project_path


# Project root: Cracksense/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Configurable GitHub Release base URL for missing cloud checkpoints (set via env or Streamlit secrets).
DEFAULT_RELEASE_BASE_URL = os.environ.get("CRACKSENSE_RELEASE_BASE_URL", "").strip().rstrip("/")
MAX_CACHED_MODELS = int(os.environ.get("CRACKSENSE_MAX_CACHED_MODELS", "1"))

# Verified class mapping for the completed SDNET2018 benchmark.
# Training config labels: {"non_crack": 0, "crack": 1}; the internal
# "Negative"/"Positive" naming below is the equivalent 0/1 convention used by
# the prediction/Grad-CAM/UI layers (Negative = non-cracked = 0, Positive = cracked = 1).
DEFAULT_CLASS_MAPPING = {"Negative": 0, "Positive": 1}


def _resolve_benchmark_run_dir() -> Path | None:
    """Locate the completed classification benchmark run directory.

    Primary source is config/settings.json -> classification_benchmark.checkpoint_path
    (…/run_xxx/<arch>/<arch>_best.pth), whose grandparent is the run directory.
    Falls back to the newest run under outputs/classification_benchmark_1000.
    """
    try:
        settings = load_settings()
    except Exception:
        settings = {}
    checkpoint_rel = (settings.get("classification_benchmark", {}) or {}).get("checkpoint_path")
    if checkpoint_rel:
        checkpoint_path = resolve_project_path(checkpoint_rel)
        run_dir = checkpoint_path.parent.parent
        if run_dir.is_dir():
            return run_dir

    benchmark_root = PROJECT_ROOT / "outputs" / "classification_benchmark_1000"
    if benchmark_root.is_dir():
        runs = sorted((p for p in benchmark_root.iterdir() if p.is_dir()), reverse=True)
        if runs:
            return runs[0]
    return None


BENCHMARK_RUN_DIR = _resolve_benchmark_run_dir()


def _resolve_checkpoint(architecture: str, release_asset: str) -> Path:
    """Return the verified local checkpoint path for an architecture.

    Prefers the completed benchmark run directory; falls back to the legacy
    models/ location so cloud/Release workflows keep working.
    """
    if BENCHMARK_RUN_DIR is not None:
        candidate = BENCHMARK_RUN_DIR / architecture / f"{architecture}_best.pth"
        if candidate.is_file():
            return candidate
    return PROJECT_ROOT / "models" / release_asset


# Only register checkpoints that have been verified to load and run inference.
MODEL_REGISTRY = {
    "ResNet-50": {
        "architecture": "resnet50",
        "checkpoint": _resolve_checkpoint("resnet50", "resnet50_best.pth"),
        "release_asset": "resnet50_best.pth",
        "url_env": "CRACKSENSE_MODEL_URL_RESNET50",
    },
    "MobileNetV2": {
        "architecture": "mobilenetv2",
        "checkpoint": _resolve_checkpoint("mobilenetv2", "mobilenetv2_best.pth"),
        "release_asset": "mobilenetv2_best.pth",
        "url_env": "CRACKSENSE_MODEL_URL_MOBILENETV2",
    },
    "EfficientNet-B0": {
        "architecture": "efficientnet_b0",
        "checkpoint": _resolve_checkpoint("efficientnet_b0", "efficientnet_b0_best.pth"),
        "release_asset": "efficientnet_b0_best.pth",
        "url_env": "CRACKSENSE_MODEL_URL_EFFICIENTNETB0",
    },
}

# Same preprocessing used during training.
IMAGE_SIZE = (224, 224)

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_checkpoint_url(config: dict) -> str:
    """Resolve optional remote checkpoint URL from env vars or Streamlit secrets."""
    url_env = config.get("url_env", "")
    if url_env and os.environ.get(url_env):
        return os.environ[url_env].strip()

    base_url = DEFAULT_RELEASE_BASE_URL
    if not base_url:
        try:
            import streamlit as st
            if "CRACKSENSE_RELEASE_BASE_URL" in st.secrets:
                base_url = str(st.secrets["CRACKSENSE_RELEASE_BASE_URL"]).strip().rstrip("/")
            elif url_env and url_env in st.secrets:
                return str(st.secrets[url_env]).strip()
        except Exception:
            pass

    if base_url and config.get("release_asset"):
        return f"{base_url}/{config['release_asset']}"
    return ""


def get_checkpoint_source_status(model_name: str) -> dict:
    """Return non-mutating status of local file vs configured GitHub Release URL."""
    config = MODEL_REGISTRY[model_name]
    checkpoint_path = config["checkpoint"]
    if checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
        return {
            "status": "local",
            "available_locally": True,
            "release_configured": bool(_resolve_checkpoint_url(config)),
            "size_mb": round(checkpoint_path.stat().st_size / (1024 * 1024), 2),
        }
    has_url = bool(_resolve_checkpoint_url(config))
    return {
        "status": "release" if has_url else "missing",
        "available_locally": False,
        "release_configured": has_url,
        "size_mb": 0.0,
    }


def ensure_checkpoint(model_name: str) -> Path:
    """
    Ensure the requested checkpoint exists locally.
    Never overwrites an existing local checkpoint; downloads from configured
    GitHub Release URL only when the file is missing (e.g., on Streamlit Cloud).
    """
    config = MODEL_REGISTRY[model_name]
    checkpoint_path = config["checkpoint"]
    if checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
        return checkpoint_path

    download_url = _resolve_checkpoint_url(config)
    if not download_url:
        raise FileNotFoundError(
            f"{model_name} checkpoint not found:\n{checkpoint_path}\n"
            "Place the trained .pth file in models/ or configure CRACKSENSE_RELEASE_BASE_URL "
            "(pointing to your GitHub Release assets folder) in Streamlit Cloud Secrets."
        )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(".pth.tmp")
    try:
        import requests  # lazy: only required for remote checkpoint download

        with requests.get(download_url, stream=True, timeout=300, allow_redirects=True) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded checkpoint for {model_name} is empty.")
        os.replace(tmp_path, checkpoint_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return checkpoint_path


@lru_cache(maxsize=MAX_CACHED_MODELS)
def load_model(model_name):
    """Load a trained model once and reuse it for subsequent predictions."""

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    config = MODEL_REGISTRY[model_name]
    checkpoint_path = ensure_checkpoint(model_name)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    architecture = checkpoint.get("architecture") or config["architecture"]

    model = get_model(
        architecture,
        pretrained=False,
        num_classes=2,
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    # The benchmark checkpoints store preprocessing metadata under "model_config"
    # (input_size + ImageNet normalization) and do not embed a class mapping, so
    # fall back to the verified default. All sources are checked explicitly.
    model_config = checkpoint.get("model_config", {}) or {}

    class_mapping = (
        checkpoint.get("class_mapping")
        or checkpoint.get("class_to_label")
        or DEFAULT_CLASS_MAPPING
    )

    normalization = checkpoint.get("normalization") or model_config.get("normalization") or {}
    mean = normalization.get("mean", DEFAULT_MEAN)
    std = normalization.get("std", DEFAULT_STD)

    image_size = checkpoint.get("image_size") or model_config.get("input_size") or IMAGE_SIZE

    # Free large embedded optimizer tensors (e.g., inside resnet50_best.pth) promptly on Cloud RAM.
    del checkpoint
    gc.collect()

    return model, class_mapping, mean, std, tuple(image_size)


def preprocess_image(image, mean, std, image_size):
    """Apply the same RGB resizing and ImageNet normalization as training."""

    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))

    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an RGB image with 3 channels.")

    else:
        raise TypeError("Input must be a PIL image or RGB NumPy array.")

    image = cv2.resize(
        image,
        (int(image_size[1]), int(image_size[0])),
        interpolation=cv2.INTER_AREA,
    )

    image = image.astype(np.float32) / 255.0

    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    image = (image - mean) / std

    image = np.transpose(image, (2, 0, 1))
    tensor = torch.from_numpy(image).unsqueeze(0)

    return tensor.to(DEVICE)


def predict_image(image, model_name="ResNet-50"):
    """Predict whether a concrete surface image contains a crack."""

    model, class_mapping, mean, std, image_size = load_model(model_name)

    input_tensor = preprocess_image(image, mean, std, image_size)

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    index_to_class = {
        int(index): name
        for name, index in class_mapping.items()
    }

    predicted_index = int(torch.argmax(probabilities).item())
    predicted_label = index_to_class[predicted_index]

    negative_probability = float(probabilities[int(class_mapping["Negative"])])
    positive_probability = float(probabilities[int(class_mapping["Positive"])])

    return {
        "model_name": model_name,
        "prediction": predicted_label,
        "predicted_class": (
            "Cracked" if predicted_label == "Positive" else "Non-cracked"
        ),
        "confidence": float(probabilities[predicted_index]) * 100.0,
        "probabilities": {
            "Negative": negative_probability * 100.0,
            "Positive": positive_probability * 100.0,
        },
        "device": str(DEVICE),
    }


def clear_model_cache():
    """Clear cached models when checkpoints are replaced."""

    load_model.cache_clear()
