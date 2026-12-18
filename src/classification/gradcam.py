"""

Grad-CAM explainability for Crack Sense.

Supports:
- ResNet-50
- MobileNetV2
- EfficientNet-B0

Uses the existing trained checkpoints and preprocessing pipeline.
Does not modify or retrain any model.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from src.classification.inference import (
    load_model,
    preprocess_image,
)


def get_target_layer(model, model_name):
    """Return the final convolutional feature layer for each architecture."""

    if model_name == "ResNet-50":
        return model.layer4[-1]

    if model_name == "MobileNetV2":
        return model.features[-1]

    if model_name == "EfficientNet-B0":
        return model.features[-1]

    raise ValueError(f"Unsupported model for Grad-CAM: {model_name}")


def get_target_layer_name(model_name):
    """Return a human-readable description of the Grad-CAM target layer."""

    if model_name == "ResNet-50":
        return "model.layer4[-1] (final residual bottleneck block)"
    if model_name == "MobileNetV2":
        return "model.features[-1] (final 1x1 inverted-residual conv)"
    if model_name == "EfficientNet-B0":
        return "model.features[-1] (final MBConv stage conv)"
    raise ValueError(f"Unsupported model for Grad-CAM: {model_name}")


def generate_gradcam(image, model_name="ResNet-50"):
    """
    Generate a Grad-CAM heatmap and overlay for an input image.

    Returns:
        prediction: predicted class label
        confidence: prediction confidence percentage
        heatmap_image: coloured Grad-CAM heatmap as PIL image
        overlay_image: heatmap blended with original image as PIL image
        cam_normalized: normalized CAM (float32, shape H×W, range [0, 1])
        target_layer: human-readable target layer description
    """

    if isinstance(image, Image.Image):
        original_image = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an RGB image with 3 channels.")
        original_image = Image.fromarray(
            image.astype(np.uint8)
        )
    else:
        raise TypeError("Input must be a PIL image or RGB NumPy array.")

    model, class_mapping, mean, std, image_size = load_model(model_name)

    target_layer = get_target_layer(model, model_name)

    input_tensor = preprocess_image(
        original_image,
        mean,
        std,
        image_size,
    )

    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()

        # Grad-CAM requires gradients, unlike ordinary inference.
        with torch.enable_grad():
            input_tensor = input_tensor.detach().requires_grad_(True)

            model.zero_grad(set_to_none=True)

            outputs = model(input_tensor)

            probabilities = F.softmax(outputs, dim=1)[0]

            predicted_index = int(
                torch.argmax(probabilities).item()
            )

            outputs[0, predicted_index].backward()

        if not activations or not gradients:
            raise RuntimeError(
                "Grad-CAM could not capture feature activations or gradients."
            )

        feature_maps = activations[0].detach()
        feature_gradients = gradients[0].detach()

        # Average gradients spatially to obtain channel weights.
        weights = torch.mean(
            feature_gradients,
            dim=(2, 3),
            keepdim=True,
        )

        # Weighted combination of feature maps.
        cam = torch.sum(
            weights * feature_maps,
            dim=1,
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(
                original_image.height,
                original_image.width,
            ),
            mode="bilinear",
            align_corners=False,
        ).squeeze()

        cam = cam.detach().cpu().numpy()

        if not np.isfinite(cam).all():
            raise RuntimeError("Grad-CAM produced non-finite feature values; no heatmap is displayed.")

        # Normalize heatmap to [0, 1].
        cam_min = float(cam.min())
        cam_max = float(cam.max())

        if cam_max - cam_min <= 1e-8:
            raise RuntimeError(
                "Grad-CAM feature map is constant; no meaningful heatmap is available."
            )

        cam_normalized = ((cam - cam_min) / (cam_max - cam_min)).astype(np.float32)
        cam = cam_normalized

        cam_uint8 = np.uint8(
            np.clip(cam * 255, 0, 255)
        )

        # Convert heatmap to RGB.
        heatmap_bgr = cv2.applyColorMap(
            cam_uint8,
            cv2.COLORMAP_JET,
        )

        heatmap_rgb = cv2.cvtColor(
            heatmap_bgr,
            cv2.COLOR_BGR2RGB,
        )

        original_rgb = np.asarray(
            original_image,
            dtype=np.uint8,
        )

        # Blend heatmap with original image.
        overlay = cv2.addWeighted(
            original_rgb,
            0.55,
            heatmap_rgb,
            0.45,
            0,
        )

        index_to_class = {
            int(index): name
            for name, index in class_mapping.items()
        }

        prediction = index_to_class[predicted_index]

        confidence = float(
            probabilities[predicted_index].detach().cpu().item()
        ) * 100.0

        return {
            "prediction": prediction,
            "confidence": confidence,
            "heatmap_image": Image.fromarray(heatmap_rgb),
            "overlay_image": Image.fromarray(overlay),
            "cam_normalized": cam_normalized,
            "target_layer": get_target_layer_name(model_name),
            "model_name": model_name,
        }

    finally:
        handle.remove()
