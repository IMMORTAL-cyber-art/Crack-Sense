
from pathlib import Path

import cv2
import numpy as np


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image and convert BGR format to RGB."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_image(
    image: np.ndarray,
    size: tuple[int, int] = (224, 224)
) -> np.ndarray:
    """Resize an image to the required dimensions."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    width, height = size

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )


def preprocess_image(
    image_path: str | Path,
    size: tuple[int, int] = (224, 224)
) -> np.ndarray:
    """Load, convert and resize a concrete surface image."""

    image = load_image(image_path)

    return resize_image(image, size)
