# =============================================================================
# src/classification/augmentation.py
#
# Purpose:
#   Defines Albumentations 2.x image augmentation pipelines for CrackSense.
#
# Design Rules:
#   1. Training split: Random geometric and photometric transformations.
#   2. Validation & Test splits: Strictly deterministic (return None, no transforms).
#   3. Transformations operate on uint8 NumPy arrays (H x W x C, 0..255)
#      before float32 conversion and ImageNet normalization.
#   4. Preserves fine concrete crack geometry (no extreme elastic warps).
#   5. Preserves natural concrete tones (no unrealistic hue/saturation shifts).
#
# Albumentations 2.x API Note:
#   - GaussNoise uses `std_range`
#   #   - RandomBrightnessContrast uses `brightness_limit` and `contrast_limit`
# =============================================================================

import numpy as np

try:
    import albumentations as A
except ImportError:
    A = None


def get_train_transforms():
    """
    Return Albumentations Compose pipeline for TRAINING images only.
    Preserves fine crack lines while simulating orientation and site lighting variations.
    """
    if A is None:
        return None

    return A.Compose([
        # Geometric transformations (simulate crack orientations on surface)
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=0.3),

        # Photometric transformations (simulate lighting & sensor noise)
        A.RandomBrightnessContrast(
 brightness_limit=(-0.2, 0.2),
contrast_limit=(-0.2, 0.2),
    p=0.4
),
        A.GaussNoise(
            std_range=(0.04, 0.15),
            per_channel=True,
            p=0.3
        ),
        A.GaussianBlur(
            blur_limit=(3, 5),
            p=0.2
        ),
    ])


def get_val_test_transforms():
    """
    Return None for validation and test splits.
    Validation and test evaluation must remain strictly deterministic.
    """
    return None


def test_augmentation_pipeline():
    """
    Sanity test for the augmentation pipeline:
    Verifies output shapes, channel order, and deterministic behavior.
    """
    if A is None:
        return {"status": "skipped", "reason": "Albumentations not installed in local environment."}

    # Create dummy synthetic image (224, 224, 3) in uint8
    dummy_img = np.full((224, 224, 3), 128, dtype=np.uint8)

    train_pipe = get_train_transforms()
    val_pipe = get_val_test_transforms()

    # Test training transform output integrity
    if train_pipe is not None:
        aug_out = train_pipe(image=dummy_img)["image"]
        assert aug_out.shape == (224, 224, 3), f"Unexpected augmented shape: {aug_out.shape}"
        assert aug_out.dtype == np.uint8, f"Unexpected augmented dtype: {aug_out.dtype}"

    # Test val/test pipeline is None (deterministic)
    assert val_pipe is None, "Validation transform must be None for deterministic evaluation."

    return {
        "status": "passed",
        "output_shape": (224, 224, 3),
        "output_dtype": "uint8",
        "val_deterministic": True
    }
