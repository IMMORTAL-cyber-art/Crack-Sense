"""Image ingestion, validation, modality tagging, and geometry-preserving preprocessing."""

from src.imaging.loader import (
    LIGHTING_CONDITIONS,
    MODALITY_OPTIONS,
    SUPPORTED_EXTENSIONS,
    ImageValidationError,
    LoadedInspectionImage,
    letterbox_resize,
    load_and_validate_image,
    prepare_inference_tensor,
    unpad_and_resize_mask,
)

__all__ = [
    "LIGHTING_CONDITIONS",
    "MODALITY_OPTIONS",
    "SUPPORTED_EXTENSIONS",
    "ImageValidationError",
    "LoadedInspectionImage",
    "letterbox_resize",
    "load_and_validate_image",
    "prepare_inference_tensor",
    "unpad_and_resize_mask",
]
