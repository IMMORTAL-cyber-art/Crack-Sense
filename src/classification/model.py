# =============================================================================
# src/classification/model.py
#
# Purpose:
#   Architecture definitions for the three transfer-learning backbones:
#   1. ResNet-50
#   2. MobileNetV2
#   3. EfficientNet-B0
#
# Features:
#   - Configurable pretrained weights (default ImageNet) or weights=None (offline).
#   - Binary classification head (2 output logits: Negative=0, Positive=1).
#   - Fine-grained backbone freezing/unfreezing helpers for staged training.
# =============================================================================

import torch
import torch.nn as nn

try:
    import torchvision.models as models
except ImportError:
    models = None


def get_resnet50(pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """
    Construct ResNet-50 model adapted for binary crack classification.
    Replaces final linear layer with Linear(2048, num_classes).
    """
    if models is None:
        raise ImportError("torchvision is required to build ResNet-50.")

    if pretrained:
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
    else:
        model = models.resnet50(weights=None)

    in_features = model.fc.in_features  # 2048
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_mobilenetv2(pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """
    Construct MobileNetV2 model adapted for binary crack classification.
    Replaces final classifier dropout + linear layer with Linear(1280, num_classes).
    """
    if models is None:
        raise ImportError("torchvision is required to build MobileNetV2.")

    if pretrained:
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
    else:
        model = models.mobilenet_v2(weights=None)

    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def get_efficientnet_b0(pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """
    Construct EfficientNet-B0 model adapted for binary crack classification.
    Replaces final classifier linear layer with Linear(1280, num_classes).
    """
    if models is None:
        raise ImportError("torchvision is required to build EfficientNet-B0.")

    if pretrained:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    else:
        model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def get_model(model_name: str, pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """
    Dispatcher to instantiate any of the three project architectures.
    """
    name = model_name.lower().replace("-", "").replace("_", "")
    if name == "resnet50":
        return get_resnet50(pretrained=pretrained, num_classes=num_classes)
    elif name == "mobilenetv2":
        return get_mobilenetv2(pretrained=pretrained, num_classes=num_classes)
    elif name == "efficientnetb0":
        return get_efficientnet_b0(pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError(
            f"Unknown model name '{model_name}'. Choose from: 'resnet50', 'mobilenetv2', 'efficientnet_b0'."
        )


def freeze_backbone(model: nn.Module, model_name: str):
    """
    Freeze all feature-extractor layers and leave only the new classification head trainable.
    Useful for Stage 1 of transfer learning.
    """
    name = model_name.lower().replace("-", "").replace("_", "")
    for param in model.parameters():
        param.requires_grad = False

    if name == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif name in ("mobilenetv2", "efficientnetb0"):
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_backbone(model: nn.Module):
    """
    Unfreeze all layers in the network for fine-tuning.
    """
    for param in model.parameters():
        param.requires_grad = True
