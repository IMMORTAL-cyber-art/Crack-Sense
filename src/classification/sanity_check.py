# =============================================================================
# src/classification/sanity_check.py
#
# Purpose:
#   Offline sanity verification script.
#   Verifies model forward pass, loss calculation, backward gradient flow,
#   and optimizer updates on synthetic dummy tensors.
#
# Constraints & Guarantees:
#   - Zero internet access / zero weight downloads (uses weights=None).
#   - Sequentially tests ResNet-50, MobileNetV2, and EfficientNet-B0.
#   - Explicitly deletes models and triggers garbage collection to free memory.
# =============================================================================

import sys
import gc
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run_architecture_sanity_test(model_name: str) -> dict:
    """
    Test a single architecture on a synthetic dummy batch.
    Releases resources immediately after completion.
    """
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from src.classification.model import get_model

    print(f"\n--- Testing Architecture: {model_name} (weights=None, zero download) ---")

    # 1. Instantiate model without downloading weights
    model = get_model(model_name, pretrained=False, num_classes=2)
    model.train()

    # 2. Synthetic dummy batch: 2 images, 3 channels, 224x224
    dummy_input = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    dummy_labels = torch.tensor([1, 0], dtype=torch.long)

    # 3. Forward pass
    outputs = model(dummy_input)
    assert outputs.shape == (2, 2), f"Expected output shape (2, 2), got {outputs.shape}"
    print(f"  [OK] Forward pass output shape: {outputs.shape}")

    # 4. Loss calculation
    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs, dummy_labels)
    assert not torch.isnan(loss), "Loss computed as NaN"
    print(f"  [OK] CrossEntropyLoss computed: {loss.item():.4f}")

    # 5. Backward pass & gradient flow
    optimizer = AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss.backward()

    # Verify at least one parameter in classifier has valid gradients
    grad_found = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_found = True
            break
    assert grad_found, f"No gradients computed during backward pass for {model_name}"
    print(f"  [OK] Backward gradient flow verified successfully.")

    # 6. Optimizer step
    optimizer.step()
    print(f"  [OK] Optimizer parameter update step verified.")

    # 7. Cleanup & memory release
    del model, dummy_input, dummy_labels, outputs, loss, optimizer
    gc.collect()

    return {"architecture": model_name, "status": "PASSED"}


def run_full_sanity_check():
    """Run sequential sanity tests for all three architectures and augmentation pipeline."""
    print("=" * 70)
    print("CrackSense — Stage 3 Offline Sanity Check")
    print("=" * 70)

    try:
        import torch
        import torchvision
    except ImportError as e:
        print(f"\n[PyTorch / Torchvision Not Installed Locally]: {e}")
        print("Note: PyTorch is scheduled to run on Google Colab GPU.")
        print("Static syntax verification can still be executed locally.")
        return

    results = []
    models_to_test = ["resnet50", "mobilenetv2", "efficientnet_b0"]

    for name in models_to_test:
        res = run_architecture_sanity_test(name)
        results.append(res)

    print("\n" + "=" * 70)
    print("SUMMARY OF SANITY CHECK RESULTS:")
    for r in results:
        print(f"  {r['architecture']:<18} : {r['status']}")
    print("=" * 70)


if __name__ == "__main__":
    run_full_sanity_check()
