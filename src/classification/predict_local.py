
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "resnet50_best.pth"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 3. LOAD TRAINED RESNET-50
# --------------------------------------------------

def load_model():

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, checkpoint["class_mapping"]


# --------------------------------------------------
# 4. PREDICT CONCRETE IMAGE
# --------------------------------------------------


def predict_image(image_path):

    model, class_mapping = load_model()

    # Accept either a PIL image or an image file path
    if isinstance(image_path, Image.Image):
        image = image_path.convert("RGB")

    else:
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

    # Preprocess image
    input_tensor = transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    # Model inference
    with torch.inference_mode():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

    reverse_mapping = {
        value: key
        for key, value in class_mapping.items()
    }

    predicted_class = reverse_mapping[predicted_index]

    confidence = float(
        probabilities[predicted_index].item() * 100
    )

    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": {
            reverse_mapping[i]: round(
                float(probabilities[i].item()) * 100, 2
            )
            for i in range(len(probabilities))
        }
    }
