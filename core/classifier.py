
import json

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from core.config import (
    CLASSIFICATION_MODEL,
    RECYCLABILITY_FILE,
    DEVICE,
)


class WasteClassifier:

    def __init__(self):
        self.device = torch.device(DEVICE)

        # Load EcoSort checkpoint
        checkpoint = torch.load(
            CLASSIFICATION_MODEL,
            map_location=self.device,
            weights_only=False,
        )

        self.class_names = checkpoint["classes"]

        # Load recyclability mapping
        with open(
            RECYCLABILITY_FILE,
            "r",
            encoding="utf-8-sig",
        ) as file:
            self.recyclability_mapping = json.load(file)

        # Build EfficientNet-B0
        self.model = models.efficientnet_b0(weights=None)

        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features,
            len(self.class_names),
        )

        # Load trained EcoSort weights
        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        # EcoSort preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print("EcoSort EfficientNet-B0 loaded successfully.")
        print("Classes:", self.class_names)
        print("Device:", self.device)

    def classify(self, image):

        if image is None:
            raise ValueError("Input image is empty.")

        # Convert OpenCV BGR image to PIL RGB
        if not isinstance(image, Image.Image):
            if image.size == 0:
                raise ValueError("Input image is empty.")

            image = Image.fromarray(
                image[:, :, ::-1].copy()
            )

        image = image.convert("RGB")

        tensor = (
            self.transform(image)
            .unsqueeze(0)
            .to(self.device)
        )

        # Model inference
        with torch.inference_mode():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        # Get all class probabilities
        probability_values = probabilities.cpu().tolist()

        class_probabilities = {
            category: round(probability * 100, 2)
            for category, probability in zip(
                self.class_names,
                probability_values,
            )
        }

        # Get top 3 predictions
        top_count = min(3, len(self.class_names))

        top_values, top_indices = torch.topk(
            probabilities,
            k=top_count,
        )

        top_candidates = []

        for probability, index in zip(
            top_values.cpu().tolist(),
            top_indices.cpu().tolist(),
        ):
            category = self.class_names[index]

            top_candidates.append({
                "category": category,
                "confidence": round(probability * 100, 2),
            })

        # Highest probability prediction
        best_prediction = top_candidates[0]
        category = best_prediction["category"]
        confidence = best_prediction["confidence"]

        return {
            "category": category,
            "confidence": confidence,
            "recyclability": self.recyclability_mapping.get(
                category,
                "Unknown",
            ),
            "probabilities": class_probabilities,
            "top_candidates": top_candidates,
        }
