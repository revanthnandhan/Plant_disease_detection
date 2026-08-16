"""CNN architecture and the disease classifier service.

The network definition and the inference wrapper live together so the rest of
the app only ever talks to a single `Classifier` object.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from . import config


class PlantDiseaseCNN(nn.Module):
    """Four-block convolutional network used to classify leaf images."""

    def __init__(self, num_classes):
        super().__init__()

        # One flat Sequential of four conv blocks (32 -> 64 -> 128 -> 256).
        # Kept flat so the layer indices line up with the trained weight file.
        layers, channels = [], 3
        for out_ch in (32, 64, 128, 256):
            layers += [
                nn.Conv2d(channels, out_ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(out_ch),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(out_ch),
                nn.MaxPool2d(2),
            ]
            channels = out_ch
        self.conv_layers = nn.Sequential(*layers)
        self.dense_layers = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(50176, 1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(-1, 50176)
        return self.dense_layers(x)


class Prediction:
    """A single inference result, ready to hand to a template."""

    def __init__(self, index, confidence, alternatives):
        self.index = index
        self.confidence = confidence
        self.alternatives = alternatives  # list of {index, confidence}

    @property
    def is_healthy(self):
        return self.index in config.HEALTHY_INDICES

    @property
    def is_background(self):
        return self.index == config.BACKGROUND_INDEX


class Classifier:
    """Loads the trained CNN once and runs predictions on demand."""

    def __init__(self, model_path=config.MODEL_PATH, num_classes=config.NUM_CLASSES):
        self.device = torch.device("cpu")
        self.model = PlantDiseaseCNN(num_classes)
        state = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state)
        self.model.eval()

    def predict(self, image_path, top_k=3):
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        tensor = TF.to_tensor(image).view((-1, 3, 224, 224))

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).numpy()[0]

        ranked = probs.argsort()[::-1]
        top_index = int(ranked[0])
        alternatives = [
            {"index": int(i), "confidence": round(float(probs[i]) * 100, 1)}
            for i in ranked[:top_k]
        ]
        return Prediction(
            index=top_index,
            confidence=round(float(probs[top_index]) * 100, 1),
            alternatives=alternatives,
        )
