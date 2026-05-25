"""
Deepfake Detection Model Architecture

This module defines the deepfake detection model using EfficientNet-B3
with transfer learning for binary classification (REAL vs FAKE).
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional, Dict, Any


class DeepfakeDetector(nn.Module):
    """
    EfficientNet-based deepfake detector with binary classification.

    Uses transfer learning from ImageNet pretrained weights and replaces
    the classifier head for binary classification.
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True, backbone: str = 'efficientnet_b3'):
        """
        Initialize the deepfake detector model.

        Args:
            num_classes: Number of output classes (default: 2 for REAL/FAKE)
            pretrained: Whether to use ImageNet pretrained weights
            backbone: Backbone model name ('efficientnet_b0' or 'efficientnet_b3')
        """
        super(DeepfakeDetector, self).__init__()

        # Load the backbone
        if backbone == 'efficientnet_b3':
            weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b3(weights=weights)
        elif backbone == 'efficientnet_b0':
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Get the number of features from the last layer before classifier
        num_features = self.backbone.classifier[1].in_features

        # Replace classifier head for binary classification
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(num_features, num_classes)
        )

        # Store feature extractor for Grad-CAM
        self.features = self.backbone.features
        self.avgpool = self.backbone.avgpool
        self.classifier = self.backbone.classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)

        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze all layers except the classifier head for transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze classifier
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self):
        """Unfreeze all layers for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature maps from the last convolutional layer for Grad-CAM.

        Args:
            x: Input tensor

        Returns:
            Feature maps from the last conv layer
        """
        # Forward through features (convolutional layers)
        features = self.features(x)
        return features

    def get_classifier_input(self, feature_maps: torch.Tensor) -> torch.Tensor:
        """
        Get the input to the classifier (after global average pooling).

        Args:
            feature_maps: Feature maps from get_feature_maps

        Returns:
            Flattened features ready for classifier
        """
        pooled = self.avgpool(feature_maps)
        return torch.flatten(pooled, 1)


class MesoNet(nn.Module):
    """
    Lightweight MesoNet architecture for deepfake detection.
    Alternative to EfficientNet for resource-constrained environments.
    """

    def __init__(self, num_classes: int = 2):
        """
        Initialize MesoNet model.

        Args:
            num_classes: Number of output classes
        """
        super(MesoNet, self).__init__()

        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(8)

        self.conv3 = nn.Conv2d(8, 16, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(16)

        self.conv4 = nn.Conv2d(16, 16, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(16)

        self.pool = nn.MaxPool2d(2, 2)

        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(16 * 14 * 14, 16)
        self.fc2 = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MesoNet.

        Args:
            x: Input tensor

        Returns:
            Logits tensor
        """
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)

        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)

        x = x.view(-1, 16 * 14 * 14)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def create_model(model_type: str = 'efficientnet', num_classes: int = 2,
                 pretrained: bool = True) -> nn.Module:
    """
    Factory function to create deepfake detection model.

    Args:
        model_type: Type of model ('efficientnet' or 'mesonet')
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights (EfficientNet only)

    Returns:
        Initialized model
    """
    if model_type.lower() == 'efficientnet':
        model = DeepfakeDetector(num_classes=num_classes, pretrained=pretrained)
    elif model_type.lower() == 'mesonet':
        model = MesoNet(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'efficientnet' or 'mesonet'")

    return model


def load_checkpoint(model: nn.Module, checkpoint_path: str,
                   device: torch.device) -> nn.Module:
    """
    Load model checkpoint.

    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        Model with loaded weights
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"Best validation accuracy: {checkpoint.get('best_acc', 'N/A'):.4f}")

    return model


if __name__ == "__main__":
    # Test model creation
    model = create_model('efficientnet', pretrained=False)
    print(f"Model created: {model.__class__.__name__}")

    # Test forward pass
    x = torch.randn(1, 3, 224, 224)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output: {output}")