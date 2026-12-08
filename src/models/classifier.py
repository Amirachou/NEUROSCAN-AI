"""ResNet18 transfer-learning classifier."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_classifier(num_classes=4, pretrained=True):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
