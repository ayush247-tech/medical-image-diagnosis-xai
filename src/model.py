import torch
import torch.nn as nn
from torchvision import models


def get_model(num_classes):
    # Load DenseNet121: A powerful pre-trained model standard in medical imaging
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

    # We find out how many inputs the final layer expects
    num_ftrs = model.classifier.in_features

    # We replace that final layer with a new one that outputs exactly our number of diseases
    model.classifier = nn.Linear(num_ftrs, num_classes)

    return model


# Quick test to make sure PyTorch and Torchvision are working perfectly
if __name__ == "__main__":
    # The NIH dataset tracks 14 different conditions
    test_model = get_model(num_classes=14)
    print("AI Model architecture loaded successfully!")