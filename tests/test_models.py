import torch
from src.models.classifier import build_classifier
from src.models.unet import UNet


def test_classifier_output_shape():
    model=build_classifier(4,pretrained=False)
    assert model(torch.randn(2,3,224,224)).shape==(2,4)


def test_unet_output_shape():
    model=UNet(features=(16,32,64))
    assert model(torch.randn(2,3,128,128)).shape==(2,1,128,128)
