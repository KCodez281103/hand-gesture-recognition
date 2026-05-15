import torch.nn as nn
from torchvision.models import (
    AlexNet_Weights,
    EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    alexnet,
    efficientnet_b0,
    mobilenet_v3_small,
    resnet18,
)

SUPPORTED_MODELS = ("alexnet", "efficientnet_b0", "resnet18", "mobilenet_v3_small")


def _tail(sequential: nn.Sequential, start: int) -> list[nn.Module]:
    return list(sequential.children())[start:]


def build_model(name: str, num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    if name == "alexnet":
        model = alexnet(weights=AlexNet_Weights.DEFAULT)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        # small dataset: only train the final linear head to avoid overfitting 54M FC params
        trainable = [model.classifier[6]]

    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        # freeze stem + first 2 MBConv stages (features[0:3]), train stages 3-8 + classifier
        trainable = [*_tail(model.features, 3), model.classifier]

    elif name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        # freeze stem (conv1+bn1) + layer1, train layer2 + layer3 + fc
        trainable = [model.layer2, model.layer3, model.fc]

    elif name == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        # freeze stem + first 3 InvertedResidual blocks (features[0:4]), train blocks 4-12 + classifier
        trainable = [*_tail(model.features, 4), model.classifier]

    else:
        raise ValueError(f"Unknown model '{name}'. Choose from: {SUPPORTED_MODELS}")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        for module in trainable:
            for param in module.parameters():
                param.requires_grad = True

    return model
