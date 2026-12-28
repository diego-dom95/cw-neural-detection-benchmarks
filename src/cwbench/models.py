from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from .transformer import PatchEncoder
from .inputs import validate_inputs


class DualDetectorCNN(nn.Module):
    """Train two detector branches jointly, with separate weights for H1 and L1."""

    def __init__(self, backbone: str = "resnet50", head_dimension: int = 128,
                 readout: str = "global_mean") -> None:
        super().__init__()
        if backbone not in {"resnet50", "resnext50_32x4d", "convnext_tiny"}:
            raise ValueError("unsupported detector backbone")
        if head_dimension <= 0:
            raise ValueError("head dimension must be positive")
        if readout not in {"global_mean", "frequency_max"}:
            raise ValueError("unsupported readout")
        if readout == "frequency_max" and backbone == "convnext_tiny":
            raise ValueError("frequency_max currently requires a ResNet-family backbone")
        self.readout = readout
        self.backbone = backbone
        branches = []
        for _ in range(2):
            branch = getattr(models, backbone)(weights=None)
            if backbone == "convnext_tiny":
                dimension = branch.classifier[-1].in_features
                branch.classifier[-1] = nn.Identity()
            else:
                dimension = branch.fc.in_features
                branch.fc = nn.Identity()
            branches.append(branch)
        self.detector_branches = nn.ModuleList(branches)
        self.output = nn.Sequential(
            nn.Linear(2 * dimension, head_dimension), nn.ReLU(),
            nn.Linear(head_dimension, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.readout == "frequency_max":
            return self.frequency_scores(inputs).amax(dim=-1)
        validate_inputs(inputs)
        features = [branch(inputs[:, detector]) for detector, branch in
                    enumerate(self.detector_branches)]
        return self.output(torch.cat(features, dim=1)).squeeze(-1)

    def frequency_scores(self, inputs: torch.Tensor) -> torch.Tensor:
        validate_inputs(inputs)
        if self.backbone == "convnext_tiny":
            raise ValueError("frequency scores require a ResNet-family backbone")
        features = []
        for detector, branch in enumerate(self.detector_branches):
            current = branch.maxpool(branch.relu(branch.bn1(branch.conv1(inputs[:, detector]))))
            for layer in (branch.layer1, branch.layer2, branch.layer3, branch.layer4):
                current = layer(current)
            features.append(current.mean(dim=-2))
        return self.output(torch.cat(features, dim=1).transpose(1, 2)).squeeze(-1)

    def attribution_layers(self) -> tuple[nn.Module, nn.Module]:
        return tuple(branch.features[-1] if self.backbone == "convnext_tiny"
                     else branch.layer4 for branch in self.detector_branches)


class MaskAwareViT(nn.Module):
    """Score one frequency window using the six channels from H1 and L1."""

    def __init__(self, time_bins: int = 224, frequency_bins: int = 10) -> None:
        super().__init__()
        if time_bins < 2 or time_bins % 2 or frequency_bins < 4 or frequency_bins % 2:
            raise ValueError("ViT requires even dimensions compatible with its patch grid")
        self.network = PatchEncoder(time_bins, frequency_bins)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        validate_inputs(inputs)
        config = self.network
        if inputs.shape[-2:] != (config.time_bins, config.frequency_bins):
            raise ValueError("input dimensions must match the ViT time and frequency window")
        patches = self.network.unfold(inputs.flatten(1, 2)).transpose(1, 2)
        tokens = self.network.patch_embedding(patches) + self.network.position_embedding
        return self.network.output(self.network.encoder(tokens).mean(dim=1)).squeeze(-1)
