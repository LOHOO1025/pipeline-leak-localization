"""
SK-ResNet: Selective Kernel Attention enhanced ResNet for image classification.

Reference:
    - SKNet: Selective Kernel Networks (Li et al., CVPR 2019)
    - Deep Residual Learning for Image Recognition (He et al., CVPR 2016)

This module provides SKConv (Selective Kernel Convolution), SKBasicBlock
(a ResNet BasicBlock variant with SK attention), and utilities to replace
standard ResNet blocks with SK-enhanced blocks.
"""

import torch
import torch.nn as nn
import torchvision
from torchvision import models


class SKConv(nn.Module):
    """
    Selective Kernel Convolution.

    Dynamically selects receptive field sizes via a channel-wise attention
    mechanism across multiple convolution branches with different kernel sizes.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        stride:       Convolution stride.
        M:            Number of branches (different kernel sizes). Default: 2.
        r:            Reduction ratio for the FC layers. Default: 16.
        L:            Minimum dimension for the compressed representation. Default: 32.
    """

    def __init__(self, in_channels, out_channels, stride=1, M=2, r=16, L=32):
        super(SKConv, self).__init__()
        self.M = M
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Kernel sizes: [3, 5, 7, ...] for M branches
        self.kernel_sizes = [3 + 2 * i for i in range(M)]

        # Multi-branch convolutions
        self.convs = nn.ModuleList()
        for k in self.kernel_sizes:
            padding = k // 2
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=k,
                          stride=stride, padding=padding, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        # Channel attention for kernel selection
        d = max(out_channels // r, L)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, d, bias=False),
            nn.BatchNorm1d(d),
            nn.ReLU(inplace=True)
        )
        self.fc_weights = nn.Linear(d, out_channels * M, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        # Split: multi-branch convolution
        feats = [conv(x) for conv in self.convs]        # list of [B, C, H, W]

        # Fuse: element-wise summation
        U = sum(feats)                                    # [B, C, H, W]

        # Global information extraction
        s = self.fc(U)                                    # [B, d]

        # Attention weights for each branch
        z = self.fc_weights(s).view(-1, self.M, self.out_channels)  # [B, M, C]
        a = self.softmax(z)                               # [B, M, C]

        # Select: weighted combination of branches
        a = a.unsqueeze(-1).unsqueeze(-1)                 # [B, M, C, 1, 1]
        feats = torch.stack(feats, dim=1)                 # [B, M, C, H, W]
        out = (a * feats).sum(dim=1)                      # [B, C, H, W]
        return out


class SKBasicBlock(nn.Module):
    """
    ResNet BasicBlock with Selective Kernel convolution replacing the second
    conv layer. Compatible with ResNet18 and ResNet34 architectures.

    Args:
        inplanes:   Input channel count.
        planes:     Output channel count.
        stride:     Stride for the first conv layer.
        downsample: Downsample module for the residual connection.
        M:          Number of SK branches.
        r:          Reduction ratio for SK attention.
    """
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, M=2, r=16):
        super(SKBasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.skconv = SKConv(planes, planes, stride=1, M=M, r=r)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.skconv(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


def replace_resnet_blocks(model, M=2, r=16):
    """
    Recursively replace all BasicBlock modules in a ResNet with SKBasicBlock.

    Args:
        model: A torchvision ResNet model instance.
        M:     Number of SK branches.
        r:     Reduction ratio.
    Returns:
        The modified model.
    """
    for name, child in model.named_children():
        if isinstance(child, nn.Sequential):
            for block_name, block in child.named_children():
                if isinstance(block, torchvision.models.resnet.BasicBlock):
                    inplanes = block.conv1.in_channels
                    planes = block.conv1.out_channels
                    stride = block.conv1.stride[0]
                    downsample = block.downsample
                    new_block = SKBasicBlock(inplanes, planes, stride,
                                             downsample, M=M, r=r)
                    setattr(child, block_name, new_block)
        else:
            replace_resnet_blocks(child, M, r)
    return model


def sk_resnet18(num_classes=2, pretrained=True, M=2, r=16):
    """
    Build an SK-ResNet18 model.

    Args:
        num_classes: Number of output classes.
        pretrained:  Whether to use ImageNet pretrained weights.
        M:           Number of SK branches.
        r:           Reduction ratio.
    Returns:
        SK-ResNet18 model instance.
    """
    model = models.resnet18(pretrained=pretrained)
    model = replace_resnet_blocks(model, M=M, r=r)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model


def sk_resnet34(num_classes=2, pretrained=True, M=2, r=16):
    """
    Build an SK-ResNet34 model.

    Args:
        num_classes: Number of output classes.
        pretrained:  Whether to use ImageNet pretrained weights.
        M:           Number of SK branches.
        r:           Reduction ratio.
    Returns:
        SK-ResNet34 model instance.
    """
    model = models.resnet34(pretrained=pretrained)
    model = replace_resnet_blocks(model, M=M, r=r)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model
