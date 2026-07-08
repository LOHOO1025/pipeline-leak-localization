"""
Attention Modules for CNN Enhancement.

Implements plug-and-play attention mechanisms that can be inserted into
ResNet or other CNN backbones to improve feature representation.

Supported modules:
    - CA  (Coordinate Attention, CVPR 2021)
    - ECA (Efficient Channel Attention, CVPR 2020)
    - CBAM (Convolutional Block Attention Module, ECCV 2018)
    - SK  (Selective Kernel Attention, CVPR 2019)
"""

import torch
import torch.nn as nn
import torchvision


# ==================== Coordinate Attention (CA) ====================

class CoordAtt(nn.Module):
    """
    Coordinate Attention.

    Encodes both channel relationships and long-range dependencies along
    horizontal and vertical spatial directions.

    Args:
        inp:       Input channels.
        oup:       Output channels.
        reduction: Reduction ratio for the intermediate bottleneck.
    """

    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        out = identity * a_w * a_h
        return out


# ==================== Efficient Channel Attention (ECA) ====================

class ECA(nn.Module):
    """
    Efficient Channel Attention.

    Uses a fast 1D convolution of adaptive kernel size for cross-channel
    interaction, avoiding dimensionality reduction.

    Args:
        channel: Number of input channels.
        k_size:  Adaptive kernel size for the 1D conv. Default: 3.
    """

    def __init__(self, channel, k_size=3):
        super(ECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,
                              padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


# ==================== CBAM ====================

class ChannelAttention(nn.Module):
    """
    CBAM Channel Attention sub-module.

    Uses both average-pooling and max-pooling features through a shared MLP.
    """

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result = self.maxpool(x)
        avg_result = self.avgpool(x)
        max_out = self.se(max_result)
        avg_out = self.se(avg_result)
        output = self.sigmoid(max_out + avg_out)
        return output


class SpatialAttention(nn.Module):
    """
    CBAM Spatial Attention sub-module.

    Applies a convolution over pooled channel-dimension features to
    highlight informative spatial regions.
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        result = torch.cat([max_result, avg_result], dim=1)
        output = self.conv(result)
        output = self.sigmoid(output)
        return output


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.

    Sequentially applies channel attention and spatial attention to
    refine feature maps.

    Args:
        channel:    Number of input channels.
        reduction:  Reduction ratio for the channel attention MLP.
        kernel_size: Kernel size for spatial attention.
    """

    def __init__(self, channel, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channel, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# ==================== Selective Kernel Attention (SK, standalone) ====================

class SKConvStandalone(nn.Module):
    """
    Standalone Selective Kernel Convolution (group-conv variant).

    Uses dilated grouped convolutions instead of standard convolutions
    for efficiency. Suitable as a drop-in attention block after any conv layer.

    Args:
        features: Number of input/output channels.
        M:        Number of branches. Default: 2.
        r:        Reduction ratio. Default: 16.
        L:        Minimum dimension for the bottleneck. Default: 32.
    """

    def __init__(self, features, M=2, r=16, L=32):
        super(SKConvStandalone, self).__init__()
        d = max(int(features / r), L)
        self.M = M
        self.features = features
        self.convs = nn.ModuleList()
        for i in range(M):
            self.convs.append(nn.Sequential(
                nn.Conv2d(features, features, kernel_size=3, stride=1,
                          padding=1 + i, dilation=1 + i,
                          groups=features, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=False)
            ))
        self.fc = nn.Linear(features, d)
        self.fcs = nn.ModuleList()
        for i in range(M):
            self.fcs.append(nn.Linear(d, features))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batch_size = x.shape[0]
        feats = [conv(x) for conv in self.convs]
        feats = torch.stack(feats, dim=1)          # [B, M, C, H, W]
        U = feats.sum(dim=1)
        s = U.mean(-1).mean(-1)                    # [B, C]
        z = self.fc(s)                             # [B, d]
        weights = []
        for fc in self.fcs:
            weight = fc(z)
            weights.append(weight.view(batch_size, self.features, 1, 1))
        attention_weights = torch.stack(weights, dim=1)   # [B, M, C, 1, 1]
        attention_weights = self.softmax(attention_weights)
        V = (feats * attention_weights).sum(dim=1)
        return V


class SKAttention(nn.Module):
    """Wrapper for standalone SKConv as an attention module."""

    def __init__(self, channel, M=2, r=16, L=32):
        super().__init__()
        self.sk = SKConvStandalone(channel, M=M, r=r, L=L)

    def forward(self, x):
        return self.sk(x)


# ==================== Insert attention into ResNet ====================

def insert_attention_to_resnet(model, attention_name):
    """
    Insert an attention module after every BasicBlock in a ResNet.

    Args:
        model:          A torchvision ResNet instance (e.g., resnet18).
        attention_name: One of 'CA', 'ECA', 'CBAM', 'SK'.
    Returns:
        Modified model with attention inserted.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Sequential):
            new_layers = []
            for sub_name, sub_module in module.named_children():
                new_layers.append(sub_module)
                if isinstance(sub_module, torchvision.models.resnet.BasicBlock):
                    out_channels = sub_module.conv1.out_channels
                    if attention_name == 'CA':
                        att = CoordAtt(out_channels, out_channels)
                    elif attention_name == 'ECA':
                        att = ECA(out_channels)
                    elif attention_name == 'CBAM':
                        att = CBAM(out_channels)
                    elif attention_name == 'SK':
                        att = SKAttention(out_channels)
                    else:
                        continue
                    new_layers.append(att)
            module = nn.Sequential(*new_layers)
    return model
