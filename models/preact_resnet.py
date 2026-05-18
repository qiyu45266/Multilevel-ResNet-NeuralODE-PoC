"""Configurable PreActResNet with N residual blocks, all at the same width.

Same width across all blocks keeps the parameter-injection restriction trivial:
coarse block k inherits from fine block 2k with zero shape mismatch.
"""
import torch.nn as nn
import torch.nn.functional as F


class PreActBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(w)
        self.conv1 = nn.Conv2d(w, w, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(w)
        self.conv2 = nn.Conv2d(w, w, 3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return x + out


class PreActResNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=10, depth=8, width=16):
        super().__init__()
        self.depth = depth
        self.width = width
        self.stem = nn.Conv2d(in_ch, width, 3, padding=1, bias=False)
        self.blocks = nn.ModuleList([PreActBlock(width) for _ in range(depth)])
        self.bn_out = nn.BatchNorm2d(width)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        x = F.relu(self.bn_out(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)
