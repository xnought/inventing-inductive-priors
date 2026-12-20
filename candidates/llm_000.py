# idea: shallow wide-kernel prior — one 5x5 conv (stroke detectors) + maxpool, one 3x3 conv (part detectors), then shift-invariant global max+mean readout; fewer layers than cnn for throughput
import torch
import torch.nn as nn
import torch.nn.functional as F


class ShallowGlobalNet(nn.Module):
    def __init__(self, c1=16, c2=64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 5, padding=2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.head = nn.Linear(2 * c2, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)      # 14x14 -> 7x7, local shift tolerance
        x = F.relu(self.conv2(x))                       # 7x7 part detectors
        x = x.flatten(2)                                # (B, C, 49)
        feat = torch.cat([x.amax(dim=2), x.mean(dim=2)], dim=1)  # translation-invariant "is it present" + "how much"
        return self.head(feat)


def make_model():
    return ShallowGlobalNet()
