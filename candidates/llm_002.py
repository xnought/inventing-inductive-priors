# idea: minimal-op shift-invariant CNN: thin 3x3 stem at full res, max-pool downsample, one wide 3x3 conv with dilation-free 8px receptive field, then fused global max pool (single max_pool2d kernel=7 instead of amax) -- half the MACs and fewer ops than cnn
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 64, 3, padding=1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.relu(self.c2(x))
        x = F.max_pool2d(x, 7).flatten(1)
        return self.fc(x)


def make_model():
    return Net()
