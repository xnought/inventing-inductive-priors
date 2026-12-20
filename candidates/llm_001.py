# idea: shallow wide-receptive-field CNN: one 5x5 stem + one 3x3 conv, then global max pooling (full shift invariance) with fewer ops for throughput
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 24, 5, padding=2)
        self.c2 = nn.Conv2d(24, 64, 3, padding=1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.relu(self.c2(x))
        return self.fc(x.amax(dim=(2, 3)))


def make_model():
    return Net()
