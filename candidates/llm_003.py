# idea: shift canonicalization instead of shift invariance: a parameter-free circular centre-of-mass roll re-centres each digit (undoing the random shift), so a tiny CNN can keep a coarse 3x3 spatial layout in its head instead of discarding position with a global max pool
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        ang = (torch.arange(14, dtype=torch.float32) + 0.5) * (2 * math.pi / 14)
        self.register_buffer("sin", torch.sin(ang))
        self.register_buffer("cos", torch.cos(ang))
        self.register_buffer("ar", torch.arange(14))
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 9, 10)

    def _shift(self, marg):
        # marg: (B,14) non-negative mass profile along one axis -> integer roll per sample
        s = marg @ self.sin
        c = marg @ self.cos
        pos = torch.atan2(s, c) * (14 / (2 * math.pi))  # circular centroid, in pixels
        d = torch.round(pos - 7.0).long()
        return torch.remainder(self.ar[None, :] + d[:, None], 14)  # (B,14) source indices

    def canonicalize(self, x):
        B = x.shape[0]
        flat = x.reshape(B, 196)
        with torch.no_grad():
            w = (flat - flat.amin(dim=1, keepdim=True)).view(B, 14, 14)
            rows = self._shift(w.sum(2))
            cols = self._shift(w.sum(1))
            idx = (rows[:, :, None] * 14 + cols[:, None, :]).view(B, 196)
        return flat.gather(1, idx).view(B, 1, 14, 14)

    def forward(self, x):
        x = self.canonicalize(x)
        x = F.max_pool2d(F.relu(self.c1(x)), 2)            # 7x7
        x = F.max_pool2d(F.relu(self.c2(x)), 3, stride=2)  # 3x3 coarse layout
        return self.fc(x.flatten(1))


def make_model():
    return Net()
