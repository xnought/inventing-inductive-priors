# idea: canonicalize-then-crop with residual jitter: the parameter-free circular centre-of-mass roll re-centres the digit, so the gather directly emits only the central 12x12 window (borders are empty after centring -> ~27% fewer conv MACs, clean 12->6->3 non-overlapping pooling pyramid); at train time a random +-1px jitter is folded into the same gather index for free, teaching the where/what head to tolerate the canonicalizer's rounding residue instead of paying for overlapping pools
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
        self.register_buffer("ar", torch.arange(1, 13))  # central 12-pixel window
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 48, 3, padding=1)
        self.drop = nn.Dropout(0.25)
        self.fc_where = nn.Linear(48 * 9, 10)
        self.fc_what = nn.Linear(48, 10, bias=False)

    def _shift(self, marg):
        # marg: (B,14) non-negative mass profile along one axis -> (B,12) source indices of the centred crop
        s = marg @ self.sin
        c = marg @ self.cos
        pos = torch.atan2(s, c) * (14 / (2 * math.pi))  # circular centroid in pixels
        d = torch.round(pos - 7.0).long()
        if self.training:
            d = d + torch.randint(-1, 2, d.shape, device=d.device)
        return torch.remainder(self.ar[None, :] + d[:, None], 14)

    def canonicalize(self, x):
        B = x.shape[0]
        flat = x.reshape(B, 196)
        with torch.no_grad():
            w = (flat - flat.amin(dim=1, keepdim=True)).view(B, 14, 14)
            rows = self._shift(w.sum(2))
            cols = self._shift(w.sum(1))
            idx = (rows[:, :, None] * 14 + cols[:, None, :]).view(B, 144)
        return flat.gather(1, idx).view(B, 1, 12, 12)

    def forward(self, x):
        x = self.canonicalize(x)                    # 1 x 12 x 12, centred
        x = F.max_pool2d(F.relu(self.c1(x)), 2)     # 16 x 6 x 6
        x = F.max_pool2d(F.relu(self.c2(x)), 2)     # 48 x 3 x 3 coarse layout
        x = self.drop(x.flatten(2))                 # (B, 48, 9)
        g = x.amax(dim=2)                           # position-free "what" summary
        return self.fc_where(x.flatten(1)) + self.fc_what(g)


def make_model():
    return Net()
