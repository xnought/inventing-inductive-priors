# idea: canonicalize-then-pool hybrid: parameter-free circular centre-of-mass roll undoes the random shift, then a 2-conv net reads BOTH a coarse 3x3 "where" layout (overlapping max pool, absorbs the +-1px canonicalization residue) and a global-max "what" summary derived from that same pooled map for free; dropout on the pooled features regularizes the tiny-N head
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
        self.c2 = nn.Conv2d(16, 48, 3, padding=1)
        self.drop = nn.Dropout(0.25)
        self.fc_where = nn.Linear(48 * 9, 10)
        self.fc_what = nn.Linear(48, 10, bias=False)

    def _shift(self, marg):
        # marg: (B,14) non-negative mass profile along one axis -> source indices for a circular roll
        s = marg @ self.sin
        c = marg @ self.cos
        pos = torch.atan2(s, c) * (14 / (2 * math.pi))
        d = torch.round(pos - 7.0).long()
        return torch.remainder(self.ar[None, :] + d[:, None], 14)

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
        x = F.max_pool2d(F.relu(self.c1(x)), 2)            # 16 x 7 x 7
        x = F.max_pool2d(F.relu(self.c2(x)), 3, stride=2)  # 48 x 3 x 3 coarse layout
        x = self.drop(x.flatten(2))                        # (B, 48, 9)
        g = x.amax(dim=2)                                  # global max, position-free summary
        return self.fc_where(x.flatten(1)) + self.fc_what(g)


def make_model():
    return Net()
