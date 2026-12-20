# idea: affine-deformation invariance folded into the canonicalizing gather: the circular centre-of-mass crop is kept, but the centroid stays sub-pixel (one rounding at the end instead of two) and at train time each image gets a random small affine warp (scale/shear/rotation +-0.14 plus +-1px jitter) expressed purely as nearest-neighbour gather indices -- class identity is invariant to small affine deformations, which acts as free data augmentation at tiny N with zero eval cost and no extra conv work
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
        self.register_buffer("u", torch.arange(12, dtype=torch.float32) - 5.5)  # centred 12-px output grid
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 48, 3, padding=1)
        self.drop = nn.Dropout(0.25)
        self.fc_where = nn.Linear(48 * 9, 10)
        self.fc_what = nn.Linear(48, 10, bias=False)

    def _centroid(self, marg):
        # marg: (B,14) non-negative mass profile -> (B,) circular centroid as a fractional pixel index
        s = marg @ self.sin
        c = marg @ self.cos
        pos = torch.atan2(s, c) * (14 / (2 * math.pi))
        return pos - 0.5

    def canonicalize(self, x):
        B = x.shape[0]
        flat = x.reshape(B, 196)
        with torch.no_grad():
            w = (flat - flat.amin(dim=1, keepdim=True)).view(B, 14, 14)
            cy = self._centroid(w.sum(2)).view(B, 1, 1)
            cx = self._centroid(w.sum(1)).view(B, 1, 1)
            uy = self.u.view(1, 12, 1)
            ux = self.u.view(1, 1, 12)
            if self.training:
                r = torch.rand(B, 6, device=x.device) * 2 - 1
                e = r[:, :4] * 0.14                      # random linear part: I + E
                t = r[:, 4:]                             # +-1 px translation jitter
                rows = cy + t[:, 0].view(B, 1, 1) + (1 + e[:, 0].view(B, 1, 1)) * uy + e[:, 1].view(B, 1, 1) * ux
                cols = cx + t[:, 1].view(B, 1, 1) + e[:, 2].view(B, 1, 1) * uy + (1 + e[:, 3].view(B, 1, 1)) * ux
            else:
                rows = (cy + uy).expand(B, 12, 12)
                cols = (cx + ux).expand(B, 12, 12)
            ri = torch.remainder(torch.round(rows), 14).long()
            ci = torch.remainder(torch.round(cols), 14).long()
            idx = (ri * 14 + ci).view(B, 144)
        return flat.gather(1, idx).view(B, 1, 12, 12)

    def forward(self, x):
        x = self.canonicalize(x)                    # 1 x 12 x 12, centred (+ random affine warp in training)
        x = F.max_pool2d(F.relu(self.c1(x)), 2)     # 16 x 6 x 6
        x = F.max_pool2d(F.relu(self.c2(x)), 2)     # 48 x 3 x 3 coarse layout
        x = self.drop(x.flatten(2))                 # (B, 48, 9)
        g = x.amax(dim=2)                           # position-free "what" summary
        return self.fc_where(x.flatten(1)) + self.fc_what(g)


def make_model():
    return Net()
