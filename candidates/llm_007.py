# idea: orbit-averaged prediction: keep the sub-pixel circular centre-of-mass crop and the random affine gather-warp for training, but at eval average log-probabilities over a fixed orbit of 9 small affine views (identity, +-rotation, +-scale, +-shear x/y) of the canonical crop -- the invariance the net is trained towards is enforced exactly-ish at test time by group averaging, which costs zero training throughput; plus per-image contrast normalisation (min->0, max->1) so the prior is invariant to brightness/contrast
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
        a = 0.08
        # fixed eval orbit: columns are (e00, e01, e10, e11) of the linear part I + E
        views = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],      # identity
            [0.0, -a, a, 0.0],         # rotate +
            [0.0, a, -a, 0.0],         # rotate -
            [a, 0.0, 0.0, a],          # zoom out
            [-a, 0.0, 0.0, -a],        # zoom in
            [0.0, a, 0.0, 0.0],        # shear y by x +
            [0.0, -a, 0.0, 0.0],       # shear y by x -
            [0.0, 0.0, a, 0.0],        # shear x by y +
            [0.0, 0.0, -a, 0.0],       # shear x by y -
        ], dtype=torch.float32)
        self.register_buffer("views", views)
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

    def _prep(self, x):
        # contrast-normalise and find the sub-pixel circular centroid
        B = x.shape[0]
        flat = x.reshape(B, 196)
        with torch.no_grad():
            w = flat - flat.amin(dim=1, keepdim=True)
            w = w / w.amax(dim=1, keepdim=True).clamp_min(1e-3)
            img = w.view(B, 14, 14)
            cy = self._centroid(img.sum(2)).view(B, 1, 1)
            cx = self._centroid(img.sum(1)).view(B, 1, 1)
        return w, cy, cx

    def _gather(self, w, rows, cols):
        B = w.shape[0]
        ri = torch.remainder(torch.round(rows), 14).long()
        ci = torch.remainder(torch.round(cols), 14).long()
        idx = (ri * 14 + ci).reshape(B, 144)
        return w.gather(1, idx).view(B, 1, 12, 12)

    def _features(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)     # 16 x 6 x 6
        x = F.max_pool2d(F.relu(self.c2(x)), 2)     # 48 x 3 x 3 coarse layout
        x = self.drop(x.flatten(2))                 # (B, 48, 9)
        g = x.amax(dim=2)                           # position-free "what" summary
        return self.fc_where(x.flatten(1)) + self.fc_what(g)

    def forward(self, x):
        B = x.shape[0]
        w, cy, cx = self._prep(x)
        uy = self.u.view(1, 12, 1)
        ux = self.u.view(1, 1, 12)
        if self.training:
            with torch.no_grad():
                r = torch.rand(B, 6, device=x.device) * 2 - 1
                e = r[:, :4] * 0.14                      # random linear part: I + E
                t = r[:, 4:]                             # +-1 px translation jitter
                rows = cy + t[:, 0].view(B, 1, 1) + (1 + e[:, 0].view(B, 1, 1)) * uy + e[:, 1].view(B, 1, 1) * ux
                cols = cx + t[:, 1].view(B, 1, 1) + e[:, 2].view(B, 1, 1) * uy + (1 + e[:, 3].view(B, 1, 1)) * ux
                xc = self._gather(w, rows, cols)
            return self._features(xc)
        # eval: average log-probabilities over the fixed affine orbit (one view at a time to bound memory)
        out = None
        nv = self.views.shape[0]
        for k in range(nv):
            v = self.views[k]
            rows = (cy + (1 + v[0]) * uy + v[1] * ux).expand(B, 12, 12)
            cols = (cx + v[2] * uy + (1 + v[3]) * ux).expand(B, 12, 12)
            lp = F.log_softmax(self._features(self._gather(w, rows, cols)), dim=1)
            if k == 0:
                lp = lp * 2.0                        # identity view counts double
            out = lp if out is None else out + lp
        return out / (nv + 1)


def make_model():
    return Net()
