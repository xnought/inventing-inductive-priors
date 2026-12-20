# idea: elastic-deformation prior with sub-pixel bilinear resampling: class identity is assumed invariant to smooth local warps, not just global affine ones, so each training crop is sampled through a random affine map plus a smooth random displacement field (coarse 3x3 field upsampled by a fixed 12x3 interpolation matrix); all sampling is bilinear with circular wrap (one fused 4-tap gather) so the centre-of-mass canonicalisation and the eval affine orbit are truly sub-pixel instead of nearest-pixel snapped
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
        # fixed linear-interpolation matrix: coarse 3-node field -> 12 output pixels
        p = torch.linspace(0.0, 2.0, 12).view(12, 1)
        j = torch.arange(3, dtype=torch.float32).view(1, 3)
        self.register_buffer("up", (1.0 - (p - j).abs()).clamp_min(0.0))        # (12, 3)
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
        # bilinear, circularly wrapped sampling of w (B,196) at fractional (rows, cols) of shape (B,12,12)
        B = w.shape[0]
        with torch.no_grad():
            r0 = torch.floor(rows)
            c0 = torch.floor(cols)
            fr = (rows - r0).reshape(B, 144)
            fc = (cols - c0).reshape(B, 144)
            r0i = torch.remainder(r0, 14).long().reshape(B, 144)
            c0i = torch.remainder(c0, 14).long().reshape(B, 144)
            r1i = torch.remainder(r0i + 1, 14)
            c1i = torch.remainder(c0i + 1, 14)
            a0 = r0i * 14
            a1 = r1i * 14
            idx = torch.cat([a0 + c0i, a0 + c1i, a1 + c0i, a1 + c1i], dim=1)   # (B, 576) one fused gather
            v = w.gather(1, idx).view(B, 4, 144)
            top = v[:, 0] + (v[:, 1] - v[:, 0]) * fc
            bot = v[:, 2] + (v[:, 3] - v[:, 2]) * fc
            out = top + (bot - top) * fr
        return out.view(B, 1, 12, 12)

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
                e = r[:, :4] * 0.13                      # random linear part: I + E
                t = r[:, 4:]                             # +-1 px translation jitter
                # smooth elastic displacement: coarse 3x3 field -> 12x12 via fixed interpolation
                d = (torch.rand(B, 2, 3, 3, device=x.device) * 2 - 1) * 0.7
                disp = torch.matmul(torch.matmul(self.up, d), self.up.t())     # (B, 2, 12, 12)
                rows = cy + t[:, 0].view(B, 1, 1) + (1 + e[:, 0].view(B, 1, 1)) * uy + e[:, 1].view(B, 1, 1) * ux + disp[:, 0]
                cols = cx + t[:, 1].view(B, 1, 1) + e[:, 2].view(B, 1, 1) * uy + (1 + e[:, 3].view(B, 1, 1)) * ux + disp[:, 1]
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
