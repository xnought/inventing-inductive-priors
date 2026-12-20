# idea: canonicalise more of the nuisance group before the conv sees it: on top of the circular centre-of-mass crop, estimate each image's isotropic spatial spread (mass-weighted circular second moment) and half-normalise scale towards a self-calibrated running reference (pose = translation + scale, not just translation), and resample with true bilinear sub-pixel interpolation (4 fused gathers) instead of nearest rounding so the sub-pixel centroid, the scale canonicalisation, the random affine training warp and the 9-view eval orbit are all exact smooth warps rather than aliased pixel shuffles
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
        self.register_buffer("idx14", torch.arange(14, dtype=torch.float32))
        self.register_buffer("u", torch.arange(12, dtype=torch.float32) - 5.5)  # centred 12-px output grid
        self.register_buffer("ref", torch.tensor(4.0))  # running mean spatial spread (self-calibrated per dataset)
        self._seen = 0
        a = 0.08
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

    def _circ_var(self, marg, c):
        # mass-weighted second moment of wrapped distance to the centroid; marg (B,14), c (B,)
        d = torch.remainder(self.idx14.view(1, 14) - c.view(-1, 1) + 7.0, 14.0) - 7.0
        return (marg * d * d).sum(1) / marg.sum(1).clamp_min(1e-3)

    def _prep(self, x):
        B = x.shape[0]
        flat = x.reshape(B, 196)
        with torch.no_grad():
            w = flat - flat.amin(dim=1, keepdim=True)
            w = w / w.amax(dim=1, keepdim=True).clamp_min(1e-3)
            img = w.view(B, 14, 14)
            my = img.sum(2)
            mx = img.sum(1)
            cy = self._centroid(my)
            cx = self._centroid(mx)
            s = torch.sqrt(self._circ_var(my, cy) + self._circ_var(mx, cx) + 1e-4)   # isotropic spread
            if self.training:
                m = s.mean()
                if self._seen == 0:
                    self.ref.copy_(m)
                else:
                    self.ref.mul_(0.95).add_(0.05 * m)
                self._seen += 1
            # half-normalise scale: big objects are sampled with a wider grid, small ones with a tighter grid
            g = torch.sqrt((s / self.ref).clamp(0.75, 1.3))
        return w, cy.view(B, 1, 1), cx.view(B, 1, 1), g.view(B, 1, 1)

    def _sample(self, w, rows, cols):
        # bilinear sampling with circular wrap; rows/cols: (B,12,12) fractional pixel coords
        B = w.shape[0]
        rows = rows.reshape(B, 144)
        cols = cols.reshape(B, 144)
        r0 = torch.floor(rows)
        c0 = torch.floor(cols)
        fr = rows - r0
        fc = cols - c0
        r0i = torch.remainder(r0, 14).long()
        c0i = torch.remainder(c0, 14).long()
        r1i = torch.remainder(r0i + 1, 14)
        c1i = torch.remainder(c0i + 1, 14)
        v00 = w.gather(1, r0i * 14 + c0i)
        v01 = w.gather(1, r0i * 14 + c1i)
        v10 = w.gather(1, r1i * 14 + c0i)
        v11 = w.gather(1, r1i * 14 + c1i)
        top = v00 + (v01 - v00) * fc
        bot = v10 + (v11 - v10) * fc
        return (top + (bot - top) * fr).view(B, 1, 12, 12)

    def _features(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)     # 16 x 6 x 6
        x = F.max_pool2d(F.relu(self.c2(x)), 2)     # 48 x 3 x 3 coarse layout
        x = self.drop(x.flatten(2))                 # (B, 48, 9)
        g = x.amax(dim=2)                           # position-free "what" summary
        return self.fc_where(x.flatten(1)) + self.fc_what(g)

    def forward(self, x):
        B = x.shape[0]
        w, cy, cx, g = self._prep(x)
        uy = self.u.view(1, 12, 1)
        ux = self.u.view(1, 1, 12)
        if self.training:
            with torch.no_grad():
                r = torch.rand(B, 6, device=x.device) * 2 - 1
                e = r[:, :4] * 0.14                      # random linear part: I + E
                t = r[:, 4:]                             # +-1 px translation jitter
                rows = cy + t[:, 0].view(B, 1, 1) + g * ((1 + e[:, 0].view(B, 1, 1)) * uy + e[:, 1].view(B, 1, 1) * ux)
                cols = cx + t[:, 1].view(B, 1, 1) + g * (e[:, 2].view(B, 1, 1) * uy + (1 + e[:, 3].view(B, 1, 1)) * ux)
                xc = self._sample(w, rows, cols)
            return self._features(xc)
        # eval: average log-probabilities over the fixed affine orbit of the canonical (centred, scale-normalised) crop
        out = None
        nv = self.views.shape[0]
        zy = torch.zeros(1, 12, 12, device=x.device, dtype=w.dtype)
        for k in range(nv):
            v = self.views[k]
            rows = cy + g * ((1 + v[0]) * uy + v[1] * ux) + zy
            cols = cx + g * (v[2] * uy + (1 + v[3]) * ux) + zy
            lp = F.log_softmax(self._features(self._sample(w, rows, cols)), dim=1)
            if k == 0:
                lp = lp * 2.0                        # identity view counts double
            out = lp if out is None else out + lp
        return out / (nv + 1)


def make_model():
    return Net()
