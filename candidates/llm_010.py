# idea: stroke-thickness invariance + anti-aliased canonical warp: keep llm_007's circular centre-of-mass crop, contrast normalisation and affine orbit averaging, but (1) sample the warp with circular BILINEAR 4-tap gathers instead of nearest rounding, so small rotations/scales/shears are smooth sub-pixel deformations rather than jaggy pixel reshuffles at 14px, and (2) add a morphological prior: randomly blend each training crop towards its 3x3 dilation or erosion (pen-width / silhouette-margin jitter), and add a thick and a thin view to the eval orbit, so class identity is tied to stroke topology, not stroke width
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
        # fixed eval orbit: (e00, e01, e10, e11) of the linear part I + E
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
            [0.0, 0.0, 0.0, 0.0],      # identity geometry, thicker strokes
            [0.0, 0.0, 0.0, 0.0],      # identity geometry, thinner strokes
        ], dtype=torch.float32)
        self.register_buffer("views", views)
        self.thick = [0.0] * 9 + [0.25, -0.25]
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
        # circular bilinear sampling of the flattened 14x14 image at fractional (rows, cols), each (B,12,12)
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
        top = v00 + fc * (v01 - v00)
        bot = v10 + fc * (v11 - v10)
        return (top + fr * (bot - top)).view(B, 1, 12, 12)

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
                r = torch.rand(B, 7, device=x.device) * 2 - 1
                e = r[:, :4] * 0.14                      # random linear part: I + E
                t = r[:, 4:6]                            # +-1 px translation jitter
                rows = cy + t[:, 0].view(B, 1, 1) + (1 + e[:, 0].view(B, 1, 1)) * uy + e[:, 1].view(B, 1, 1) * ux
                cols = cx + t[:, 1].view(B, 1, 1) + e[:, 2].view(B, 1, 1) * uy + (1 + e[:, 3].view(B, 1, 1)) * ux
                xc = self._gather(w, rows, cols)
                # stroke-thickness jitter: blend towards 3x3 dilation (th>0) or erosion (th<0)
                th = (r[:, 6] * 0.5).view(B, 1, 1, 1)
                dil = F.max_pool2d(xc, 3, stride=1, padding=1)
                ero = -F.max_pool2d(-xc, 3, stride=1, padding=1)
                xc = xc + th.clamp_min(0) * (dil - xc) + (-th).clamp_min(0) * (ero - xc)
            return self._features(xc)
        # eval: average log-probabilities over the fixed affine + thickness orbit (one view at a time)
        out = None
        nv = self.views.shape[0]
        for k in range(nv):
            v = self.views[k]
            rows = (cy + (1 + v[0]) * uy + v[1] * ux).expand(B, 12, 12)
            cols = (cx + v[2] * uy + (1 + v[3]) * ux).expand(B, 12, 12)
            xc = self._gather(w, rows, cols)
            th = self.thick[k]
            if th > 0:
                xc = xc + th * (F.max_pool2d(xc, 3, stride=1, padding=1) - xc)
            elif th < 0:
                xc = xc + (-th) * (-F.max_pool2d(-xc, 3, stride=1, padding=1) - xc)
            lp = F.log_softmax(self._features(xc), dim=1)
            if k == 0:
                lp = lp * 2.0                        # identity view counts double
            out = lp if out is None else out + lp
        return out / (nv + 1)


def make_model():
    return Net()
