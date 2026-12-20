# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision"]
# ///
"""Gradient arm v2: same factored layer, but with a pooled scaffold and proximal L1 (beta-LASSO style).

Changes from v1 (learn_sharing.py): 5x5 conv as the reference (K=25), 64 channels, a global
max-pool over positions before the head (so a translation-equivariant layer actually pays off),
U is always learned on digits 0-4 and tested on 5-9, and LAM>0 soft-thresholds U after every
step, which drives entries to exactly zero.

v1 notes follow.
Gradient arm: learn a first-layer weight-sharing structure, then test it as a prior.

First layer maps a 14x14 image to C maps of 14x14. Its weights are factored:
    W[c, out, in] = sum_k U[out, in, k] * v[c, k]
U (196 x 196 x K) is the structure, shared by all channels. v is per-channel.
A 3x3 convolution is the special case where U[:, :, k] is a shifted identity.

Phase 1 learns U (with v and a head) on a large split of the fixed problem.
Phase 2 freezes U, re-initialises v and the head, and trains on tiny episodes.
We compare three frozen structures in phase 2: learned U, true conv U, and dense
(no sharing). Then we check whether learned U looks local and translation-equivariant.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import prior_bench as pb

R = 5
S, P, K, C = pb.S, pb.S * pb.S, R * R, 64
DEV = pb.DEV


def conv_U():
    U = torch.zeros(P, P, K)
    offs = [(di, dj) for di in range(-(R // 2), R // 2 + 1) for dj in range(-(R // 2), R // 2 + 1)]
    for o in range(P):
        oi, oj = divmod(o, S)
        for k, (di, dj) in enumerate(offs):
            ii, jj = oi + di, oj + dj
            if 0 <= ii < S and 0 <= jj < S:
                U[o, ii * S + jj, k] = 1.0
    return U


class Structured(nn.Module):
    def __init__(self, U=None, learn_U=True, dense=False):
        super().__init__()
        self.dense = dense
        if dense:
            self.W = nn.Parameter(torch.randn(C, P, P) * P ** -0.5)
        else:
            U = U if U is not None else torch.randn(P, P, K) * P ** -0.5
            self.U = nn.Parameter(U.clone(), requires_grad=learn_U)
            self.v = nn.Parameter(torch.randn(C, K) * K ** -0.5)
        self.head = nn.Linear(C, 10)

    def weight(self):
        return self.W if self.dense else torch.einsum("oik,ck->coi", self.U, self.v)

    def forward(self, x):
        h = torch.einsum("coi,bi->bco", self.weight(), x.flatten(1))
        return self.head(F.relu(h).amax(-1))  # global max-pool over positions


LAM = float(os.environ.get("LAM", "0"))  # proximal L1 strength on U in phase 1
SPLIT = True


def train(m, x, y, steps, lr=2e-3):
    m.to(DEV)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(steps):
        b = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(m(pb.shift(x[b]).to(DEV)), y[b].to(DEV))
        opt.zero_grad(); loss.backward(); opt.step()
        if LAM and not m.dense and m.U.requires_grad:
            with torch.no_grad():  # proximal step for L1: shrink toward 0, exact zeros below threshold
                t = sched.get_last_lr()[0] * LAM
                m.U.copy_(m.U.sign() * (m.U.abs() - t).clamp_min(0))
        sched.step()
    return m


def evaluate(m, xt, yt):
    m.eval()
    with torch.no_grad():
        return (m(xt.to(DEV)).argmax(1).cpu() == yt).float().mean().item()


def structure_stats(U):
    """Locality: share of |W| mass within distance 1.5 px. Equivariance: corr of W(o,i) vs W(o+s,i+s)."""
    W = U.detach().cpu().abs().sum(-1)  # P x P
    pos = torch.stack(torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij"), -1).reshape(P, 2).float()
    dist = torch.cdist(pos, pos)
    local = (W * (dist <= R // 2 * 1.42)).sum() / W.sum()
    Wf = torch.einsum("oik->oi", U.detach().cpu())  # signed sum over k, one structure map
    a = Wf.reshape(S, S, S, S)
    x1, x2 = a[:-1, :-1, :-1, :-1].flatten(), a[1:, 1:, 1:, 1:].flatten()  # shift out and in by (1,1)
    eq = torch.corrcoef(torch.stack([x1, x2]))[0, 1]
    return local.item(), eq.item()


if __name__ == "__main__":
    torch.manual_seed(0)
    idx = torch.randperm(len(pb.XTR))
    if SPLIT:
        lo = (pb.YTR < 5)[idx]
        big, rest = idx[lo][:20000], idx[~lo]
        tmask = pb.YTE >= 5
        XTE, YTE = pb.XTE[tmask], pb.YTE[tmask]
    else:
        big, rest = idx[:20000], idx[20000:]
        XTE, YTE = pb.XTE, pb.YTE
    m = train(Structured(), pb.XTR[big], pb.YTR[big], steps=4000)
    Ulearn = m.U.detach().cpu()
    torch.save(Ulearn, f"learned_U_v2_lam{LAM:g}.pt")
    print(f"LAM={LAM}  zero fraction of U: {(Ulearn == 0).float().mean():.3f}")
    for name, U in (("random", torch.randn(P, P, K)), ("learned", Ulearn), ("conv", conv_U())):
        loc, eq = structure_stats(U)
        print(f"structure {name:8s}: locality {loc:.3f}  shift-equivariance corr {eq:.3f}")

    for n in (100, 300):
        for name, make in (("dense", lambda: Structured(dense=True)),
                           ("learned U", lambda: Structured(Ulearn, learn_U=False)),
                           ("conv U", lambda: Structured(conv_U(), learn_U=False))):
            accs = []
            for seed in range(3):
                g = torch.Generator().manual_seed(seed)
                e = rest[torch.randperm(len(rest), generator=g)[:n]]
                torch.manual_seed(seed)
                mm = train(make(), pb.XTR[e], pb.YTR[e], steps=2000)
                t = torch.randperm(len(XTE), generator=g)[:2000]
                accs.append(evaluate(mm, pb.shift(XTE[t], g), YTE[t]))
            print(f"N={n:4d} {name:9s}: acc {sum(accs)/3:.3f} (min {min(accs):.3f}, max {max(accs):.3f})", flush=True)
