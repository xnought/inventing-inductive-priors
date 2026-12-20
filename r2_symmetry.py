# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision"]
# ///
"""R2, symmetry-first: recover a hidden pixel grid from data, then build the prior mechanically.

Every image in the search family is scrambled by one secret, fixed pixel permutation, so a model
sees a flat 196-vector with no visible geometry. The symmetry-first method:
  1. Discover structure from UNLABELED scrambled images: pixel-pixel correlations -> a 4-nearest-
     neighbour graph -> Isomap to 2D -> pick the rotation and snap the 196 points onto a 14x14 grid.
  2. Derive the layer: on the recovered grid, translation-equivariant linear maps are exactly
     convolutions (PriorProofs/ShiftConv.lean), so the prior is "unscramble, then CNN".
We report how much of the true grid is recovered, and accuracy of: MLP (no prior), CNN on
scrambled pixels (wrong geometry), CNN on recovered grid, and CNN on the true grid (oracle).
"""
import torch
import torch.nn as nn
import prior_bench as pb

S, P = pb.S, pb.S * pb.S
g = torch.Generator().manual_seed(1234)
PERM = torch.randperm(P, generator=g)  # secret: scrambled[:, q] = original[:, PERM[q]]


class Reindex(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", idx)

    def forward(self, x):
        return x.flatten(1)[:, self.idx].view(-1, 1, S, S)


def snap(e):
    """Sort points into 14 rows by coordinate 1, then each row by coordinate 2."""
    rows = e[:, 0].argsort().view(S, S)
    return torch.stack([r[e[r, 1].argsort()] for r in rows]).flatten()


def edges_kept(order, A):
    """Unsupervised check: share of graph edges whose endpoints land in adjacent grid cells."""
    cell = torch.empty(P, 2)
    cell[order, 0] = (torch.arange(P) // S).float()
    cell[order, 1] = (torch.arange(P) % S).float()
    i, j = A.nonzero(as_tuple=True)
    return ((cell[i] - cell[j]).abs().sum(1) == 1).float().mean().item()


def recover_grid(n_per_set=5000, k=4):
    """Return order[q] = index (in scrambled space) of the pixel to place at grid cell q."""
    xs = []
    for name in pb.SEARCH_SETS:  # unlabeled pool from the search family, shifted then scrambled
        (x, _), _ = pb.data(name)
        xs.append(pb.shift(x[:n_per_set]).flatten(1)[:, PERM])
    X = torch.cat(xs)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    C = X.T @ X / len(X)
    # each pixel's k most correlated pixels, symmetrized -> neighbourhood graph
    A = torch.zeros(P, P)
    A.scatter_(1, (C - torch.eye(P) * 10).topk(k, dim=1).indices, 1.0)
    A = ((A + A.T) > 0).float()
    # Isomap: graph geodesic distances -> classical MDS to 2D
    D = torch.where(A > 0, 1.0, float("inf"))
    D.fill_diagonal_(0)
    for m in range(P):
        D = torch.minimum(D, D[:, m:m + 1] + D[m:m + 1, :])
    D[torch.isinf(D)] = D[~torch.isinf(D)].max() + 1
    J = torch.eye(P) - 1 / P
    ev, V = torch.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
    emb = V[:, -2:] * ev[-2:].clamp_min(0).sqrt()
    # a square grid's MDS is rotation-ambiguous: pick the rotation whose snap keeps most graph edges
    best = None
    for t in torch.linspace(0, torch.pi / 2, 91)[:-1]:
        R = torch.tensor([[torch.cos(t), -torch.sin(t)], [torch.sin(t), torch.cos(t)]])
        order = snap(emb @ R)
        score = edges_kept(order, A)
        if best is None or score > best[0]:
            best = (score, order)
    return best[1], A


def grid_recovery(order, A):
    true_pos = torch.empty(P, 2)
    orig = PERM  # scrambled pixel q came from original pixel PERM[q]
    true_pos[:, 0], true_pos[:, 1] = orig // S, orig % S
    d = torch.cdist(true_pos, true_pos)
    nbr_ok = (A * (d <= 1.5)).sum() / A.sum()  # share of graph edges that are true neighbours
    placed = true_pos[order].view(S, S, 2)  # true coords of the pixel placed at each grid cell
    adj = ((placed[1:] - placed[:-1]).norm(dim=-1) <= 1.5).float().mean() * 0.5 + \
          ((placed[:, 1:] - placed[:, :-1]).norm(dim=-1) <= 1.5).float().mean() * 0.5
    return nbr_ok.item(), adj.item()


if __name__ == "__main__":
    order, A = recover_grid()
    nbr, adj = grid_recovery(order, A)
    print(f"graph edges that are true neighbours: {nbr:.3f}; grid-adjacent cells that are truly adjacent: {adj:.3f}")
    inv = PERM.argsort()  # oracle unscramble
    scramble = Reindex(PERM)
    models = {
        "mlp (no prior)": lambda: nn.Sequential(scramble, *list(pb.mlp())),
        "cnn on scrambled": lambda: nn.Sequential(Reindex(PERM), pb.cnn()),
        "cnn on recovered grid": lambda: nn.Sequential(Reindex(PERM), Reindex(order), pb.cnn()),
        "cnn on true grid": lambda: nn.Sequential(Reindex(PERM), Reindex(inv), pb.cnn()),
    }
    for name, make in models.items():
        mean, per = pb.score_family(make, 100, pb.SEARCH_SETS)
        print(f"{name:22s} acc100 {mean:.3f}  {per}", flush=True)
