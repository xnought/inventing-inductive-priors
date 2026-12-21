# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Scorecard row 2: does a search at a fixed parameter budget choose depth?

Targets: sawtooth curves tent^k on [0, 1] (tent applied k times): 2^k linear pieces.
Candidates: ReLU networks with about 55 parameters, from 1 hidden layer of 20 units to 8 hidden
layers of 2 units. Each is fit to 256 points with Adam, best of 64 random restarts, 4,000 steps.
Two questions, kept apart:
  can represent it?   (exact: a width-w, depth-d ReLU net on a line has at most a known number of pieces)
  can training find it? (the measured best-of-64 error)
"""
import torch

torch.manual_seed(0)
SHAPES = [(1, 20), (2, 6), (3, 4), (5, 3), (8, 2)]  # (hidden layers, width)
R, STEPS, N = 64, 4000, 256


def n_params(d, w):
    return 2 * w + (d - 1) * (w * w + w) + w + 1


def max_pieces(d, w):
    """Upper bound on linear pieces of a 1-D ReLU net: each layer can multiply the count by at most (w + 1)."""
    return (w + 1) ** d


def target(k):
    x = torch.linspace(0, 1, N)
    y = x.clone()
    for _ in range(k):
        y = 1 - (2 * y - 1).abs()
    return x, y


def fit(d, w, k):
    x, y = target(k)
    dims = [1] + [w] * d + [1]
    Ws = [(torch.randn(R, dims[i + 1], dims[i]) * (2 / dims[i]) ** 0.5).requires_grad_() for i in range(d + 1)]
    bs = [(torch.rand(R, 1, dims[i + 1]) - 0.5).requires_grad_() for i in range(d + 1)]
    opt = torch.optim.Adam(Ws + bs, 0.01)
    X = x.view(1, N, 1).expand(R, N, 1)
    for step in range(STEPS):
        h = X
        for i, (W, b) in enumerate(zip(Ws, bs)):
            h = torch.bmm(h, W.transpose(1, 2)) + b
            if i < d:
                h = torch.relu(h)
        loss = (h[..., 0] - y).pow(2).mean(1)
        opt.zero_grad(); loss.sum().backward(); opt.step()
    return loss.min().item(), (loss < 1e-3).float().mean().item()


if __name__ == "__main__":
    print("best-of-64 MSE (share of the 64 restarts that reach MSE < 1e-3); 'x' = cannot represent it by the piece bound")
    print("layers x width  params  max pieces | " + " | ".join(f"tent^{k} ({2**k} pieces)" for k in range(1, 6)))
    for d, w in SHAPES:
        cells = []
        for k in range(1, 6):
            mse, share = fit(d, w, k)
            flag = "x" if max_pieces(d, w) < 2 ** k else " "
            cells.append(f"{mse:8.1e} ({share:4.0%}){flag}")
        print(f"   {d} x {w:2d}        {n_params(d, w):3d}    {max_pieces(d, w):6d}   | " + " | ".join(cells), flush=True)
