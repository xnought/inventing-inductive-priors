# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision"]
# ///
"""Fixed problem for learning inductive priors: low-data, shifted digits.

Each image is a 14x14 MNIST digit with a random shift (up to +-3 px) at train
and test time. Training sets are small (N per run), where priors matter most.

A prior is scored on two axes, like a kernel search scored on speed:
  - sample efficiency: mean test accuracy over seeds at a fixed small N
  - throughput: training images per second on this machine (MPS on the Mac mini)
The goal is the Pareto front of the two, not a single number.

  uv run prior_bench.py baselines     # MLP vs CNN gap at a few data sizes
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
S, SHIFT = 14, 3
DATA = "/Users/donny/research/data"


def load(train):
    d = MNIST(DATA, train=train, download=True)
    x = d.data.float().div(255).unsqueeze(1)
    x = F.interpolate(x, size=(S, S), mode="area")
    return x, d.targets


def shift(x, g=None):
    """Random circular-free shift: pad then crop at a random offset per image."""
    n = x.shape[0]
    xp = F.pad(x, (SHIFT,) * 4)
    i = torch.randint(0, 2 * SHIFT + 1, (n,), generator=g)
    j = torch.randint(0, 2 * SHIFT + 1, (n,), generator=g)
    rows = (i[:, None] + torch.arange(S))[:, :, None]
    cols = (j[:, None] + torch.arange(S))[:, None, :]
    return xp[torch.arange(n)[:, None, None], 0, rows, cols].unsqueeze(1)


XTR, YTR = load(True)
XTE, YTE = load(False)


def episode(n, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(XTR), generator=g)[:n]
    tidx = torch.randperm(len(XTE), generator=g)[:2000]
    return (XTR[idx], YTR[idx]), (shift(XTE[tidx], g), YTE[tidx])


def train_eval(make_model, n, seed, steps=2000, lr=2e-3):
    torch.manual_seed(seed)
    (x, y), (xt, yt) = episode(n, seed)
    m = make_model().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(steps):  # same step budget for every prior and every N
        b = torch.randint(0, n, (64,))
        xb = shift(x[b]).to(DEV)  # fresh shifts every step
        loss = F.cross_entropy(m(xb), y[b].to(DEV))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    with torch.no_grad():
        acc = (m(xt.to(DEV)).argmax(1).cpu() == yt).float().mean().item()
    return acc, sum(p.numel() for p in m.parameters())


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(S * S, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))


def cnn():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 10))


def throughput(make_model, batch=256, steps=30):
    import time
    m = make_model().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    xb = torch.randn(batch, 1, S, S, device=DEV); yb = torch.randint(0, 10, (batch,), device=DEV)
    for i in range(steps + 5):
        if i == 5:
            torch.mps.synchronize() if DEV == "mps" else None; t = time.perf_counter()
        loss = F.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    torch.mps.synchronize() if DEV == "mps" else None
    return batch * steps / (time.perf_counter() - t)


def score(make_model, n, seeds=(0, 1, 2)):
    accs = [train_eval(make_model, n, s)[0] for s in seeds]
    return sum(accs) / len(accs), min(accs), max(accs)


if __name__ == "__main__":
    if sys.argv[1:] == ["baselines"]:
        for n in (100, 300, 1000):
            for name, f in (("mlp", mlp), ("cnn", cnn)):
                mean, lo, hi = score(f, n)
                params = sum(p.numel() for p in f().parameters())
                print(f"N={n:5d} {name}: acc {mean:.3f} (min {lo:.3f}, max {hi:.3f}), params {params}, train img/s {throughput(f):.0f}", flush=True)
