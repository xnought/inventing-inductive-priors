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
from torchvision import datasets as tvd

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
S, SHIFT = 14, 3
DATA = "/Users/donny/research/data"


def _tensor(d):
    x = torch.as_tensor(d.data).float().div(255)
    if x.ndim == 4:  # CIFAR: N x 32 x 32 x 3 -> grayscale
        x = x.mean(-1)
    y = torch.as_tensor(d.targets)
    return x.unsqueeze(1), y


def load(train, name="mnist"):
    """Each dataset becomes 10-way, 14x14 grayscale, values in [0, 1]."""
    if name == "mnist":
        d = tvd.MNIST(DATA, train=train, download=True)
    elif name == "fashion":
        d = tvd.FashionMNIST(DATA, train=train, download=True)
    elif name == "kmnist":
        d = tvd.KMNIST(DATA, train=train, download=True)
    elif name == "letters":  # EMNIST letters a-j only; stored transposed
        d = tvd.EMNIST(DATA, split="letters", train=train, download=True)
    elif name == "cifar":
        d = tvd.CIFAR10(DATA, train=train, download=True)
    x, y = _tensor(d)
    if name == "letters":
        x = x.transpose(2, 3)
        keep = (y >= 1) & (y <= 10)
        x, y = x[keep], y[keep] - 1
    x = F.interpolate(x, size=(S, S), mode="area")
    return x, y


SEARCH_SETS = ["mnist", "fashion", "kmnist", "letters"]  # what the search optimizes
HELDOUT_SETS = ["cifar"]  # never shown to the search; final generalization check
_CACHE = {}


def data(name):
    if name not in _CACHE:
        _CACHE[name] = (load(True, name), load(False, name))
    return _CACHE[name]


def shift(x, g=None):
    """Random circular-free shift: pad then crop at a random offset per image."""
    n, dev = x.shape[0], x.device
    xp = F.pad(x, (SHIFT,) * 4)
    i = torch.randint(0, 2 * SHIFT + 1, (n,), generator=g).to(dev)
    j = torch.randint(0, 2 * SHIFT + 1, (n,), generator=g).to(dev)
    ar = torch.arange(S, device=dev)
    rows = (i[:, None] + ar)[:, :, None]
    cols = (j[:, None] + ar)[:, None, :]
    return xp[torch.arange(n, device=dev)[:, None, None], 0, rows, cols].unsqueeze(1)


(XTR, YTR), (XTE, YTE) = data("mnist")  # kept for learn_sharing*.py


def episode(n, seed, name="mnist"):
    (XTR, YTR), (XTE, YTE) = data(name)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(XTR), generator=g)[:n]
    tidx = torch.randperm(len(XTE), generator=g)[:2000]
    return (XTR[idx], YTR[idx]), (shift(XTE[tidx], g), YTE[tidx])


def train_eval(make_model, n, seed, steps=2000, lr=2e-3, name="mnist"):
    torch.manual_seed(seed)
    (x, y), (xt, yt) = episode(n, seed, name)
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


def _sync():
    if DEV == "mps":
        torch.mps.synchronize()
    elif DEV == "cuda":
        torch.cuda.synchronize()


def flops_per_step(make_model, batch):
    from torch.utils.flop_counter import FlopCounterMode
    m = make_model()
    xb, yb = torch.randn(batch, 1, S, S), torch.randint(0, 10, (batch,))
    with FlopCounterMode(display=False) as fc:
        F.cross_entropy(m(xb), yb).backward()
    return fc.get_total_flops()


def train_eval_timed(make_model, n, seed, budget_s=15.0, batch=256, lr=2e-3, name="mnist"):
    """Hardware-aware: train for a fixed WALL-CLOCK budget, so faster models get more steps."""
    import math, time
    torch.manual_seed(seed)
    (x, y), (xt, yt) = episode(n, seed, name)
    x, y = x.to(DEV), y.to(DEV)
    m = make_model().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    _sync(); t0 = time.perf_counter(); steps, frac = 0, 0.0
    while frac < 1.0:
        # warmup 5%, then cosine decay, driven by elapsed time instead of step count
        opt.param_groups[0]["lr"] = lr * (frac / 0.05 if frac < 0.05 else 0.5 * (1 + math.cos(math.pi * (frac - 0.05) / 0.95)))
        b = torch.randint(0, n, (batch,), device=DEV)
        loss = F.cross_entropy(m(shift(x[b])), y[b])
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        if steps % 10 == 0:
            _sync(); frac = (time.perf_counter() - t0) / budget_s
    m.eval()
    with torch.no_grad():
        acc = (m(xt.to(DEV)).argmax(1).cpu() == yt).float().mean().item()
    return acc, steps


def score_family_timed(make_model, n, names, seeds=(0, 1), budget_s=15.0, batch=256):
    per, steps = {}, []
    for name in names:
        r = [train_eval_timed(make_model, n, s, budget_s, batch, name=name) for s in seeds]
        per[name] = round(sum(a for a, _ in r) / len(r), 4)
        steps += [st for _, st in r]
    mean_steps = sum(steps) / len(steps)
    gflops = flops_per_step(make_model, batch) * mean_steps / budget_s / 1e9
    return sum(per.values()) / len(per), per, round(mean_steps), round(gflops, 1)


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


def score(make_model, n, seeds=(0, 1, 2), name="mnist"):
    accs = [train_eval(make_model, n, s, name=name)[0] for s in seeds]
    return sum(accs) / len(accs), min(accs), max(accs)


def score_family(make_model, n, names, seeds=(0, 1)):
    """Mean accuracy over a family of datasets, plus the per-dataset breakdown."""
    per = {name: round(score(make_model, n, seeds, name)[0], 4) for name in names}
    return sum(per.values()) / len(per), per


if __name__ == "__main__":
    if sys.argv[1:2] == ["timed"]:  # uv run prior_bench.py timed cand1.py cand2.py ...
        import importlib.util
        for path in sys.argv[2:]:
            spec = importlib.util.spec_from_file_location("c", path); mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mean, per, steps, gf = score_family_timed(mod.make_model, 100, SEARCH_SETS)
            held = score_family_timed(mod.make_model, 100, HELDOUT_SETS)[0]
            print(f"{path}: acc100@15s {mean:.3f} heldout {held:.3f} steps {steps} achieved {gf} GFLOP/s {per}", flush=True)
    if sys.argv[1:] == ["baselines"]:
        for n in (100, 300, 1000):
            for name, f in (("mlp", mlp), ("cnn", cnn)):
                mean, lo, hi = score(f, n)
                params = sum(p.numel() for p in f().parameters())
                print(f"N={n:5d} {name}: acc {mean:.3f} (min {lo:.3f}, max {hi:.3f}), params {params}, train img/s {throughput(f):.0f}", flush=True)
