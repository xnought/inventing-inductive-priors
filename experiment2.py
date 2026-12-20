# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Experiment 2: Experiment 1's brute-force search, scored across many datasets.

Same grammar as experiment1.ipynb (two lines, ops @ + * -, variables x, w, b).
Changes:
  - fitness = mean final MSE over K lines with independent random slope and intercept
    (each dataset gets its own fresh w, b), so weight-reuse shortcuts like x*w+w fail
  - more SGD steps, so slow-but-correct programs are not penalized for convergence speed
  - a held-out set of K new lines checks that the winners generalize to the family
"""
from itertools import permutations
import torch
import torch.nn.functional as F

torch.manual_seed(0)
K, N, STEPS, LR = 16, 16, 500, 0.05
VARS, OPS = ["x", "w", "b"], ["@", "+", "*", "-"]


def combos(vs):
    return [f"{a}{o}{b}" for o in OPS for a, b in permutations(vs, 2)]


PROGRAMS = [(p1, p2) for p1 in combos(VARS) for p2 in combos(VARS + ["op1"])]


def make_family(k):
    x = torch.linspace(-2, 2, N).reshape(1, N, 1).expand(k, N, 1)
    slope = torch.empty(k, 1, 1).uniform_(-3, 3)
    icpt = torch.empty(k, 1, 1).uniform_(-3, 3)
    return x, slope * x + icpt


def fit(prog, x, y):
    k = x.shape[0]
    w = torch.zeros(k, 1, 1, requires_grad=True)
    b = torch.zeros(k, 1, 1, requires_grad=True)
    opt = torch.optim.SGD([w, b], LR)
    for _ in range(STEPS):
        env = {"x": x, "w": w, "b": b}
        env["op1"] = eval(prog[0], {}, env)
        pred = eval(prog[1], {}, env)
        if pred.shape != y.shape:
            raise ValueError("bad shape")
        loss = F.mse_loss(pred, y, reduction="none").mean(dim=(1, 2))  # per dataset
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        if not torch.isfinite(loss).all():
            return float("inf")
    return loss.mean().item()


def search(x, y):
    out = []
    for p in PROGRAMS:
        try:
            out.append((fit(p, x, y), p))
        except Exception:
            pass
    return sorted(out)


if __name__ == "__main__":
    xt, yt = make_family(K)
    train = search(xt, yt)
    print(f"{len(train)} of {len(PROGRAMS)} programs valid")
    xh, yh = make_family(K)
    print("\nTop 15 by mean loss over", K, "random lines (held-out loss in brackets):")
    for loss, p in train[:15]:
        print(f"  {loss:.2e}  [{fit(p, xh, yh):.2e}]  op1={p[0]:6s} op2={p[1]}")
    zero = [p for l, p in train if l < 1e-4]
    print(f"\n{len(zero)} programs reach loss < 1e-4:", zero)
    # Experiment 1's shortcut winners, for comparison
    for p in [("x@w", "w+op1"), ("x+w", "x+op1"), ("x@w", "op1+b")]:
        print("check", p, f"{dict((q, l) for l, q in train).get(p, 'invalid'):.3g}")
