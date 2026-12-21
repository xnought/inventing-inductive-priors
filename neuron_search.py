# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Experiment 2 of the toy track: reinvent the neuron.

Task family: "hinge" curves  y = a * max(s * (x - t), 0) + c  with random a, t, c and direction s.
Each task gives N = 24 points; a candidate is fit to each task separately and scored on a dense
held-out grid, averaged over tasks (and over a second, wider held-out family).

Candidates: every expression tree with up to 5 operations over x and fresh weights, using
  +   *   relu(u) = max(u, 0)
The answer, a neuron  w3 * relu(w1 * x + w2) + w4,  is not given; it is one tree among thousands.
Search is on the QUOTIENT: trees are simplified (w+w -> w, w*w' -> w, commutativity) and deduplicated
first, and trees without relu are polynomials, which lens E rules out without fitting (we still fit
the smallest ones as a control).
"""
import itertools, math, sys, time
import torch

torch.manual_seed(0)
MAX_OPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
N, K, RESTARTS = 24, 8, 12


# ---------- trees ----------
# a tree is "x", "w", ("+", a, b), ("*", a, b) or ("relu", a)
def simplify(t):
    if isinstance(t, str):
        return t
    if t[0] == "relu":
        a = simplify(t[1])
        if a == "w":
            return "w"  # relu(w) is just a (non-negative) constant: never more expressive than w
        if isinstance(a, tuple) and a[0] == "relu":
            return a  # relu(relu(u)) = relu(u)
        return ("relu", a)
    a, b = simplify(t[1]), simplify(t[2])
    if a == "w" and b == "w":
        return "w"  # w + w' and w * w' are one free constant
    if repr(a) > repr(b):
        a, b = b, a
    # (u + w) + w' -> u + w   and   (u * w) * w' -> u * w
    for u, v in ((a, b), (b, a)):
        if v == "w" and isinstance(u, tuple) and u[0] == t[0] and "w" in u[1:]:
            return u
    return (t[0], a, b)


def size(t):
    return 0 if isinstance(t, str) else 1 + sum(size(c) for c in t[1:])


def enumerate_trees(max_ops):
    by_size = {0: {"x", "w"}}
    for s in range(1, max_ops + 1):
        new = set()
        for a in by_size[s - 1]:
            new.add(("relu", a))
        for sa in range(s):
            for a in by_size[sa]:
                for b in by_size[s - 1 - sa]:
                    new.add(("+", a, b)); new.add(("*", a, b))
        by_size[s] = new
    raw = sum(len(v) for v in by_size.values())
    canon = {}
    for s in sorted(by_size):
        for t in by_size[s]:
            c = simplify(t)
            while True:  # simplify to a fixed point
                c2 = simplify(c)
                if c2 == c:
                    break
                c = c2
            if has(c, "x"):
                canon.setdefault(c, size(c))
    return raw, canon


def has(t, leaf):
    return t == leaf if isinstance(t, str) else any(has(c, leaf) for c in t[1:])


def has_relu(t):
    return False if isinstance(t, str) else t[0] == "relu" or any(has_relu(c) for c in t[1:])


def n_weights(t):
    return (t == "w") if isinstance(t, str) else sum(n_weights(c) for c in t[1:])


def show(t, counter=None):
    counter = counter if counter is not None else itertools.count(1)
    if t == "x":
        return "x"
    if t == "w":
        return f"w{next(counter)}"
    if t[0] == "relu":
        return f"relu({show(t[1], counter)})"
    return f"({show(t[1], counter)} {t[0]} {show(t[2], counter)})"


def evaluate(t, x, W, counter):
    """x: (1, 1, n); W: (tasks, restarts, n_weights). Weights are consumed in the order show() prints them."""
    if t == "x":
        return x
    if t == "w":
        return W[..., next(counter)].unsqueeze(-1)
    if t[0] == "relu":
        return torch.relu(evaluate(t[1], x, W, counter))
    a = evaluate(t[1], x, W, counter); b = evaluate(t[2], x, W, counter)
    return a + b if t[0] == "+" else a * b


# ---------- tasks ----------
def hinge_tasks(k, t_range):
    a = torch.empty(k).uniform_(0.5, 2) * torch.where(torch.rand(k) < 0.5, -1.0, 1.0)
    s = torch.where(torch.rand(k) < 0.5, -1.0, 1.0)
    t = torch.empty(k).uniform_(-t_range, t_range)
    c = torch.empty(k).uniform_(-1, 1)
    return lambda x: a[:, None] * torch.relu(s[:, None] * (x[None, :] - t[:, None])) + c[:, None]


def fit(t, f, steps, restarts=RESTARTS):
    nw = int(n_weights(t))
    xtr = torch.linspace(-2, 2, N); xte = torch.linspace(-2, 2, 201)
    ytr, yte = f(xtr), f(xte)
    W = torch.randn(K, restarts, max(nw, 1), requires_grad=True)
    opt = torch.optim.Adam([W], 0.05)
    for i in range(steps if nw else 0):
        pred = evaluate(t, xtr.view(1, 1, -1), W, itertools.count()).expand(K, restarts, N)
        loss = ((pred - ytr[:, None, :]) ** 2).mean(-1)
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        tr = ((evaluate(t, xtr.view(1, 1, -1), W, itertools.count()).expand(K, restarts, N) - ytr[:, None]) ** 2).mean(-1)
        te = ((evaluate(t, xte.view(1, 1, -1), W, itertools.count()).expand(K, restarts, 201) - yte[:, None]) ** 2).mean(-1)
        tr = torch.nan_to_num(tr, nan=1e9, posinf=1e9)
        best = tr.argmin(1)  # pick the restart by TRAIN loss, report its TEST loss
        return te[torch.arange(K), best].mean().item()


if __name__ == "__main__":
    t0 = time.time()
    raw, canon = enumerate_trees(MAX_OPS)
    trees = sorted(canon, key=lambda t: (canon[t], repr(t)))
    with_relu = [t for t in trees if has_relu(t)]
    poly = [t for t in trees if not has_relu(t)]
    print(f"{raw} syntactic trees with <= {MAX_OPS} ops -> {len(trees)} after simplification "
          f"({len(poly)} polynomials ruled out by lens E, {len(with_relu)} to score)")

    search, heldout = hinge_tasks(K, 1.0), hinge_tasks(K, 1.5)
    # control: the smallest polynomials really cannot fit
    ctrl = sorted((fit(t, search, 300), show(t)) for t in poly[:12])
    print(f"control, best of 12 smallest polynomials: test MSE {ctrl[0][0]:.3f}  {ctrl[0][1]}")

    # successive halving on the relu trees
    stage = [(fit(t, search, 150, 6), t) for t in with_relu]
    stage.sort(key=lambda r: r[0])
    keep = [t for _, t in stage[: max(30, len(stage) // 10)]]
    final = sorted(((fit(t, search, 1500), canon[t], t) for t in keep), key=lambda r: (round(r[0], 4), r[1]))
    print(f"\ntop candidates after full fit (test MSE on search family; ops; held-out family MSE):")
    for mse, ops, t in final[:12]:
        print(f"  {mse:.5f}  ops {ops}  heldout {fit(t, heldout, 1500):.5f}   {show(t)}")
    solved = [(ops, show(t)) for mse, ops, t in final if mse < 1e-3]
    if solved:
        m = min(o for o, _ in solved)
        print(f"\nsmallest programs that solve the family (MSE < 1e-3), {m} ops:")
        for o, s in solved:
            if o == m:
                print("  ", s)
    print(f"\ntotal {time.time() - t0:.0f}s")
