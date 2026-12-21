# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Ladder rung 4: do training-stability priors (activations, normalization, skip connections)
come out of a search on long toy training runs?

Fixed problem: a DEEP, narrow student (20 blocks, width 32) regresses random teacher functions on
R^16 from N = 512 fixed samples. Training is plain SGD (no momentum, no Adam: the optimizer would
itself be a stability prior), 4,000 steps, batch 128, at 5 learning rates. Init is always
N(0, 1/fan_in). Each candidate block is trained on 3 teachers x 2 seeds x 5 learning rates = 30
runs, batched into one tensor program.

A block is  h <- [h +] act(W @ norm(h) + b)  with three searched parts:
  act     one of 12 small formulas over x, max, min, exp, tanh, sin, *
  norm    z = (h - c * mean(h)) / scale(h), c in {0, 1}, scale in {1, rms, mean|.|, max|.|},
          statistics taken over features or over the batch  (15 combinations)
  skip    off / add (h + u) / scaled (h + u / sqrt(depth))
  outnorm apply the same norm once more before the linear readout (off / on)
Nothing is named: LayerNorm is (c=1, rms, features), RMSNorm (c=0, rms, features), BatchNorm
(c=1, rms, batch).

Score per candidate: best median test MSE over learning rates (predicting the mean scores 1.0),
and how many of the 5 learning rates train at all (median test MSE < 0.5) = robustness.

  uv run stability_search.py            # both stages, ~6 worker processes
"""
import itertools, json, math, sys, time
from multiprocessing import Pool
import torch

DEPTH, WIDTH, DIN, N, BATCH, STEPS = 20, 32, 16, 512, 128, 4000
LRS = [0.003, 0.01, 0.03, 0.1, 0.3]
TEACHERS, SEEDS = 3, 2

ACTS = {
    "identity": lambda x: x,
    "relu": lambda x: torch.clamp(x, min=0),                       # max(x, 0)
    "leaky": lambda x: torch.maximum(x, 0.1 * x),                  # max(x, 0.1x)
    "abs": lambda x: x.abs(),                                      # max(x, -x)
    "square": lambda x: x * x,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "sin": torch.sin,
    "hardtanh": lambda x: torch.clamp(x, -1, 1),                   # min(max(x, -1), 1)
    "elu": lambda x: torch.clamp(x, min=0) + torch.clamp(torch.exp(torch.clamp(x, max=0)) - 1, max=0),
    "swish": lambda x: x * torch.sigmoid(x),
    "softplus": lambda x: torch.nn.functional.softplus(x),
}
SCALES = ["none", "rms", "meanabs", "maxabs"]
NORMS = [(0, "none", "-")] + [(1, "none", ax) for ax in ("feat", "batch")] + \
        [(c, s, ax) for s in SCALES[1:] for c in (0, 1) for ax in ("feat", "batch")]


def norm(h, center, scale, axis):
    dim = -1 if axis == "feat" else 1
    if center:
        h = h - h.mean(dim, keepdim=True)
    if scale == "rms":
        h = h / (h.pow(2).mean(dim, keepdim=True) + 1e-5).sqrt()
    elif scale == "meanabs":
        h = h / (h.abs().mean(dim, keepdim=True) + 1e-5)
    elif scale == "maxabs":
        h = h / (h.abs().amax(dim, keepdim=True) + 1e-5)
    return h


def make_data():
    g = torch.Generator().manual_seed(123)
    Xs, Ys, Xt, Yt = [], [], [], []
    for _ in range(TEACHERS):
        A = torch.randn(DIN, 24, generator=g) / DIN ** 0.5
        B = torch.randn(24, 24, generator=g) / 24 ** 0.5
        c = torch.randn(24, 1, generator=g) / 24 ** 0.5
        f = lambda x: torch.tanh(torch.tanh(x @ A * 2) @ B * 2) @ c
        x, xt = torch.randn(N, DIN, generator=g), torch.randn(2000, DIN, generator=g)
        y, yt = f(x), f(xt)
        mu, sd = y.mean(), y.std()
        Xs.append(x); Ys.append((y - mu) / sd); Xt.append(xt); Yt.append((yt - mu) / sd)
    return torch.stack(Xs), torch.stack(Ys), torch.stack(Xt), torch.stack(Yt)


def run_candidate(cfg):
    act_name, (center, scale, axis), skip, outnorm = cfg
    torch.set_num_threads(1)
    act = ACTS[act_name]
    Xs, Ys, Xt, Yt = make_data()
    runs = list(itertools.product(range(TEACHERS), range(SEEDS), range(len(LRS))))
    R = len(runs)
    task = torch.tensor([r[0] for r in runs])
    lr = torch.tensor([LRS[r[2]] for r in runs])
    torch.manual_seed(0)
    # same init for the same (teacher, seed) across learning rates
    def init(o, i):
        base = {}
        out = torch.empty(R, o, i)
        for k, (t, s, _) in enumerate(runs):
            if (t, s) not in base:
                base[(t, s)] = torch.randn(o, i) / i ** 0.5
            out[k] = base[(t, s)]
        return out.requires_grad_()
    Win = init(WIDTH, DIN); Ws = [init(WIDTH, WIDTH) for _ in range(DEPTH)]; Wout = init(1, WIDTH)
    bs = [torch.zeros(R, 1, WIDTH, requires_grad=True) for _ in range(DEPTH)]
    params = [Win, Wout] + Ws + bs

    def forward(x):  # x: (R, B, DIN)
        h = act(torch.bmm(x, Win.transpose(1, 2)))
        for W, b in zip(Ws, bs):
            u = act(torch.bmm(norm(h, center, scale, axis), W.transpose(1, 2)) + b)
            h = u if skip == "off" else h + u if skip == "add" else h + u / DEPTH ** 0.5
        if outnorm:
            h = norm(h, center, scale, axis)
        return torch.bmm(h, Wout.transpose(1, 2))

    alive = torch.ones(R, dtype=torch.bool)
    Xr, Yr = Xs[task], Ys[task]
    g = torch.Generator().manual_seed(1)
    for step in range(STEPS):
        idx = torch.randint(0, N, (BATCH,), generator=g)
        loss = (forward(Xr[:, idx]) - Yr[:, idx]).pow(2).mean((1, 2))
        alive &= torch.isfinite(loss) & (loss < 1e6)
        grads = torch.autograd.grad(loss[alive].sum() if alive.any() else loss.sum() * 0, params, allow_unused=True)
        with torch.no_grad():
            step_lr = (lr * alive)[:, None, None]
            for p, gr in zip(params, grads):
                if gr is not None:
                    p -= step_lr * torch.nan_to_num(gr, nan=0.0, posinf=0.0, neginf=0.0)
        if not alive.any():
            break
    with torch.no_grad():
        te = (forward(Xt[task]) - Yt[task]).pow(2).mean((1, 2))
        tr = (forward(Xr) - Yr).pow(2).mean((1, 2))
        te = torch.where(alive & torch.isfinite(te), te, torch.tensor(float("inf")))
        tr = torch.where(alive & torch.isfinite(tr), tr, torch.tensor(float("inf")))
    per_lr, per_lr_tr = [], []
    for j in range(len(LRS)):
        m = torch.tensor([r[2] == j for r in runs])
        per_lr.append(te[m].median().item()); per_lr_tr.append(tr[m].median().item())
    best = min(per_lr)
    return {"act": act_name, "center": center, "scale": scale, "axis": axis, "skip": skip, "outnorm": int(outnorm),
            "best_test": best, "best_lr": LRS[per_lr.index(best)], "train_at_best": per_lr_tr[per_lr.index(best)],
            "robust": sum(v < 0.5 for v in per_lr), "per_lr": per_lr, "diverged": int((~alive).sum())}


def norm_name(r):
    if r["scale"] == "none" and not r["center"]:
        return "none"
    return f"{'center+' if r['center'] else ''}{r['scale'] if r['scale'] != 'none' else 'only'}/{r['axis']}"


def table(rows, title, top=None):
    rows = sorted(rows, key=lambda r: (r["best_test"], -r["robust"]))
    print(f"\n{title}\n  test MSE  train   lrs-ok/5  best-lr  act        norm                 skip    outnorm")
    for r in rows[:top]:
        print(f"  {r['best_test']:7.3f}  {r['train_at_best']:6.3f}    {r['robust']}       {r['best_lr']:<6}  {r['act']:9s}  {norm_name(r):20s} {r['skip']:7s} {'yes' if r['outnorm'] else 'no'}")
    return rows


def enc(cfg):
    a, (c, sc, ax), sk, o = cfg
    return f"one {a},{c},{sc},{ax},{sk},{o}"


def marginals(allr, r1):
    def marg(key, fn=lambda r, k: r[k]):
        d = {}
        for r in allr:
            d.setdefault(fn(r, key), []).append((r["robust"], min(r["best_test"], 2.0)))
        return {k: (round(sum(a for a, _ in v) / len(v), 2), round(sum(b for _, b in v) / len(v), 3), len(v)) for k, v in d.items()}
    print("\nmarginals (mean learning rates that train out of 5, mean best test MSE capped at 2, count):")
    print("  skip:", marg("skip"))
    print("  outnorm (normed candidates only):", marg("outnorm", lambda r, k: r[k] if norm_name(r) != "none" else "n/a"))
    print("  norm:", dict(sorted(marg("norm", lambda r, k: norm_name(r)).items(), key=lambda kv: -kv[1][0])))
    acts = sorted({r["act"] for r in r1})
    print("  act (stage 1):", dict(sorted({a: marg("act")[a][:2] for a in acts}.items(), key=lambda kv: -kv[1][0])))


LN = (1, "rms", "feat")
SK = ("off", "add", "scaled")

if __name__ == "__main__":
    # one <act,center,scale,axis,skip,outnorm>   run one candidate, print RESULT json (used by the Modal sweep)
    # cfgs1 | cfgs2 act1,act2,act3               print the ";"-separated argument list for a stage
    # report results.jsonl                       tables and marginals
    cmd = sys.argv[1]
    if cmd == "one":
        a, c, sc, ax, sk, o = sys.argv[2].split(",")
        print("RESULT " + json.dumps(run_candidate((a, (int(c), sc, ax), sk, int(o)))))
    elif cmd == "cfgs1":
        st = [(a, (0, "none", "-"), s, 0) for a in ACTS for s in SK] + [(a, LN, s, o) for a in ACTS for s in SK for o in (0, 1)]
        print(";".join(enc(c) for c in st))
    elif cmd == "cfgs2":
        st = [(a, n, s, o) for a in sys.argv[2].split(",") for n in NORMS[1:] for s in SK for o in (0, 1) if n != LN]
        print(";".join(enc(c) for c in st))
    elif cmd == "report":
        rows = [json.loads(l[7:]) for l in open(sys.argv[2]) if l.startswith("RESULT ")]
        r = table(rows, f"{len(rows)} candidates, best 40 by test MSE", top=40)
        marginals(rows, rows)
        seen = []
        for x in r:
            if x["act"] not in seen:
                seen.append(x["act"])
        print("\nactivations by best configuration:", seen)
