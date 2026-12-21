# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Rows 4-7, second attempt: activations, normalization, skips and init scale on a deep toy net,
with a NO-TRAINING screen first and only ~30 candidates trained.

Fixes to stability_search.py (whose task turned out not to need depth):
  - Task needs nonlinearity: y = tent(tent(tent(s))), s = sigmoid(1.7 * <a, x>/|a|), an 8-piece
    sawtooth along a random direction in R^16. A linear model scores train MSE ~1.
  - Score = TRAIN MSE after training (can the deep net be optimized?), test MSE reported separately.
  - Init scale is searched: weights ~ N(0, gain^2 / fan_in), gain in {0.5, 1, sqrt(2), 2}.
  - Screen (milliseconds, no training) on one batch at init:
        fwd   = rms(last hidden) / rms(first hidden)
        grad  = |dL/dW_first block| / |dL/dW_last block|
        nonlin = share of the net's output variance a linear map of x cannot explain
    Pre-registered pass rule: 0.1 <= fwd <= 10, 0.1 <= grad <= 10, nonlin >= 0.2.
    Rank passers by |log fwd| + |log grad| (0 = perfectly preserved signal).

  uv run stability2.py screen            # screen all 4,320 candidates -> stability2_screen.json, prints the train list
  uv run stability2.py one <cfg>         # train one candidate (Modal sweep calls this)
  uv run stability2.py report <jsonl>    # compare screen and training
"""
import itertools, json, math, random, sys
import torch
from stability_search import ACTS, NORMS, norm, DEPTH, WIDTH, DIN, N, BATCH

STEPS = 2000
LRS = [0.003, 0.01, 0.03, 0.1, 0.3]
TEACHERS, SEEDS = 3, 2
GAINS = {"0.5": 0.5, "1": 1.0, "sqrt2": 2 ** 0.5, "2": 2.0}
SKIPS = ("off", "add", "scaled")


def make_data():
    g = torch.Generator().manual_seed(321)
    out = []
    for _ in range(TEACHERS):
        a = torch.randn(DIN, generator=g); a = a / a.norm()
        def f(x):
            s = torch.sigmoid(1.7 * x @ a)
            for _ in range(3):
                s = 1 - (2 * s - 1).abs()
            return s[:, None]
        x, xt = torch.randn(N, DIN, generator=g), torch.randn(2000, DIN, generator=g)
        y, yt = f(x), f(xt)
        mu, sd = y.mean(), y.std()
        out.append((x, (y - mu) / sd, xt, (yt - mu) / sd))
    return [torch.stack(z) for z in zip(*out)]


def build(cfg, R, base_seed):
    act_name, (center, scale, axis), skip, outnorm, gain = cfg
    act, gval = ACTS[act_name], GAINS[gain]
    def init(o, i, k):
        g = torch.Generator().manual_seed(base_seed * 1000 + k)
        return torch.randn(o, i, generator=g) * gval / i ** 0.5
    return act, (center, scale, axis), skip, outnorm, init


def forward(x, P, act, nm, skip, outnorm, keep=None):
    Win, Ws, bs, Wout = P
    h = act(torch.bmm(x, Win.transpose(1, 2)))
    if keep is not None:
        keep.append(h)
    for W, b in zip(Ws, bs):
        u = act(torch.bmm(norm(h, *nm), W.transpose(1, 2)) + b)
        h = u if skip == "off" else h + u if skip == "add" else h + u / DEPTH ** 0.5
        if keep is not None:
            keep.append(h)
    if outnorm:
        h = norm(h, *nm)
    return torch.bmm(h, Wout.transpose(1, 2))


def params(init, seeds):
    """One network per seed, stacked on the first axis."""
    st = lambda o, i, k: torch.stack([init(o, i, 100 * s + k) for s in seeds]).requires_grad_()
    Win = st(WIDTH, DIN, 0); Ws = [st(WIDTH, WIDTH, 1 + l) for l in range(DEPTH)]; Wout = st(1, WIDTH, 99)
    bs = [torch.zeros(len(seeds), 1, WIDTH, requires_grad=True) for _ in range(DEPTH)]
    return Win, Ws, bs, Wout


def screen_one(cfg, X, Y):
    act, nm, skip, outnorm, init = build(cfg, 2, 7)
    P = params(init, [0, 1])
    keep = []
    x = X[0][None, :BATCH].expand(2, -1, -1); y = Y[0][None, :BATCH].expand(2, -1, -1)
    out = forward(x, P, act, nm, skip, outnorm, keep)
    loss = (out - y).pow(2).mean()
    if not torch.isfinite(loss):
        return {"fwd": float("inf"), "grad": float("inf"), "nonlin": 0.0, "loss0": float("inf")}
    g = torch.autograd.grad(loss, [P[1][0], P[1][-1]], allow_unused=True)
    gn = [0.0 if q is None else q.norm().item() for q in g]
    rms = lambda h: h.pow(2).mean().sqrt().item()
    with torch.no_grad():  # nonlinearity of the function at init, on more points
        xx = X[0][None].expand(2, -1, -1)
        o = forward(xx, P, act, nm, skip, outnorm)[0, :, 0]
        A = torch.cat([X[0], torch.ones(N, 1)], 1)
        res = o - A @ torch.linalg.lstsq(A, o[:, None]).solution[:, 0]
        nonlin = (res.var() / (o.var() + 1e-12)).item() if o.var() > 1e-12 else 0.0
    return {"fwd": rms(keep[-1]) / (rms(keep[0]) + 1e-30), "grad": gn[0] / (gn[1] + 1e-30), "nonlin": nonlin, "loss0": loss.item()}


def passes(s):
    ok = lambda v: math.isfinite(v) and 0.1 <= v <= 10
    return ok(s["fwd"]) and ok(s["grad"]) and s["nonlin"] >= 0.2


def screen_score(s):
    return abs(math.log(s["fwd"])) + abs(math.log(s["grad"]))


def enc(cfg):
    a, (c, sc, ax), sk, o, g = cfg
    return f"{a},{c},{sc},{ax},{sk},{o},{g}"


def dec(sarg):
    a, c, sc, ax, sk, o, g = sarg.split(",")
    return (a, (int(c), sc, ax), sk, int(o), g)


def train_one(cfg):
    torch.set_num_threads(2)
    X, Y, Xt, Yt = make_data()
    act, nm, skip, outnorm, init = build(cfg, 0, 7)
    runs = list(itertools.product(range(TEACHERS), range(SEEDS), range(len(LRS))))
    R = len(runs)
    task = torch.tensor([r[0] for r in runs]); lr = torch.tensor([LRS[r[2]] for r in runs])
    P = params(init, [r[0] * 10 + r[1] for r in runs])  # same init across learning rates
    flat = [P[0], P[3]] + P[1] + P[2]
    alive = torch.ones(R, dtype=torch.bool)
    Xr, Yr = X[task], Y[task]
    g = torch.Generator().manual_seed(1)
    for step in range(STEPS):
        idx = torch.randint(0, N, (BATCH,), generator=g)
        loss = (forward(Xr[:, idx], P, act, nm, skip, outnorm) - Yr[:, idx]).pow(2).mean((1, 2))
        alive &= torch.isfinite(loss) & (loss < 1e6)
        if not alive.any():
            break
        grads = torch.autograd.grad(loss[alive].sum(), flat, allow_unused=True)
        with torch.no_grad():
            slr = (lr * alive)[:, None, None]
            for p, gr in zip(flat, grads):
                if gr is not None:
                    p -= slr * torch.nan_to_num(gr, nan=0.0, posinf=0.0, neginf=0.0)
    with torch.no_grad():
        inf = torch.tensor(float("inf"))
        tr = (forward(Xr, P, act, nm, skip, outnorm) - Yr).pow(2).mean((1, 2))
        te = (forward(Xt[task], P, act, nm, skip, outnorm) - Yt[task]).pow(2).mean((1, 2))
        tr = torch.where(alive & torch.isfinite(tr), tr, inf); te = torch.where(alive & torch.isfinite(te), te, inf)
    per = [tr[torch.tensor([r[2] == j for r in runs])].median().item() for j in range(len(LRS))]
    pte = [te[torch.tensor([r[2] == j for r in runs])].median().item() for j in range(len(LRS))]
    j = per.index(min(per))
    return {"cfg": enc(cfg), "train": per[j], "test": pte[j], "best_lr": LRS[j], "robust": sum(v < 0.5 for v in per), "per_lr": per}


if __name__ == "__main__":
    cmd = sys.argv[1]
    import os
    if os.environ.get("DEPTH") or (cmd == "one" and len(sys.argv) > 3):  # deeper variants: DEPTH=100 ... / one <cfg> 100
        DEPTH = int(sys.argv[3]) if cmd == "one" and len(sys.argv) > 3 else int(os.environ["DEPTH"])
    TAG = "" if DEPTH == 20 else f"_d{DEPTH}"
    if cmd == "screen":
        X, Y, _, _ = make_data()
        cfgs = [(a, n, s, o, g) for a in ACTS for n in NORMS for s in SKIPS for o in (0, 1) for g in GAINS
                if not (o and n[1] == "none" and not n[0])]  # outnorm needs a norm
        res = {enc(c): screen_one(c, X, Y) for c in cfgs}
        ok = sorted((k for k, v in res.items() if passes(v)), key=lambda k: screen_score(res[k]))
        fail = [k for k in res if not passes(res[k])]
        random.seed(0)
        top, ctrl = ok[:20], random.sample(fail, 10)
        json.dump({"screen": res, "top": top, "control": ctrl}, open(f"stability2_screen{TAG}.json", "w"))
        print(f"{len(cfgs)} candidates screened, {len(ok)} pass ({100 * len(ok) / len(cfgs):.0f}%)")
        from collections import Counter
        frac = lambda idx: {k: f"{sum(1 for c in ok if c.split(',')[idx] == k)}/{sum(1 for c in res if c.split(',')[idx] == k)}"
                            for k in sorted({c.split(',')[idx] for c in res})}
        print("pass counts by activation:", frac(0)); print("by scale stat:", frac(2)); print("by axis:", frac(3))
        print("by skip:", frac(4)); print("by gain:", frac(6))
        print("top 20 by screen:"); [print("  ", k, {a: round(b, 2) for a, b in res[k].items()}) for k in top]
        print("ARGS " + ";".join(f"one {k}" + (f" {DEPTH}" if TAG else "") for k in top + ctrl))
    elif cmd == "one":
        print("RESULT " + json.dumps(train_one(dec(sys.argv[2]))))
    elif cmd == "report":
        sc = json.load(open(f"stability2_screen{TAG}.json"))
        rows = {r["cfg"]: r for r in (json.loads(l[7:]) for l in open(sys.argv[2]) if l.startswith("RESULT "))}
        print("group    train MSE  test   lrs-ok  best-lr  candidate (act,center,scale,axis,skip,outnorm,gain)")
        for grp in ("top", "control"):
            for k in sorted((k for k in sc[grp] if k in rows), key=lambda k: rows[k]["train"]):
                r = rows[k]; print(f"{grp:8s} {r['train']:8.3f}  {r['test']:6.3f}   {r['robust']}      {r['best_lr']:<6}  {k}")
        for grp in ("top", "control"):
            v = [rows[k] for k in sc[grp] if k in rows]
            print(f"{grp}: {len(v)} trained, {sum(r['train'] < 0.5 for r in v)} reach train MSE < 0.5, "
                  f"median train MSE {sorted(min(r['train'], 9) for r in v)[len(v) // 2]:.3f}, mean lrs-ok {sum(r['robust'] for r in v) / len(v):.2f}")
