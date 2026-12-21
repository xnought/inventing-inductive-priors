# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Scorecard row 8: do momentum and Adam come out of an update-rule search on toy problems?

An update rule is  x <- x - lr * num / den  with per-coordinate state:
    m = running average of the gradient g        (rate b1)
    v = running average of g*g                   (rate b2)
  num in {g, m, sign(g), sign(m)}
  den in {1, sqrt(v), v, |g|}
  b1 in {0.5, 0.9, 0.99} (when m is used), b2 in {0.9, 0.99, 0.999} (when v is used)
  bias correction of the running averages: off / on
Named members of this space: SGD (g/1), momentum (m/1), signSGD, RMSprop (g/sqrt(v)), Adam (m/sqrt(v), corrected).

Tasks, 300 steps each, score = log10(final loss / initial loss) at the best of 9 learning rates:
  search family   A rotated ill-conditioned quadratic (condition 1e3)
                  B axis-aligned badly scaled quadratic (condition 1e4)
                  C problem A with noisy gradients
  held-out family D Rosenbrock in 10 dimensions
                  E tiny tanh network regression with badly scaled inputs
A rule's score is its mean over the search family; held-out is reported, not used for ranking.
"""
import itertools
import numpy as np

rng = np.random.default_rng(0)
LRS = np.logspace(-4, 0, 9)
STEPS, EPS = 300, 1e-8


# ---------- tasks: each returns (x0, loss(x), grad(x)) for x of shape (n_lr, dim) ----------
def quad(D, Q=None, noise=0.0):
    d = len(D)
    Q = np.eye(d) if Q is None else Q
    H = Q.T @ np.diag(D) @ Q
    x0 = np.ones(d) @ Q  # same starting point in the eigenbasis whatever the rotation
    loss = lambda x: 0.5 * np.einsum("ni,ij,nj->n", x, H, x)
    grad = lambda x: x @ H + noise * rng.normal(size=x.shape)
    return x0, loss, grad


def rosenbrock(d=10):
    loss = lambda x: (100 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1 - x[:, :-1]) ** 2).sum(1)
    def grad(x):
        g = np.zeros_like(x)
        g[:, :-1] = -400 * x[:, :-1] * (x[:, 1:] - x[:, :-1] ** 2) - 2 * (1 - x[:, :-1])
        g[:, 1:] += 200 * (x[:, 1:] - x[:, :-1] ** 2)
        return g
    return np.zeros(d), loss, grad


def tiny_net(n=64, din=6, hid=8):
    r = np.random.default_rng(5)
    X = r.normal(size=(n, din)) * np.logspace(-1.5, 1.5, din)  # badly scaled inputs
    w_true = r.normal(size=din) / np.logspace(-1.5, 1.5, din)
    y = np.tanh(X @ w_true)
    x0 = r.normal(size=din * hid + hid) * 0.3
    def unpack(x):
        return x[:, : din * hid].reshape(-1, din, hid), x[:, din * hid:]
    def loss(x):
        W, a = unpack(x)
        return ((np.einsum("nh,knh->kn", a, np.tanh(np.einsum("kd,ndh->knh", X, W))) - y[:, None]) ** 2).mean(0)
    def grad(x):
        W, a = unpack(x)
        hpre = np.einsum("kd,ndh->knh", X, W); h = np.tanh(hpre)
        err = 2 * (np.einsum("nh,knh->kn", a, h) - y[:, None]) / n
        ga = np.einsum("kn,knh->nh", err, h)
        gW = np.einsum("kd,knh->ndh", X, err[:, :, None] * a[None] * (1 - h ** 2))
        return np.concatenate([gW.reshape(len(x), -1), ga], 1)
    return x0, loss, grad


d = 20
Qrot = np.linalg.qr(rng.normal(size=(d, d)))[0]
SEARCH = {"A rotated quadratic": quad(np.logspace(0, 3, d), Qrot),
          "B scaled quadratic": quad(np.logspace(-2, 2, d)),
          "C noisy rotated": quad(np.logspace(0, 3, d), Qrot, noise=1.0)}
HELDOUT = {"D rosenbrock": rosenbrock(), "E tiny net": tiny_net()}


# ---------- update rules ----------
def run(rule, task):
    num, den, b1, b2, corr = rule
    x0, loss, grad = task
    x = np.tile(x0, (len(LRS), 1)).astype(float)
    m, v = np.zeros_like(x), np.zeros_like(x)
    l0 = loss(x)[0]
    alive = np.ones(len(LRS), bool)
    for t in range(1, STEPS + 1):
        g = grad(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t) if corr else m
        vh = v / (1 - b2 ** t) if corr else v
        n_ = {"g": g, "m": mh, "sign(g)": np.sign(g), "sign(m)": np.sign(mh)}[num]
        d_ = {"1": 1.0, "sqrt(v)": np.sqrt(vh) + EPS, "v": vh + EPS, "|g|": np.abs(g) + EPS}[den]
        x = x - LRS[:, None] * n_ / d_
        bad = ~np.isfinite(x).all(1) | (np.abs(x).max(1) > 1e8)
        alive &= ~bad
        x[bad] = 0.0
    lf = np.where(alive, loss(x), np.inf)
    lf = np.where(np.isfinite(lf), lf, np.inf)
    red = np.log10(np.maximum(lf, 1e-30) / l0)
    return float(red.min()), float(LRS[red.argmin()]), int((red < red.min() + 1).sum())  # best, its lr, lrs within 10x of best


def rules():
    out = []
    for num, den in itertools.product(["g", "m", "sign(g)", "sign(m)"], ["1", "sqrt(v)", "v", "|g|"]):
        if num.startswith("sign") and den == "|g|":
            continue  # sign/|g| is ill-posed
        b1s = [0.5, 0.9, 0.99] if "m" in num else [0.0]
        b2s = [0.9, 0.99, 0.999] if "v" in den else [0.0]
        corrs = [0, 1] if ("m" in num or "v" in den) else [0]
        out += [(num, den, b1, b2, c) for b1 in b1s for b2 in b2s for c in corrs]
    return out


def name(r):
    num, den, b1, b2, c = r
    known = {("g", "1"): "SGD", ("m", "1"): "momentum", ("sign(g)", "1"): "signSGD", ("g", "sqrt(v)"): "RMSprop",
             ("m", "sqrt(v)"): "Adam" if c else "Adam, no correction", ("g", "|g|"): "signSGD (as g/|g|)"}
    s = f"{num}/{den}" + (f" b1={b1}" if "m" in num else "") + (f" b2={b2}" if "v" in den else "") + (" corrected" if c else "")
    return s, known.get((num, den), "")


if __name__ == "__main__":
    R = rules()
    res = []
    for r in R:
        s = {k: run(r, t) for k, t in SEARCH.items()}
        h = {k: run(r, t) for k, t in HELDOUT.items()}
        res.append((np.mean([v[0] for v in s.values()]), r, s, h))
    res.sort(key=lambda z: z[0])
    print(f"{len(R)} update rules, {STEPS} steps; numbers are log10(final/initial loss), lower is better")
    print("rank  mean   A-rot  B-scal C-noise | held D-rosen E-net | lrs-ok(A,B,C) | rule")
    def row(i, z):
        m, r, s, h = z; a, b, c = [s[k] for k in SEARCH]; dd, e = [h[k] for k in HELDOUT]
        nm, kn = name(r)
        print(f"{i:4d} {m:6.2f}  {a[0]:6.2f} {b[0]:6.2f} {c[0]:6.2f} |    {dd[0]:6.2f} {e[0]:6.2f}   |   {a[2]},{b[2]},{c[2]}     | {nm}  {('<- ' + kn) if kn else ''}")
    for i, z in enumerate(res[:12], 1):
        row(i, z)
    print("...")
    seen = set()
    for i, z in enumerate(res, 1):  # best representative of each named family
        kn = name(z[1])[1]
        if kn and kn not in seen:
            seen.add(kn); row(i, z)
    # which structural choices matter: best search-family score by numerator and denominator
    print("\nbest mean score by structure (numerator / denominator):")
    for den in ["1", "sqrt(v)", "v", "|g|"]:
        print("  den", f"{den:8s}", {num: round(min((z[0] for z in res if z[1][0] == num and z[1][1] == den), default=float('nan')), 2) for num in ["g", "m", "sign(g)", "sign(m)"]})
    top = [z for z in res[:10]]
    print("\nheld-out check: rank correlation between search-family score and held-out mean over all rules:",
          round(float(np.corrcoef(np.argsort(np.argsort([z[0] for z in res])),
                                  np.argsort(np.argsort([np.mean([v[0] for v in z[3].values()]) for z in res])))[0, 1]), 2))
