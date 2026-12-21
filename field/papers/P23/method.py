"""P23. Empirical Wiener filtering of shared operators and hinges."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location(
    "sym", Path(__file__).resolve().parents[2] / "canon/symmetry_v1/method.py")
sym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sym)


def operators(support):
    maps, residual, df = [], 0., 0
    for x, y in support:
        w, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        maps.append(w)
        residual += np.sum((y - x @ w)**2)
        df += (len(x) - rank) * y.shape[1]
    return np.array(maps) / np.sqrt(len(maps)), residual / max(df, 1)


def filters(prior, x, y, q, shrink):
    maps, noise = prior
    a = (x @ maps).reshape(len(maps), -1).T
    if shrink:
        a = np.vstack([a, np.sqrt(noise) * np.eye(len(maps))])
    b = np.pad(y.ravel(), (0, len(a) - y.size))
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    yield q @ np.einsum('i,ijk->jk', coef, maps)
    yield q @ np.linalg.lstsq(x, y, rcond=None)[0]


def hinges(support):
    residuals = []
    for x, y in support:
        i = x.ravel().argsort()
        h = np.diff(x.ravel()[i])
        d = np.diff(y.ravel()[i])
        norm = np.sqrt(h[:-1]**2 + h[1:]**2 + (h[:-1]+h[1:])**2)
        residuals.extend((d[1:]*h[:-1] - d[:-1]*h[1:])[norm>0] / norm[norm>0])
    sigma = np.median(np.abs(residuals)) / .67449 if residuals else 0.
    xs = np.concatenate([x for x, y in support])
    knots = np.linspace(xs.min(), xs.max(), 401)
    power = np.mean([y.var() for x, y in support]) / max(xs.var(), 1e-12)
    return knots, sigma**2, max(2*power, 1e-12)


def curves(prior, x, y, q, shrink):
    knots, noise, power = prior
    def features(z):
        d = z - knots
        return np.maximum(np.c_[d, -d], 0)
    h = features(x)
    a = h - h.mean(0)
    b = features(q) - h.mean(0)
    r = y - y.mean()
    lam = max(noise/power if shrink else 0., 1e-10)
    # Most probable hinge after integrating out its slope.
    den = (a*a).sum(0) + lam
    slopes = (r.T @ a).ravel() / den
    rss = ((r - a*slopes)**2).sum(0) + lam*slopes**2
    j = np.argmin(rss + lam*power*np.log(den))
    yield y.mean() + b[:, j:j+1]*slopes[j]
    # Same total slope budget distributed over all hinges.
    yield y.mean() + b @ a.T @ np.linalg.solve(
        a @ a.T + len(knots)*2*lam*np.eye(len(x)), r)


def fit(family, support, x, y, shrink=True, fixed=None):
    build, predict = (operators, filters) if family == 'filters' else (hinges, curves)
    losses = np.zeros(2)
    if fixed is None and len(support) > 1:
        for i, (u, v) in enumerate(support):
            if len(u) <= len(x):
                continue
            prior = build(support[:i] + support[i+1:])
            for start in range(0, len(u)-len(x)+1, len(x)):
                test = np.ones(len(u), bool)
                test[start:start+len(x)] = False
                for j, p in enumerate(predict(prior, u[~test], v[~test], u[test], shrink)):
                    losses[j] += min(2, np.mean((p-v[test])**2)/(v[test].var()+1e-12))
    choice = losses.argmin() if fixed is None else fixed
    prior = build(support)
    return lambda q: next(p for j,p in enumerate(predict(prior,x,y,q,shrink)) if j == choice)


def solve(family, support, X, Y):
    if family == 'recall':
        return sym.solve(family, support, X, Y)
    return fit(family, support, X, Y)
