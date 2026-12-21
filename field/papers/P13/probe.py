"""From field/, run python -m papers.P13.probe."""
import numpy as np
import tasks
from . import method


def trial(seed, k):
    rng = np.random.default_rng(seed)
    make = tasks._curves(rng, kinks=k)

    def sample(f, n):
        x = rng.uniform(-2, 2, (n, 1))
        return x, f(x)

    support = [sample(make(), 64) for _ in range(8)]
    q = np.linspace(-2, 2, 200)[:, None]
    scores = []
    for _ in range(12):
        f = make()
        x, y = sample(f, 12)
        preds = [solver("curves", support, x, y)(q)
                 for solver in (method.sym.solve, method.solve)]
        scores.append([tasks.error("curves", p, f(q)) for p in preds])
    return method._select(support, 12), np.mean(scores, axis=0)


if __name__ == "__main__":
    for k in (1, 2, 4):
        choices, scores = zip(*(trial(seed, k) for seed in range(10)))
        print(k, choices, np.mean(scores, axis=0), flush=True)
