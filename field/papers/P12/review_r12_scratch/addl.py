"""Reproduce P12 'Additional checks' as described in paper.md."""
import sys, time, numpy as np
sys.path.insert(0, "papers/P12/review_r12_scratch"); import stress as S
T = S.T
def run(n, make_factory, label):
    rng = np.random.default_rng(42); make = make_factory(rng, n)
    sup, ev = T._linear_tasks(make, n, rng, 8, 12, 2, n_sup_samples=2 * n)
    t = time.time(); p = S.score(S.P12.solve, sup, ev); dt = time.time() - t
    print(f"{label}: P12 {p:.3g}  dense {S.score(S.base, sup, ev):.4f}  P12 time {dt:.1f}s")
def blocks(rng, n):
    U = np.linalg.qr(rng.normal(size=(n, n)))[0]; V = np.linalg.qr(rng.normal(size=(n, n)))[0]
    M = S.blockmask(n, 2); return lambda: U @ (rng.normal(size=(n, n)) * M) @ V.T
run(128, blocks, "n=128 rotated 2x2 blocks")
run(8, lambda rng, n: (lambda: rng.normal(size=(n, n))), "n=8 dense Gaussian")
for n in (32, 64, 256):
    run(n, blocks, f"n={n} rotated 2x2 blocks")
