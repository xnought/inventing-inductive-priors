# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Experiment 3 of the assumption search: reinvent attention on key-value recall, at fixed N.

Task: L (key, value) pairs with distinct keys, then a query key; answer = the paired value.
Tokens are opaque ids (one-hot). No dot product, softmax or attention module is given.

A candidate prior is a set of ASSUMPTIONS, compiled to a model that is linear in its parameters:
  degree d in {1, 2, 3}     polynomial interactions allowed among (query, key_i, value_i)
  pair symmetry             the answer does not depend on the order of the pairs (sum over i)
  key relabeling            renaming key ids (in query and keys together) does not change the answer
  value relabeling          renaming value ids (inputs and answer together) renames the answer
Symmetry assumptions tie weights along orbits (Lean: PriorProofs/GroupEquivariant.lean), so each
candidate is a design matrix and a least-squares solve. 24 candidates, no gradient descent.
Score = test accuracy at fixed N, plus accuracy at double length (2L) where the model can run.
"""
import itertools
import numpy as np

K, U, L = 8, 8, 4
rng = np.random.default_rng(0)


def sample(n, L):
    keys = np.stack([rng.permutation(K)[:L] for _ in range(n)])
    vals = rng.integers(0, U, (n, L))
    qi = rng.integers(0, L, n)
    return keys, vals, keys[np.arange(n), qi], vals[np.arange(n), qi]


def features(keys, vals, q, degree, pairsym, Lmax):
    """Return Phi (n, F) and a description of each feature: (type, position, key ids, value ids)."""
    n, Lc = keys.shape
    Kh, Vh, Qh = np.eye(K)[keys], np.eye(U)[vals], np.eye(K)[q]
    blocks, desc = [], []

    def add(name, arr, kdims, vdims):  # arr: (n, Lc, *dims) per-position block
        dims = arr.shape[2:]
        idx = list(itertools.product(*[range(d) for d in dims]))
        ks = [tuple(i[j] for j in kdims) for i in idx]
        vs = [tuple(i[j] for j in vdims) for i in idx]
        flat = arr.reshape(n, Lc, -1)
        if pairsym:
            blocks.append(flat.sum(1)); desc.extend((name, None, k, v) for k, v in zip(ks, vs))
        else:
            pad = np.zeros((n, Lmax, flat.shape[2])); pad[:, :Lc] = flat
            blocks.append(pad.reshape(n, -1))
            desc.extend((name, p, k, v) for p in range(Lmax) for k, v in zip(ks, vs))

    blocks.append(Qh); desc.extend(("q", None, (a,), ()) for a in range(K))
    blocks.append(np.ones((n, 1))); desc.append(("1", None, (), ()))
    add("k", Kh, [0], []); add("v", Vh, [], [0])
    if degree >= 2:
        add("qk", np.einsum("na,nib->niab", Qh, Kh), [0, 1], [])
        add("qv", np.einsum("na,niu->niau", Qh, Vh), [0], [1])
        add("kv", np.einsum("nib,niu->nibu", Kh, Vh), [0], [1])
    if degree >= 3:
        add("qkv", np.einsum("na,nib,niu->niabu", Qh, Kh, Vh), [0, 1], [2])
    return np.concatenate(blocks, 1), desc


def pattern(t):
    """Equality pattern of a tuple, e.g. (3, 3) -> (0, 0), (3, 5) -> (0, 1): what survives relabeling."""
    seen = {}
    return tuple(seen.setdefault(x, len(seen)) for x in t)


def orbit_ids(desc, tieK, tieU):
    """For each (output u', feature) give a parameter id; tied entries share one parameter."""
    table, ids = {}, np.empty((U, len(desc)), int)
    for u in range(U):
        for f, (name, pos, ks, vs) in enumerate(desc):
            key = (name, pos, pattern(ks) if tieK else ks, pattern((u,) + vs) if tieU else (u, vs))
            ids[u, f] = table.setdefault(key, len(table))
    return ids, table


def design(Phi, ids, n_params):
    n = Phi.shape[0]
    D = np.zeros((n, U, n_params))
    for u in range(U):
        np.add.at(D[:, u].T, ids[u], Phi.T)
    return D


def run_candidate(degree, pairsym, tieK, tieU, N, train, test, test2):
    Phi, desc = features(*train[:3], degree, pairsym, 2 * L)
    ids, table = orbit_ids(desc, tieK, tieU)
    P = len(table)
    D = design(Phi[:N], ids, P).reshape(N * U, P)
    Y = np.eye(U)[train[3][:N]].ravel()
    theta = np.linalg.lstsq(D, Y, rcond=None)[0]  # min-norm least squares

    def acc(data):
        Ph, _ = features(*data[:3], degree, pairsym, 2 * L)
        return float((np.einsum("nup,p->nu", design(Ph, ids, P), theta).argmax(1) == data[3]).mean())

    return P, acc(test), acc(test2), theta, table


if __name__ == "__main__":
    train, test, test2 = sample(1000, L), sample(1000, L), sample(1000, 2 * L)
    print(f"key-value recall: {K} keys, {U} values, {L} pairs; chance = {1 / U:.3f}")
    print("deg pair keyrel valrel | params |  test acc at N=30   N=100   N=300  | acc at 2L (N=300)")
    rows = []
    for degree, pairsym, tieK, tieU in itertools.product((1, 2, 3), (0, 1), (0, 1), (0, 1)):
        accs = []
        for N in (30, 100, 300):
            P, a, a2, theta, table = run_candidate(degree, pairsym, tieK, tieU, N, train, test, test2)
            accs.append(a)
        rows.append((degree, pairsym, tieK, tieU, P, accs, a2, theta, table))
        print(f" {degree}    {pairsym}     {tieK}      {tieU}    | {P:6d} |      {accs[0]:.3f}        {accs[1]:.3f}   {accs[2]:.3f}  |  {a2:.3f}")

    best = max(rows, key=lambda r: (r[5][0], -r[4]))
    print(f"\nbest at N=30: degree {best[0]}, pair symmetry {best[1]}, key relabel {best[2]}, value relabel {best[3]}: {best[4]} parameters")
    print("its parameters (what the compiled model computes):")
    for key, pid in sorted(best[8].items(), key=lambda kv: -abs(best[7][kv[1]])):
        name, pos, kp, vp = key
        print(f"   {best[7][pid]:+.3f}  feature {name:3s} key pattern {kp} value pattern (answer first) {vp}")
