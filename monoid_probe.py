# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""First probe of a non-group symmetry: coarse-graining (2-to-1 block averaging D: R^n -> R^(n/2)).

Assumption: "averaging then processing = processing then averaging", i.e. a pair of layers
(W_fine on R^n, W_coarse on R^(n/2)) with  D W_fine = W_coarse D.  D is not invertible, so this
is a monoid constraint, not a group. We compile it alone and together with shift symmetry, and
report the dimension and structure of what comes out.
"""
import numpy as np

def null_space(A, tol=1e-9):
    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    return Vt[int((s > tol).sum()):]

def shift(n):
    return np.roll(np.eye(n), 1, axis=0)

def compile_pair(n, with_shift):
    m = n // 2
    D = np.kron(np.eye(m), np.ones((1, 2)) / 2)          # block average
    nf, nc = n * n, m * m
    rows = []
    # D Wf - Wc D = 0   (unknown vector = [vec(Wf), vec(Wc)], row-major)
    rows.append(np.hstack([np.kron(D, np.eye(n)), -np.kron(np.eye(m), D.T)]))
    if with_shift:
        Sf, Sc = shift(n), shift(m)
        S2 = Sf @ Sf  # a coarse shift by 1 is a fine shift by 2
        rows.append(np.hstack([np.kron(S2, np.eye(n)) - np.kron(np.eye(n), S2.T), np.zeros((nf, nc))]))
        rows.append(np.hstack([np.zeros((nc, nf)), np.kron(Sc, np.eye(m)) - np.kron(np.eye(m), Sc.T)]))
    B = null_space(np.vstack(rows))
    return B, D

for n in (4, 8, 16):
    for with_shift in (False, True):
        B, D = compile_pair(n, with_shift)
        m = n // 2
        # how many of the free directions change the coarse layer at all, and how many are invisible to D
        coarse_rank = np.linalg.matrix_rank(B[:, n * n:], tol=1e-9)
        print(f"n={n:2d} shift={with_shift!s:5}: {len(B):4d} free parameters "
              f"(unconstrained pair: {n*n + m*m}); coarse layer has {coarse_rank} free; "
              f"{len(B) - coarse_rank} fine-only directions (detail that averaging cannot see)")

# structure for n=8 with shift: show the fine layer as a 2x2-block-circulant in the (average, difference) basis
n = 8; B, D = compile_pair(n, True)
H = np.kron(np.eye(n // 2), np.array([[1, 1], [1, -1]]) / np.sqrt(2))  # per-block Haar: (avg, diff)
perm = np.r_[0:n:2, 1:n:2]                                              # all averages first, then all differences
rng = np.random.default_rng(0)
Wf = (rng.normal(size=len(B)) @ B)[: n * n].reshape(n, n)
Wh = (H @ Wf @ H.T)[np.ix_(perm, perm)]
blk = lambda A: np.abs(A).max()
print("\nrandom compiled fine layer in the Haar (average | difference) basis, max |entry| per block:")
print(f"  avg->avg {blk(Wh[:4,:4]):.2f}   diff->avg {blk(Wh[:4,4:]):.2e}")
print(f"  avg->diff {blk(Wh[4:,:4]):.2f}  diff->diff {blk(Wh[4:,4:]):.2f}")
