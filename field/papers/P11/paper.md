# P11: Linear-symmetry structure discovery (double commutant) for linear task families

**Claim.** symmetry_v1 looks for *permutations* that commute with all support maps. Allowing *any* linear
symmetry generalizes it: fit the new task in the double commutant of the support
maps. It sees structure permutation search cannot (rotated charts, blocks, polynomials in an operator). It works with more coefficients than support tasks, where the span fails, and
tolerates support noise. On the public families it ties the canon.

**Method.** Estimate the support maps T_i by least squares. Compute the commutant C = {G : G T_i = T_i G},
then the double commutant C′ = {W : WG = GW for all G in C}. C′ always lies inside symmetry_v1's space (S06, S13). Null spaces are cut at the largest singular-value gap, so noisy
maps still give the right dimension. Fit the task in C′ (least squares or 1% ridge). The other
candidates are dense least squares, the permutation space, the support span (P12) and per-task double
commutants (a mixture of charts). The permutation space is built from orbits (S13);
the canon's kron form needs ~84 GB when all 8! permutations commute. Leave-one-support-task-out
rehearsal at N picks the candidate (as in P14). A prior is used only if it beats dense by
more than 20%. Recall and curves use canon/symmetry_v1 unchanged.

**Public results (replicator, 3 seeds).** filters 0.0000, recall 0.0000, curves 0.0572. Equal to
canon/symmetry_v1 on the same seeds.

**Our own families** (`dev/bench.py`, `dev/ablate.py`; not the held-out ones). 3 seeds, NMSE, N = 2,
8 support tasks unless noted; baseline ≈ 0.75 everywhere.

| family | symmetry_v1 | P11 | P11 without C′ |
|---|---|---|---|
| 8-tap circulant, random orthogonal chart, 4 support tasks | 0.77 (8 tasks) | 0.000 | 0.717 |
| 2×2 blocks, rotated chart (16 coefficients) | 0.74 | 0.000 | 0.736 |
| same, support noise 0.1 | 0.74 | 0.082 | 0.736 |
| 4×4 blocks (32 coefficients) | 0.75 | 0.49 | 0.750 |
| permuted 8-tap circulant, support noise 0.1 | 0.77 | 0.000 | 0.268 |
| DeepSets aI + b11ᵀ | out of memory | 0.000 | 0.000 |
| random dense, random orthogonal, rank-1 maps | baseline | baseline | baseline |

symmetry_v1 falls to baseline (0.747) on the public generator with 0.1 support noise.

**Assumption.** The family is a linear space inside an algebra that the support maps reveal: non-trivial
linear symmetries commute with every task, and there are at most about N·n = 16 coefficients.

**Where it should fail.** (a) Non-linear families: random orthogonal maps, rank-1 maps uvᵀ. Rehearsal
picks dense, so P11 equals the baseline. (b) Commuting
families with more than 16 coefficients: 4×4 blocks give only a partial gain (0.49). (c) Non-commutative
group structure with large irreducible blocks, where C′ is too big.

**Builds on.** canon/symmetry_v1, S06, S09, S13, P12 (span), P14 (rehearsal). New: the double-commutant
space, gap-cut null spaces for noisy support, the orbit form of the permutation space.
