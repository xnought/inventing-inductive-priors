# P14: Support-validated prior selection, with a Lean identifiability bound

**Claim.** One rule improves filters and curves at once. It builds a ladder of candidate priors from
the support tasks and rehearses the test condition on each support task: fit on N of its points with
the prior built from the *other* support tasks, then score on the rest. The best is used.
Dense least squares is always a candidate, so without shared structure it equals the baseline.

**Method.** *filters:* dense | canon symmetry commutant | span of the top-k support maps (k < m) |
shared input space W = C Vᵀ | empirical-Bayes Gaussian over vec(W). *curves:* free-knot ReLU splines
c + [m·x] + Σ a_j relu(s_j(x − t_j)), k = 0..4 kinks. We keep the simplest model within 10% of the best
rehearsal error. The canon's unit is k = 1 with no linear term. *recall:* canon/symmetry_v1.

**Theory (`Identifiability.lean`, Lean-checked, no sorry).** `not_identifiable`: if dim V > N·n,
two different maps in the linear prior V agree on all N inputs. `identifiable_of_injective`: if the data
map is injective on V, least squares in V returns the true task. `span_finrank_le`: a span of m maps
has dim ≤ m. So with N = 2 and n = 8 a usable prior has dim ≤ 16, yet rehearsal can only validate a
span of ≤ 7. The theorem marks the 8–16 gap where this method fails (below).

**Public results (replicator, 3 seeds).** filters 0.0000, recall 0.0000, curves 0.0022
(0, 0.0065, 0). On the same seeds canon/symmetry_v1 scores 0 / 0 / **0.0572**, not the 0.00 in
CANON.md. On seed 1002 one task scores error 2.0: its hinge column is zero on all 12 training points,
so the weight is arbitrary. Our fit adds a ridge term, which avoids this.

**Our own stress families (5 seeds; baseline / canon / P14).** Filters: circulant conjugated by a random
rotation 0.75/0.75/**0.00**; by a signed permutation 0.75/0.75/**0.00**; shared rank-2 input space
0.73/0.73/**0.00**; public with output noise σ = 0.5 0.85/0.85/**0.08** (canon 1e-6 symmetry test
fails); structureless random maps 0.757/0.757/0.757, identical to the baseline. Curves:
2 kinks 0.43/0.16/**0.005**; 3 kinks 0.40/0.18/**0.026**; a·sin(bx+c) 0.95/0.77/**0.14**; pure noise
1.19/1.51/1.09, which wins only by choosing a constant, the best guess for noise.

**Assumption.** Support tasks come from the test task's family. The family's structure is visible
from m support maps: a subspace of dim < m, a symmetry, or a shared input space. For curves it is a
piecewise-linear curve with ≤ 4 kinks.

**Where it should fail.** A random linear filter family of dim 8–16. Two examples identify it (by the
theorem), but 8 support tasks cannot reveal it. Measured: dim 6 → 0.00, 7 → 0.19, 9 → 0.50,
12 → 0.71 (baseline 0.75). Also: support tasks drawn from a different distribution than test tasks,
and curves with over 4 kinks.

**Builds on.** canon/symmetry_v1 and canon/baseline (rungs), S09 (shared subspace across tasks),
S06/S07 (symmetry), S11 (search over model classes), S13, and `GroupEquivariant.lean` (open problem 4).
