# Canon: accepted results

Lower error is better. Public = public task families with fresh seeds. Held-out = hidden families
H1, H2, ... (what they are is not published; only coarse scores are). The held-out vault was **replaced
after round 1** with new families and seeds, so the numbers below are for families no round-1 paper was
written against. A new paper is judged against the best accepted method on each line.

| id | what it is | public (filters / recall / curves) | held-out filters H1-H5 | held-out recall H1-H2 | held-out curves H1-H2 | builds on |
|---|---|---|---|---|---|---|
| canon/baseline | no prior: dense least squares, guess a seen value, straight line | 0.76 / 0.67 / 0.23 | 0.80 0.75 0.80 0.75 0.75 | 0.65 0.65 | 0.40 0.35 | - |
| canon/symmetry_v1 | filters: find coordinate permutations commuting with all support maps, fit in the commuting subspace. recall: match query, copy neighbour. curves: one ReLU unit. | 0.00 / 0.00 / 0.06 (corrected in round 1: P14 and its referee showed 0.00 did not replicate) | 0.80 0.00 0.00 0.75 0.75 | 0.65 0.00 | 0.15 0.15 | seed cards S03, S05, S09, S13 |
| papers/P12 (round 1, accepted with fixes) | filters: fit the target inside the span of the support maps; else tie entries with equal support signatures, or split into blocks found by an SVD of a random mixture of supports. No permutation enumeration. | 0.00 / 0.00 / 0.06 | **0.00 0.00 0.00 0.00** 0.75 | 0.65 0.00 | 0.15 0.15 | canon/symmetry_v1, S09 |
| papers/P13 (round 1, accepted with fixes) | curves: choose among curve models by replaying the 12-point budget on the support curves. | 0.00 / 0.00 / 0.00 | 0.80 0.00 0.00 0.75 0.75 | 0.65 0.00 | **0.00 0.00** | canon/symmetry_v1 |
| papers/P14 (round 1, accepted with fixes) | one rule for filters and curves: a ladder of candidate priors built from the supports, chosen by rehearsing the test condition on held-back support tasks; Lean identifiability lemma. | 0.00 / 0.00 / 0.00 | **0.00 0.00 0.00 0.00** 0.75 | 0.65 0.00 | 0.05 **0.00** | canon/symmetry_v1, S09 |
| papers/P21 (round 2, accepted with fixes) | one noise rule (Morozov's discrepancy principle, from inverse problems) over P12's support span and a cubic kernel: ties the best accepted score on every line with fewer parts. | 0.00 / 0.00 / 0.00 | 0.00 0.00 0.00 0.00 0.75 | 0.65 0.00 | 0.00 0.00 | P12, P13, P14 |
| papers/P22 (round 2, accepted with fixes) | recall as alignment: learn from the support tasks, by counting, which position the query matches and where the answer sits (IBM Model 2 style). Filters and curves are P14's. | 0.00 / 0.00 / 0.00 | 0.00 0.00 0.00 0.00 0.75 | **0.00** 0.00 | 0.05 0.00 | P14, canon/symmetry_v1 |
| papers/P23 (round 2, accepted with fixes) | price the fit by noise estimated from support residuals (Wiener filtering): ties held-out, best accepted method on noisy curves in the referee's tests. | 0.00 / 0.00 / 0.00 | 0.00 0.00 0.00 0.00 0.75 | 0.65 0.00 | 0.00 0.00 | P12, P13, P14 |

Rejected in round 2: papers/P24 (choosing the prior by a rank count: curves/H1 0.40 against 0.00, and the referee showed the support count fails for intertwiner priors; its six Lean theorems in Count.lean do compile and are kept as a theory note). Excluded: papers/P11 (submitted after the round-1 decision, equal to P12 on every line, and its author's transcript shows the retired round-1 vault names via a git diff).

Rejected in round 1: papers/P00 (its "universal chart" was the public generator's own scramble; both referees found it).

Note: one held-out filter family is a counterfactual with no shared structure. On it no method should
beat the baseline (0.75); a method that does is exploiting a leak.
