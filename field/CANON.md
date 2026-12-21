# Canon: accepted results

Lower error is better. Public = public task families with fresh seeds. Held-out = hidden families
H1, H2, ... (what they are is not published; only coarse scores are). A new paper is judged against
the best accepted method on each line.

| id | what it is | public (filters / recall / curves) | held-out filters H1-H5 | held-out recall H1-H2 | held-out curves H1-H2 | builds on |
|---|---|---|---|---|---|---|
| canon/baseline | no prior: dense least squares, guess a seen value, straight line | 0.76 / 0.67 / 0.23 | 0.75 0.70 0.75 0.75 0.75 | 0.70 0.65 | 0.30 0.30 | - |
| canon/symmetry_v1 | filters: find coordinate permutations commuting with all support maps, fit in the commuting subspace. recall: match query, copy neighbour. curves: one ReLU unit. | 0.00 / 0.00 / 0.06 (corrected in round 1: P14 and its referee showed 0.00 did not replicate on 3 seeds) | 0.00 0.00 0.75 0.50 0.75 | 0.00 0.00 | 0.15 0.00 | seed cards S03, S05, S09, S13 |
| papers/P12 (round 1, accepted with fixes) | filters: fit the target inside the span of the support maps; if that fails, tie entries with equal support signatures, or split into blocks found by an SVD of a random mixture of supports. No permutation enumeration. | 0.00 / 0.00 / 0.06 | **0.00 0.00 0.00 0.00** 0.75 | 0.00 0.00 | 0.15 0.00 | canon/symmetry_v1, S09 |
| papers/P13 (round 1, accepted with fixes) | curves: choose among curve models by replaying the 12-point budget on the support curves. | 0.00 / 0.00 / 0.00 | 0.00 0.00 0.75 0.50 0.75 | 0.00 0.00 | **0.00** 0.00 | canon/symmetry_v1 |
| papers/P14 (round 1, accepted with fixes) | one rule for filters and curves: build a ladder of candidate priors from the supports and pick by rehearsing the test condition on held-back support tasks; Lean identifiability lemma. | 0.00 / 0.00 / 0.00 | 0.00 0.00 **0.00** 0.50 0.75 | 0.00 0.00 | **0.00** 0.00 | canon/symmetry_v1, S09 |

Rejected in round 1: papers/P00 (its "universal chart" was the public generator's own scramble; both referees found it; held-out filters 1.05 0.00 0.60 1.15 1.20).

Note: one of the held-out filter families is a counterfactual with no shared structure. On it, no
method should beat the baseline (0.75); a method that does is exploiting a leak.
