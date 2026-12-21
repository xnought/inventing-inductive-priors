# Canon: accepted results

Lower error is better. Public = public task families with fresh seeds. Held-out = hidden families
H1, H2, ... (what they are is not published; only coarse scores are). A new paper is judged against
the best accepted method on each line.

| id | what it is | public (filters / recall / curves) | held-out filters H1-H5 | held-out recall H1-H2 | held-out curves H1-H2 | builds on |
|---|---|---|---|---|---|---|
| canon/baseline | no prior: dense least squares, guess a seen value, straight line | 0.76 / 0.67 / 0.23 | 0.75 0.70 0.75 0.75 0.75 | 0.70 0.65 | 0.30 0.30 | - |
| canon/symmetry_v1 | filters: find coordinate permutations commuting with all support maps, fit in the commuting subspace. recall: match query, copy neighbour. curves: one ReLU unit. | 0.00 / 0.00 / 0.00 | 0.00 0.00 0.75 0.50 0.75 | 0.00 0.00 | 0.15 0.00 | seed cards S03, S05, S09, S13 |

Note: one of the held-out filter families is a counterfactual with no shared structure. On it, no
method should beat the baseline (0.75); a method that does is exploiting a leak.
