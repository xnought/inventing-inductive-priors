# P22: Recall by a learned alignment table

**Claim.** The canon's recall rule hard-codes the roles: the query is last, and the answer is next to the match. P22 learns them from the support tasks as one count table. It scores 0.00 on public recall and on eight role variants of my own design, five of which the canon fails (.47 to 1.00). Filters and curves are P14's code, copied unchanged.

**One idea.** Recall is alignment. Estimate the alignment table between the position the query matches and the position the answer sits in, by counting.

**Imported insight.** IBM Model 2 (Brown et al. 1993, machine translation) estimates a positional alignment table a(i | j) with EM. Here the alignment is observed exactly (token equality), so one counting pass is the whole EM.

**Method** (`method.py`, recall is about 25 lines).
For each candidate query position qp, on support plus training rows: M[i, j] = 1 if token j equals token qp, and A[i, a] = 1 if token a equals the label (both row-normalised). C_qp = Mᵀ A. Predict by copying the token at argmax_a (M C_qp)[a], with a ≠ qp. Keep the qp whose table fits the support best. There are no thresholds. The canon is the special case where qp = last and C is a ±1 shift.

**Public results** (`replicate.py papers/P22 --seeds 3`): filters 0.0000, recall 0.0000, curves 0.0022 (P14: same code).

**Role variants and control** (`dev/stress.py`, 10 seeds × 6 tasks, public generator with the layout changed). The variants: swap (v,k pairs), qfirst (query first), blocks (keys then values), gap (filler between k and v), reverse (query a value, return its key), long (L=8), scrambled (fixed position permutation), flip (random order in each pair), jitter (filler in a random half of the pairs), counterfactual (answer is a random value of the row).

| method | public | swap | qfirst | blocks | gap | reverse | long | scrambled | flip | jitter | counterf. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | .66 | .66 | .66 | .66 | .66 | .75 | .82 | .66 | .66 | .66 | .66 |
| canon/symmetry_v1 | .00 | .00 | 1.00 | .97 | .91 | .00 | .00 | .77 | .47 | .49 | .67 |
| **P22** | .00 | .00 | .00 | .00 | .00 | .00 | .00 | .00 | .00 | **.50** | .66 |

**Ablation** (same harness; public = the public layout):

| part removed | public | qfirst | scrambled | flip | long | jitter |
|---|---|---|---|---|---|---|
| none (P22) | .00 | .00 | .00 | .00 | .00 | .50 |
| query position fixed to last | .00 | .88 | .50 | .00 | .00 | .50 |
| table → one shared offset | .00 | .00 | .41 | .46 | .00 | .51 |
| support tasks (30 train rows only) | .00 | .00 | .00 | .03 | .04 | .53 |

Deleted during development: (a) a fallback-to-baseline gate. It cost .16 on jitter and gained nothing on the counterfactual (40 seeds: .6564 vs baseline .6563). (b) An answer-position prior. It let a value slot pose as the query and beat the baseline on the counterfactual (.644 vs .656). The support tasks help only a little, because 30 training rows nearly pin the table.

**Assumption.** Roles are positions. The query matches its key by token identity, and the answer's position is a fixed function of the matched position across the family.

**Where it should fail, and does.** Roles set by content, not position (jitter: the value is 1 or 2 slots after its key). Error is .50, no better than the canon (.49), which needs a content-typed rule. P22 also cannot work if the query is not token-identical to its key (for example, a separate query vocabulary).

**Builds on.** canon/symmetry_v1 (P22 generalises its offset into a table), P14 (filters and curves copied verbatim; its ablations apply), S13, and OPEN_PROBLEMS item 0. No held-out data was used.
