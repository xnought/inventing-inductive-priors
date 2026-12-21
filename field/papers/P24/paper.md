# P24: Choose the prior by counting: order, rank and overidentification

**Claim.** Two counts replace rehearsal. N examples identify a task in a d-dimensional prior V **iff** the data map on V has rank d (d ≤ N·n is necessary, not sufficient). V is *certified* if every support map lies in V built from the others (needs m > d), or if the task's data overidentify V (rank = d < N·n) and fit exactly. Fit the smallest certified prior by min-norm least squares. On public tasks this equals P14's rehearsal. On 21 noiseless stress families it beats P14 on 8 and loses on 5.

**Theory (`Count.lean`, 6 theorems, no sorry).** `rank_condition`: injective ⇔ rank = dim V. `order_condition`: injective ⇒ dim V ≤ Σₖ rank(example k) ≤ N·n. `overidentified_restricts`: dim V < #observations ⇒ an exact fit is a real restriction. `support_certifies`, `recovery`: a saturated support span plus the rank condition make any exact fit the task. Order without rank: the first-row family has d = 8 ≤ 16 but rank 2, and a shared output space is never identifiable at N < n.

**Imported idea.** Econometric identification: order vs rank condition (Koopmans 1949; Fisher 1966), Jacobian rank for local identification (Rothenberg 1971), overidentification tests (Sargan 1958; Hansen 1982). Intertwiners: Schur's lemma.

**Method.** *Filters* priors: the span of the support maps; the **intertwiner** prior {W : PW = WQ for every pair with PT = TQ on all support maps}, which covers symmetries, shared input spaces and two-sided blocks; dense. *Curves*: the smallest spline class (k ≤ 4, P14's fitter) that fits every support curve (relative residual < 1e-3), else the line. *Recall*: canon/symmetry_v1.

**Public (replicator, 3 seeds).** filters 0.0000, recall 0.0000, curves 0.0022. P14 is identical; canon/symmetry_v1 curves .057.

**Stress (5 seeds; baseline / P14 / P24; `dev/stress.txt`).** diag in a hidden basis .745/.394/**0**; dim7 .751/.056/**0**; dim8 .753/.364/**0**; 4+4 blocks (d = 32 > 16, so not identifiable) .746/.746/**.495**; 3 kinks .349/.016/**.014**; 6 kinks .389/.050/**.032**; 2 kinks .419/**.043**/.044. P12's two-sided 2×2 blocks: **0** (baseline .757).

**Ablations** (`dev/ablate.txt`). Public results are unchanged (0 / 0.0022) except where noted.

| removed | effect |
|---|---|
| support certification (always span) | iid **1.57**, row2 1.13 (baseline .75) |
| overidentification | dim8 0 → .753 |
| span prior | dim7, dim8 0 → .75 |
| intertwiner prior | row2, 2×2 blocks 0 → .75; 4+4 .495 → .746 |
| two-sided → bicommutant (P = Q) | row2, 2×2 blocks 0 → .75 |
| curve certification, canon k=1 | 2/3/6 kinks .20/.11/.13 |
| curve certification, k=4+linear | public .0075; noise 1.87 |
| drop unidentified kinks | public .035; 2 kinks .142 |

Negative result: the Jacobian null count *predicts* error (2 kinks: null 0 → .008, null > 0 → .049) but is a bad *selector*.

**Counterfactuals.** Structureless filters and pure-noise curves both equal the baseline (.7672, 1.207).

**Assumption.** Tasks are noiseless and lie in a prior that the support exposes.

**Where it should fail, measured.** (a) Noise breaks every exact certificate, so P24 returns the baseline: filters σ = .01 → .744 (P14 0), curves σ = .1 → .263 (P14 .034). (b) m < d ≤ N·n: identifiable, but 8 support maps cannot supply the prior: dim9 .758, dim12 .731 (P14 .562/.699). (c) Sine curves 1.094 (P14 .414). The intertwiner is skipped for n > 32.

**Builds on.** P12 (span fit; its consistency gate is the overidentification test). P14 (spline fitter copied, `evalData` lemmas, the ladder; we delete its rehearsal). canon/symmetry_v1 (recall; symmetry generalized to intertwiners). S06, S09.
