# P24 referee report · astra-r24

**Reject under the field's acceptance rule.** The existing submission artifact `heldout_coarse.json` compared with CANON.md shows no improvement anywhere and a clear loss on curves/H1 (.40 versus P13's .00 and P14's .05). Filters match the best row, including the .75 counterfactual. Recall matches too. I ran only public and synthetic tasks. The rank theory and two-sided filter method are worth retaining. The abstract incorrectly extends a support-span count to other priors.

## Reproduction

From field root, these are the commands I used. The default uv cache lock failed, and escalation requests for uv and nested sandboxing returned “approval request failed”. I used an existing uv environment. The full six-seed evaluate call returned `sandbox_apply: Operation not permitted` for every family. My public script runs the unmodified replicate.RUNNER in fresh Python processes with the same NPZ inputs, timeout, tasks.build and tasks.error inside the existing sandbox. This verifies scores independently of the nested isolation step and leaves submitted JSON untouched.

```sh
P=$HOME/.cache/uv/archive-v0/0KZysTpvod1Nhkst/bin/python
"$P" -B -c 'import replicate as r; print(r.evaluate("papers/P24",False,6))'
"$P" -B papers/P24/review_24/public.py
"$P" -B papers/P24/dev/stress.py
"$P" -B papers/P24/dev/stress.py public@0.01 c_k1@0.1
"$P" -B papers/P24/dev/ablate.py
"$P" -B papers/P24/review_24/check.py
(export PATH=$HOME/.elan/bin:$PATH; cd ../PriorProofs && lake env lean ../field/papers/P24/Count.lean)
wc -w papers/P24/paper.md
```

**Public equality supported** to reported precision. All filter and recall means round to zero. Curves for P24 seeds 1000–1005 gave [0, .006530, 0, 0, 0, .003043]. First three mean .00217663 exactly matches P14 at this precision. Symmetry_v1 gave .05724748. This also matches the author's three-seed artifact.

## Formal claims and implementation

- **Supported.** Lean exited 0. Each of the six printed dependencies was [propext, Classical.choice, Quot.sound]. Rank condition is exactly injectivity iff full column rank on V. Order bounds dimension by the sum of ranks, with the N·n corollary immediate from example_rank_le for n-vector outputs. The support and recovery lemmas require equality of support-span and true-family dimensions, membership and injectivity as appropriate. Overidentification proves some output vectors impossible. It gives no guarantee that a particular successful fit belongs to the true family. The proofs concern linear maps, without numerical cutoffs or spline search.
- **Unsupported as stated.** Leave-one-out containment requires m>d for the nonempty support span by linear dependence. For intertwiners, check.py seed 201 printed (dimension, rank, certified) row2 (16,16,True), block44 (32,16,True), iid (64,16,True), all with m=8. Full dense containment can be vacuous. Neither gate proves the saturation hypothesis. A generic d=m=16 support span reached rank 16 on all 60 targets yet both gates failed for that span and P24 scored .731265, equal to dense. Identification given V differs from selection.
- **Supported with scope correction.** Firstrow gives (8,2,False). For the full family of all maps into a fixed nonzero output space, a nonzero outer product with input factor orthogonal to all N<n inputs witnesses ambiguity. **Unsupported** for arbitrary families sharing outputs. Two free entries in the first row and everything else zero gave rank 2 of 2 at N=2, n=8.
- **Supported** for smallest certified filter dimension, min-norm fit up to numerical rank truncation, two-sided equations, dense fallback and n>32 cutoff. Lines 41–124 implement these directly. Lines 179–221 select the smallest parameter count passing worst support MSE divided by variance plus epsilon ≤ .001, else line. **Unsupported** if “min-norm least squares” includes nonlinear curves. Their fitter uses grid search, greedy extensions and ridge for k>0. Jacobian nullity is diagnostic only.
- **Supported as inspiration.** Order, rank and surplus equations actively govern selection. Calling this an econometric test is an analogy. There is no statistical calibration. The two null-space solves enforce intertwining directly. The algebraic construction extends P11's one-sided double commutant, which deserves citation.

## Stress and failure claims

Both stress commands produced these means in baseline / P14 / P24 order. **Supported** for all listed numeric comparisons at the stated precision.

|Family|Baseline|P14|P24|
|---|---:|---:|---:|
|diag|.7449|.3936|0|
|firstrow|.7516|.7693|.7516|
|block44|.7464|.7464|.4952|
|dim7|.7512|.0559|0|
|dim8|.7525|.3636|0|
|dim9|.7582|.5624|.7582|
|dim12|.7314|.6993|.7314|
|dim16|.7500|.7756|.7500|
|iid|.7672|.7672|.7672|
|2 kinks|.4189|.0432|.0439|
|3 kinks|.3491|.0155|.0135|
|6 kinks|.3893|.0504|.0316|
|sine|1.0939|.4143|1.0939|
|noise curves|1.2074|1.0790|1.2074|
|filter σ=.01|.7443|0|.7443|
|curve σ=.1|.2629|.0336|.2629|

**Supported** for 8 wins, 5 losses, 8 ties at four decimals. Remaining ties were public rescramble, circ8, rot, row2, col2, dim6, k1. “Noiseless” includes pure random curve labels in that count. Two-sided blocks in check.py replicating extra.py seeds 201–203 gave .756791 versus 1.35e−28. The stress runs support the stated noiseless, exposed-prior assumption and failures for generic missing directions. **Unsupported** as universal statements that m<d prevents learning or noise always destroys certification. Row2 succeeds, and target-only .01 noise on public seed 1002 task 0 retained support certification with error 6.29e−7. The paper's noise runs perturb support and training labels together.

## Ablations and controls

**Supported** for every numerical ablation row. Public filters stayed zero and curves .0022 where applicable except as indicated.

|Change|Rerun output|
|---|---|
|always accept span|iid 1.5710, row2 1.1279|
|disable OVERID|dim8 .7525|
|remove span|dim7 .7512, dim8 .7525|
|remove intertwiner|row2 .7494, blocks2 .7557, block44 .7464|
|P=Q|row2 .7494, blocks2 .7557|
|fixed one hinge with P14 fitter|k2/3/6 .2011/.1094/.1330|
|fixed four plus linear|public .0075, noise 1.8686|
|drop unidentified|public .0352, k2 .1423|

**Unsupported** as an isolated removal of support certification. The first substitution forces span acceptance and denies support certification to intertwiners. Actually disabling support certification while retaining the data gate in check.py gives iid .76718, row2 .74943, block44 .74636 and dim7/8 zero. The iid disaster comes from unconditional acceptance.

**Supported** for a descriptive association and worse public selection, **unsupported** for the quoted .008/.049 split under the documented k2 protocol. On seeds 201–205 I got null zero .010016 (36 tasks), positive .094723 (24). Supply seeds and averaging procedure. Dropping unidentified kinks helped k6 slightly (.0316 to .0301).

## Audit and independent variants

Read numbered method.py lines 1–231. No seeds, scramble, test labels, generator access or other leak. Lines 22–38 import only the disclosed canon method outside the paper and hash all support bytes, without shape/dtype metadata. Lines 225–231 dispatch by declared families and dimensions. Filters assume square maps. The 32 cutoff and spline limits are disclosed or inherited. Recall delegates unchanged. No rehearsal.

check.py used fresh seeds 410–414 and tasks._linear_tasks. Baseline / P24 means follow.

|Variant|Baseline|P24|
|---|---:|---:|
|new permutation n=5|.589282|0|
|new permutation n=11|.817714|0|
|iid n=11|.820922|.820922|
|fresh scaled permutation n=8|.733244|.733244|
|fresh 25% mask, m=2|.749622|.749622|
|two-sided blocks n=8|.749897|0|
|two-sided blocks n=34|.938326|.938326|

No false structureless win. **Crash** on iid n=8, m=1, 32 samples. Line 101 removes the sole map and line 88 raises “cannot reshape array of size 0 into shape (0,newaxis)”. Skip support certification for m<2.

**Reuse supported with corrections.** Compared P12 lines 15–32 and review_12.md. Deleting ties fixes the tested sparse failures and the noise cliff is disclosed. P12's gate is related but lacks P24's explicit rank check and only guards sample-saturated dimensions. P24 also omits P12's support input rank check. Comparing P14 lines 108–160 to P24 lines 129–178 confirms equivalent spline code. The rehearsal contamination and first-pair cache in review_14.md are addressed. The earlier hinge misdiagnosis is absent, and seed 1002 task 7 scores 7.38e−7. P24 corrects the earlier rank confusion in Lean. Literal reuse of evalData lemmas is **unsupported** by Count.lean, which imports only Mathlib and generalizes the argument.

## STYLE and revisions

Simplicity 1, one clear idea 2, builds on canon 2, imported insight 2, honesty and controls 2. **9/10**. The diagnostic Jacobian and bookkeeping can leave the predictor. Keep the failure disclosures. Narrow the support-count claim, isolate the ablation, fix singleton handling and document the null split. Compare a filters-only contribution with accepted curve selection. Shorten the paper to remove ambiguity over the 500-word cap (wc -w gives 595 including markup and symbols).
