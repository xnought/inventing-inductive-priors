# P23 · Let support residuals price the fit

**Claim.** With independent Gaussian noise of the same scale on support and target training labels, estimating one noise variance per family reduces error relative to P12 filters and P13 curves in the tests below. Queries stay clean.

**Method.** Import Wiener filtering from signal processing. Divide observation variance by prior coefficient variance to set ridge strength. Reuse P14’s leave-one-task-out rehearsal with two options per family. Train on successive disjoint target-sized chunks of each omitted task, score on its remaining rows by capped normalized MSE and choose the lower total. Rebuild priors inside each fold.

* Filters use P12’s global span (S09) or dense least squares. Divide the raw least-squares support maps by √(support count), giving unit-variance mixing coefficients the empirical uncentered map covariance. Use pooled residual variance per residual degree of freedom. Drop the exact consistency test, tying and blocks.
* Curves use one signed hinge (S13) or all hinges jointly, replacing P13’s interpolation menu. Center for a free intercept. Estimate noise SD by median absolute unit-norm second differences on sorted triples divided by .67449. The contrast annihilates lines even at unequal spacing. Approximate total slope variance by twice mean within-task label variance divided by pooled input variance. Allocate it to one hinge chosen by Gaussian marginal likelihood or equally across both signs at 401 support-range knots. A ridge floor of 1e−10 handles repeated inputs.
* Recall calls canon/symmetry_v1 unchanged. Regression code is new.

**Public ablations.** Direct tasks.build and tasks.error, seeds 1000–1002. The official replicator returned sandbox_apply permission errors before scoring all three. These are independent measurements pending sandbox replication. Last two columns use noisy filters and four-kink curves at σ=.1, seeds 0–9.

|Rule|Filters|Recall|Curves|F noisy|4 noisy|
|---|---:|---:|---:|---:|---:|
|Full|0|0|.0010|.0026|.0415|
|Set estimated noise to zero|0|0|.0010|.0090|.1469|
|Span / single only|0|0|.0061|.0026|.1471|
|Dense / joint only|.7596|0|.0031|.7525|.0415|
|Baseline|.7596|.6691|.2441|.7525|.3641|

On seed 1002 task 7 the selected curve predicts 1.242 at −2 (truth 1.231).

**Stress tests.** Run `uv run -q --with numpy --with scipy python -m papers.P23.probe` from field. Means over seeds 0–9, P23 / P12 or P13. Four kinks use tasks._curves at public sizes.

|σ|Filters|One kink|Four kinks|
|---|---:|---:|---:|
|0|0 / 0|.0130 / .0182|.0214 / .0246|
|.1|.0026 / .7525|.0487 / .0935|.0415 / .1569|
|.3|.0234 / .7748|.1804 / .2692|.0826 / .1773|

Filters at σ=1e−5 score below .000001 versus .7496. Replacing half the recall labels in expectation with shuffled labels gives zero error.

**Costs.** Most support triples should be locally linear. Clean supports with noisy targets (σ=.1) miscalibrate smoothing, raising four-kink error to .3910. At σ=.3 joint hinges alone beat selection on single-kink tasks (.1727 versus .1804). Eight maps cannot span sixteen independent coefficients in randomly rotated 2×2 blocks. P23 scores .7785 there versus P12’s zero. Independent dense Gaussian maps give .7515, matching baseline.
