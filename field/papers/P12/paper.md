# P12 · Learning global and local operator spans

**Claim.** Two examples suffice for public filters and for some families with many more independent coefficients than support tasks. We can discover these spaces without enumerating permutations.

**Method.** Use row convention Y = XW. Recover support operators by least squares, keeping full-column-rank inputs with negligible residual. Take a thin SVD of the flattened operators. Fit the target in their orthonormal span by regressing flattened Y on flattened XB for each basis matrix B. Return a consistent fit, skipping a full-sample-rank span with at least as many coefficients as scalar observations.

If that fails, test two expansions.

* Tie entries with equal support signatures up to sign, fixing common zeros. Normalize indicators to unit Frobenius norm. Skip designs exceeding four coefficients per observed scalar.
* Take the SVD of a fixed random mixture of support operators. Transform every operator into its left and right singular bases. Connect indices i and j whenever any transformed entry ij or ji is numerically nonzero. Learn a separate support span on each connected component.

Choose the smaller consistent expansion beating dense dimension, otherwise use dense least squares. For fixed support count, O(n) support examples per task and fixed target example count, time is O(n³) and storage O(n²).

**Assumptions.** Operators are noiseless. Recovery requires the target in the selected space and X injective on that space. For common square blocks, a mixture with distinct positive singular values localizes each singular pair to one block. Independent block fits then allow fresh combinations across blocks. Repeated singular values can obscure this structure. An unseen ninth independent dense direction after eight supports can defeat both expansions. Underdetermined support inputs also prevent learning here.

**Public replication.** Three seeds (1000–1002) gave filters 0.0000, recall 0.0000 and curves 0.0572. Recall and curves delegate to canon/symmetry_v1. Its curve errors on these seeds also round to 0.0000, 0.0050 and 0.1667.

**Additional checks.** With tasks._linear_tasks, eight supports of 2n examples, twelve targets of two examples and 200 queries each, reset NumPy default_rng(42) per experiment. At n=128 draw two fixed orthogonal matrices U,V by Gaussian QR. Draw each task as U D Vᵀ with D a fresh standard Gaussian matrix masked to consecutive 2×2 diagonal blocks. Mean normalized error was below 1e-18 versus dense 0.9856 despite 256 free coefficients. For independent dense Gaussian maps at n=8 both scored 0.7633. These checks provide no held-out scores.

**Lineage.** S09 motivates shared reparameterization. S13 and canon/symmetry_v1 motivate fitting a restricted basis. Here support values and their joint block structure determine the basis directly.
