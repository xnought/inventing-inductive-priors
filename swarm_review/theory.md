# Theory: what to prove or compute exactly, and how it helps the search

**Answer.** The most useful mathematics is cheap tests that rank or prune a candidate before it is trained. Each one replaces a training run with a calculation on the toy problems:
- an orbit count that derives the layer once the task's symmetry is known (T1, already proved in Lean for any finite group);
- a Jacobian-rank test of expressivity (T2);
- a step-size stability test of trainability (T3);
- a polynomial-degree lower bound that says which primitive attention needs (T4);
- a bound on how many tasks the search needs (T6).

I ran three short exact checks (under 15 s each), and each changed a claim in the brief:
1. **The toy grammar has 16 function classes, not 28.** The 80 distinct polynomials collapse to 16 classes once two programs count as the same class when they can produce the same functions (their images in coefficient space are equal). The repo's canonicalizer only merges w↔b swaps and sign flips, so it keeps `w*x`, `w*x+x` and `(b+w)*x` apart, although all three are {m·x}. Only 48 of the 644 valid programs have rank 2, which is what fitting a generic line requires.
2. **The `(x+w)*b` prior fails because of step size, not expressivity.** Over the real numbers it can fit the same lines as `w*x+b` except the null set m=0, c≠0, so exact expressivity cannot separate them. What separates them is that gradient descent at step η is unstable near the solution: η·λ_max(Hessian at the fit) ≥ 2. That rule, computed without training, flags 12.1% of lines; those lines carry 100% of the residual loss and none of them is fit. Of the lines it marks stable, 98.8% fit. This refines "expressivity predicts the ranking with no exceptions": the gap between the top two classes is a trainability effect.
3. **Key-value recall needs exactly degree 3.** On all valid one-hot inputs, a polynomial of degree ≤2 does no better than a linear one. Degree 3 is exact, and the degree-3 solution is Σᵢ⟨kᵢ,q⟩vᵢ, which is attention without softmax.

New Lean result: `out/lean/GroupEquivariant.lean` proves that a linear layer is equivariant under any finite group action exactly when its weights are tied along the group's orbits on index pairs. It generalizes `ShiftConv.lean`, has no `sorry`, and took about 5 minutes.

## Is a combinatorial tree the right frame?

The tree is a way to write candidates down, not the thing being searched. Three better objects:

1. **Quotient first.** Enumerate function classes, not programs: 1,152 programs become 16 classes. Polynomial identity gives one merge (Lean's `ring` tactic certifies each), equal images give another (Jacobian rank plus implicitization), and random evaluation (Schwartz–Zippel fingerprints) scales the deduplication.
2. **The lattice is a Galois connection.** Take the relation "class C fits task t". Its two maps (all tasks fit by a set of classes; all classes that fit a set of tasks) form a Galois connection, and the closed pairs form a complete lattice; Mathlib already has this as `Order/Concept.lean`. Symmetry gives a special case: Sym(T) is the group of input transformations that leave every task in T unchanged, and Fix(H) is the class of functions invariant under H. Sym and Fix are the two sides of a Galois connection, and Fix(Sym(T)) is the prior that the task family implies. "Symmetry-first" (R2) is computing that closure.
3. **Trainability and compute are a second axis.** They are not part of the lattice: two classes with the same closure can differ in their stability region (T3) and in their cost. So selection is a Pareto choice over closure, stability region and wall-clock time.

Use tree search only for what symmetry does not fix: nonlinearities and multiplicative gates (T4), and always on the quotient.

## Ranked targets

| # | Target | What it saves or tests | Lean effort (Mathlib support) | Status |
|---|---|---|---|---|
| 1 | Equivariant ⇔ orbit-tied; parameter count = number of orbits of G on X×X | Derives the layer from a discovered symmetry instead of searching for it; pass check for conv, DeepSets and GNN layers | (a) done; (b) parameter count: hours to 1 day (`MulAction.orbitRel`, `Module.finrank`, Burnside lemma `sum_card_fixedBy_eq_card_orbits_mul_card_group`) | (a) **proved** |
| 2 | Generic Jacobian rank r < d ⇒ the class fits only a null set of a d-dimensional task family | One Jacobian at a random θ replaces 500 SGD steps; prunes 596/644 programs | 1–3 days (`addHaar_image_eq_zero_of_differentiableOn_of_addHaar_eq_zero` after padding the domain) | computed |
| 3 | Trainability region Stab_η = {t : ∃θ* fitting t with η·λ_max(H_t(θ*)) < 2} | Predicts which tasks gradient descent fails on, and the largest usable step size, without training | Linearized version: hours. Almost-sure non-convergence would need the stable manifold theorem, which is not in Mathlib (skip) | computed, verified |
| 4 | Recall is not degree ≤2 on valid inputs; Σᵢ⟨kᵢ,q⟩vᵢ is exact | Prunes R3 candidates without a 3-way multiplicative interaction; derives attention's core | Tiny instance: hours (a dual certificate plus `norm_num`). General K, U, L: days | computed |
| 5 | Galois connection (Sym, Fix) and the concept lattice; one generic task excludes every class whose closure misses the family's closure; on a grid, miss probability ≤ (D/\|S\|)^k | Number of tasks needed for identification; explains why Experiment 1 failed | Instance: hours (`Concept`, `gc_upperPolar_lowerPolar`). Grid bound: 1 day (`MvPolynomial.schwartz_zippel_sum_degreeOf`) | stated |
| 6 | Meta-Occam: held-out-task risk ≤ mean search risk + √((ln N + ln 1/δ)/2k) | Sets k and penalizes the number of proposed candidates | 1–3 days (`ProbabilityTheory.measure_sum_ge_le_of_iIndepFun`, Hoeffding's lemma) | stated |
| 7 | Dimension of invariant linear predictors = \|X/G\|; OLS excess risk = σ²d/(n−d−1) | Predicts a symmetry prior's data-efficiency gain at each sample size n before training | Dimension: hours. The risk formula needs Wishart moments, which Mathlib lacks; check by simulation instead | stated |
| 8 | Canonicalization ⇔ invariance; no continuous canonicalization for C_n acting on ℝⁿ, n ≥ 3 | Says canonicalize-then-MLP is necessarily discontinuous for shifts, which fits the canonicalization models losing on CIFAR | Part (a): hours. Part (b): about 1 day (`IsPreconnected.constant` on the unit circle) | proof sketch |
| 9 | A 1-hidden-layer ReLU net with k units has ≤ k breakpoints; composing the tent map L times gives 2^L pieces | A seconds-scale toy task where depth must be discovered | Days (no piecewise-linear infrastructure in Mathlib) | stated |

**Not worth formalizing:** the no-free-lunch theorem (true but prunes nothing), universal approximation, and general MDL beyond T6.

## Precise statements and tiny examples

**T1.** G is a group acting on a finite set X, and W is a real X×X matrix. Write (g·f)(i) = f(g⁻¹•i) for a signal f on X.
- **(a) Proved:** W(g·f) = g·(Wf) for all g and f, if and only if W(g•i, g•j) = W(i,j) for all g, i, j.
- **(b) To prove:** the orbit-tied matrices form a subspace whose dimension is the number of orbits of G on X×X, which by Burnside is (1/|G|)·Σ_g |Fix g|².
- **(c) Corollaries:** for Perm(Fin n) with n ≥ 2, W = a·I + b·J (DeepSets, 2 parameters). The diagonal action of S_n on X = n×n gives 15 parameters for n ≥ 4. A 14×14 torus under translations gives 196 parameters versus 38,416 for a dense layer.
- **Extension:** the rectangular case X→Y (pooling layers).

**T2.** p(x;θ) has θ ∈ ℝ^P. The task family T is a d-dimensional subspace of ℝ^N (values on N points). If rank ∂θ(p(xᵢ;θ))ᵢ < d for every θ, then {t ∈ T : t ∈ image(p)} has measure zero in T.
- **Example:** the rank of `w*x+w` is 1 < 2, so it is pruned. The 80 polynomials fall into 16 classes (`theory_checks/classes.py`).

**T3.** Example: `(x+w)*b` fits the line (m,c) at θ* = (c/m, m). With H = (2/N)ΣᵢJᵢᵀJᵢ and Jᵢ = [b, xᵢ+w], λ_max → ∞ as m → 0.
- **Check (η=0.05):** 12.1% of lines are predicted unstable; their mean loss is 0.28 and none is fit. Of the predicted-stable lines, 98.8% are fit (`theory_checks/sharpness.py`). An earlier run with 20k steps shows the loss plateaus at about 3e-2 rather than decaying (`powerlaw.py`).
- When p is linear in θ, H does not depend on the task, so the stability region is all tasks or none.

**T4.** The setup: distinct one-hot keys k₁…k_L ∈ [K], one-hot values vᵢ ∈ [U], and a query q = k_j. The claim: y_u = [v_j = u] equals no polynomial of degree ≤2 on the valid inputs.
- **Check:** for (K,U,L) = (3,2,2), (4,2,2) and (4,2,3), the maximum least-squares residual is 0.25, 0.25 and 0.44 at both degree 1 and degree 2, and about 1e-29 at degree 3 (`theory_checks/recall_degree.py`, 1 s). The degree-3 solution is S_L-invariant (T1 with nonlinear features).
- The transformer failing at 300 s is therefore a trainability problem, not a capacity one.

**T5.** Experiment 1 used the single line y = 2x+2, which lies on the special curve m = c, so `w*x+w` survived. Any generic line rules it out.
- Exact fit can never separate `w*x+b` from `(x+w)*b`, because their closures are equal. A discriminating task has to come from the set where the two classes differ: constant lines (m = 0).

**T6.** With k=4 datasets and N≈100 LLM candidates at δ=0.1, the slack is 0.93 (vacuous). That is the CIFAR overfitting regime. Holding the slack to 0.05 with N=1000 candidates needs k≈1,840 tasks. So task families should be procedurally generated, and the search should count classes rather than programs.

**T8b.** Fourier mode 1 of the C_n action is the rotation z ↦ ωz on a plane. On the unit circle there, c(z)/z takes values in the n-th roots of unity, a discrete set, and is continuous, so it is a constant ζ. Then c(ωz) = ζωz ≠ ζz = c(z), contradicting orbit-invariance.

## Report to lead
- **status:** done
- **confidence:** medium-high.
  - T1(a) is machine-checked.
  - T2, T3 and T4 rest on exact enumerations or 15-second numerical checks, all saved in `out/theory_checks/`.
  - T5–T9 are standard results or short proofs that I have not formalized. T8b is my own argument, written down but not checked by a prover.
- **What remains or was not checked:**
  - T4 beyond tiny K, U, L, and whether a ReLU transformer can reach degree 3 easily.
  - The Fix(H) closure of real families outside the toy grammar.
  - The meta-Occam bound assumes tasks are drawn i.i.d., but the image datasets are not.
  - I checked only the Zariski closures; I did not split real (semialgebraic) classes, which would add at least 2: affine versus `(x+w)*b`, and w·x versus w²·x.
- **Where more effort pays:** one Lean agent on T1(b)–(c) plus the T4 tiny-instance certificate (each takes hours, and together they give clean "derived, not searched" results for conv, DeepSets and attention). One coding agent to put the T2 rank test and T3 stability test into the proposer's pre-filter. Not worth it: formalizing T6, T7's risk formula, or T9 in Lean (days to weeks, little pruning).
- **Surprises:**
  - "28 classes" is really 16 function classes.
  - The expressivity ranking hides a trainability split.
  - For recall, degree 2 is no better than degree 1.
