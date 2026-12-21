# newpriors: how to find NEW inductive priors, simply

## Answer
**Backbone: assumption search with a constraint compiler.** A candidate is not code. It is a short set of *assumptions*, each a linear constraint on a layer's weights: "commutes with operator G", "zero outside mask M", "tied across index set I", "polynomial of degree ≤ k in the inputs". The compiler computes the null space of the stacked constraints, which gives the layer (milliseconds). The existing scorer then trains it on the k-task family plus a held-out family under a wall-clock budget.

I checked the compiler idea in <1 s with numpy (`/tmp/np_check/nullspace.py`, n=6):

| assumption (generators) | null-space dim | layer it produces |
|---|---|---|
| none | 36 | dense / MLP |
| cyclic shift (group Z_n) | 6 | circular convolution (agrees with `ShiftConv.lean`) |
| **truncating shift, not invertible (a monoid, not a group)** | 6 | **causal convolution** (lower-triangular Toeplitz) |
| S_n (shift + swap) | 2 | DeepSets (aI + b·11ᵀ) |
| S_n, bilinear maps Rⁿ×Rⁿ→Rⁿ | 5 (=Bell(3)) | the pairwise-interaction basis that attention's x_iᵀA x_j·Vx_j term lives in (softmax must be added separately) |

So four known priors come out of one solver. The causal-conv row matters most: **a non-group symmetry already yields a known prior**. That suggests the unexplored space of non-group assumptions is a good place to look for new ones.

**Why this backbone and not a tree over code.** On Donny's open question: a tree over programs is the wrong frame. 1,152 programs collapsed to 28 classes, so the tree is mostly redundancy. Constraint sets instead form a **lattice**: adding a constraint shrinks the null space. That gives two kinds of pruning for free, and both can be proved:
- **Exact dedup.** Two assumption sets with the same null space are the same prior; a rank check settles it.
- **Monotone expressivity.** If a constraint set provably cannot fit the family (the exact-expressivity analysis from the toy track), then every superset fails too.

The search becomes a lattice walk with sound cuts, which is exactly "theory prunes search". It also fits the one method that worked (R2 symmetry-first: discover structure, then derive the layer) and avoids the two that failed (gradient sharing, LLM-written code that overfit).

## (1) Search formulations compared

| formulation | reinvents known priors? | can produce what the LLM hasn't memorized? | cost / candidate | theory behind it | role |
|---|---|---|---|---|---|
| **Assumption search + constraint compiler** | yes: MLP, conv, causal conv, DeepSets, attention's bilinear core (checked above) | yes: operators are discovered from data or enumerated, not recalled | ms to compile + 10–60 s to train a toy | equivariance ⇔ commutant (Lean: ShiftConv); lattice monotonicity | **backbone** |
| Program tree + proved pruning | yes, for tiny grammars | in principle, but blows up fast | ~1 s each, ×10³–10⁶ | symbolic equivalence classes (toy_symbolic) | keep for H3 (parametrization priors), where code shape *is* the prior |
| Symmetry discovery from data (R2) | conv from scrambled pixels, ~70% of conv's gain | yes; it reads the data | seconds | correlation graph → Isomap | **supplies the generators G** to the backbone |
| Gradient relaxations (learned U, soft constraints) | not yet (see audit below) | yes | one training run | weak; collapses easily | fits continuous generators and soft-constraint strength λ (H2) |
| LLM proposer | yes, but from memory | weakest; it overfit the search sets (72.0 vs 68.9 there, lost on held-out CIFAR) | ~$0.01 + training | none | proposes *assumptions in the constraint language*, so its output is checkable and dedupable |
| Library learning across solved tasks | builds on rediscoveries | yes: recurring sub-constraints become new primitives | cheap, offline | MDL / compression | after ~20 tasks are solved, turn common constraint pieces into lattice atoms |
| Zoo of trained toy nets + weight/activation models | detects emergent structure | yes | 100s of training runs | weak | measure ‖GW−WG‖ in trained dense nets to propose candidate G; secondary |

**Audit (affects the brief's fact 3).**
- The gradient-sharing negative is **confounded**. In both learn_sharing testbeds the *dense* model beat the true conv-U (0.945 vs 0.935; 0.940 vs 0.914), so the task never rewarded convolution.
- With LAM ≥ 3, U collapsed to all zeros (accuracy 0.19).
- Conclusion: "gradients can't find conv" is untested, not refuted.
- R3: attention **solved** induction at 300 s on seed 0 (acc_L 1.0) and failed on seed 1. That makes it seed-dependent, not a uniform failure.

## (2) Five falsifiable hypotheses (each toy runs in under an hour on CPU)

| # | where new priors may live | toy experiment | pass / falsified if |
|---|---|---|---|
| H1 | **Monoid / semigroup symmetries**: non-invertible operators like truncation, coarse-graining, deletion. | Compile the intertwiner of 2→1 block-averaging R (W₈R = RW₁₆), stacked across scales. Task family: regression on 6 self-similar 1D processes (random cascades, 1/f noise, sums of bumps at random scales). Held out: 2 new processes. Compare against MLP, conv, conv+pool at N=100, 60 s each. | Pass: the compiled layer beats conv on held-out. Falsified: the null space equals a known one (conv+pool or wavelet, checked by principal angles) **or** it doesn't win. |
| H2 | **Approximate symmetry, with the strength of the prior predictable before training.** | 1D signals whose shift symmetry is broken by a position-dependent gain of strength ε ∈ {0, .1, .3, 1}. Model: W = W_sym + W_free with penalty λ‖W_free‖. Measure the best λ* per ε. Predict λ* from a statistic computed on unlabeled data: how much shifting changes the data covariance (‖ΣG − GΣ‖). | Pass: rank correlation ≥ 0.9 between the predicted and best λ*. Falsified: no monotone relation, so data statistics cannot prune choices of soft prior. |
| H3 | **Priors on parametrization/optimizer, not on function class.** Same expressivity, different implicit bias. | Extend `toy_symbolic` to 3 lines with products of parameters (w₁w₂x, u⊙u−v⊙v). Family: 16 sparse regressions with d=100 and N=30. Group programs by exact expressivity class, then compare test error *within* each class. | Pass: within-class spread exceeds 5× the seed noise. Falsified: same class gives same error, which would mean expressivity is the whole story and the toy-track ranking result generalizes. |
| H4 | **Algebraic structure of the target as a prior**: "the output is a fold under an associative op" compiles to a shared cell on a balanced tree or scan. | Tasks: parity, prefix-sum mod 5, running max, Dyck depth. Train at length 8, test at 32. Compare tree-of-shared-cells vs GRU vs attention vs MLP, 60 s each, 3 seeds. | Pass: the tree length-generalizes on ≥ 3 of 4 tasks where the others don't. Falsified: GRU matches it, which would make associativity a free rediscovery of RNN with no gain. |
| H5 | **Throughput priors differ from sample-efficiency priors** (Donny's attention point). | Compiled layers from H1/H4, each also run as a dense matrix with a mask vs a structured kernel. Sweep the wall-clock budget over 2/8/30/120 s. Predict the winner from (accuracy vs steps curve) × (measured steps/s) taken from 2 s probes. | Pass: the ranking flips with budget **and** the prediction picks the winner in ≥ 80% of cells. Falsified: the ranking doesn't depend on budget, so hardware cost can be ignored on toys. |

## (3) Telling a new prior from a rediscovery or from overfitting

**Novelty is a structural test, not a vibe:**
1. Keep a library of the constraint subspaces of known priors: dense, circulant, causal Toeplitz, DeepSets, graph automorphism, low-rank, diagonal, attention-bilinear, wavelet, and so on.
2. A candidate is a **rediscovery** if its null space equals a library entry, or a direct sum, intersection or tensor product of entries. Check with principal angles to a tolerance of 1e-6.
3. Run a blind-naming probe: give the LLM only the basis matrices. If it names a known architecture, tag it as a likely rediscovery.
4. Require **mechanical provenance**: the generator came from data discovery or enumeration, not from LLM text.

"Not in LLM memory" can't be certified, only made unlikely.

**Overfitting to the family needs three checks:**
- **Held-out generator.** Hide a task family produced by a different process that obeys the same assumption.
- **Counterfactual family.** The same tasks with the assumption deliberately broken. A real prior must *lose or tie* there. Winning on both sides means a generic optimization or capacity trick, not a prior.
- **Short description.** Cap the assumption set at a few generators, so a candidate can't encode the family itself.

## Report to lead
- **status:** done.
- **confidence:** medium.
  - High for the compiler check: I ran it, and four known priors came out of one solver.
  - Medium for the backbone choice: the backbone was not run on any task; nothing beyond the compiler check was run.
  - The hypotheses are designed, not run.
- **what remains:**
  - Attention needs softmax (a normalization prior) on top of the bilinear null space. The constraint language must allow nonlinear atoms (normalization, gating), or attention is only partly reinvented.
  - I did not check the literature on H1 (multiscale and wavelet equivariance exists; novelty is uncertain) or H2 (Residual Pathway Priors, Finzi 2021, is close).
  - I did not open the brain-rule suite.
- **where more effort pays off:**
  - 1 builder agent (research) to write `compile.py` (constraint set → layer) plus the lattice dedup, and to run H4 and H1 first: cheapest, and the most likely to yield something non-group.
  - 1 Lean agent to prove "commutant of the nilpotent shift = causal Toeplitz" for all n (short; it mirrors ShiftConv).
  - It does not pay to spend more on LLM-written code proposals or on image-scale gradient sharing.
- **surprises:**
  - Brief fact 3 is confounded: dense beat conv in the learn_sharing testbed, and U collapsed to zero at LAM ≥ 3.
  - Brief fact 5 overstates the failure: attention solved induction on 1 of 2 seeds at 300 s.
  - Causal convolution falls out of a *non-group* symmetry.
