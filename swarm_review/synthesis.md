# Synthesis: where next for "inventing inductive priors"

## 1. The decision in 5 lines
1. **Stop searching programs; search assumptions.** A candidate is a short set of linear constraints ("commutes with G", "zero outside M", "degree ≤ k"). A null-space solve turns it into a layer in milliseconds. One solver already gives dense, circular conv, causal conv and DeepSets [newpriors; re-run here].
2. **Score priors at a fixed training set size N** (and a fixed wall-clock budget), not on fresh-data streams. Conv, sets and attention are mostly *sample-complexity* priors. Fresh data hides them [ladder].
3. **Use three exact lenses before any training:** E = expressivity (Jacobian rank, quotient classes), S = sample complexity (dimension of the span), D = trainability (η·λ_max < 2) [theory, ladder].
4. **Next 3 experiments:** (1) conv and sets from a discovered symmetry via the compiler; (2) MLP and depth on piecewise-linear targets; (3) attention at fixed N. Each takes seconds to minutes on CPU, and each comes with a theorem.
5. **Look for new priors in non-group structure** (monoids, associativity) and in parametrization. A non-group symmetry already gave a known prior (causal conv).

## 2. Corrections to what we believed
| Brief claim | Corrected | Source |
|---|---|---|
| 28 classes; expressivity predicts the loss ranking "with no exceptions" | **16** classes when two programs count as the same if their images have the same algebraic (Zariski) closure. Reproduced here: 80 polynomials → 16. **≥18** when classes are split by their exact image over the reals (audit counts 18; theory predicts ≥18). Only the split between "fits every line" and the rest holds (all 24 full programs win). Finer ranks fail: `2x+w` scores 12.6 versus 6.63 for a "none" quadratic. The `(x+w)*b` gap is caused by the gradient-descent step size, not expressivity: η·λ_max ≥ 2 flags 12.1% of lines, and those lines carry 100% of the residual loss. | audit, theory |
| Gradient-learned sharing "did not become conv" | **Uninformative.** Dense beat true-conv U (0.945 vs 0.935; 0.940 vs 0.914), so the task never rewarded conv. With λ ≥ 3, U collapsed to zero. The failure itself is real in the given coordinates: projection onto conv keeps 19% / 6% of U's norm. MSR (Zhou et al. 2021) did recover conv from dense weights by meta-learning across filter tasks. | audit, newpriors, lit |
| R3: the transformer can't do recall | The 300 s runs sit exactly at the **modal-value predictor** (14.95%, computed exactly). The task mixes **binding** (pairing keys with values) with retrieval, and tests at 2L with position embeddings never trained. With pair sums as input, the same encoder gets 100%. At V=16, L=4 with fresh data, the MLP, a 2-layer transformer and pair attention all reach 100%. Degree 3 is enough for recall, so this is a trainability or format problem, not a capacity one. Induction succeeded on 1 of 2 seeds. | audit, ladder, theory, newpriors |
| A family of datasets fixes shortcuts; a held-out set catches overfitting | **Weak.** One held-out dataset; augmentation is confounded; at N=300 the CNN wins the search sets. The meta-Occam bound says k=4 tasks gives a vacuous slack (0.93). Bounding it to 0.05 with 1,000 candidates needs about 1,840 tasks, so task families must be procedurally generated. | audit, theory |
| 99% true neighbours, 70% of conv's advantage | **Weak.** No run log for either number. The method assumes square geometry. | audit |

**Lean.** Machine-checked: `ShiftConv.lean` (shift-equivariant ⇔ circular conv), `AffineExpressivity.lean` (3 fits) [audit], and the new `out/lean/GroupEquivariant.lean` (a layer is equivariant under **any finite group** ⇔ its weights are tied along orbits) [theory]. I re-compiled the last file in 3 s; its axioms are only propext, Classical.choice and Quot.sound. Everything else here is computed or stated, not proved: parameter count = number of orbits, the Jacobian-rank prune, the stability rule, recall degree 3, and "no continuous canonicalization".

## 3. Next 3 experiments, in order
| # | Task | Primitives (answer absent) | Pass check | Runtime | Theorem |
|---|---|---|---|---|---|
| **1. Conv and sets from a discovered symmetry** | k=8 random width-3 circular filters on ℝ⁸; held out: width-5 filters. Set family: sum, max, Σx², #>0 on ℝ⁵; held out: median, range. Plus causal (truncating) filters. | Find the symmetry by testing all 8! permutations for commuting with every task, which gives Sym(T). The compiler then takes the null space, giving Fix(Sym(T)). The searcher is never told "shift" or "set". | Recovers exactly Z₈ (or S₅). Compiled subspace = circulant (dim 8) / DeepSets (dim 2) / causal Toeplitz, with principal angles < 1e-6. **Lens S:** held-out MSE < 1e-6 at the N the rank predicts, about 8× fewer samples than dense. | seconds | T1(a) proved. To add: T1(b) parameter count = number of orbits (hours, Burnside); commutant of the nilpotent shift = causal Toeplitz (short, mirrors ShiftConv). |
| **2. MLP and depth** | k=8 random piecewise-linear functions on [−1,1] with ≤3 kinks (held out: 5). Sawtooth tentᵏ, k=2..4 (held out: 5). | Toy grammar extended to 3–4 lines over @ + − *, with and without `max(·,0)`. Search on the **quotient** (Jacobian rank and closure dedup first). | The class contains Σ vⱼ relu(wⱼx+bⱼ)+c and reaches every held-out kink count. With about 30 parameters it picks depth ≥ k (2ᵏ pieces). The stability rule (T3) predicts which deep nets gradient descent fails to train. | seconds to minutes | T9: k ReLU units give ≤ k breakpoints, and the tent map composed L times gives 2ᴸ pieces (stated; Lean would take days, skip). T2 rank prune; T3 stability. |
| **3. Attention at fixed N** | Key-value recall, V=16, L=4, **fixed N=500**. Variants: other vocabularies and pair counts. Held out: 2L, unseen key subsets. | Pair tokens, sum pooling, elementwise product, MLP. Compiler over S_L-equivariant maps of degree ≤3. Softmax and q·k are absent. | Finds Σᵢ⟨kᵢ,q⟩vᵢ. 100% at N=500 and at 2L, while the MLP and transformer score about 35% (measured, 1 seed). Rotation control: about 1/32 against stale labels. Report over 3 seeds. | 20 s per model on CPU | T4: recall is not degree ≤2 on valid inputs, and degree 3 is exact (computed; a Lean proof of a tiny instance takes hours). |

**Workers disagree on order.** Ladder puts MLP first because Donny named it first. I put conv/sets first because the compiler is also the backbone for new priors, it costs milliseconds, and it replaces the uninformative sharing negative. Experiment 3's pairing is still supplied by hand; learning the binding belongs to the positional-encoding rung.

## 4. The reinvention ladder
| Rung | Prior | Toy | Lens | Method |
|---|---|---|---|---|
| 0 | Affine | 16 random lines | E | done (quotient: 16 classes) |
| 1 | MLP, depth | piecewise-linear functions, sawtooth | E + D | quotient program search |
| 2 | Conv, pooling, DeepSets, GNN, low-rank | Z₈ filters, cyclic bit patterns, set functions, 5-node graphs, rank-r maps | S (+E) | compiler, Sym/Fix |
| 3 | Attention, recurrence, positional encoding, gating | fixed-N recall, finite-state languages, "token at position i", latch | E + S | compiler + degree bound; automata search |
| 4 | Residual, normalization, dropout, momentum/Adam | scalar deep chain, scaled features, noisy regression, quadratics | D (closed form) | update-rule search (shared with brain-rule-suite) |

## 5. Route to new priors
**Backbone:** a lattice of assumptions plus the constraint compiler, scored at fixed N and fixed wall-clock on procedurally generated families with a held-out generator. Theory and newpriors reached this independently: theory describes it as the Galois closure Fix(Sym(T)) and the concept lattice; newpriors as null-space dedup and monotone pruning. The lattice gives sound cuts:
- two assumption sets with the same null space are the same prior;
- if a set of constraints cannot fit the family, no superset can.

Tree search stays, but only for nonlinear atoms, and always on the quotient. LLMs propose *constraints*, not code.

**Novelty test:** a candidate is a rediscovery if its null space matches a library entry (or a sum or product of entries). A real prior must also **lose or tie on a counterfactual family** where its assumption is broken.

| Rank | Hypothesis | Pass if | Risk |
|---|---|---|---|
| 1 | **Monoid symmetries** (truncation, coarse-graining): compile the intertwiner of 2→1 block averaging | beats conv+pool on held-out self-similar processes, and its null space is not a known one | may turn out to be wavelets |
| 2 | **Parametrization priors**: same function class, different implicit bias | spread within a class > 5× the seed noise on sparse regression. The `(x+w)*b` result already points this way. | overlaps with known implicit-bias work |
| 3 | **Associativity**: a fold under an associative op compiles to a shared cell on a tree or scan | length-generalizes from 8 to 32 on ≥3 of 4 tasks where GRU and attention fail | GRU may tie |

Approximate symmetry (H2) is close to Residual Pathway Priors. Throughput (H5) should be reported as a measurement on every run, not tested as a hypothesis.

## 6. What to stop doing
- Image benchmarks, and claims based on a single held-out dataset.
- LLM-written model code as the proposer.
- Gradient-relaxed sharing on tasks where dense wins.
- Fresh-data streams for sample-complexity priors.
- Enumerating syntactic programs.
- Single-seed results.
- Saying "exact ranking".
- R3 in its current format.

## 7. Questions for Donny
1. Is "fewer samples at fixed N (and fixed time)" the definition of a prior winning?
2. What may be given? For example, may the search enumerate candidate symmetries, or must they come from data the way R2 did?
3. Are training-procedure priors (residual, normalization, Adam) in scope, or left to brain-rule-suite?
4. Should each rung need a Lean theorem before moving on, or are exact numeric checks enough?

## 8. Sources
`out/audit.md`, `out/theory.md` (+ `theory_checks/`), `out/ladder.md` (`/tmp/ladder/fixed.py`), `out/newpriors.md` (`/tmp/np_check/nullspace.py`), `out/lit.md`, `out/lean/GroupEquivariant.lean`. Repo spot checks: `learn_sharing*_results.txt`, `r3_results_modal_300s.txt`.

## Report to lead
- status: done
- confidence: **medium-high.**
  - Every recommendation traces to a worker.
  - I re-ran three checks: the Lean file compiles with standard axioms; `classes.py` gives 16; `nullspace.py` gives conv/causal/DeepSets/dim 5.
  - I read the sharing and R3 logs and they match the audit.
- what remains / what I could not check:
  - The fixed-N recall result (torch is not installed; 1 seed; the pair model is hand-built).
  - The audit's exact list of 18 real classes.
  - Ladder's runtimes beyond rows 0 and 6.
  - The "8× fewer samples" figure depends on output dimension (ladder's "dense needs N≥64" assumes a scalar output).
- where more effort would pay off:
  - research: 1 builder for `compile.py` plus the fixed-N scorer (Experiment 1, then 3).
  - research: 1 Lean agent for T1(b), the causal-Toeplitz commutant and the T4 tiny certificate.
  - review: 1 agent for 3-seed torch reruns of fixed-N recall.
  - Not worth it: images, broad NAS literature, LLM code proposers.
- surprises:
  - Brief fact 1 is wrong as a ranking (only the binary split holds).
  - Fact 3 is uninformative rather than negative.
  - Fact 5's failure is a modal-value plateau plus a format confound.
  - newpriors cites the induction seed split as evidence against fact 5, but fact 5 is about recall.
