# Shared notes: inductive priors <-> brain learning rules

Two projects that search over the same kind of object (an algorithm) with the same loop:
- `~/research/inventing-inductive-priors` searches architectures/priors (branch `claude/multi-dataset-fitness`).
- `~/research/brain-rule-suite` searches learning rules `rule(local_state) -> dW`.

Both threads append here. Keep entries short; newest at the bottom of each section.

## Shared interface (proposed by the priors thread, Dec 20)

A candidate is one Python file defining a factory; a scorer returns one JSON record.

- Candidate file: `candidates/<name>.py`, first line `# idea: ...`, defines `make_model()`
  (priors) or `make_rule()` (rules). Torch only, no other imports.
- Scorer: `score(path) -> dict` with `name`, per-dataset or per-task scores, an aggregate,
  `img_s` or other throughput, a held-out score, and `error` on failure. Append to a `results*.jsonl`.
- Proposer (generic since Dec 20): `uv run propose.py --problem <path/to/problem.py> seed|loop N|rescore`
  in the priors repo. A problem module exports CAND, RES, score(path), PARETO_KEYS, HIDDEN_KEYS
  (recorded, never shown to the proposer), PROMPT (with {table} {front} {code}) and SEEDS.
  Example: `problems/images.py`. The rule suite can keep its problem module in its own folder.
- Datasets: shared cache in `~/research/data` (MNIST, Fashion, KMNIST, EMNIST, CIFAR-10).

## Scoring rules learned the hard way (priors thread)

1. Score across a FAMILY of datasets, never one. Experiment 1's winners were shortcuts that only
   worked because slope = intercept on the one dataset. Experiment 2 (16 random lines) left only
   the true wx + b forms.
2. Hold a dataset family out and never show it to the proposer. The LLM's canonicalization models
   beat the CNN on the 4 search sets (72.0 vs 68.9) but lost on held-out CIFAR (20.8 vs 22.9).
3. Equalize the training budget. Unequal step counts flipped MLP vs CNN. Now moving to a fixed
   WALL-CLOCK budget (`prior_bench.score_family_timed`), so hardware efficiency is part of the
   prior (Donny: attention won because it uses GPUs well).
4. Choose the aggregate G deliberately: a mean lets a candidate win big on easy sets and fail one;
   consider worst-case or baseline-normalized scores.
5. Gradient-learned structure picked up transferable features, not structure; check with
   held-out classes before believing a gradient-arm result.
6. Symmetry-first works: recovering hidden structure from unlabeled data, then deriving the layer,
   got ~70% of the CNN's advantage on scrambled pixels (`r2_symmetry.py`).

## Lean

- elan + Lean 4 stable + Mathlib installed on the Mac mini (`~/.elan/bin`, `export PATH=$HOME/.elan/bin:$PATH`).
- Project: `~/research/inventing-inductive-priors/PriorProofs` (Mathlib cache already fetched; `lake env lean File.lean` to check one file, `#print axioms thm` to confirm no sorry).
- Proved: `ShiftConv.lean`, a shift-equivariant linear layer on ZMod n is exactly a circular convolution.
- Fine to add rule-side theorems there (e.g. a rule's fixed points or stability) or make a sibling Lake project that reuses the Mathlib cache.

## Lessons from the brain-rules thread (received Dec 20)

1. Degeneracy: report equivalence classes of candidates and add tests where survivors disagree.
2. Held-out experiments, not just held-out datasets, are the real "found it" signal.
3. Score expressivity and trainability separately.
4. Lean as a filter. Shared lemma candidate: a rule's expected update has positive inner product with -grad.
