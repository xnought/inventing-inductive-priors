# Review of P13: "Choosing curve models at the target sample budget" (reviewer r13)

## 1. Verdict: **accept with fixes**

Every number in the paper replicates exactly. The method does not leak, and on structureless curves it does not beat the baseline. Selecting a model by replaying the 12-point budget on support curves gives a real gain: on the public family it beats every fixed candidate. Two flaws need fixing before held-out evaluation:
- **(a)** The method crashes whenever the training x values contain duplicates and the selected rule is the cubic (`CubicSpline` needs strictly increasing x).
- **(b)** Every non-hinge candidate interpolates the data, so under observation noise the method can lose to canon/symmetry_v1. The paper does not report this result.

All scratch scripts are in `papers/P13/r13/` and run from `field/` with `uv run -q --with numpy --with scipy python <script>`. I never ran replicate.py itself, so `papers/P13/replication.json` is untouched.

## 2. Claims

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Public results over seeds 1000–1002: filters 0, recall 0, curves 0.0043 (0, .0066, .0064) | **supported** | `r13/rep_public.py 20 curves filters recall` calls `replicate.run` for seeds 1000–1019. Curves per seed: 0.0, 0.0066, 0.0064, … Over 20 seeds the means are **P13 0.0014**, sym 0.0137, baseline 0.2828. Filters and recall are 0.0 on all 20 seeds. |
| 2 | Filters and recall delegate unchanged to symmetry_v1 | **supported** | Code: `if family != "curves": return sym.solve(...)`. Scores are identical. |
| 3 | Probe table (kinks 1/2/4: sym .03194/.11525/.14823, P13 .01824/.00535/.02464) | **supported, exactly** | `python -m papers.P13.probe` prints `[0.03194255 0.01823535]`, `[0.11524981 0.00534627]`, `[0.14822672 0.02464324]`. |
| 4 | At 4 kinks the cubic is chosen on 6 seeds and the corner rule on 4 | **supported** | Probe choices: (3,2,3,3,2,3,2,3,3,2). Index 3 is the cubic and index 2 is the corner rule. |
| 5 | The method lowers error against sym on multi-kink extensions | **supported** | My own generator (`r13/variants.py`, 10 seeds × 12 tasks). The cubic column is the "always cubic" ablation the paper concedes it did not run. Results below. |
| 6 | Corner reconstruction recovers a single interior kink flanked by straight gaps exactly | **supported** | `r13/edges.py`: max abs error 2.2e-16. Two kinks inside one gap give 0.12, as expected. |
| 7 | Linear and corner models extend endpoint secants; the cubic extends endpoint tangents | **supported** | Code reading. `i` is clipped to the end gaps, so `between` is false there. The cubic uses `spline(t) + spline'(t)(q - t)`. |
| 8 | "Does not establish superiority over always using a cubic" | **honest, and partly answered** | On public seeds 1000–1019, P13 scores 0.0014, against cubic 0.0025, corner 0.0023, chord 0.0067 and hinge 0.0103 (`edges.py`). Selection beats every fixed rule on the public family. With 2–8 kinks, P13 roughly equals the cubic. |
| 9 | Failure case: a narrow pulse | **partly supported** | The paper names this case but never runs it. I ran it: P13 0.85, sym 1.11, baseline 1.08. The method does fail in absolute terms, but it still scores below the baseline. |
| 10 | "Hidden performance is untested" | n/a | Correct; out of scope for me. |

Claim 5 results (`r13/variants.py`, 10 seeds × 12 tasks):

| Kinks | sym | P13 | always cubic |
|---|---:|---:|---:|
| 2 | 0.125 | 0.0145 | 0.0136 |
| 4 | 0.149 | 0.0069 | 0.0064 |
| 8 | 0.151 | 0.0130 | 0.0131 |

## 3. Attempts to break it

**Leak read.** I read `method.py` line by line:
- The only file it reads outside its own folder is `canon/symmetry_v1/method.py`, which is allowed reuse.
- `default_rng(42)` only shuffles the support subsets. It is not tied to the task generator.
- Nothing special-cases data by shape or by seed. The only branch is on the family name, which the interface allows.
- The `_last` cache is keyed on the support bytes and `n`, so it cannot carry state across support sets.

I found no leak.

**Variants** (`r13/variants.py`; mean over 10 seeds; "→" gives the rule P13 selected):

| Variant | baseline | sym | **P13** | Note |
|---|---:|---:|---:|---|
| 1 kink, public setup | .301 | .0167 | **.0008** | |
| 1 kink, n=6 | .398 | .132 | **.104** | The cubic alone scores .090. |
| 1 kink, n=24 | .251 | .0001 | **.0000** | |
| 4 kinks, n=24 | .322 | .124 | **.0018** | |
| Small support (2 curves × 16 points) | .307 | .0001 | **.0000** | |
| sine | .967 | .799 | **.0050** | → RBF with bandwidth 0.35 |
| quadratic | .672 | .276 | **.0091** | |
| step | .399 | .340 | **.122** | → chord |
| 1 kink, noise σ=0.1 | .316 | .0435 | .0385 | → hinge |
| 1 kink, noise σ=0.3 | .385 | .1905 | .1905 | → hinge |
| 2 kinks, noise σ=0.1 | .385 | .142 | .134 | |
| **4 kinks, noise σ=0.1** | .405 | **.157** | **.181** | **Loses to sym.** Picks the chord on 9 of 10 seeds. |
| 4 kinks, noise σ=0.05 | .401 | .152 | .081 | |
| **Structureless (y is iid noise)** | **1.22** | 1.47 | 1.47 | Does **not** beat the baseline. It picks the hinge, the most rigid rule. Same result with n=24. |

**Robustness** (`r13/edges.py`, `r13/dup.py`):
- **Duplicate x crash.** If training x values repeat and the selected rule is the cubic, the method raises `ValueError: x must be strictly increasing`. I reproduced this with x rounded to 1 decimal, 4 kinks, cubic selected. In the replicator, one exception makes the whole family/variant report `error`. A hidden family on a discrete or grid input would therefore score nothing. Duplicates in the support crash it regardless of which rule wins, because the cubic is always evaluated during selection.
- **Support smaller than or equal to n.** The test split is empty, the error is NaN, and `argmin` silently returns the hinge. That is a safe fallback, but it is accidental.
- **n=2, n=3 and empty support** all run and return finite predictions.

## 4. STYLE rubric

| Criterion | Score | Reason |
|---|---|---|
| Simplicity | 1 | The mechanism is one rule (cross-validated choice). The six-candidate menu, with two hand-set bandwidths and a bespoke corner rule, is partly arbitrary. Candidates were never ablated. RBF with bandwidth 0.12 never won anywhere I looked. |
| One clear idea | 2 | "Choose the prior by replaying the target sample budget on support tasks." |
| Builds on the canon | 2 | Reuses the symmetry_v1 code directly and cites S13. |
| Imported insight | 1 | This is cross-validation / empirical-Bayes model selection (Stone 1974; meta-learning), but the paper never names it. |
| Honesty and controls | 1 | It concedes the always-cubic ablation and the untested hidden set. But it never runs its named failure case, and it reports no structureless control and no noise result. |
| **Total** | **7/10** | |

## 5. What would make it stronger

1. **Fix the crash** (required). Average y over duplicate x before fitting, e.g. with `np.unique(x, return_inverse=True)`, or catch the exception and fall back to the next candidate.
2. **Add one smoothing candidate** (cubic smoothing spline or ridge-regularized RBF), or select a ridge strength. This targets the noisy-kink loss. As it stands, every candidate except the hinge interpolates, so noisy support can only push the choice toward the chord.
3. **Report the controls:** the pulse result, the structureless counterfactual (it does not beat the baseline, which is good news), and the public-seed ablation showing selection beats every fixed rule (0.0014 vs best fixed 0.0023).
4. **Delete RBF 0.12** unless some variant needs it, and name cross-validation as the imported idea.
