# Review of P23 (referee opus-r23)

## 1. Verdict: **accept with fixes**, conditional on the editor's held-out gate

P23 estimates one noise variance per family and sets ridge strength by the Wiener ratio
noise / prior coefficient variance. It does this for P12's span of support maps on filters and for a
hinge basis on curves. A leave-one-task-out (LOTO) rehearsal picks between two options per family.
The code is short, has no leaks, replicates in the sandbox, and every number in paper.md reproduced to
the printed digits. The noise idea does real work: it is the only thing that cures P12's noise cliff and
P13's noise loss. On noisy curves it also beats P14, the strongest accepted method.

Three things must be fixed in the text before acceptance:
- **Missing comparison with P14 under noise.** The paper compares noise only with P12 and P13. P14
  already degrades gracefully on noisy filters and is slightly *better* than P23 there (.0024 vs .0026,
  .0214 vs .0234). The filter-noise gain is a gain over P12, not over the canon.
- **Untested failure: noisy straight lines.** P23 has no "line only" option. On noisy straight lines
  it scores .130 against the baseline's .035 (3.7× worse).
- **The recall noise claim is vacuous.** canon/symmetry_v1 uses Y only to choose a ±1 offset.

Held-out (`papers/P23/heldout_coarse.json`, written by the editor's run, not by me) shows filters
0/0/0/0/.75, recall .65/0, curves 0/0. That is a tie with the best accepted line everywhere at 0.05
resolution, a win nowhere, and baseline on the counterfactual (.75, so no leak signal). Whether a tie plus
public noise robustness meets "beats the best accepted method somewhere" is the editor's call. On the
evidence I can see, the paper's contribution is robustness to noise, not a held-out gain.

Scratch code is in `papers/P23/review_r23_scratch/` (`stress.py`, `vs_p14.py`). Run it from `field/`
with `uv run -q --with numpy --with scipy python -m papers.P23.review_r23_scratch.<name> [f|c]`.

## 2. Claims

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Public results 0 / 0 / .0010. The paper says the official replicator gave sandbox permission errors | **supported; the error statement is out of date** | `replicate.py papers/P23 --seeds 3` gives 0.0 / 0.0 / 0.001 (curve seeds 0, .0029, 0). With `--seeds 8` it gives 0 / 0 / .0007 (two seeds at .0029, the rest 0). The sandbox ran cleanly, under 1 s per family. Remove the "pending sandbox replication" text. |
| 2 | Ablation table (all five rows, five columns) | **supported, every cell** | `python -m papers.P23.probe` (41 s). Public: full 0/0/.00096; noise=0 0/0/.00096; fixed=0 0/.0061; fixed=1 .7596/.0031; baseline .7596/.6691/.2441. Noisy filters: .0026 / .0090 / .0026 / .7525. Four kinks σ=.1: .0415 / .1469 / .1471 / .0415. I reran all rows, not just two. |
| 3 | Seed 1002 task 7 predicts 1.242 at −2 (truth 1.231) | **supported** | My one-liner gives 1.24186 vs 1.23079, error 3.6e-5. canon/symmetry_v1 scores 2.0 on this task. |
| 4 | Stress table: P23 vs P12/P13 at σ=0, .1, .3 | **supported** | probe: filters .0026/.7525 and .0234/.7748; one kink .0130/.0182, .0487/.0935, .1804/.2692; four kinks .0214/.0246, .0415/.1569, .0826/.1773. |
| 5 | Main claim: estimating noise reduces error relative to P12 (filters) and P13 (curves) | **supported as stated, but it leaves out the strongest competitor** | `vs_p14.py` uses the paper's own noise generator, seeds 0–9, P23 / P14 / sym. Filters σ=.1: .0026 / **.0024** / .7525. σ=.3: .0234 / **.0214** / .7748. One kink σ=.1: **.0487** / .0585 / .0935. σ=.3: **.1804** / .2491. Four kinks σ=.1: **.0415** / .075. σ=.3: **.0826** / .1532. P23 wins on noisy curves, and P14 is slightly ahead on noisy filters. |
| 6 | Filters at σ=1e−5 score below 1e−6 vs P12's .7496 | **supported** | probe row `filters 1e-05`: P23 0.000000, P12 .749619. |
| 7 | Half the recall labels shuffled gives zero error | **true but says nothing about P23** | probe `recall 0.5`: 0.0. In `canon/symmetry_v1/method.py:30-39`, Y is used only to choose offset d∈{+1,−1} by majority vote. P23 passes recall through unchanged, so this is a property of the canon. Delete the claim or say exactly this. P23 does nothing for open problem 0 (recall/H1 stays .65). |
| 8 | Costs: clean support with noisy targets gives four-kink error .3910 | **supported** | probe: `four clean support only 0.39096`. That is worse than P13's .157 in the same setting with noisy supports. |
| 9 | Costs: at σ=.3 joint alone beats selection on one kink (.1727 vs .1804) | **supported** | probe `curves 0.3`: fixed=1 .172718, full .180383. |
| 10 | Costs: rotated 2×2 blocks .7785 vs P12 0. Dense Gaussian .7515 = baseline | **supported** | probe: blocks P23 .77847, P12 0, baseline .750921. Dense .751473, identical to baseline. On blocks P23 sits slightly *above* the baseline (+.028), which is a small loss. |
| 11 | The second-difference contrast annihilates lines at unequal spacing and has unit norm | **supported (algebra)** | The contrast is y₂h₀ − y₁(h₀+h₁) + y₀h₁. It is zero for y=ax+b, and the norm is √(h₀²+h₁²+(h₀+h₁)²), as coded at `method.py:41`. The one-hinge score `rss + lam·power·log(den)` equals noise × (−2 log marginal likelihood) up to a constant. It is a correct Gaussian evidence. |
| 12 | Assumption: support and target noise have the same scale | **named and run** | See row 8, and my `stress.py` rows with sigs≠sig. |

## 3. Attempts to break it

**Leaks (read method.py line by line).**
- No seeds, no permutation, no n=8 or N=2 constants.
- Constants: 401 knots over the support x-range, .67449 (Gaussian MAD), a 1e-10 ridge floor, and the factor 2 in the slope budget.
- The only external file is `canon/symmetry_v1/method.py`, loaded via `parents[2]`. That path exists in the sandbox copy.
- The family string chooses filters, recall or curves. Anything else goes to curves.
- `heldout_coarse.json` was written by the replicator's held-out run (it has the same timestamp as replication.json). I did not run `--heldout`.

**Filters (`stress.py f`). 4 seeds × 12 tasks, n=8, 8 supports, N=2 unless stated. Columns: P23 / P12 / P14 / sym / base.**

| family | result | comment |
|---|---|---|
| circulant, new scramble | 0 / 0 / 0 / 0 / .7496 | no dependence on the public scramble |
| 5-tap circulant | 0 / 0 / 0 / 0 / .7472 | |
| R·diag·Rᵀ, random rotation | 0 / 0 / .3588 / .7664 / .7664 | better than P14 |
| shared rank-2 (U diag Vᵀ) | 0 / 0 / 0 / .7576 / .7576 | |
| symmetric A+Aᵀ (fresh per task) | **.7402 / .5711** / .7402 / .7402 / .7402 | **loses clearly to P12.** P12's tying expansion, which P23 deleted, finds symmetry. Not reported in the paper. |
| dense Gaussian (no structure) | .7452 = all | does not falsely win |
| per-task random 25% sparsity | .7585 = base (P12 .8652) | r12's flaw does not appear in P23 |
| per-task random scaled permutation | .7378 = base (P12 1.0636) | same |
| circulant, σ=.1 on both | .0030 / .7533 / .0027 / .0084 / .7533 | |
| R·diag·Rᵀ, σ=.1 | **.1571** / .7709 / .3931 / .7709 | best |
| circulant σ=.1, 32 supports | .0015 / .7577 / .0013 | |
| circulant, clean support, noisy target | .0016 / .7533 / .0050 | |
| circulant, noisy support, clean target | .0011 / .7496 / .0011 / **0** (sym) | |
| circulant σ=.1, **2 supports** | **.5386** / .7600 / .9724 / **.0368** | LOTO rehearsal with one remaining support; loses to the canon |
| R·diag·Rᵀ, **N=1** | **.4440** / **0** / .5761 / .8867 | rehearsal flaw, below |
| n=16 circulant, σ=0 / σ=.1 | 0 / 0 / 0 and .0052 / .8797 / .0040 | (sym skipped: enumerating 16! permutations kills the process) |
| n=16 dense | .8768 = base | |

**A flaw in the rehearsal (new).** When the number of supports equals the span dimension, every
leave-one-out fold builds a span one dimension too small. The span option then looks bad in rehearsal, and
P23 sometimes picks dense least squares. For R·diag·Rᵀ with N=1, the span alone (`fixed=0`) scores 0,
dense scores .8867, and the automatic choice scores .444 with 8 supports. With 9 or 12 supports it
scores 0. P14's ladder has the same LOTO structure. The fix is cheap: when the span fits the training
data with zero residual on more equations than coefficients, use it without rehearsal. P24's
overidentification gate (board #12) is the same idea.

**Curves (`stress.py c`). 6 seeds × 12 tasks, N=12, x∈[−2,2]. Columns: P23 / P13 / P14 / sym / base.**

| family | result | comment |
|---|---|---|
| 1 / 2 / 4 kinks | .0014/.0023/.0001 · .0088/.0083/.0078 · .0031/.0028/.0046 | ties |
| quadratic | **.0038** / .0042 / .0143 | |
| sine | .0231 / **.0008** / .0671 | sees curvature as noise and over-smooths; P13 is 30× better |
| \|x−t\|+.5\|x+t\| | **.0341** / .0419 / .0549 | |
| step | .1840 / .1624 / .1624 | |
| straight line, σ=0 | .0002 / 0 / 0 / .0018 / 0 | |
| **straight line, σ=.1** | **.1300** / .1117 / **.0353** / .1126 / **.0353** | **3.7× worse than the baseline. Unreported failure.** Neither option can return a plain line fit, so noise is fitted with hinges. |
| quad σ=.1 / sine σ=.1 / 1 kink σ=.1 | **.0138**/.1113/.0410 · **.2202**/.3047/.2405 · .0213/.0410/**.0184** | |
| structureless (random 64-point interpolant) | 1.2438 / 1.3709 / 1.0725 / 1.38 / 1.1849 | does not falsely win; slightly worse than the baseline |
| x∈[0,100], y×50 | .0014 / .0031 | scale-free, as the method claims |
| duplicated x (every third point repeated) | .0144 / **P13 crashes (ValueError)** / .0285 | r13's flaw is fixed in P23 |
| N=6 | .0391 / .0988 (best on both) | |
| N=40 | ≈0 | |
| clean target, noisy support | .0045 / .0018 / .0001 | the ridge is mis-set when support noise ≠ target noise (the assumption named in the paper) |

**Round-1 flaws that P23 says it fixes.**

| paper | flaw flagged in round 1 | fixed in P23? | evidence |
|---|---|---|---|
| P12 (r12) | tying loses to the baseline on per-task sparse/permutation families | **yes** | ties deleted; .7585 and .7378 = baseline |
| P12 (r12) | noise cliff at 1e-6 | **yes** | σ=1e-5 gives 0 |
| P12 (r12) | vacuous consistency check | **yes** | deleted |
| P13 (r13) | crash on duplicate x | **yes** | no crash; .0144 |
| P13 (r13) | loses to the canon under noise | **yes** | .0487 vs sym .0935 |
| P14 (r14) | hinge diagnosis for seed 1002 task 7 | **consistent** | P23's prediction is correct there (row 3) |

Deleting P12's blocks and ties costs P23 two families. Rotated blocks: .78 vs 0, which the paper reports.
Symmetric maps: .74 vs .57, which it does not report. The held-out coarse scores suggest neither
family is in the vault.

## 4. STYLE rubric

| criterion | score | reason |
|---|---|---|
| Simplicity | 2 | Ties, blocks and the consistency test are deleted. Two options per family; the ablation shows both are needed. |
| One clear idea | 2 | "Price the fit by the support residuals: ridge = noise / prior variance." The paper is about that. |
| Builds on the canon | 2 | Names P12's span, P14's rehearsal, P13's replacement, symmetry_v1 recall and S09/S13. Says what code is new. |
| Imported insight | 2 | Wiener filtering, robust MAD noise estimation and Gaussian evidence. The noise=0 ablation shows it matters (.0090 vs .0026; .1469 vs .0415). |
| Honesty and controls | 1 | Failure cases are named and run (blocks, clean support, σ=.3), and the structureless control is run. But it leaves out P14 under noise, where P14 is slightly better on filters. It misses noisy straight lines (3.7× worse than the baseline) and over-smoothing of smooth curves (sine). The recall robustness claim belongs to the canon. |
| **Total** | **9 / 10** | |

## 5. What would make it stronger

1. Add P14 to the noise tables and state the result plainly: equal on noisy filters, better on noisy
   curves.
2. Add "straight line" as a third curve option: zero hinges, intercept plus slope, also priced by
   evidence. The one-hinge evidence comparison already has the form to choose it. This should cure the
   noisy-line failure. Rerun with the line option ablated.
3. Gate the rehearsal. When the support span fits the training data exactly with more equations than
   coefficients, skip LOTO. This fixes R·diag·Rᵀ at N=1 (.444 → 0) and the 2-support case. Cite P24 if
   you use its gate.
4. Report symmetric maps (.74 vs P12 .57) as a cost of deleting ties, or bring back a gated tie.
5. Fix the noise estimate for smooth families. Second differences mistake curvature for noise (sine
   .023 vs P13 .0008). A pooled-residual estimate from the rehearsal fits would not have this bias.
6. Delete the recall-shuffle sentence and the "pending sandbox" text.
