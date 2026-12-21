# Referee report r21 on P21: "One discrepancy rule for two kernels"

## 1. Verdict: **accept with fixes**

Every public number and every stress-table number replicates exactly. The method does not leak, and it does not beat the baseline on any structureless filter control I built (7 variants). It removes P12's tying/blocks, P14's rehearsal ladder and P13's model menu, and puts Morozov's discrepancy principle in their place. That principle does real work: with a zero noise radius, noisy public filters go from .0053 to .7496 and noisy 4-hinge curves from .054 to .43. This is a credible answer to Open Problem 1 (fewer parts).

The noise claim needs a qualifier the paper does not state. On structured filters with noise, P21 **falls to the dense baseline whenever the number of support tasks is at least N·n, the number of scalar training targets.** Examples: 16 supports at N=2, or 8 supports at N=1. Accepted P14 still scores .002 there. P21 also **loses clearly to the baseline on curves when the training Y is noisy but the supports are clean.** Both are concrete and reproducible, and the paper reports neither. The fixes are textual plus a reported number, so the result does not need rejecting.

All scratch code is in `papers/P21/review_r21_scratch/` (`stress.py`, `compare.py`, `fixtry.py`). Run each from `field/` with `uv run -q --with numpy --with scipy python -m papers.P21.review_r21_scratch.<name>`.

## 2. Claims

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Public 0 / 0 / .0049 (curve seeds .0014/.0015/.0119) | **supported** | `replicate.py papers/P21 --seeds 3` → `filters 0.0, recall 0.0, curves 0.0049`, seeds identical. (I restored the paper's replication.json afterwards; the content was the same.) |
| 1b | "Official command hit a nested sandbox permission error" | **obsolete** | The official replicator ran fine for me in 1.5 s. The paper can just quote it. |
| 2 | Misses P14's .0022 on curves but rounds to the same hundredth | **supported** | With 10 seeds (`--seeds 10`), curves = .0024 and filters/recall = 0 on all seeds. The outlier is still seed 1002 (.0119). |
| 3 | Seed 1002 task 7: one active hinge point, cubic scores .0800 | **supported** | probe: `task 7 0.08000216`. This is consistent with board finding #5 (r14). |
| 4 | Ablation table (public) | **supported (all 6 rows rerun)** | `python -m papers.P21.probe`: exact radius 0/0/.00492, unguarded 0/0/.00492, tight 0, allow-saturated 0. Dense = base .759604, baseline recall .669074, line .244066. The noise radius and the guard do nothing on public; they are justified only by the stress table (see 5). |
| 5 | Stress table (10 seeds) | **supported, every row** | probe output: public σ=1e-6 .0000 vs zero radius .749619. σ=.1 .005293 vs tight .128602. Fresh perms .755252 vs unguarded 1.580974. iid16 .754988 vs saturated 1.999914. Four hinges σ=.1 .053695 vs exact .428664. Rounded inputs .006526. Line .401213. Noisy canon .1571. |
| 6 | Structureless filter rows equal baseline | **supported, and extended** | `stress.py`: iid Gaussian with 2/8/16/32 supports, symmetric matrices, random rank-1 per task, and iid with noise .1 all give P21 = base exactly (e.g. .7515/.7515, .7179/.7179). It does not falsely win anywhere. |
| 7 | Failure case: 8 random directions recovered, 9 → dense .7519 (unchecked .2086) | **supported, and run** | probe: `8 0 → 0.0`, `9 0 → 0.751912, unguarded 0.208553`. |
| 8 | "Degrades gracefully under noise" (implicit in the stress table and the Method section) | **partly supported** | It holds only while #supports < N·n. `compare.py`, circ filters, noise .1 on supports and train: 8 supports P21 .0055 / P14 .0026. **16 supports P21 .7563 (= base) / P14 .0023. N=1 P21 .8799 (= base) / P14 .0065.** Noise .01 with 16 supports: P21 .7523 / P14 .0000. Cause: the eps rank cutoff keeps the noise-inflated directions, so the span saturates and the guard sends it to dense LS. Removing the saturation guard recovers the structured case (.0048) but breaks the iid control (1.9999). |
| 9 | Assumes transferable noise (named) | **assumption named, consequence not run** | Curves with σ=.1 noise on train and clean supports: **P21 .4783 vs baseline .3155**; P14 .0243, sym .0435. With σ estimated as 0 the cubic interpolates the noise. Filters in the same setting fall back safely to base (.7469). |
| 10 | Duplicates allowed (fixes P13's crash) | **supported** | x rounded to integers (5 distinct values): .0317, no crash. All-equal x, two distinct x, a single point, and degenerate supports all return finite output. |
| 11 | Recall = canon symmetry_v1 unchanged | **supported** | `method.py` dispatches to `sym.solve`. Held-out recall/H1 therefore stays at baseline; the paper makes no claim on Open Problem 0. |
| 12 | "Held-out parity remains untested" | **stale** | The folder now has `heldout_coarse.json`: 0/0/0/0/.75, .65/0, 0/0. That ties the best accepted line everywhere and beats it nowhere, at the coarse 0.05 resolution. The paper should report this and state its contribution as Open Problem 1 (same scores, fewer parts), not as a held-out gain. |

## 3. Attempts to break it

**Leak read (method.py line by line).** The only file read is `canon/symmetry_v1/method.py` (via parents[2], which resolves inside the sandbox copy). There are no seeds, no RNG, and nothing tied to the size 8 or the permutation seed 11. Branching is by family name only. The constants are generic: `.67449` (Gaussian MAD), allowance 2, and machine-eps tolerances. Clean.

**Other scrambles and sizes** (`stress.py`): a different scramble per seed gives 0. Also 0: n=12, n=16 with 5 taps, N=1, 3 supports, diagonal maps in a hidden basis with 8 or 16 supports. With 2 supports, or supports with fewer rows than n, it gives exactly base (a safe fallback). Scale invariance: Y×1e±6 and X×1e±3 do not change the curve or filter scores.

**Curves:** k=2 .0136 (sym .125), k=4 .0064 (sym .149), sin .0846 (P14 .155; P13 .0054 is better here), n=6 points .090 (P14 .076). With n=3 points it ties sym at about .49. A step function gives .211 (base .391): imperfect but no worse than base. Structureless curves: P21 1.31 vs base 1.22, so no false win.

**Tested partial fix** (`fixtry.py`): cut the rank by the noise radius, `d > σ²·m`. This recovers 16 supports (.7563 → .0047) and N=1 (.8799 → .0136) while keeping the clean cases at 0. But it then loses on iid noise with 16 supports (.977 vs .756). The saturation test needs a real certificate, such as support leave-one-out containment (board #12), not only a rank count.

**Round-1 flaws the paper says it fixes:**
- P12's tying harm (r12: 1.84) is fixed by deletion: fresh scaled perms .7553 = base.
- P13's duplicate-x crash is fixed.
- P13's loss to the canon under noise is fixed when noise is transferable (k=4 .054 vs sym .157). It is *not* fixed when the noise sits only in the train set (see 9).
- P14's hinge diagnosis is cited correctly.

## 4. STYLE rubric

Simplicity **2** (one mechanism, Morozov, used twice; ablated deletions). One clear idea **2**. Builds on the canon **2** (it names P12 span, P14 second moment, P13 cubic and the canon recall). Imported insight **2** (the discrepancy principle carries the noise results). Honesty and controls **1**: it names and runs a failure, reports structureless controls and the curve loss to P14, but misses the noisy-saturation and train-only-noise failures, and its held-out statement is stale. **Total 9/10.**

## 5. Required fixes and what would make it stronger

1. Report claim 8: noisy filters with #supports ≥ N·n fall to the baseline while P14 stays at .002. State the condition in the Assumption/Failure section.
2. Report the train-only-noise curve row (.478 vs base .316), or guard against it. One option is a floor on σ from the training residual of a line fit.
3. Replace "held-out untested" and the sandbox-error sentence with the real replicator and coarse held-out lines.
4. To be stronger: certify the span with a noise-aware test (support leave-one-out, or the overidentification test from board #12) in place of the `len(d)==len(y)` rule. With that, the noisy-supports regime would beat P14's ladder with fewer parts, not only match it.
