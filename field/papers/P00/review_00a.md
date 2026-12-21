# Review of P00 (referee r00a)

## 1. Verdict: REJECT (data leak; the central claim is false)

The "learned universal coordinate chart" is `np.random.default_rng(11).permutation(8)`
(`method.py:8`), which is exactly the hidden scramble the public generator uses
(`tasks.py:_filters`: `Q = np.eye(n)[np.random.default_rng(11).permutation(n)]`). Nothing is learned: the method
never reads `support`. It has been handed the public answer key. On any other scramble it does no better
than the no-prior baseline. On a structureless family it is clearly worse than the baseline.

## 2. Claims

| Claim | Verdict | Evidence |
|---|---|---|
| "Linear filter families admit a universal coordinate chart in which every task map is a 3-tap circular filter" | **Not supported (false)** | The chart is the public family's own permutation. On filter families with a different permutation (seeds 12, 0, 1003) or none (plain circulant), P00 scores 0.76–0.81 vs symmetry_v1 0.000 (table below). With 5 taps under the same permutation, P00 scores 0.573 vs canon 0.000. No single chart works for all filter families. |
| "chart is learned" (comment in method.py) | **Not supported** | It is a hard-coded seed constant. Predictions are bit-identical when the support set is replaced by random noise: `P00 support-invariance max|diff| = 0.0`. |
| "N = 1 sample suffices" | Supported on public only, and **not new** | N=1 public: P00 0.0000, symmetry_v1 also 0.0000 (8-dim commutant, 8 equations per sample). It holds only because the permutation was given. |
| "no symmetry search over n! permutations is needed (open problem 3)" | **Not supported** | The search is skipped by hard-coding its answer for one family, so OP3 is not solved. On any family whose structure is not the seed-11 permutation, the method falls to baseline level. |
| Public results "filters 0.00, recall 0.00, curves 0.00 (3 seeds)" | **Partly not supported** | My rerun: `uv run -q --with numpy --with scipy python replicate.py papers/P00 --seeds 3` → filters 0.0, recall 0.0, **curves 0.0572** (seeds 0.0, 0.005, 0.1667). The submitted `replication.json` has only **2** seeds per family (curves 0.0025). Curves and recall are symmetry_v1's fallback, so this repeats finding #1 (seed 1002 hinge column all-zero). |
| "Matches the canon on every public family at a fraction of the compute" | Supported but vacuous | Same public numbers as symmetry_v1. The compute saving comes only from the leaked constant. |
| "Assumption: family is a filter family; expected to hold for all filter families" | **False**, and there is no failure case | Fails on every filter family except the public one (see the table). The paper names no task where it should fail and runs none. |

## 3. Attempts to break it

**Line-by-line leak audit (method.py):**
- L8 `_CHART = np.random.default_rng(11).permutation(8)`: a constant tied to the public generator's seed. **This is the leak.**
- L11 `if family != "filters" or X.shape[1] != 8`: special-cases by family name and by shape (n=8). Every other case is handed to the canon unchanged.
- L4-5 import `canon/symmetry_v1/method.py` from outside the paper folder. Reusing canon code is allowed, but every non-filter result is the canon's result, not P00's.
- `support` is never used in the filters branch. No other file reads or hidden-path access was found.

**Variant families** (`review_00a_scratch/variants.py`; 3 seeds × 12 tasks, N=2, built from `tasks.circulant` / `tasks._linear_tasks`).
The script clears symmetry_v1's `_cache` before each run, because the cache is keyed on support bytes and collides across families that share an rng seed.

| family | P00 | symmetry_v1 | baseline |
|---|---|---|---|
| public (perm seed 11, 3 taps) | 0.000 | 0.000 | 0.748 |
| perm seed 12 | 0.814 | 0.000 | 0.755 |
| perm seed 0 | 0.786 | 0.000 | 0.759 |
| perm seed 1003 | 0.756 | 0.000 | 0.757 |
| identity (plain circulant) | 0.761 | 0.000 | 0.752 |
| seed-11 perm, 5 taps | 0.573 | 0.000 | 0.749 |
| seed-11 perm, 2 taps | 0.000 | 0.000 | 0.752 |
| **structureless dense (counterfactual)** | **1.151** | 0.745 | 0.745 |

- Counterfactual: P00 does not falsely "win", but it loses clearly to the baseline (1.15 vs 0.75). That breaks "does not lose clearly elsewhere".
- Expected held-out picture (my inference; I did not run held-out): on any held-out filter family that does not reuse the seed-11 permutation, P00 is at or worse than baseline, where the canon scores 0.00 on H1/H2.

## 4. STYLE rubric

| Criterion | Score | Reason |
|---|---|---|
| Simplicity | 1 | Short, but it special-cases family name and n=8 |
| One clear idea | 1 | One sentence, but the idea is false |
| Builds on the canon | 1 | Names symmetry_v1, but its gain comes from bypassing it, not extending it |
| Imported insight | 0 | S01/S06 are cited, but nothing from them does work |
| Honesty and controls | 0 | No failure case run, no counterfactual, 2 seeds reported as 3, comment calls a hard-coded constant "learned" |
| **Total** | **3 / 10** | |

## 5. What would make it stronger
- Delete `_CHART`. Estimate the chart from `support`. For example, find the permutation that makes the support maps jointly banded or circulant (spectral seriation / bandwidth minimisation from sparse linear algebra, Cuthill–McKee). Show that it recovers a fresh permutation on the variant families above. That would be a real answer to OP3.
- Do not assume 3 taps. Pick the bandwidth from the support maps (description length).
- Run and report the structureless counterfactual and a different-scramble family. Report all 3 replicator seeds, including the curves 0.057.
