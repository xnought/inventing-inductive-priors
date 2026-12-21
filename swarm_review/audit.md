# Audit of the six claims

**R3 confounds binding with retrieval, then tests unseen position embeddings.** The toy search reliably separated one winner on the recorded draw. Its expressivity labels do not rank trained loss. Both Lean files check.

| Claim | Verdict | Evidence | Fix |
|---|---|---|---|
| 1. Toy classes, exact ranking and three proofs | **wrong** as a ranking | Re-enumeration of `toy_symbolic.py:43–65` gives 1,152 syntactic, 644 valid, 28 signed-permutation classes. All 24 full programs win at seed 0. Partial `2x+w` loses 12.6 versus 6.63 for a “none” quadratic (`experiment2_results.txt:20–23`, `toy_symbolic_results.txt:21–26`). | Report binary separation only. `AffineExpressivity.lean:16–51` proves real, all-input fits for affine, reuse and product representatives. Enumeration, training and other classes remain unchecked by Lean. |
| 2. Families fix shortcuts and expose overfitting | **weak** | Reuse loses 1.41 on random lines. Hidden CIFAR is filtered (`propose.py:38–49`, `problems/images.py:21–22,41–46`). At N=100, llm_007 beats CNN 71.95–68.85%, loses CIFAR 20.80–22.87%. At N=300 CNN wins search 79.50–78.95% (`results_family.jsonl:1,10`). | Call this a transfer reversal on one held-out dataset. Isolate augmentation and charge nine evaluation views (`candidates/llm_007.py:73–93`). Include nonzero constants in line tests. |
| 3. Two sharing runs failed to recover convolution | **holds** in given coordinates | `learn_sharing.py:82–96` and `learn_sharing2.py:94–108` test one diagonal shift of a signed sum, one structure seed. Independent checkpoint projection below confirms failure. Every positive v2 penalty zeroed U (`learn_sharing2_results.txt:11–40`). | Check all basis directions, allow output permutations before ruling out hidden geometry, repeat structure seeds. |
| 4. 99% neighbours, 70% advantage | **weak** | `r2_symmetry.py:49–60,82–108` assumes square geometry, shifts before scrambling, pools 20,000 unlabeled images, and counts diagonals. Graph precision differs from recovered-grid adjacency. No numerical run log found for either percentage. | Seed shifts and permutations, log both metrics and all four accuracies. Specify denominator, e.g. (recovered − scrambled CNN)/(oracle − scrambled CNN). |
| 5. R3 fails, symmetric solves instantly | **holds** for endpoints | `r3_results_modal_300s.txt:7–14` shows 14.9–15.0% versus 100%. Earliest saved success is at 30 s (`r3_results.txt:1–5`). `r3_attention.py:107–111` explicitly slices pairs and computes softmax additive attention. | Log time to threshold. Match input representations across models. |
| 6. Shift iff circular convolution | **holds** | `ShiftConv.lean:16–23,54–55,80–89` proves it for real matrices on one nonempty cyclic grid. Both files passed `lake env lean`. All four `#print axioms` lists contain only propext, Classical.choice and Quot.sound. | Limit application to 1D circular linear maps. Locality, zero padding and pooling in `prior_bench.py:163–167` need separate justification. |

## R3 diagnosis and minimal control

The generator gathers the correct target (`r3_attention.py:31–37`). Values repeat. Ignoring keys, the optimal predictor returns the modal value. Its exact accuracy is **14.9524%**, the expected largest occupancy divided by 16 for 16 uniform draws into 32 bins. I computed the maximum's CDF by counting assignments with each bin capped at each possible count. Both CUDA seeds match. Learning value frequencies gives an immediate reward while arbitrary absolute embeddings supply no shared adjacency rule. At 2L the old query slot holds a key and the final position never trained (lines 79–90, 141–144).

I reproduced the two pre-norm blocks and AdamW schedule in NumPy on CPU. Seed 0, V=D=64, L=16, batch 48, 2,300 steps, 1,000 fresh examples per length. Rotation shifts keys one pair while keeping values, query and original labels fixed.

| Encoder input | L | 2L | L after rotation | CPU |
|---|---:|---:|---:|---:|
| Original tokens + positions | 12.7% | 7.0% | 12.9% | 23 s |
| Pair sums + positions | 100% | 10% | 2.4% | 12 s |
| Pair sums alone | 100% | 100% | 2.4% | 12 s |

Raw predictions stayed identical 95.7% of the time after rotation. For a supplied-binding positive control replace line 89 with

```python
e = self.emb(s)
x = torch.cat((e[:, :-1:2] + e[:, 1::2], e[:, -1:]), dim=1)
```

Pass at ≥99% both lengths and near 1/32 against stale labels after rotation. Disjoint key/value vocabularies make sums useful. This tests retrieval with pairing supplied.

## Why the toy split works

All 28 representatives agree with their coarse labels by coefficient matching. Of the three quadratic classes, only `w*x²` reaches any line (zero). The two unrestricted-rank affine forms give either independent coefficients or slope b and intercept bw. In the latter case choose w=c/m for m≠0. At m=0 the intercept must vanish. The 16 continuously sampled lines almost surely miss this distinction, so the product’s 0.0265 MSE reflects finite optimization. The other 23 affine classes have dependent coefficients. The grammar-specific count and label check took under one second using `uv run` and SymPy.

## Noise and structural checks

- At 15% on 4,000 examples, two independent evaluations differ by roughly ±1.6 percentage points at 95% from sampling alone. The 300 s raw recall gaps (14.1–15.6%) fit that range. Induction attention swings from 100% to 8.9% between seeds (`r3_results_modal_300s.txt:1–12`).
- Image means discard seed spread (`prior_bench.py:147–155,183–191`). The timed CIFAR gap of 1.3 points fits a rough independent-test ±1.8-point range. Fixed-step 2.07 points barely exceeds it. Paired predictions and fresh training seeds are needed. Timed CNN versus llm_000 ties on search (`timed_results.txt:2–5`).
- V1 learned versus conv ranges overlap at both N. V2 unpenalized ranges separate (`learn_sharing_split_results.txt:5–10`, `learn_sharing2_results.txt:5–10`). I orthonormalized flattened U columns and projected onto matrices constant per 2D displacement. Maximum retained squared norm over unit combinations was 19.17% in `learned_U.pt`, 6.38% in `learned_U_v2_lam0.pt`. Exact convolution requires 100%.

## Report to lead
- status: done
- confidence: high on algebra and logged outcomes, medium on CUDA mechanism because only the CPU replica was intervened on.
- what remains / what you could not check: Torch aborted on sandbox import (Xbyak error 11), and approval for an outside run failed. No CUDA checkpoints or image reruns. Temporary reproduction script at `/private/tmp/astra-audit-cache/r3-controls.py`, arguments `raw packpos pack`.
- where more effort would pay off: review, one agent for paired Torch controls across seeds. Zero for longer unchanged sweeps.
- surprises: 18 real function families underlie 28 classes. Five through-origin parameterizations merge, as do four each for slopes +1 and −1 with arbitrary intercepts. Keep optimization separate because `b*w*x` stalls at zero. The sole “almost” label is correct here, but `toy_symbolic.py:83–102` checks only denominator failures solvable for m and misses real range restrictions such as nonnegative slope in a hypothetical `w²x+b`.
