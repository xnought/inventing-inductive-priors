# P21 · One discrepancy rule for two kernels

**Claim.** One kernel per regression family and one noise rule suffice for zero public filter error and .0049 curve error. This misses P14’s .0022 on curves but rounds to the same hundredth. Held-out parity remains untested.

**Method.** Import Morozov’s discrepancy principle from inverse problems. Choose the minimum-energy fit whose residual norm is within σ√m for m scalar coordinates. Diagonalize the training kernel and find the ridge strength by scalar root search. If infeasible, keep the least-squares limit subject to the filter check below.

* Filters use P12’s full support span with P14’s empirical second moment. Each feature is one least-squares support map applied to the inputs. Estimate noise variance by averaging support residual sums of squares per residual degree of freedom. Fall back to dense least squares if the design spans every observation or its minimum residual exceeds twice the noise radius, allowing one radius each for support and target error (heuristic, with numerical tolerance).
* Curves use P13’s natural cubic, projecting the |x−x′|³ kernel off affine functions. This penalizes bending. Singular directions drop out, allowing duplicates. With one distinct input return the mean. Estimate σ by median absolute unit-length contrasts annihilating lines on consecutive support triples, divided by Gaussian median .67449.
* Recall imports canon/symmetry_v1 unchanged (S13). S09 motivates shared features. We delete entry tying, block discovery, rehearsal and both model menus.

**Public evidence.** The official command hit a nested sandbox permission error. Direct tasks.build/error scores on the same seeds 1000–1002 follow. Curve errors were .0014/.0015/.0119. On seed 1002 task 7, one active hinge point leaves slope ambiguous (P14 referee). Our cubic scores .0800 there.

|Ablation|Filters|Recall|Curves|
|---|---:|---:|---:|
|Full|0|0|.0049|
|Zero noise radius|0|0|.0049|
|Remove check, allow saturation, or halve allowance|0|0|.0049|
|Replace span with dense|.7596|0|.0049|
|Replace copy with baseline|0|.6691|.0049|
|Replace cubic with line|0|0|.2441|

**Stress tests.** Seeds 0–9, Gaussian noise on supports and training only. Run `uv run -q --with numpy --with scipy python -m papers.P21.probe`.

|Task|Full|Ablation|
|---|---:|---|
|Public filters σ=1e−6|.0000|.7496 zero radius|
|Public filters σ=.1|.0053|.1286 halve allowance|
|Fresh scaled permutations|.7553|1.5810 remove check|
|Independent Gaussian maps, 16 supports|.7550|1.9999 allow saturation|
|Four hinges σ=.1|.0537|.4287 zero radius|
|Four hinges, rounded inputs|.0065|.4012 line|

Both structureless filter rows equal baseline. Noisy four-hinge canon scored .1571.

**Failure.** Assume transferable noise, mostly locally linear support curves, and filters in the observed span with injective measurements for exact recovery. Dimension alone cannot ensure injectivity. Eight supports recovered eight random Gaussian directions (.0000). With nine directions the check discarded partial information (.7519, dense baseline, versus .2086 unchecked).
