# Review of P12 (referee opus-r12)

## 1. Verdict: **accept with fixes**

The core idea is to fit the target inside the span of the support operators, and failing that, inside that span block by block after a random-mixture SVD. It is correct, fast, leak-free, and it reproduces. It solves the rotated and two-sided block families that `symmetry_v1` cannot, with no permutation enumeration. One of its three parts, the `_ties` expansion, sometimes scores clearly *worse* than dense least squares on families with no shared structure. On those runs it scored up to 1.84 where the baseline scored 0.75. All the harm comes from that one part. It must be gated or deleted before acceptance (fix below, tested). The noise cliff and the named failure case should also be shown with numbers.

All scratch code: `papers/P12/review_r12_scratch/` (`stress.py`, `look.py`, `look2.py`, `addl.py`, `fail.py`, `ablate.py`, `fixtest.py`). Run from `field/` with `uv run -q --with numpy --with scipy python papers/P12/review_r12_scratch/<file>`.

## 2. Claims

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Two examples suffice for public filters | **supported** | `replicate.py papers/P12 --seeds 3` → filters 0.0, recall 0.0, curves 0.0572. `look.py`: public `tasks.build("filters", seed=s)` for s=0..29 has max error 3.3e-29. `stress.py struct`: with a different scramble Q it scores 0.0000, and also 0.0000 with only 2 supports and with N=1 training example. |
| 2 | Also suffices for some families with many more independent coefficients than support tasks | **supported** | `stress.py`: rotblock2 (U·blockdiag 2×2·Vᵀ, n=8: 16 coefficients, 8 supports) P12 0.0000 vs sym 0.7594 / base 0.7594. permblock2 0.0000 vs 0.7450. `addl.py`: n=128 with 256 coefficients gives 1.3e-22. |
| 3 | Discovers these spaces without enumerating permutations | **supported** | Code: the filters path never calls `sym` and has no permutation loop. Timing (`addl.py`): n=32/64/128/256 take 0.0/0.1/0.5/3.1 s for 12 tasks. The canon method cannot run past n≈10. |
| 4 | Public replication numbers (0/0/0.0572; curves seeds 0, 0.005, 0.1667) | **supported** | Same replicator output. The curves score is `symmetry_v1`'s, including the seed-1002 bad task (finding #1). Reporting it is honest. |
| 5 | Additional checks: n=128 rotated 2×2 blocks error <1e-18 vs dense 0.9856; dense n=8 both 0.7633 | **supported** | `addl.py`: P12 1.31e-22, dense 0.9856. Dense Gaussian n=8: P12 0.763, dense 0.7633. |
| 6 | Time O(n³), storage O(n²) | **plausible** | Timings grow about 5–6× per doubling of n. I did not prove the bound. |
| 7 | Assumption: noiseless operators | **supported, and the cliff is sharper than the paper suggests** | `stress.py robust`: support noise 1e-6 sends public_newQ from 0.0000 to 0.7483 (baseline), while sym degrades only to 0.098. rotblock2 already falls to baseline at noise 1e-9 (`_blocks` uses a hard 1e-9 nonzero threshold). |
| 8 | Failure task: a ninth independent dense direction after eight supports defeats both expansions | **supported, but the paper did not run it** | `fail.py`: span of 8 fixed dense matrices → 0.0000. Span of 9 → 0.7446 (= base), span of 12 → 0.7698 (= base). It fails safely. |
| 9 | (implicit, acceptance rule) Does not beat baseline on structureless tasks, and does not lose clearly | **half** | It does not falsely win on dense Gaussian or Haar-orthogonal tasks (supports 2/8/16/20/64/100; N=1/4/8/12): identical to base every time. **It loses clearly** on structureless-per-task sparse families. Fresh random 25% mask per task: 1.1977 vs 0.7476 (2 supports), 0.8523 vs 0.7410 (8 supports). Fresh random scaled permutation per task: 1.8406 vs 0.7484 (8 supports), 0.9404 vs 0.7503 (16). |

## 3. Attempts to break it

**Leaks (read method.py line by line).**
- No hard-coded seed or constant is tied to the generator. `default_rng(0)` only draws the mixture weights.
- Nothing is special-cased by shape or n. The only branch on `family` is the name "filters".
- The only file read outside the folder is `canon/symmetry_v1/method.py`, which is legitimate reuse.
- No state is carried between calls (checked by running the eval tasks in reverse order, `look2.py`).

**Ablation (`ablate.py`, mean of 5 seeds):**

| case | span only | span+ties | span+blocks | full | base |
|---|---|---|---|---|---|
| rot_circulant | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7479 |
| rotblock2 | 0.7594 | 0.7594 | 0.0000 | 0.0000 | 0.7594 |
| permblock4 | 0.7441 | 0.4786 | 0.7441 | 0.4786 | 0.7441 |
| symmetric | 0.7414 | 0.5807 | 0.7414 | 0.5807 | 0.7414 |
| fixed_sparse | 0.7339 | 0.1753 | 0.7339 | 0.1753 | 0.7339 |
| fresh_sparse s=2 | 0.7476 | **1.1977** | 0.7476 | **1.1977** | 0.7476 |
| fresh_perm_scaled s=8 | 0.7484 | **1.8406** | 0.7484 | **1.8406** | 0.7484 |

Span plus blocks never hurts. Ties gives real gains on families with tied entries, symmetry or a shared sparsity pattern, and causes every loss.

**Cause** (`look.py`): `_ties` fixes every entry that is zero in all supports. With few sparse supports these zeros are coincidences: 41 of 64 entries with 2 supports, 22 of 64 with scaled permutations. It then picks this expansion because d < n² and the fit is "consistent". But with d=23–24 ≥ Y.size=16, any fit is consistent, so the consistency check proves nothing. `_span` has a guard against exactly this (`d == s and d >= Y.size`). `_ties` and `_blocks` do not.

**Tested fix** (`fixtest.py`): accept ties only if, leaving out each support task in turn, ties fitted from the other supports on 2 of that task's rows predicts its other rows better than dense least squares does. With the fix, fresh_perm_scaled goes 1.84 → 0.7484 and fresh_sparse s=2 goes 1.20 → 0.7476. The gains are kept: permblock4 0.4786, symmetric 0.5807, fixed_sparse 0.1753, public 0. Fresh_sparse s=8 is still slightly worse than base (0.7947 vs 0.7410).

**Held-out (not my evidence).** `papers/P12/heldout_coarse.json` was already in the folder (written by the editor's run, not by me). It reads filters H1–H5 = 0, 0, 0, 0, 0.75 against canon 0, 0, 0.75, 0.50, 0.75, and leaves recall/curves unchanged. I did not run `--heldout`.

## 4. STYLE rubric

- **Simplicity: 1.** Three mechanisms plus a selection rule. The ties branch is the deletable or gate-able part, and it is also the harmful one.
- **One clear idea: 1.** "Fit the target in the span of the support operators, block by block" fits in a sentence. The paper spends most of its words on two expansions.
- **Builds on the canon: 2.** Reuses symmetry_v1 code and names S09/S13 and what is new.
- **Imported insight: 0.** The random-mixture SVD block finder is a known numerical-linear-algebra method: block-diagonalizing a matrix *-algebra from a generic element (Murota–Kanno–Kojima–Kojima 2010; also the commutant/Wedderburn decomposition from representation theory). It does real work here, but the paper never names it.
- **Honesty and controls: 1.** It names a failure case and the noise assumption, and reports the inherited curves flaw. But it runs neither the failure case nor a structureless control with sparse or degenerate supports, and the noise cliff is not quantified.
- **Total: 5/10.**

## 5. What would make it stronger

1. Gate `_ties` and `_blocks` with a non-vacuous test: leave-one-support-out validation as above, or require d < Y.size. Alternatively, delete `_ties` if the held-out scores do not change. Then report the fresh-mask and scaled-permutation controls.
2. Replace the hard 1e-9 / 1e-8 tolerances with thresholds scaled to the support residuals, so that 1e-6 noise does not fall to baseline while sym survives.
3. Run the named failure case (`fail.py` numbers) and put it in the paper.
4. Name the imported idea (*-algebra block diagonalization / commutant decomposition) and cite it.
5. Recall and curves are pure delegation. Say so in the claim, and claim only filters.
