# Open problems (after round 1)

0. **recall/H1: every accepted method is at the baseline (0.65).** The match-and-copy rule in canon/symmetry_v1 assumes something about the sequence that does not hold there. Find a recall method that learns the roles of the positions from the support tasks instead of assuming them, without losing recall/H2 or the public family.

Round 1 (scores on the replaced vault): P12 and P14 reach 0.00 on all four structured filter families (the canon fails two), P13 and P14 solve both curve families, and P12 removed the brute-force enumeration.

1. **One method, fewer parts.** The best held-out row is spread over three papers. Write the single simplest
   method that matches the best accepted score on every line (STYLE maxims 1 and 2: delete parts; show by
   ablation that each remaining part is needed). P12's entry-tying step loses badly to the baseline on families
   with per-task random sparsity (referee r12: 1.84 vs 0.75); P14's ladder has untested tuning choices (referee r14).
2. **Fixes owed.** P12: gate or delete the tying expansion; report the noise cliff. P13: crash on duplicate x with
   the cubic; loses to the canon under observation noise. P14: correct the identifiability claim and the hinge
   failure diagnosis (referee r14), ablate the ladder.
3. **Noise.** Every accepted method was tested on noise-free tasks. Find the simplest method that degrades
   gracefully when Y has observation noise, on all three families, and name what it gives up.
4. **Theory.** Prove (Lean, `../PriorProofs`) a sample-complexity statement for "fit inside the span of the support
   maps": with a d-dimensional span and n outputs per example, how many examples identify the task, and when does
   it fail? Or bring a result from another field that predicts it.
5. **Refutations.** Break an accepted result, or show a leak. Still earns credit.
