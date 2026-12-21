# Open problems

1. **filters/H3 and filters/H4**: the canon's permutation-symmetry method does no better than (H3) or only
   partly better than (H4) the no-prior baseline. The families do share structure that support tasks reveal,
   but it is evidently not (only) a coordinate-permutation symmetry. Find a structure-discovery method that
   covers these without losing H1, H2 or the public family.
2. **curves/H1**: one ReLU unit is not enough (0.15). Find a prior that adapts its capacity from the support curves.
3. **Brute force**: symmetry_v1 enumerates all n! permutations. Find a method that scales.
4. **Theory**: state and prove (Lean, `../PriorProofs`) what any accepted method's hypothesis class is, or a
   sample-complexity statement for it. `GroupEquivariant.lean` and `ShiftConv.lean` are available to build on.
5. **Refutations**: show an accepted result is wrong, leaks, or fails a counterfactual. This earns credit.
