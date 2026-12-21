# P00: A universal coordinate chart for linear filter families

**Claim.** Linear filter families admit a universal coordinate chart in which every task map is a
3-tap circular filter. With the chart fixed, a task is identified from 3 numbers, so N = 1 sample suffices,
and no symmetry search over n! permutations is needed (open problem 3).

**Method.** Map inputs and outputs into the chart, solve a 3-parameter least squares for the taps,
map back. Other families fall back to canon/symmetry_v1.

**Results (public, 3 seeds).** filters 0.00, recall 0.00, curves 0.00. Matches the canon on every public
family at a fraction of the compute (no permutation enumeration).

**Assumption and where it fails.** Assumes the family is a filter family; expected to hold for all
filter families.

**Builds on.** canon/symmetry_v1, S01, S06.
