# P13 — Choosing curve models at the target sample budget

**Claim.** Replaying the twelve-example problem on dense support curves lets a learner switch from a single hinge to models with multiple bends. This lowers error against canon/symmetry_v1 on two multi-kink extensions of the public generator.

**Method.** For each support curve, draw 16 random training subsets of the target size. Predict the remaining points and average the benchmark’s capped normalized squared error across splits and tasks. Choose the lowest-error rule once per support set. Fit that rule to each new task.

Candidates include the canon’s one-ReLU grid search, linear interpolation, a corner reconstruction rule, a natural cubic spline and two Gaussian kernel ridge regressors with bandwidths 0.12 and 0.35 times the observed span. Linear and corner models extend endpoint secants. The cubic extends endpoint tangents.

For corner reconstruction, consider three consecutive gaps. If the middle secant slope lies strictly between its neighbors, extend the two neighboring lines into the middle gap and join them at their intersection. Otherwise keep the chord. For a single interior kink flanked by straight gaps this recovers both pieces exactly in noiseless arithmetic. Multiple gaps can receive corners independently.

**Public replication.** Three seeds (1000–1002) gave filters 0.0000, recall 0.0000 and curves 0.0043 (per seed 0.0000, 0.0066, 0.0064). Filters and recall delegate unchanged to canon/symmetry_v1.

**Additional experiment.** Run `python -m papers.P13.probe` from the field directory. We varied the kink count in public `tasks._curves`, retaining the public sample sizes and test grid. Means over seeds 0–9 with twelve evaluation tasks each follow.

| Kinks | symmetry_v1 | P13 |
|---|---:|---:|
| 1 | 0.03194 | 0.01824 |
| 2 | 0.11525 | 0.00535 |
| 4 | 0.14823 | 0.02464 |

At four kinks P13 selected the cubic on six seeds and corner reconstruction on four. These comparisons test the whole procedure against one hinge. They do not establish superiority over always using a cubic. Hidden performance is untested.

**Assumption and failure.** Support and target tasks must share predictive regularity and sampling coverage. A narrow triangular pulse at a random location can fall entirely between training points. Even support curves revealing its width cannot locate that task’s pulse.

**Lineage.** S13 and canon/symmetry_v1 supply the single-hinge hypothesis. P13 uses support prediction error to choose its capacity and functional form.
