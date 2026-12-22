# Exact Score paired volume control

We compare two ways to use the same single-face proposal distribution. Face Quota ranks the pool with a frozen ensemble, then queries at most 16 children. Exact Score queries the feasible proposals in their original order, then applies the same face quota to their measured utilities for queue admission. The proposal limit of 128 includes infeasible proposals. A fresh feasible evaluation always costs one query and can improve the incumbent, even if the child stays out of the queue. The final pool stops at the budget. A quota gives one slot per represented face in each pass, up to the available batch capacity.

## Data

The [h35](results/h35) and [h50](results/h50) folders contain 120 complete trajectories. Each has query zero followed by 1,000 evaluations. The rollout summaries record every expansion's parent, pool counts, cumulative budget before the expansion and retained query indices. The paired [Face Quota trajectories](../icml_revision_20261220/results/) use the identical starts, face lists and search seeds, with the run identifiers `quota_r0` and `quota_r1`. The suffix is the base search seed. The full comparison has 30 polytopes, two starts and two search seeds per method.

In [volume_effects.csv](results/supplement/volume_effects.csv), positive differences favor Face Quota. At 100 queries the pooled difference is 5.493 [5.034, 5.940] with 30/30 wins. At 1,000 queries it is 1.622 [1.193, 2.021] with 28/30 wins. Each interval uses 20,000 paired bootstrap draws of polytopes with seed 194. The four observations on each polytope stay together. These are pointwise intervals.

[pools.csv](results/supplement/pools.csv) reports the number of feasible first proposals, the log-volume gap between the best feasible child and the best learned selection, and aggregate queue counts. Face Quota includes a best first child in 66/120 cases. The first pools average 112.4 feasible children. Exact Score enters only one pool by query 100 in 104/120 runs.

## Verification

Run from the repository root in the project environment. The checks below use the stored traces, rollouts and rational certificates. No solver or training job is required.

```bash
export PYTHONPATH="$PWD"
study=eval/sweep/exact_score_20261221
(cd "$study" && sha256sum -c results/trajectories.sha256)
python "$study/scripts/check.py"
python "$study/scripts/paired.py"
python eval/sweep/icml_revision_20261220/scripts/verify.py "$study/results/supplement"
```

The queue checker replays best-first expansion and retention for each measured pool. The pairing script checks that the first 16 learned selections occur with the same values in each corresponding first pool. It also recomputes the paired effect after replacing the original winner by its certified volume and after reranking the five best recorded states plus all rescaled solves per run. These checks do not replay the entire search under rational arithmetic.

## Fresh experiments

Use a separate output directory or a clean working copy without archived results for fresh runs. The runners skip completed starts. The code requires the original dataset, CYTools, CYOpt and a MOSEK license. Worker counts below reflect the original machine. Each worker uses a single solver thread.

```bash
study=eval/sweep/exact_score_20261221
bash "$study/scripts/run.sh" 35 28
bash "$study/scripts/run.sh" 50 40
bash "$study/scripts/audit.sh"
python "$study/scripts/paired.py"
```

The numerical audit also supports starting while the two searches run. Its resident loop waits for all 120 trajectories before packing and verifying the certificates. Complete archives retain a hash-bound list of all rescaled states. The final analysis appears in the [paired study](../face_quota_20261221/).
