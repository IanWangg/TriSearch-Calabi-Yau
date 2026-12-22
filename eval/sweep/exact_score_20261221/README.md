# Exact Score paired controls

We compare two ways to use the same single-face proposal distribution. Face Quota ranks the pool with a frozen ensemble, then queries at most 16 children. Exact Score queries the feasible proposals in their original order, then applies the same face quota to their measured utilities for queue admission. The proposal limit of 128 includes infeasible proposals. A fresh feasible evaluation always costs one query and can improve the incumbent, even if the child stays out of the queue. The final pool stops at the budget. A quota gives one slot per represented face in each pass, up to the available batch capacity.

## Axion and Mori

The six cells use the original Face Quota settings at h = 30, 35 and 50, with both starting triangulations and search seed 0. Every feasible proposal is charged in draw order up to the budget. The first 16 Face Quota selections from each search all occur with matching state and objective in the corresponding first pool. Face Quota and Exact Score can diverge on subsequent pools.

| Objective | Traces by scale | Queries each | Utility |
| --- | --- | ---: | --- |
| Axion | [30](results/axion_h30/queries/), [40](results/axion_h35/queries/), [20](results/axion_h50/queries/) | 1,000 | Original log decay constant of the lightest axion in Planck units |
| Mori | [20](results/mori_h30/queries/), [20](results/mori_h35/queries/), [20](results/mori_h50/queries/) | 500 | Negative ray count, active-set reduction with MOSEK |

Each trace includes the initial state at query 0. The 150 files contain 120,000 fresh evaluations and 150 initial values. The rollout files record each pool in `exact_expansions`, including the parent tuple, proposal and feasibility counts, number of evaluated children, and retained query indices in admission order. Query numbers begin at 1 for the first new evaluation. The summary file in each cell describes that method alone.

The [paired results](results/supplement/exact_effects.csv) report Face Quota minus Exact Score at every checkpoint. [Per-start Exact Score records](results/supplement/exact_runs.csv) join the Face Quota rows of [the primary panel](../face_quota_20261221/results/supplement/per_start.csv) by task, scale, index and start. For each polytope, average the differences on its two starts. Resample polytopes 20,000 times with seed 194 for pointwise 95% percentile intervals. Pooled estimates include only scales above training.

| Task | Pooled scales | Gain at 100 | Gain at full budget | Final wins, ties, losses |
| --- | --- | ---: | ---: | ---: |
| Axion | 35, 50 | +0.820 [0.668, 0.979] | +0.608 [0.492, 0.735] | 30, 0, 0 |
| Mori | 30, 35, 50 | +21.300 [17.850, 24.967] | +3.717 [2.833, 4.667] | 28, 2, 0 |

A higher utility is better. A positive Mori gain is the mean number of rays saved. The additional h = 30 axion comparison appears separately in the per-scale results.

## Volume

The [h35](results/h35) and [h50](results/h50) folders contain 120 complete trajectories. Each has query zero followed by 1,000 evaluations. The rollout summaries record every expansion's parent, pool counts, cumulative budget before the expansion and retained query indices. The paired [Face Quota trajectories](../icml_revision_20261220/results/) use the identical starts, face lists and search seeds, with the run identifiers `quota_r0` and `quota_r1`. The suffix is the base search seed. The full comparison has 30 polytopes, two starts and two search seeds per method.

In [volume_effects.csv](results/supplement/volume_effects.csv), positive differences favor Face Quota. At 100 queries the pooled difference is 5.493 [5.034, 5.940] with 30/30 wins. At 1,000 queries it is 1.622 [1.193, 2.021] with 28/30 wins. Each interval uses 20,000 paired bootstrap draws of polytopes with seed 194. The four observations on each polytope stay together. These are pointwise intervals.

[pools.csv](results/supplement/pools.csv) reports the number of feasible first proposals, the log-volume gap between the best feasible child and the best learned selection, and aggregate queue counts. Face Quota includes a best first child in 66/120 cases. The first pools average 112.4 feasible children. Exact Score enters only one pool by query 100 in 104/120 runs.

## Verification

Run from the repository root in the project environment. The checks below use the stored traces, rollouts and rational certificates. No solver or training job is required.

```bash
export PYTHONPATH="$PWD"
study=eval/sweep/exact_score_20261221
(cd "$study" && sha256sum -c results/trajectories.sha256)
(cd "$study" && sha256sum -c results/axion_mori.sha256)
python "$study/scripts/paired_objectives.py"
python "$study/scripts/check.py"
python "$study/scripts/paired.py"
python eval/sweep/icml_revision_20261220/scripts/verify.py "$study/results/supplement"
```

The queue checker replays best-first expansion and retention for each measured pool under the correct optimization direction, including tied ray counts and the last incomplete pool. The volume pairing script checks that the first 16 learned selections occur with the same values in each corresponding first pool. It also recomputes the paired effect after replacing the original winner by its certified volume and after reranking the five best recorded states plus all rescaled solves per run. These checks do not replay the entire search under rational arithmetic.

## Fresh experiments

Use a separate output directory or a clean working copy without archived results for fresh runs. The runners skip completed starts. The code requires the original dataset, CYTools, CYOpt and a MOSEK license. Worker counts below reflect the original machine. Each worker uses a single solver thread.

```bash
study=eval/sweep/exact_score_20261221
bash "$study/scripts/run_other.sh"
bash "$study/scripts/run.sh" 35 28
bash "$study/scripts/run.sh" 50 40
bash "$study/scripts/audit.sh"
python "$study/scripts/paired.py"
```

For a single Axion or Mori cell, call `bash eval/sweep/face_quota_20261221/scripts/search.sh axion 35 20 exact_score` with task, scale and worker count. Use `paired_objectives.py --partial` to check completed records during a run. Use `--prepare` only to create the checksum manifest for a new complete run. Default verification checks the published manifest before exporting tables.

The volume numerical audit also supports starting while the two volume searches run. Its resident loop waits for all 120 trajectories before packing and verifying the certificates. Complete archives retain a hash-bound list of all rescaled states. The final analysis appears in the [paired study](../face_quota_20261221/).
