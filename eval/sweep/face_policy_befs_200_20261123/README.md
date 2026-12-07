# Learned face selection with 32 parallel BeFS environments

The primary comparison is the difference in best log CY volume, learned minus uniform,
at 100 objective queries per start. Both methods use 16 proposals per parent and the
same per-polytope codebook. The initial FRST is free. If the search exhausts the
frontier early, its last best value carries forward to the budget.

The fixed seed is 42. The training manifest samples 128 distinct favorable polytopes
without replacement from the h11=15 training split. Each of the 32 workers handles a
shard of four polytopes. A seeded permutation cycles through each shard and through
the four starts of each polytope. Workers run complete searches concurrently while
one GPU model supplies face logits. Each of 200 synchronous optimizer steps uses
32 episodes collected with the same weights. Training starts from uniform face logits.
The actor uses undiscounted best-so-far log-volume gain and the optimizer is Adam
with learning rate 0.0003. An atomic model and optimizer checkpoint supports restart
at the last complete batch.

The final checkpoint is evaluated on 12 preselected test polytopes each at h11=25
and h11=30, using both provided starts. The runner checks source and vertex-set
disjointness. Separate search seeds are derived by the evaluation runner for each
algorithm. The paired confidence interval resamples polytopes within each h11
stratum and keeps both starts together. A difference within 1e-8 in log volume
counts as a tie.

Run from the repository root in the sage environment:

```bash
env CUDA_VISIBLE_DEVICES=GPU-d3b7ae6d-d43c-b563-d732-ce4c3fda17d0 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 taskset -c 20-43 python \
  eval/sweep/face_policy_befs_200_20261123/scripts/run_study.py

env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 20,21 python \
  eval/sweep/face_policy_befs_200_20261123/scripts/plot_paired_gain.py
```

Physical GPU 3 is the sole visible device. Affinity limits the job to 24 logical
CPUs. The training process tree has a 48 GiB RSS budget. The trainer reserves
72 GiB of host available RAM plus a 2 GiB stop margin. The launcher also monitors
available memory through evaluation. See `logs/` for resource records,
`results/training/iterations/` for per-environment outcomes, and
`results/paired_summary.json` for the final comparison. The supplementary plot
in `plots/paired_log_volume_gain.png` shows the paired difference at every query.
Its shaded intervals are pointwise 95% bootstrap intervals over test polytopes.

## Completed training

The 200 updates used 6,400 episodes across all 128 training polytopes and 512
starts. The batch records confirm 32 distinct worker processes and 32 distinct
polytopes in every iteration. The searches made 639,900 objective queries across
62,147 frontier expansions. One episode exhausted its frontier before a feasible
proposal could be queried. The other 6,399 episodes each used all 100 queries.
After a checkpoint export failure on the first iteration, the trainer resumed
with that iteration's saved model and Adam state. The final policy SHA-256 is
`42524ed97575e0756f0b0afc8cc56c007a9a43737a2be4ea9717fa6917f76e03`.

## Held-out results

All 48 paired starts used exactly 100 queries per method, for 9,600 evaluation
queries. Both evaluation runs used the final checkpoint hash recorded above.
Each ratio below is the geometric mean of best volume under the learned policy
divided by best volume under uniform face selection. The intervals use 10,000
stratified polytope bootstrap samples.

| Test set | Paired starts | Volume ratio | 95% interval | Policy wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| h11=25 | 24 | 1.052 | 0.672–1.699 | 11 / 0 / 13 |
| h11=30 | 24 | 1.365 | 0.750–2.502 | 12 / 0 / 12 |
| Combined | 48 | 1.198 | 0.822–1.767 | 23 / 0 / 25 |

The combined mean paired log-volume difference was 0.181. The interval includes
equal performance, and the median start-level volume ratio was 0.962. The data
do not establish a reproducible improvement for this checkpoint at the
100-query budget. This experiment used one training seed and one search per
method per held-out start. The lowest observed host available RAM over training
and evaluation was 158.7 GiB.

## Extension to 1,000 queries

The deeper evaluation uses the frozen iteration-200 checkpoint and the same
48 held-out starts, per-method seeds, FRT codebooks, proposal count, and query
charging rule as the 100-query comparison. Each single-polytope shard copies
both start rows from its original setup and retains the original polytope index.
The standard evaluation CLI runs both methods in separate jobs. Each process
tree is pinned to one CPU, with a 4 GiB RSS budget and one BLAS thread.
Only policy jobs see GPU 3. The launcher supervises up to 24 trees and monitors
host available RAM with a stop threshold of 72 GiB.

The primary endpoint is the geometric mean of the 48 paired volume ratios at
query 1,000. A second estimate compares that ratio to its value at query 100
on the same trajectories. Both intervals use the original stratified polytope
bootstrap with the two starts kept together. The prefix audit checks each
method's seed, state, DNA, objective and running best through query 100.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  taskset -c 20-43 python eval/sweep/face_policy_befs_200_20261123/scripts/run_budget_1000.py
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 20,21 python eval/sweep/face_policy_befs_200_20261123/scripts/analyze_budget_1000.py
```

The raw single-polytope evaluations, paired endpoints, bootstrap estimates, and
prefix audit are under `results/budget_1000/`. Resource records and subprocess
logs are under `logs/budget_1000/`.

All 96 trajectories reached 1,000 charged queries (48,000 per method).
For all 96 trajectories, the initial state and all 100 subsequent queries
matched the previous run on seed, state key, DNA and objective (relative
tolerance 1e-8 for the objective and running best). The lowest available host
RAM recorded by the launcher was 224.7 GiB.

| Test set | Paired starts | Ratio at 100 | Ratio at 1,000 | 95% interval at 1,000 | Wins / ties / losses at 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| h11=25 | 24 | 1.052 | 1.352 | 1.022–1.808 | 13 / 0 / 11 |
| h11=30 | 24 | 1.365 | 1.722 | 1.008–3.112 | 16 / 0 / 8 |
| Combined | 48 | 1.198 | 1.526 | 1.126–2.127 | 29 / 0 / 19 |

At query 1,000 the learned policy attained a higher geometric mean best volume
on these 48 starts. The median start-level ratio was 1.346. The combined ratios
at queries 250 and 500 were 1.906 and 1.712. The relative advantage varied with
depth. Its estimated change from query 100 to query 1,000 was a factor of 1.273
(paired 95% interval 0.835–1.948), leaving the size and direction of that
change uncertain. These intervals describe variation across test polytopes for
this checkpoint and one run per method per start.
