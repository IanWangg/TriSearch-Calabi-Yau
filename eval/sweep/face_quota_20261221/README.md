# Face Quota against Uniform Jump

The [manuscript supplement](results/supplement/) contains the paired measurements, figure data, nine frozen models, search replay and rational volume certificates. The [plots](plots/) use 10 shared polytopes at each scale and two starts per polytope. The tables use the complete cohorts.

The primary baseline draws up to 16 unseen single-face changes per parent and queries all feasible ones. Face Quota draws up to 128, ranks with a frozen ensemble and queries up to 16 feasible children. Each pass takes the best remaining candidate per face in priority order. When the entire feasible pool fits, use score order. The search budget excludes the known initial value.

## Original axion objective

Maximize `max_lightest_axion_f`. It returns the natural log of the lightest axion decay constant in Planck units. Both the search utility and the archived query value already use this scale. The evaluation uses the original three second-round checkpoints, with no additional training.

| h | Polytopes | Paired starts | Gain at 100 | Gain at 1,000 | Final wins, ties, losses |
|---|---:|---:|---:|---:|---:|
| 30 | 15 | 30 | +0.187 | +0.238 | 12, 0, 3 |
| 35 | 20 | 40 | +0.378 | +0.234 | 18, 0, 2 |
| 50 | 10 | 20 | +0.247 | +0.244 | 8, 0, 2 |
| 35 and 50 | 30 | 60 | +0.334 | +0.237 | 26, 0, 4 |

The pooled pointwise 95% intervals are [0.234, 0.436] and [0.099, 0.354]. The geometric mean ratios of the best decay constants are 1.397 and 1.268. See [estimates.csv](results/supplement/estimates.csv) for all scales and checkpoints.

## Recorded searches

- [Axion h = 30](results/axion_h30), [35](results/axion_h35) and [50](results/axion_h50) provide 90 traces of 1,000 fresh queries each.
- [Mori h = 30](results/mori_h30), [35](results/mori_h35) and [50](results/mori_h50) provide 60 traces of 500 fresh queries each. At h = 30, both reported checkpoints were verified with the direct LP on all 20 starts for Face Quota and Exact Score.
- The primary volume rows use [h = 30](../zero_shot_prior_20261124/results/concern1_test_h30/) and seed 0 of the [two-seed volume archive](../icml_revision_20261220/) at h = 35 and 50. [Exact Score](../exact_score_20261221/) is paired with both of the latter seeds and all 150 axion and Mori searches using their original seed.
- All Uniform Jump rows come from [the original searches](../icml_controls_20261216/results/analysis/sources.csv). The collector checks their hashes, seeds, budgets, utilities and times against the archived data.

The configuration field `rollout_seed_name` preserves the historical random stream. The actual selector is `face_stratified` with `face_cap=1`. The identifier `quota_r0` means Face Quota with base search seed 0. Every trace starts at query 0. For each subsequent query it records the objective, SHA-256 of the full state key and vector of mutable-face entries in order.

## Reproduce the analyses

Run from the repository root in the project environment. The following commands require no new objective evaluations. Keep the checksum verification before regeneration.

```bash
set -e
export PYTHONPATH="$PWD"
study=eval/sweep/face_quota_20261221
exact=eval/sweep/exact_score_20261221
(cd "$study" && sha256sum -c results/trajectories.sha256)
(cd "$exact" && sha256sum -c results/trajectories.sha256)
(cd "$exact" && sha256sum -c results/axion_mori.sha256)
python "$exact/scripts/check.py"
python "$exact/scripts/paired_objectives.py"
python "$exact/scripts/paired.py"
python "$study/scripts/collect_results.py"
python "$study/scripts/archived_controls.py"
python "$study/scripts/plot_quota.py"
python "$study/scripts/plot_search.py"
python "$study/scripts/make_tables.py"
python "$study/scripts/make_release.py"
```

The independent certificate and model checks are described in the [supplement README](results/supplement/README.md). The compressed replay bundle includes the test data, configuration and weights. Its `replay.py` supports the primary methods and Exact Score on all three tasks. The two volume seeds are available at h = 35 and 50.

## Full searches

The original sweep runners use the local favorable data files and checkpoint paths in [configs](configs/). They require the project environment, CYTools, CYOpt and a valid MOSEK license. Run with a clean output location for fresh timing measurements. The scripts skip already completed starts. Each worker uses one solver thread.

```bash
study=eval/sweep/face_quota_20261221
bash "$study/scripts/search.sh" axion 30 30
bash "$study/scripts/search.sh" axion 35 40
bash "$study/scripts/search.sh" axion 50 20
```

The three axion groups ran concurrently via `bash "$study/scripts/run_axion.sh"`. Reduce the final worker argument for smaller machines. Substitute `mori` for `axion` and use up to 20 workers per scale to reproduce the ray-count study. To check the h = 30 ray counts with the original direct solver, source `scripts/env.sh` from this study and run `python "$study/scripts/check_mori.py"` for Face Quota or add `--method exact_score` for the measured-pool control.
