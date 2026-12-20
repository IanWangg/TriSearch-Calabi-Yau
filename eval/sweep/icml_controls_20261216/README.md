# Paired controls for CYJump

This study supplies matched search controls and training-loss comparisons for `paper/main_new.tex`. It uses the original volume study in `../zero_shot_prior_20261124` and the axion and Mori experiments in `../multi_objective_prior_20261129`. The source tree started at `f109473633077576b73501233810ea1810524e84`. Local changes enable the existing random-pool selector on the other objectives and reproduce the original ray-counting backend at each scale.

## Search comparisons

All searches use best-first expansion, the same face-list construction, the first two recorded starting triangulations, a pool limit of 128 unseen proposals and up to 16 feasible evaluations per batch. Feasibility checks are free under the original objective budget. A proposal that was screened is marked as seen. An algorithm's rollout seed derives from 0, its identifier, the polytope index and the start index. The encoding seed depends only on 0 and the polytope index. Methods share starts and the proposal distribution. Realized candidate pools can differ from the first draw and later trajectories can diverge.

| New selector | Objective | Test h | Polytopes | Starts | Queries per start | Total queries |
|---|---|---|---|---|---|---|
| Top 16 by ranker score | Volume | 50 | 10 | 20 | 1,000 | 20,000 |
| Uniform from feasible pool | Volume | 50 | 10 | 20 | 1,000 | 20,000 |
| Direct regression with DPP | Volume | 35, 50 | 20 + 10 | 60 | 1,000 | 60,000 |
| Uniform from feasible pool | Axion | 30, 35, 50 | 15 + 20 + 10 | 90 | 1,000 | 90,000 |
| Uniform from feasible pool | Mori | 30, 35, 50 | 10 + 10 + 10 | 60 | 500 | 30,000 |
| Gap-only ranking with DPP | Volume | 35, 50 | 20 + 10 | 60 | 1,000 | 60,000 |
| Group-standardized MSE with DPP | Volume | 35, 50 | 20 + 10 | 60 | 1,000 | 60,000 |

The 10 primary settings comprise 250 starts and 220,000 logical objective queries after initialization. The extra familiar-scale axion control fills the last missing entry of the matched pool table. The last two rows add four secondary settings. They compare all four training losses online at the two extrapolation scales. In total there are 370 new starts and 340,000 logical queries. The larger-scale comparisons exclude h = 30 on the two continuous objectives. For Mori all three test scales exceed training. We use a positive difference in utility to indicate higher log volume, a higher log axion decay constant or fewer rays. The comparison includes only the method IDs explicitly listed in `scripts/paired_search.py`.

Each config under `configs/` is a one-method specification with fixed parameters. The output folder is `results/{objective}_h{h}_{selector}/`. `random_pool` samples without replacement and uses no model. `top_16` uses the frozen ranker. `mse_dpp` uses the three archived direct MSE networks and the same DPP settings as CYJump, including the embedding directions from each respective model. This changes scores and embeddings jointly. The kernel bandwidth is 0.7 and the log determinant coefficient is 1.

## Results

Overleaf commit `6386de5` reports the study. Commit `b0c239b` updates Figures 2, 5 and 6. The new search outputs cover all 14 settings in this directory. The tables retain all starts. The Mori run at h = 35 resumed from four complete starts and supplied the remaining 16. The three tasks each contribute 30 extrapolation polytopes, with two starts per polytope. The effects below compare methods at the same full budget. Positive values favor CYJump. Brackets show pointwise 95% intervals from resampling polytopes conditional on the fitted models.

| Objective | CYJump minus Random Pool | CYJump minus Top 16 | Faces per expansion, Top 16 → CYJump |
|---|---|---|---|
| Log volume | 0.639 [0.066, 1.179] | 0.820 [0.293, 1.416] | 7.59 → 8.42 |
| Log axion decay constant | 0.271 [0.186, 0.358] | 0.044 [−0.049, 0.149] | 8.64 → 9.24 |
| Mori rays saved | 0.450 [0.083, 0.833] | 0.033 [−0.383, 0.450] | 7.63 → 8.46 |

Top 16 leads at 100 queries on all three objectives. DPP selection expands face coverage on all three, with the clearest full-budget advantage over Top 16 on volume. Across the two volume extrapolation scales, top-weighted ranking gains 0.777 [0.084, 1.447] over direct regression, 0.159 [−0.528, 0.843] over group-standardized regression and 0.573 [−0.092, 1.270] over gap-only ranking. The last two comparisons remain uncertain. Group-standardized regression has the best final mean at h = 50. Gap-only ranking has the highest offline Hit@25% at 53.6%, followed by top-weighted ranking at 51.4%, group-standardized regression at 50.1% and direct regression at 45.3%.

The post-run audit reproduced all 421 paired comparisons from 1,410 start records and checked 64 rows of the manuscript against stored results. The regression suite for ray counting and the two prior studies passed all 47 tests. Auxiliary smoke tests and resumed runs do not add to the query totals above.

## Shared starts in Figures 5 and 6

For each scale we intersect the three objective test sets using polytope and start indices. We include every shared polytope, with indices 4090–4099 at h = 30, 0–9 at h = 35 and 225–234 at h = 50. The four methods are CYJump, Random Pool, Uniform Jump and cached CYOpt. Each uses starts 0 and 1 on the same ten polytopes per scale. Each curve thus averages 20 runs, and each of the nine panels shows 80 runs. The figures display 720 existing trajectories. No additional search queries were required.

At each measured query count q, resample ten polytopes with replacement 2,000 times using NumPy seed q, keeping both starting states together. The curves show means and pointwise 95% intervals. The tables use the full test sets. For example, at h = 35 the final volume gain over Uniform Jump is 0.047 on the ten shared polytopes and 0.814 on all twenty. Figure 2c uses all 15 and 20 polytopes in the two full volume splits. The winner is the method with higher mean best log volume over both starts at 1,000 queries. The win counts for uniform jumps and elementary flips are 13 and 2 at h = 30, then 17 and 3 at h = 35.

## Reproduction

Run from the project root in the sage environment with MOSEK enabled. This run uses Python 3.11, PyTorch 2.4.1, PyG 2.7.0, NumPy 2.3.5, SciPy 1.15.2, MOSEK 11.1.10 and the local CYTools checkout at `eae67f1`. The archived data and checkpoint directories must be present. GPU identifiers below refer to the visible devices on the study host.

```bash
conda activate sage
w=eval/sweep/icml_controls_20261216
mkdir -p "$w/logs"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="$HOME/mosek/mosek.lic"
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

bash "$w/scripts/train_controls.sh" pair_unif 4
bash "$w/scripts/train_controls.sh" std_mse 6
bash "$w/scripts/run_search.sh" volume 50 top_16 4
for selector in mse_dpp gap_dpp std_mse_dpp; do
    for h in 35 50; do
        bash "$w/scripts/run_search.sh" volume "$h" "$selector" 4
    done
done
(
export CUDA_VISIBLE_DEVICES=""
bash "$w/scripts/run_search.sh" volume 50 random_pool 12
for h in 35 30 50; do
    bash "$w/scripts/run_search.sh" axion "$h" random_pool 6
done
for h in 30 35 50; do
    bash "$w/scripts/run_search.sh" mori "$h" random_pool 10
done
)
```

The last search argument is the CPU worker count or workers per GPU on visible GPUs 4, 5 and 6. Worker counts and CPU affinities can be adjusted without changing the paired seeds. The two evaluators support resuming missing starts from JSONL. Run only one writer per output directory. Ray counts use MOSEK. The h = 30 reference benchmark predates active-set reduction. We disable the reduction with `CY_MORI_DIRECT_LP=1` only for that setting. The wrapper unsets it for the larger scales.

## Training and metrics

The two training jobs each fit seeds 1 and 2, reusing archived seed 0. All four losses use the same graph architecture and the same round-two volume cache. Training uses AdamW, a learning rate of 0.0003 with cosine decay, dropout 0.1, weight decay 0.0005, 12 groups per minibatch, accumulation over two minibatches, a maximum of 35 epochs and patience 8. The controls use group-standardized MSE and gap-only pairwise ranking with gamma = 0. The archived comparison ensembles use direct value MSE and top-weighted pairwise ranking with gamma = 1.5.

Run the analyses with the same environment and the GPUs visible again. The offline evaluator also accepts `--device cpu`.

```bash
python "$w/scripts/split_audit.py" > "$w/logs/split_audit.log" 2>&1
python "$w/scripts/training_budget.py" > "$w/logs/training_budget.log" 2>&1
python "$w/scripts/loss_study.py" --device cuda:5 > "$w/logs/loss_study.log" 2>&1
python "$w/scripts/paired_search.py" > "$w/logs/paired_search.log" 2>&1
python "$w/scripts/plot_batches.py" > "$w/logs/plot_batches.log" 2>&1
python "$w/scripts/plot_search_curves.py" > "$w/logs/plot_search_curves.log" 2>&1
```

* `split_audit.json` records source and start checks. The original h = 50 offline and closed-loop sets also have disjoint vertex counts.
* `search_figures.json` records the shared polytope indices, means, intervals, counts, full volume differences and diagnostic inputs. Use `plot_search_curves.py --plot-only` to redraw `design_search_wins.pdf`, `volume_paired.pdf` and `objectives_paired.pdf` from this file.
* `training_budget.json` counts post-initialization feasible labels in both training rounds and the validation split. Epoch hours add the six training and validation histories for each objective. They exclude data collection, caching, auxiliary experiments and initialization. The reuse calculation assumes identical cost per label and a hypothetical saving of half the online budget on every new search.
* `offline_losses.json` records checkpoint hashes, per-seed metrics, ensemble metrics and paired Hit@25% differences. Model scores are standardized per polytope before averaging for offline evaluation. All metrics use the archived groups and their tie-breaking seed. The 2,000 bootstrap draws resample polytopes and retain all their eligible groups. `plots/design_ranking.pdf` uses the ensemble hit rates.
* `coverage.csv` compares greedy and DPP selection using the logged mean number of distinct faces per expansion that received queries, including the last partial batch. Differences are paired by polytope as for search utility. The two methods can visit different states.
* `offline_hits.csv` contains one binary hit per ensemble for each of the 1,396 improving groups. `plots/design_batches.pdf` preserves the validation-pool diagnostics and uses paired gains at both volume extrapolation scales for panel (c).
* `observations.csv` contains the matched archived and new starts used for the controls. The columns `u_0` through `u_1000` give best utility at each recorded query count, with an empty final field for the shorter ray-counting budget. The `new` indicator marks the additional experiments. Original JSONL files stay unchanged.
* `sources.csv`, `benchmarks.csv` and `paired.csv` under `results/analysis/` contain the input hashes, per-scale means and paired effects. Run `paired_search.py --check-only` for an audit of unfinished experiments. The full analysis requires every start, the exact query budget, valid termination, matching initial utility, nondecreasing best utility and matching rollout seeds. It averages paired differences over the two starts on each polytope, sorts by scale and index, then resamples polytopes with replacement 20,000 times using NumPy seed 194. All intervals are pointwise.

The nine loss-control checkpoints referenced by the configs are included. The three original volume checkpoints are in the [inference bundle](../icml_revision_20261220/results/supplement/cyjump.zip). See the [batch setup](../icml_revision_20261220/README.md#run-the-searches-from-the-project-root) for their expected paths. Machine logs and local caches are excluded. Search timings on a shared machine include queue management, feasibility checks, online scoring and objective evaluations. They are descriptive measurements.
