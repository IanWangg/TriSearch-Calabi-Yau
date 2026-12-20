# Volume search with shuffled scores

## Design

Start from the fixed extrapolation test sets and the deployed volume ensemble in the existing CYJump study. The training data, model weights, inputs, proposal mechanism, feasibility oracle, batch size, DPP similarity parameters and best-first queue are identical in both arms. The published volume reference ran on a different device. Use the new CPU rerun with correctly assigned scores as the primary comparator to remove that device difference. Both arms score on CPU. We make no speed claim for this experiment.

Each rollout builds the same face lists from both stored starts, using the archive's seed 0, a 12-point enumeration threshold and up to 1,000 samples per larger face. The two arms share the original rollout seed derived with the algorithm key `r2_dpp_map`. The primary contrast is the best log volume with aligned scores minus that with randomly permuted scores at 1,000 fresh objective queries. Read 100 and 500 from the same trajectories. Use all 30 polytopes at h = 35 and 50, with two starts per polytope, and report each scale separately. We use seed 194 and 20,000 paired bootstrap replicates over polytopes, as in the main paper.

| Config | Rule | Queries per start | Polytopes at 35 / 50 | Total queries |
|---|---|---:|---:|---:|
| aligned_scores | Original DPP with correctly assigned scores | 1000 | 20 / 10 | 60000 |
| permuted_scores | Same DPP with a uniform permutation of the feasible scores | 1000 | 20 / 10 | 60000 |

The ranker scores up to 128 proposed edits with the three frozen round-two checkpoints listed in `configs/`. At each expansion we keep each feasible edit aligned with its embedding direction. The similarity matrix is constructed before the permutation with bandwidth 0.7 and no score projection. Only the correspondence between scalar ensemble scores and feasible candidates changes. A dedicated NumPy generator seeded by `derive_seed(rollout_seed, "score_permutation")` draws one permutation per nonempty feasible pool. Fixed points are allowed. The greedy MAP routine and its log determinant coefficient of 1 are unchanged. The algorithm considers at most 16 edits, including the usual score ordering when all feasible edits fit. Later parents and pools may differ. This ablation retains learned representations throughout.

## Running the searches

Run in the sage environment from the project root. The original samples, CYTools, CYOpt, MOSEK and the three original volume checkpoints must be available. Run a single writer per (h, arm). The second argument is a maximum number of CPU workers and can be adjusted to host capacity. The script supports resuming at completed start boundaries.

```bash
a=eval/sweep/icml_permutation_20261220
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="$HOME/mosek/mosek.lic"
export CUDA_VISIBLE_DEVICES="" CPU_ONLY_PYG=1
mkdir -p "$a"/{logs,results}
for h in 50 35; do
    for arm in permuted_scores aligned_scores; do
        bash "$a/scripts/run_volume.sh" "$h" 4 "$arm"
    done
done
```

`CPU_ONLY_PYG=1` uses PyTorch's MKL availability flag during the import of PyTorch Geometric. This avoids an unavailable GPU driver's hardware query. It has no effect on model parameters or selection. Omit the flag on a normally functioning host. The launcher reuses the original volume evaluator and the same budget checks. Each `results/volume_h{h}_{arm}/rollouts.jsonl` contains one record per completed start.

## State equivalence and test sets

```bash
for h in 25 30 35 50; do
    python "$a/scripts/check_representatives.py" --h "$h" --out-dir "$a/results/representatives" > "$a/logs/representatives_h$h.log" 2>&1
done
d="$a/results/supplement"
python "$a/scripts/prepare_supplement.py" --out-dir "$d"
python "$a/scripts/check_supplement.py" "$d"
python "$a/scripts/instance_table.py" "$d"
```

For each supplied FRST, force a fresh decode of its tuple without the initial-state shortcut. Compare the full simplices, labeled face restrictions, divisor basis, charge matrix, sorted integer generator rows and intersection tensors. Re-evaluate both continuous objectives and count rays with the MOSEK backend. These checks are separate from the query budgets and use only benchmark starting states. Face counts and codebook digests are reconstructed with the archived seeds. The export also checks every source hash and start from the earlier controls, verifies the auxiliary Mori cohort, and checks the test source IDs against every fit and validation split. The last two scripts work directly with the released supplement and need no geometry solver.

## Results and checks

All four sets completed with exactly 1,000 fresh queries per trajectory. The aligned rerun reproduced every recorded best value of the original 60 trajectories at 0, 50, 100, 250, 500 and 1,000. The log-volume gains below compare aligned and shuffled scores with the same kernel rule.

| Queries | h = 35, n = 20 | h = 50, n = 10 | Pooled gain and paired 95% interval | Pooled wins |
|---:|---:|---:|---:|---:|
| 100 | 1.794 | 2.849 | 2.146 [1.667, 2.655] | 30/30 |
| 500 | 0.455 | 1.088 | 0.666 [0.151, 1.176] | 21/30 |
| 1000 | 0.574 | 0.841 | 0.663 [0.093, 1.217] | 19/30 |

At full budget both scale-specific intervals include zero. The pooled estimate is positive, with leave-one-out means from 0.579 to 0.785. This measures the cumulative effect of using the right scores from the start, including any benefit carried forward from earlier decisions. The intervals condition on one permutation stream per start. All 120 decoding checks produced distinct complete triangulations with identical labeled two-face restrictions, sorted generator rows, intersection numbers and ray counts. Maximum absolute differences were below 2.1e-10 for both continuous objectives.

The study used Python 3.11, NumPy 2.3.5, PyTorch 2.4.1, PyG 2.7, CYTools eae67f1 and the existing MOSEK backend. The h = 35 and 50 worker limits were 40 and 20, respectively. For h = 50 the logs record 65 unit-stretch solver retries in the aligned arm and 31 in the shuffled arm. The rescaled solver succeeded without requiring the OSQP or CVXOPT fallbacks. The initial launchers for the two shuffled runs encountered a shell error after the evaluator had completed because the launcher had been extended in place. Resuming both with the updated script reported zero pending starts and reproduced identical SHA-256 checksums for each rollout file and summary.
