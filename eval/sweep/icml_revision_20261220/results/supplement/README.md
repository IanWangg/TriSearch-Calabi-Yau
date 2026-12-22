# CYJump models, test instances and paired results

The archived analysis uses 45 main search polytopes and 15 additional Mori test polytopes at h = 25. Each polytope has two labeled starts. Join the test files by `h`, `polytope_index` and, where relevant, `start_index`. Keep the two starts together when estimating uncertainty.

For the current results and replay bundle, see the [Face Quota supplement](../../../face_quota_20261221/results/supplement/).

## Quick start

Unpack the inference bundle here. The commands below run from the directory containing this README. Keep the CSV files and `certificates.tar.xz` together.

```bash
unzip cyjump.zip
cd cyjump
sha256sum -c SHA256SUMS
python replay.py check
python effects.py ..
python verify.py ..
```

The bundle contains the original nine checkpoints, their hashes, per-task configuration, graph construction, CPU scoring, selection, closed-loop search and verification code. See its README and `requirements.txt` for the Python 3.11 scoring environment. The score test checks all three ensembles on a real pool of 128 proposals, including the 94 feasible indices and 16 selected edits for each task. The last two commands use only Python and NumPy with assertions enabled. They reconstruct the 216 volume comparisons and 72 sensitivity comparisons, then check the 3,419 distinct optimality certificates. These checks can run without a geometry solver.

For a live search, use the full environment in `cyjump/environment.yml` with CYTools eae67f1, CYOpt 5a9ba05 and a valid MOSEK license. From the unpacked `cyjump` directory, an example is

```bash
python replay.py search --task volume --method dpp --h 35 --poly 0 --start 0 --seed 0 --budget 100 --output result.json
```

## Data sources and ordering

The source is the [Kreuzer–Skarke collection on Hugging Face](https://huggingface.co/datasets/calabi-yau-data/polytopes-4d/tree/60c0e119a03608418df538191f65da3f43b5b819). We use revision `60c0e119a03608418df538191f65da3f43b5b819`. Each `source_id` records the revision, Parquet filename and zero-based row number. The N-lattice Hodge number used here corresponds to `h12` in the source. The test data adapt the source by selecting favorable polytopes, enumerating lattice points and attaching triangulations and metadata. Source and adapted geometry data are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

These are the benchmark prefixes in file order.

| h | Stored file | IDs | Tasks |
|---:|---|---|---|
| 25 | favorable_v1/test/h11_25.samples.jsonl | 4060–4074 | Auxiliary Mori |
| 30 | favorable_v1/test/h11_30.samples.jsonl | 4090–4104 | Volume and axion, with Mori on 4090–4099 |
| 35 | favorable_large_v1/train/h11_35.samples.jsonl | 0–19 | Volume and axion, with Mori on 0–9 |
| 50 | favorable_large_v1/train/h11_50.samples.jsonl | 225–234 | All three |

The label `train` in the two large archive paths comes from the original data split. No listed test instance contributed to fitting or checkpoint selection. File order determines the prefixes. The intersection in Figures 5–7 contains ten polytopes per scale. It is marked explicitly in `instances.csv`.

## File guide

- `starts.jsonl` contains one object per polytope. The field `h11` gives h. The field `vertices` contains all ordered lattice points, including the origin. Each simplex is a list of indices into this array. Reconstruct entry 0 or 1 of `frst_list` with the stored simplex labels and exclude facet-interior points. Use the supplied simplices to avoid sampler changes across library versions. The original `start_metadata` includes the sampler seed, two-face digest, neighbor count and initial log volume.
- `instances.csv` has one row per start. The mutable-face count is the number of faces with multiple available entries. The sampled-face count includes faces with more than 12 points. A sampled list may happen to be exhaustive. We rebuilt the codebooks with both starting restrictions, the recorded seed and up to 1,000 samples per large face. The digests describe this reconstruction.
- `fit_splits.csv` identifies each of the 300 training and 59 validation polytopes per task by source ID. Use these identifiers for overlap checks, since local integer indices can recur in different archives.
- `representatives.csv` compares each input with a fresh decode of the same two-face tuple. The check uses CYTools revision `eae67f1` and compares generator rows as sorted integer tuples, including redundant generators. The maximum intersection difference is entrywise. The two continuous quantities are in natural logarithms and the ray counts are positive counts.
- `per_start.csv` gives the rollout seed and best utility after each listed number of fresh objective evaluations. Query 0 is the supplied start. The main Mori budget is 500. The other budgets are 1,000. An empty field means the checkpoint was outside the budget.
- `per_instance.csv` averages the two starts at each query count. The columns beginning with `gain_over_` subtract the named method from the original CYJump result. `aligned_minus_permuted` uses the two new CPU arms. Utility is log volume, log decay constant or negative ray count. A positive gain means better performance for the first method.
- `permutation.csv` gives the paired volume effects, intervals and wins at 100, 500 and 1,000 queries. The primary comparison is `aligned_scores` minus `permuted_scores`. The remaining rows compare to the earlier runs for context. Pooled estimates weight each of the 30 extrapolation polytopes equally. Sort by h and polytope ID, draw n polytopes with replacement 20,000 times with NumPy default_rng(194), and use the 2.5 and 97.5 percentiles of the paired mean. Each comparison restarts that generator.
- `instance_rows.tex` supplies the rows of the earlier paper's final table.
- `timing.csv` contains elapsed seconds, scoring seconds and final utility for 1,200 original benchmark runs. To reproduce the 36 points of Figure 7, use `shared=1`, exclude `top_16` and average the 20 runs for each task, scale and method. Convert wall time to minutes and negate Mori utility to get the plotted count. The new CPU searches are excluded from these measurements.
- `unequal_budget.csv` gives the appendix diagnostic comparing CYJump at half budget with the full-budget Random Pool and cached CYOpt baselines.

## Original benchmark

The method key `dpp` denotes the original CYJump benchmark. The keys `random_pool`, `uniform`, `cached` and `top_16` denote Random Pool, Uniform Jump, cached CYOpt and greedy Top 16. The keys `mse_dpp`, `std_mse_dpp` and `gap_dpp` are the volume training-loss controls.

For `aligned_scores` and `permuted_scores`, both searches score on CPU with the original three networks. Hold the initial state, codebook seed, proposal and tie-breaking seed, similarity rule and DPP parameters fixed. Construct the edit similarity matrix before shuffling. At each expansion of the permuted arm, use one independent NumPy generator per trajectory, initialized with the recorded `score_shuffle_seed`, to uniformly permute the scalar scores among that parent's feasible proposals. The edit directions stay attached to the candidates. The choice at one step can change all later pools. We use one permutation stream per start, so the intervals condition on the fitted ensemble and the realized random streams.

## Repeated volume searches

The archived analysis uses **Face Quota** for the learned per-face selector at both search seeds. The CSV key is `quota`, and `quota_r0` and `quota_r1` identify runs at base seeds 0 and 1. The original same-pool comparison used a separate seed key, `r2_face_strat_c1`. Random Face Quota uses random priorities instead of the learned scores. Uniform Jump is the reference baseline.

The earlier Tables 6 and 7 use the four methods `dpp`, `quota`, `random` and `permuted`. These account for 480 trajectories. For the numerical audit of this subset, restrict `arm` to those four prefixes before grouping. This gives 2,700 evaluations of 2,681 distinct states, 305 rescaled solves and four changes of winner. The released archive and verification commands cover all 600 trajectories, including an additional 120 from a volume-specific diagnostic.

All five methods start from the same two triangulations on each of 30 extrapolation polytopes. Each method uses both base search seeds, 0 and 1. Models and face lists stay fixed. The search seeds vary candidate draws, tie breaks and, where applicable, the independent stream for score shuffling. Random Pool retains its benchmark seed key. The other four methods use the CYJump key. A trajectory includes 1,000 fresh queries after the initial observation.

| Method in `volume_repeats.csv` | Selection rule |
|---|---|
| dpp | CYJump with aligned scores |
| permuted | Same DPP kernel construction with uniformly shuffled feasible scores |
| random | Random Pool |
| quota | Face Quota using learned scores, one edit per face per pass |
| local | Archived volume-specific diagnostic |

Face Quota considers the highest-scoring feasible edit of each face first. It then considers the remaining edits in successive passes until the batch contains 16 candidates or the pool is exhausted. When at most 16 candidates are feasible, it takes all in score order.

- `flip_validation.csv` reports the mean difference from the uniform child mean for choosing the fewest or the most flippable edges, averaging tied children within each group. It covers 1,285 first-round groups on 59 validation polytopes. Average within each polytope before computing the mean per scale.
- `volume_repeats.csv` contains 600 trajectories. For the three original methods at seed 0, the 120 rows at h = 35 use the archived utilities (`archive`) and 60 at h = 50 use replayed utilities (`replay`). We replayed all 180 for the numerical audit and matched all six saved checkpoints exactly. The other 420 rows are new. Count each trajectory once.
- `volume_comparisons.csv` gives paired left-minus-right differences at 100, 500 and 1,000 queries. Table 6 uses `h=pooled` and `replicate=both`. To report Face Quota minus CYJump, negate the stored `dpp` minus `quota` difference and reverse and negate the interval endpoints. Average the two seeds and two starts within each polytope, then bootstrap polytopes as above. The remaining rows provide single-seed and scale-specific comparisons.

## Numerical checks

In the original score-permutation experiment, both CPU arms completed all 60 trajectories, each with exactly 1,000 fresh queries. The original-score rerun matched every stored benchmark value at queries 0, 50, 100, 250, 500 and 1,000. At h = 50 the solver logs recorded 65 rescaling warnings with aligned scores and 31 with permuted scores. Those solves used the equivalent rescaled quadratic program described in Appendix A. No fallback to OSQP or CVXOPT was needed. We did not discard any starts.

The geometric comparison forced a new decode of all 120 supplied starts, including the auxiliary h = 25 set. Each new full triangulation differed from its original. The largest absolute discrepancies were 1.78e-10 in log volume and 2.09e-10 in log decay constant. The intersection tensors and ray counts matched exactly.

For the repeated volume searches, the audit takes the union of the five highest recorded values on each trajectory and all 450 rescaled queries. Five queries belong to both sets. We redecoded every selected tuple, matched its full triangulation identifier and replayed the solver. We also solved for rational optimality certificates and contracted the cubic exactly before taking logs.

- `solution_audit.csv` records all 3,445 audited evaluations. The suffixes `_r0` and `_r1` in `arm` encode the base search seed. Query 0 denotes the initial state. The first rank is the recorded winner. The violation is the positive part of one minus the smallest generator product at the replayed tip.
- `audit_summary.csv` gives the counts and errors for winners, the top five, rescaled solves and their union at each scale. The subsets overlap. Table 7 uses h = 50 and the winner and retry rows of the four reported methods. The `all` rows include the full archive.
- `winning_faces.jsonl.gz` contains the recorded winning restrictions for all 600 trajectories. The state digest links this file to the audit and to the proofs in `certificates.tar.xz`. The archive includes the decoded simplices, face restrictions, integer rows and intersection numbers, rational multipliers and optimal tips. See the bundled README for the encoding and optional geometry reconstruction.
- `reranking.csv` compares the recorded winner, its recomputed value and the best audited candidate per trajectory. Five winners change, including one from outside the original top five. The replacement restrictions can be recovered from the audit by query number and state digest.
- `sensitivity.csv` repeats the full-budget paired comparisons under these three choices. All analyses condition on the observed trajectories. The certificate verifies the quadratic program and cubic for a given geometric input. It cannot establish what an online search using exact values at every step would have visited.
