# CYJump with Face Quota

This release accompanies the comparison with Uniform Jump. Each task uses its own three frozen graph networks. Volume and axion measure the natural logs of volume and lightest axion decay constant in Planck units, respectively. The axion evaluator already returns the log. Mori uses the negative number of extremal rays. Larger utilities are better throughout.

## Paired data

Join observations by `task`, `h`, `polytope_index` and `start_index`. The two starts are paired across methods. Query zero is the shared starting value. The budget counts fresh objective calls. A blank column beyond the task budget has no observation.

| Files | Contents |
| --- | --- |
| `fit_splits.csv`, `instances.csv`, `starts.jsonl` | Training and validation IDs, 90 test starts on 45 polytopes, and the geometry needed to replay them |
| `representatives.csv` | Geometric checks after independently decoding each start |
| `per_start.csv` | Primary measurements for Uniform Jump (`uniform`) and Face Quota (`quota`), 240 runs each |
| `estimates.csv`, `main_rows.tex`, `pooled_rows.tex` | Means at every checkpoint and the first two tables |
| `shared.csv`, `frontier.csv` | Curves and final time–utility pairs using the same 20 runs per method in each panel of Figures 5–7 |
| `quota_pool.csv` | Figure 4, with first choices and second choices on 12 faces |
| `pool_controls.csv`, `pool_effects.csv`, `pool_rows.tex` | Fixed proposal limit of 128 for the comparisons with Random Pool and Top 16 |
| `selection_runs.csv`, `selection_effects.csv` | Volume diagnostic with random priorities under the same quota and Top 16. The earlier h = 35 Face Quota seed is distinct |
| `volume_repeats.csv`, `volume_effects.csv`, `pools.csv` | Two search seeds on 30 larger volume polytopes, with 120 runs per method and statistics for the first and subsequent pools |
| `quota/`, `exact_score/` | Winning tuples, candidate-level audit tables and compressed rational certificates for the paired volume searches |
| `mori_direct.csv` | Direct LP checks of 40 incumbents at h = 30 |
| `per_instance.csv`, `instance_rows.tex` | The 45 paired rows of the final table. The last two gains compare Face Quota with Exact Score on volume |

For a query count b, subtract Uniform Jump from Face Quota using `u_b`. Average the two differences within each polytope, then average across polytopes. The pooled extrapolation rows combine h = 35 and 50 for continuous tasks and h = 30, 35 and 50 for Mori. In each case there are 30 polytopes. Sort by h and index, draw 20,000 samples of 30 polytopes with replacement using NumPy `default_rng(194)` and take the 2.5 and 97.5 percentiles of their means. Each interval is pointwise. For scale-specific results use the actual number of polytopes at that scale. In the repeated experiment average over the two seeds as well as the two starts before resampling. Seed 0 of Face Quota overlaps 60 primary volume runs.

The figure cohort has `shared=1`. Pareto membership uses unrounded mean time and mean final utility within a task and scale. Search time includes screening and objective calls. Different machine loads, scoring devices and the h = 30 Mori solvers limit timing comparisons.

## Reproduction

Unpack the bundle here and run the following from this directory. The scoring check verifies all 128 scores, 94 feasible indices and 16 selected edits for each of three tasks. The certificate checks use the supplied geometric inputs. None of these checks requires a geometry solver.

```bash
unzip cyjump.zip
cd cyjump
sha256sum -c SHA256SUMS
python replay.py check
python verify.py ../quota
python verify.py ../exact_score
```

The archive includes the model weights, configuration, seeds, example pool, inference code and search implementations. Its README gives the pinned environments and live search commands. The latter require CYTools, CYOpt and a valid MOSEK license.

## Data

The included starts are adapted from the [Kreuzer–Skarke data](https://huggingface.co/datasets/calabi-yau-data/polytopes-4d/tree/60c0e119a03608418df538191f65da3f43b5b819) by filtering favorable polytopes and attaching triangulations, labels and metadata. These geometry data and the derived example pool are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the accompanying manuscript supplement for split and sampling details.
