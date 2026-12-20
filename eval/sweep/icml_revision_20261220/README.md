# Paired volume searches and numerical checks

## Raw trajectories

The 600 JSONL files contain the original queries in evaluation order. Each has one initial state (index 0) and 1,000 fresh evaluations (indices 1 through 1,000). This gives 600,600 records in all. Each method runs twice from each of two starts on 30 polytopes.

| Directory | Polytope IDs | Search settings | Trajectories |
|---|---|---|---:|
| [h35](results/h35/queries/) | 0–19 | Both quota rules at seed 0 and all five methods at seed 1 | 280 |
| [legacy35](results/legacy35/queries/) | 0–19 | CYJump, Random Pool and shuffled scores at seed 0 | 120 |
| [h50](results/h50/queries/) | 225–234 | All five methods at both seeds | 200 |

For example, [h35/queries/quota_r1/p0_s0.jsonl](results/h35/queries/quota_r1/p0_s0.jsonl) records the learned face quota at search seed 1 for polytope 0, start 0. The method keys are `dpp`, `random`, `permuted`, `quota` and `local`. The suffix `_r0` or `_r1` gives the base search seed. Each row records the format version, query index, raw volume (`objective`), digest of the full triangulation key (`state_sha256`) and mutable-face indices (`dna`). Take the natural log of the running maximum to obtain the reported utility. The initial state contributes to this maximum.

Each directory also contains `rollouts.jsonl` with seeds, face-list hashes, checkpoints and timing, `summary.json` with group statistics, and `rescaled_states.json` with state hashes from solver warnings tied to the corresponding rollout file. The raw query records match the original run files byte for byte. The [supplement](results/supplement/) contains the 600-row analysis panel, exact certificates, winning faces, starts, inference bundle and data attribution. See [matched controls](../icml_controls_20261216/) and [score permutations](../icml_permutation_20261220/) for the previous experiments.

## Check a fresh checkout

From the repository root, run the following with Python 3.11 and assertions enabled. The first check uses only the standard library. It verifies all 600 file digests, query budgets and indices, distinct face tuples, best values at six checkpoints, winning queries and rescaled solves. The following checks require NumPy. No geometry solver or trained model is needed for these checks.

```bash
s=eval/sweep/icml_revision_20261220
python "$s/scripts/check_trajectories.py"
python "$s/scripts/effects.py" "$s/results/supplement"
python "$s/scripts/verify.py" "$s/results/supplement"
python eval/sweep/icml_permutation_20261220/scripts/check_supplement.py "$s/results/supplement"
```

The file [trajectories.sha256](results/trajectories.sha256) lists every trace relative to this directory. You can also run `(cd "$s" && sha256sum -c results/trajectories.sha256)`. To reproduce the wall-clock comparison, run `python "$s/scripts/timing.py" build/check_timing`. The [Pareto data and plot](results/pareto/) use the original benchmark times. Run `python "$s/scripts/plot_pareto.py"` with Matplotlib to redraw the plot.

## Question and design

Can local geometry replace a learned ranking under identical face quotas? Does the performance of CYJump with the original edit-direction kernel survive a new rollout seed? Are the numerical optima stable under exact verification of the quadratic program and volume polynomial?

Keep all 20 h = 35 and ten h = 50 volume test polytopes and both original starts. Each search gets exactly 1,000 new queries, with a fresh queue and set of seen tuples. The reference policy generates up to 128 unseen edits, tests the same global feasibility constraints and queries at most 16 per expansion. Keep all three round-two checkpoints fixed. Both quota rules take at most one candidate per face per pass in descending score order, breaking ties with the rollout generator. When all feasible candidates fit, use score order. The local heuristic favors the largest decrease in flippable interior diagonals on the changed face. It needs no network and no new objective labels. It ranks by the total number on the child up to a parent-dependent additive constant. This choice is motivated by the reviewer’s local-geometry alternative and the observed starting states. Validate the direction on first-round development trajectories only. Use every feasible group of at least two, average ties, and compare against that group's uniform mean. Average groups within a polytope, then weight polytopes equally per scale.

The arms are dpp (CYJump), quota (learned scores), local (flip reduction), random (Random Pool) and permuted (fixed rule for the similarity kernel with shuffled quality scores). The original trajectory seed is derived from base 0. A second trajectory seed uses base 1. Use the original Random Pool seed key and the CYJump key for the remaining methods. Each permutation stream uses a separate seed derived from the trajectory seed. Freeze the face codebooks at base 0. See `configs/h35.json` and `configs/h50.json` for all switches and paths. The DPP kernel uses bandwidth 0.7 and log determinant coefficient 1 with no score projection. For all methods use the original search engine, registered volume objective and query accounting. The new controls use CPU only.

The first stage ran 200 trajectories at h = 50 and 280 at h = 35. It used archived results for the remaining 120 trajectories (CYJump, Random Pool and score permutation at h = 35, seed 0). We then replayed those 120 to include all arms and scales in the numerical checks. The final panel has 600 complete trajectories and 600,000 fresh queries. The 180 replays of previously evaluated settings reproduce every recorded checkpoint exactly. Count each setting once. Report the two seeds separately and their mean. Resample the 30 polytope-level differences 20,000 times with NumPy seed 194 after averaging within each polytope. Compare at 100, 500 and 1,000 calls.

## Run the searches from the project root

For a single new run, see the [standalone inference commands](results/supplement/README.md). To repeat the full batch, use a separate clean checkout. The launchers skip completed trajectories, so move the three published result directories aside in that checkout first. The nine original networks are in `results/supplement/cyjump.zip`. The batch volume scripts expect the three volume networks in the earlier study's checkpoint directory.

```bash
s=eval/sweep/icml_revision_20261220
weights=eval/sweep/zero_shot_prior_20261124/checkpoints/phase4
mkdir -p "$weights" build/published_volume_runs
unzip "$s/results/supplement/cyjump.zip" -d build/published_volume_runs
(cd build/published_volume_runs/cyjump && sha256sum -c SHA256SUMS)
for seed in 0 1 2; do
    cp -n "build/published_volume_runs/cyjump/weights/volume_${seed}.pt" "$weights/r2_v2_s${seed}.pt"
done
for group in h35 legacy35 h50; do
    mv "$s/results/$group" build/published_volume_runs/
done
```

Use the existing sage environment, the original favorable_large_v1 samples and the frozen checkpoints. The three search commands may run concurrently on a host with enough CPUs. Use one writer per result directory. Reduce the worker counts as needed. Launch in a fresh results directory to start from scratch. Completed trajectories are reusable on a restart. The three audit scripts each wait for the required rollout files. The following commands run them after search.

```bash
s=eval/sweep/icml_revision_20261220
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="$HOME/mosek/mosek.lic"
export CPU_ONLY_PYG=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$s"/{logs,results} build/icml_revision/data
python "$s/scripts/make_specs.py"
# Optional offline validation requires the previous study’s first-round development data.
# python "$s/scripts/validate_flip.py" > "$s/logs/validation.log"
bash "$s/scripts/run.sh" 50 52
bash "$s/scripts/run.sh" 35 26
bash "$s/scripts/run.sh" legacy35 16
bash "$s/scripts/follow.sh" > "$s/logs/follow.log" 2>&1
bash "$s/scripts/shortlist.sh" > "$s/logs/shortlist.log" 2>&1
bash "$s/scripts/legacy.sh" > "$s/logs/legacy.log" 2>&1
d=build/icml_revision/final
python "$s/scripts/combined.py" "$d"
python "$s/scripts/analyze.py" "$d"
python "$s/scripts/compress.py" "$d" "$d/certificates.tar.xz"
python "$s/scripts/timing.py" "$d"
python "$s/scripts/verify.py" "$d"
python "$s/scripts/effects.py" "$d"
```

An initial parallelism pilot used unrestricted solver threads. It was stopped before any trajectory completed. Its partial output is excluded. The formal runs use the repository's one-thread MOSEK bootstrap. CPU_ONLY_PYG only avoids an unnecessary GPU check during PyG import. New timing measurements are excluded from the benchmark time comparisons. The version 1 query files store the query index, full state digest, face tuple and raw volume. A partial file is replaced on completion and only runs with a committed rollout row enter analysis. A state digest in the rescaling warnings identifies candidate solves for audit. Each audited full triangulation must match its recorded digest and face tuple.

The original two launch scripts reached the end of the Python evaluators successfully. A change to the shell script during execution to support the additional h = 35 replays caused an error when Bash resumed at the trailing timestamp command. We reran both launchers with one worker, verified zero pending runs and compared SHA256 hashes for all three rollout files before and after recovery. No trajectories changed. The v1 query records include the initial state and exactly 1,000 unique fresh evaluations. The extraction checks full budget use, face-list identity, uniqueness and monotone checkpoint values against the queries.

## Audit

The first pass selected winners and all rescaled solves in the 480 initial runs. We expanded the audit to include the top five on every trajectory and the 120 additional replays. The final audit covers 3,445 records, with 450 rescaled solves and five overlaps with the top five. There are 3,419 distinct states. The three input directories for `combined.py` are `certificates`, `shortlist` and `legacy_cert`. The merged release uses the files in `build/icml_revision/final`. First-stage files in `build/icml_revision/data` are intermediate.

The verifier computes the constraint violation of the replay tip under the original unit stretch. An LP proposes a support for the quadratic program. We derive rational multipliers by solving the active Gram system, update the working set if necessary, and require exact primal feasibility, nonnegative multipliers, stationarity and complementary slackness. We then contract the supplied integer triple intersections with the rational tip, accounting for permutations of distinct indices. These checks condition on the CYTools geometry. They do not certify an entire search path or optimality over the triangulation space.

## Portable inference

`scripts/make_release.py` assembles the runtime and nine original checkpoints. The example input and reference scores in the archival package correspond to a real first expansion. The standalone documentation and environment specification are in `configs/`. The portable package includes only inference, replay, verification and associated inputs. Training datasets are external.


## Results

The two-seed mean advantage in log volume over the local score under identical quotas was 0.888 [0.485, 1.301] at 100 queries and 0.086 [−0.304, 0.462] at 1,000. CYJump beat Random Pool by 1.012 and 0.621 at the same checkpoints. Its intervals against the local quota include zero at both budgets. Reranking the checked states changed five winners, raising the measured full-budget CYJump advantage over Random Pool to 0.623. See the [supplement README](results/supplement/README.md) for the self-contained verification commands, all released data and the distinction between benchmark and repeated searches.
