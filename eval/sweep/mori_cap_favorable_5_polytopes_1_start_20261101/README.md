# Favorable Mori cap comparison, five polytopes and one start

Compare incremental RL + BeFS, best_so_far RL + BeFS, vanilla BeFS and cyopt GA
on five favorable h11=30 polytopes, with one shared FRST start per polytope.
Each method/start receives 1000 logical objective queries; the objective is
the raw Mori cap extremal-ray count, minimized with the shared MOSEK backend.
All inference and geometry use CPU.

The setup is `eval/data/setups/h11_30_favorable_5_polytopes_1_start_seed_0`, ID
`cfb89320f99ba56b807fafe9f5808344cdaf8b68200c0c87464bf9690bcadc7f`.
It uses favorable filtering, seed 0, the pinned HF revision
`60c0e119a03608418df538191f65da3f43b5b819`, and source-order selection with no
insufficient-start skipping. The launcher independently verifies
`is_favorable(lattice="N")` and h11=30 for every saved polytope before search.
The indices 0–4 refer to this favorable cohort, not the previous study's inputs.

The frozen `400.pth` checkpoints and hashes are unchanged from
`mori_cap_rl_befs_comparison_20261029`; paths and hashes are in
`configs/checkpoint_manifest.json`. RL proposes four unseen targets and uses
critic weight 1. Full-FRST identity, GA parameters, bounded caches, budget
accounting, complete-parent overshoot handling and contextual rescoring retain
the previous study's semantics. Each method receives five CPUs, four geometry
workers, a 16 GiB process-tree memory budget and 4 GiB of runtime cache.

Run from the repository root in sage:

```bash
TRISEARCH_CPU_ONLY=1 PYTHONPATH="$PWD/tools/cpu_runtime:$PWD" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python eval/sweep/mori_cap_favorable_5_polytopes_1_start_20261101/scripts/run_study.py \
  --cpu_ids 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83
```

`--validate_only` checks the setup and both CPU checkpoints without search.
The study imports the previous study's launcher and changes its output location
only within its own process; it does not change old experiments or core logic.
Results are in `results/full/`, logs in `logs/`, and completed comparisons in
`plots/full/`. `validation.json` records independently verified favorability.
`launcher.json` identifies the detached launch process. A failed method stops
the other owned jobs and preserves failure evidence. Successful completion
automatically validates pairing and produces curves, per-start endpoints,
runtime statistics and paired comparisons versus both baselines. With one
start per polytope, within-polytope IQR bands collapse to the single trajectory.
