# CYJump frozen models and inference

Unpack `cyjump.zip`. Run the commands from its `cyjump` directory. The original three second-round models for each of volume, axion and Mori are in `weights/`. Their hashes, validation-selected epochs, architectures and search parameters are in `config.json`. The loader verifies each file and reads tensors with PyTorch's restricted weights loader. No training or download occurs during inference.

## Score an existing pool on CPU

Use Python 3.11 with the packages listed in `requirements.txt`. No CYTools, commercial solver, Sage or GPU is needed to score the provided pool. A CPU-only build of PyTorch is sufficient. On Linux, a checksum check and the three-task test run as follows.

```bash
sha256sum -c SHA256SUMS
python replay.py check
python replay.py score --task volume --input pool.json --output scores.json
```

The example is the first expansion on test instance 0 at h = 35, start 0, search seed 0. The 128 proposals and the feasibility mask are fixed. The first command in Python checks the 128 standardized ensemble scores, 94 feasible indices and 16 selected indices for each objective against `reference.json`. The tolerance for numerical scores is 0.0002 absolute and relative. The index comparisons are exact. A different BLAS implementation can affect near ties.

The indices in the reference selection come from the first 16 recorded queries in each of the three searches. Score all proposals before applying the mask. Among the feasible proposals, take the best-scoring edit of each face before a second edit of any face. Each pass follows score order until 16 are selected or no edits remain. When all candidates fit, the batch uses score order.

## Replay a recorded search

Use the full environment in `environment.yml` and a valid MOSEK license. For CPU scoring set `CPU_ONLY_PYG=1`. Each search reads its recorded rollout seed from `per_start.csv`, `exact_runs.csv` or `volume_repeats.csv`. Examples for the lightest axion decay constant are

```bash
export CPU_ONLY_PYG=1 CYTOOLS_REGULARITY_BACKEND=mosek CY_EVAL_MOSEK_NUM_THREADS=1
python replay.py search --task axion --method quota --h 35 --poly 0 --start 0 --budget 100 --output axion.json
python replay.py search --task axion --method uniform --h 35 --poly 0 --start 0 --budget 100 --output baseline.json
python replay.py search --task axion --method exact_score --h 35 --poly 0 --start 0 --budget 100 --output axion_exact.json
python replay.py search --task mori --method exact_score --h 35 --poly 0 --start 0 --budget 100 --output mori_exact.json
```

For axion and mori, use search seed 0 at h = 30, 35 or 50 with quota, uniform or exact_score. For volume, the primary methods use seed 0 at all three scales. The quota and exact_score volume comparison uses seeds 0 and 1 at h = 35 and 50. Use the default budget to replay the entire search. Face-list initialization uses seed 0 throughout. The output contains the best utility at each recorded checkpoint, the winning tuple of face entries, and the reconstructed list hash. Near ties in scoring or numerical geometry may lead to different search paths across systems. Set `CY_MORI_DIRECT_LP=1` for the historical h = 30 uniform ray-count solver only.

To reconstruct the example proposals with geometry checks, run `python replay.py pool --output rebuilt.json`. The default task is volume at h = 35, polytope 0 and start 0.

## Check rational volumes

From the extracted directory run `python verify.py ../quota` and `python verify.py ../exact_score`. Both read the adjacent certificate archives. These checks require NumPy and use rational arithmetic on the stored geometric inputs.

## Data

The included starts are adapted from the [Kreuzer–Skarke data](https://huggingface.co/datasets/calabi-yau-data/polytopes-4d/tree/60c0e119a03608418df538191f65da3f43b5b819) by filtering favorable polytopes and attaching triangulations, labels and metadata. These geometry data and the derived example pool are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the accompanying manuscript supplement for split and sampling details.
