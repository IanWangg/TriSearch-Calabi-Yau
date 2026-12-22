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

To supply another pool, use the same JSON schema. Coordinates and labels in `configuration` use the N lattice and the original point order. Each entry of `parent` contains a sorted face label list and its triangles in ambient labels. Faces are sorted lexicographically. A candidate replaces a single face at the given zero-based `face` index with `triangles`. The caller supplies its Boolean `feasible` flag. The example's `dna` records all mutable face indices for identification. The scorer only needs the new triangles. The NumPy PCG64 state `rng_state` is taken after drawing the pool. It supplies the tie breaks. Scores correspond to **all** input proposals. Both `feasible` and `selection` index the input, starting from zero. Network scores are relative to a pool and have no physical units.

## Generate candidates and run closed-loop search

These commands also require a Linux geometry environment with CYTools eae67f1, CYOpt 5a9ba05 and a valid MOSEK license. The accompanying `environment.yml` gives the dependency pins for the full environment. Set `MOSEKLM_LICENSE_FILE` to your license path. The scripts use CPU inference. On a machine where PyG probes an unavailable GPU driver on import, set `CPU_ONLY_PYG=1` to restrict that import-time check to MKL.

```bash
python replay.py pool --h 35 --poly 0 --start 0 --output fresh_pool.json
python replay.py search --task volume --method dpp --h 35 --poly 0 --start 0 --seed 0 --budget 100 --output result.json
```

The script reads the two archived full triangulations from `starts.jsonl` and rebuilds one sorted face list from both starts. It checks the digest in `instances.csv` before search. A proposal replaces one face, is screened once per trajectory, and must decode to a fine regular star triangulation with the requested restrictions before it can be queried. Only fresh objective evaluations after initialization count. The executable shares the original scorer, selection code, queue, rollout, worker and objective implementations. It reports best utilities, the winning tuple and the face-list digest. The volume and axion utilities are natural logarithms. The Mori utility is minus the ray count. All three utilities are maximized.

Use `--task volume`, `--task axion` or `--task mori` and the instance IDs and starts from `instances.csv`. Budgets default to 1,000 for the continuous objectives and 500 for the main Mori experiments. `--seed` is the base search seed, not the derived trajectory seed. The face-list seed stays fixed. See `per_start.csv` for archived utilities. The auxiliary Mori study at h = 25 used 1,000 queries. A full search may take hours. Recorded search times in the paper refer to the original benchmark.

| Method | Rule |
|---|---|
| dpp | Original ensemble scores and edit-direction DPP |
| top | Greedy ranking by the same ensemble |
| random | Uniform selection from feasible proposals |
| quota | Face Quota using ensemble scores, one candidate per face per pass |
| local | Archived volume-specific diagnostic |
| permuted | Shuffle the feasible scores after forming the DPP kernel |

The last three controls were studied for volume. The labels `quota_r0` and `quota_r1` denote Face Quota with different search seeds. Search seed 0 reproduces the reference seed conventions. Seed 1 supplies the independent replicate for volume. The top and random controls use the original method-specific seed keys. The other four rules use the CYJump key. After two rules choose different children, their future proposals can differ.

## Check the numerical evidence

Keep the CSV files and `certificates.tar.xz` from the manuscript supplement in the same directory, here called SUPPLEMENT. The second command reconstructs the paired contrasts from the CSV files. Use Python with NumPy and enabled assertions.

```bash
python verify.py SUPPLEMENT
python effects.py SUPPLEMENT
```

This verifies the exact primal and dual identities and the cubic in each record using the supplied integer generators and intersection coefficients. Each `R_h_p.bin` is a shared lexicographically ordered dictionary of little-endian signed 16-bit rows with h columns. Each mask selects the rows of one state. The corresponding JSON contains the full simplices, face restrictions, recorded value, replay tip, triple intersections, certificate and exact volume. The common denominator applies to both the primal vector and the nonnegative multipliers on the listed rows. The archived representation is sufficient to check the certificate without a solver. It takes the geometric input matrices as given.

To recompute the geometry, extract just `cases.jsonl` from `certificates.tar.xz` to an empty directory CASES. Run the following in the full geometry environment. The program decodes the five highest-ranked tuples by measured volume and all retried tuples, checks the state hashes, repeats the original solve, constructs rational certificates and writes one JSON and one matrix file per distinct state. This part requires python-flint. It can be slow.

```bash
python audit.py --starts starts.jsonl --folder CASES --workers 2
```

## Data

The included starts are adapted from the [Kreuzer–Skarke data](https://huggingface.co/datasets/calabi-yau-data/polytopes-4d/tree/60c0e119a03608418df538191f65da3f43b5b819) by filtering favorable polytopes and attaching triangulations, labels and metadata. These geometry data and the derived example pool are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the accompanying manuscript supplement for split and sampling details.
