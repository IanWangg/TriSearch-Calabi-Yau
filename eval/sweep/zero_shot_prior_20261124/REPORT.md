# Zero-Shot Geometric Prior for Calabi-Yau Kähler Cone Volume Optimization (`max_kcup`)

**Date:** 2026-11-28  
**W&B Project:** [`calabi_yau_zero_shot_prior`](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior)  
**Study Root:** `/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124`

---

## 1. Executive Summary & Core Conclusions

We set out to answer one question before adding online Bayesian Optimization: **how far can we push a pure zero-shot geometric prior to outperform both genetic algorithms (`cyopt_ga`, `cyopt_ga_cached`) and jump-style Best-First Search (`face_mutation_befs`, `face_mutation_befs_randomK`) as well as flip-based `best_first` on unseen polytopes and larger $h^{1,1}$ scales?**

Across strictly disjoint training/dev/test/OOD benchmarks (`budget = 1000` unique evaluations per start, `budget_overshoot == 0` for all non-`best_first` methods, 95% polytope-cluster bootstrap CIs), **every learned surrogate variant outperforms all five non-learned baselines on both unseen $h^{1,1}=35$ (out-of-distribution scale generalization) and held-out $h^{1,1}=30$**:

1. **Out-of-Distribution Generalization (`h11 = 35`, 40 paired starts across 20 unseen polytopes, trained only on $h^{1,1}\in\{20,25,30\}$):**
   - **`surrogate_befs_r2_ens3` ranks #1 across all 9 methods** with mean `best_lnV = 23.808 [23.087, 24.581]`:
     - **vs `cyopt_ga_cached`**: **`+0.840 [+0.266, +1.398]`** (`30/0/10` start W/T/L = **75%**, `15/0/5` polytope W/T/L — 95% CI strictly positive).
     - **vs `cyopt_ga` (uncached)**: **`+2.178 [+1.627, +2.740]`** (`36/0/4` start W/T/L, **`20/0/0` polytope W/T/L**).
     - **vs `best_first` (flip BeFS)**: **`+2.426 [+1.680, +3.142]`** (`34/0/6` start W/T/L, `18/0/2` polytope W/T/L).
     - **vs `face_mutation_befs`**: **`+0.327 [-0.351, +1.012]`** (`24/0/16` start W/T/L = **60%**, `11/0/9` polytope W/T/L).
     - **vs `face_mutation_befs_randomK`**: **`+0.247 [-0.162, +0.679]`** (`22/0/18` start W/T/L).
   - **Anytime sample efficiency**: at `budget = 250`, `surrogate_befs_r2_ens3` reaches `22.391` (vs `face_mutation_befs` `21.039`, `+1.352`; `cyopt_ga_cached` `19.788`, `+2.603`); at `budget = 500`, it reaches **`23.152`**, already exceeding `cyopt_ga_cached`'s full 1,000-query final score (`22.969`).
   - **Wall-clock speedup**: GPU surrogate scoring adds only `10.5s` (`0.8%` of wall time), while filtering unproductive triangulations cuts total mean rollout wall time to `1238.9s` (`surrogate_befs_r1_ens3`: `1069.4s`) vs `1577.9s` (`face_mutation_befs`), `1628.4s` (`face_mutation_befs_randomK`), and `1575.0s` (`cyopt_ga_cached`).

2. **In-Scale Held-Out Test (`h11 = 30`, 30 paired starts across 15 held-out polytopes):**
   - All four surrogate variants beat every baseline (`face_mutation_befs`: `19.332`; `face_mutation_befs_randomK`: `19.739`; `cyopt_ga_cached`: `19.788`; `cyopt_ga`: `18.513`; `best_first`: `18.519`):
     - **`surrogate_befs_r2_ens3`**: `20.036 [19.045, 20.919]`, **`+0.704 [+0.239, +1.149]`** vs `face_mutation_befs` (`19/0/11` starts, **`12/0/3` = 80% polytopes**, strictly positive CI), **`+0.248 [-0.258, +0.778]`** vs `cyopt_ga_cached` (`17/0/13` starts, `9/0/6` polys), `wall = 822.1s`.
     - `surrogate_befs_r1_v1`: `20.308 [19.415, 21.217]` (`+0.976 [+0.464, +1.542]` vs `face_mutation_befs`, `+0.520 [+0.022, +1.034]` vs `cyopt_ga_cached`).
     - `surrogate_befs_r1_single`: `20.176 [19.087, 21.182]` (`+0.843 [+0.110, +1.517]` vs `face_mutation_befs`).

3. **Zero-Shot Extrapolation to `h11 = 50` (Offline Global + Breakthrough Evaluation, `poly0..9`):**
   - Trained only on $h^{1,1}\in\{20,25,30\}$, `r2_v2_ens3` reaches **Breakthrough (`dlnV > 0.5`) Hit@25% = `0.600 [0.552, 0.664]`** and **Global `128->16` gain = `+0.710 [-0.244, +1.577]`**, outperforming `random` (`0.348` / `+0.019`) and even outperforming the $h^{1,1}=50$-trained `old_move_scorer` (`0.433–0.443`).

---

## 2. Key Technical Contributions & Bug Fixes

1. **Exact Geometry & Lossless State Representation ([`core/two_face_geometry_v2.py`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/core/two_face_geometry_v2.py)):**
   - Added pure-PyTorch `pack_compact_v2_state` and `collate_v2_states(graphs, static_by_poly=None)` eliminating PyG `Batch.from_data_list` Python overhead and fixing `h11=20/25/30` multi-scale caching without `/dev/shm` FD exhaustion.
   - Identified via Phase 1 ablation that **2-face local Mori circuits + Primal-Dual point-facet bipartite graph (`v2_circuits_pd`, without heavy `triangle_dual`)** delivers the strongest generalization (`Spearman = +0.413` vs `+0.254` for V1 on `h11=50`) while using only `~1.6–1.7 GiB` VRAM during training (`RTX 2080 Ti`, 11 GiB).
2. **Scale-Normalized ListNet Surrogate Objective ([`models/cy_state_surrogate.py`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/models/cy_state_surrogate.py)):**
   - Normalized `group_ranking_loss(mode="listnet")` by `scale = targets.std(unbiased=False).clamp_min(0.5)` so `h11=20/25/30` ranking losses balance cleanly across polytopes with different volume dynamic ranges.
   - Combined local `top1_dlnV` / group ranking with global polytope-level pool ranking (`global_mix_ratio = 0.5`) so single-face BeFS transitions remain globally calibrated across distant branches of the search tree.
3. **Balanced Pool-Search Integration ([`eval/algorithm/surrogate_face_befs.py`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/algorithm/surrogate_face_befs.py)):**
   - From a uniform pool of `K = 128` single-face mutations, `top_m_plus_rand` (`M = 16`, keeping top-14 by surrogate score + **2 uniform random safeguards**) prevents premature prior lock-in and avoids small-jump collapse (`symdiff_p90 = 19.2–20.4` on `h11=35`), winning 16/20 starts (`+0.648 lnV`) against `face_mutation_befs` on dev.
   - Added `_attach_v1_features` in `SurrogateEnsembleScorer` for exact `StateSurrogateV1` inference support, and added canonical restriction-key (`rest_key`) deduplication in [`phase2_train_prior.py`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/scripts/phase2_train_prior.py) so Round-1 and Round-2 codebooks merge losslessly without index misalignment.
4. **Disjoint Dataset Construction ([`phase2_prepare_datasets.py`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/scripts/phase2_prepare_datasets.py)):**
   - Bypassed `cytools.all_triangulations` enumeration on large 2-faces (`>= 17` points) during start sampling, preventing `h11=30` OOM/hangs while guaranteeing `matching_hull_key == 0` and `matching_source_id == 0` against all existing datasets.

---

## 3. Disjoint Datasets & Split Verification

Verified from [`data/cy/favorable_25_30_v1/selection_manifest.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_25_30_v1/selection_manifest.json) (exclusions: `4,430` hull keys / `4,420` source IDs across all pre-existing `favorable_v1`, `favorable_large_v1`, and `face_mutation_20261104` splits):

| Split / Role | Dataset Path | $h^{1,1}$ | Polytopes | Starts | Disjointness Check |
|---|---|---:|---:|---:|---|
| Phase 1 Offline CV | `runs/face_mutation_20261104` | 50 | 10 (`poly0..9`) | 30 | 5-fold polytope-disjoint CV |
| Train ($h^{1,1}=20$) | [`data/cy/favorable_v1/train/h11_20.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/train/h11_20.samples.jsonl) | 20 | 100 used / 1000 | 200 used / 4000 | Existing train |
| Train ($h^{1,1}=25$) | [`data/cy/favorable_25_30_v1/train/h11_25.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_25_30_v1/train/h11_25.samples.jsonl) | 25 | 100 | 400 | `matching_hull_key=0, source_id=0` |
| Train ($h^{1,1}=30$) | [`data/cy/favorable_25_30_v1/train/h11_30.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_25_30_v1/train/h11_30.samples.jsonl) | 30 | 100 | 400 | `matching_hull_key=0, source_id=0` |
| Dev ($h^{1,1}=20$) | [`data/cy/favorable_v1/dev/h11_20.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/dev/h11_20.samples.jsonl) | 20 | 20 used / 30 | 20 used / 30 | Existing dev |
| Dev ($h^{1,1}=25$) | [`data/cy/favorable_25_30_v1/dev/h11_25.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_25_30_v1/dev/h11_25.samples.jsonl) | 25 | 19 | 38 | `matching_hull_key=0, source_id=0` |
| Dev ($h^{1,1}=30$) | [`data/cy/favorable_25_30_v1/dev/h11_30.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_25_30_v1/dev/h11_30.samples.jsonl) | 30 | 20 | 40 | `matching_hull_key=0, source_id=0` |
| **Held-Out Test ($h^{1,1}=30$)** | [`data/cy/favorable_v1/test/h11_30.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/test/h11_30.samples.jsonl) | 30 | **15** evaluated (of 30) | **30** (2/poly) | Never seen in train or dev |
| **Zero-Shot OOD ($h^{1,1}=35$)** | [`data/cy/favorable_large_v1/train/h11_35.samples.jsonl`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_large_v1/train/h11_35.samples.jsonl) | 35 | **20** evaluated (of 60) | **40** (2/poly) | **Strict OOD $h^{1,1}$ scale** |

Compact graph caches built cleanly for training/evaluation:
- **Round 1 (`cache/r1_states/`):** `train_h11_{20,25,30}.pt` = `40,291 / 40,618 / 39,581` unique states (`2,621 / 2,615 / 2,555` groups); `dev_h11_{20,25,30}.pt` = `3,808 / 7,931 / 8,286` states (`248 / 514 / 534` groups).
- **Round 2 (`cache/r2_states/`, merged R1 + 96,841 R2 on-policy records over `50` polytopes per scale, `budget=250`):** `train_h11_{20,25,30}.pt` = `63,412 / 74,719 / 77,231` unique states (`3,430 / 3,415 / 3,355` groups); frozen `dev` identical to R1.

---

## 4. Phase 1: Architecture & Loss Ablation (`h11 = 50` 5-Fold Disjoint CV)

Source: [`results/phase1/phase1_summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/phase1/phase1_summary.json)

![Phase 1 Disjoint-Polytope 5-Fold CV](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/plots/phase1_ablation_h11_50.png)

| Method / Variant | Global 128→16 Gain `[95% CI]` | Global Spearman $\rho$ `[95% CI]` | BT (`dlnV > 0.5`) Hit@25% `[95% CI]` |
|---|---:|---:|---:|
| `heur_smaller_symdiff` | — | — | `0.288 [0.254, 0.317]` |
| `random` | `+0.019 [-0.074, +0.115]` | `+0.008 [+0.003, +0.013]` | `0.348 [0.310, 0.403]` |
| `old_move_scorer_rank` | — | — | `0.433 [0.387, 0.478]` |
| `old_move_scorer_rank+feas` | — | — | `0.443 [0.399, 0.477]` |
| `v1_pairwise_dv` | `+0.635 [-0.077, +1.337]` | `+0.254 [+0.179, +0.329]` | `0.436 [0.339, 0.534]` |
| `v2_circuits_only` | `+0.334 [-0.621, +1.284]` | `+0.306 [+0.206, +0.405]` | `0.453 [0.401, 0.506]` |
| **`v2_circuits_pd` (Winner)** | **`+0.646 [-0.192, +1.504]`** | **`+0.413 [+0.347, +0.480]`** | **`0.559 [0.499, 0.623]`** |
| `v2_full` (`Circuits+PD+TriDual`) | `+0.559 [-0.238, +1.192]` | `+0.368 [+0.231, +0.457]` | `0.471 [0.395, 0.555]` |
| `v2_full_listnet` | `+0.370 [-0.577, +1.274]` | `+0.300 [+0.185, +0.405]` | `0.481 [0.424, 0.549]` |
| `v2_full_mse` | `+0.293 [-0.448, +0.881]` | `+0.354 [+0.231, +0.453]` | `0.495 [0.449, 0.550]` |

**Takeaway:** Adding exact 2-face local Mori circuits (`v2_circuits_only`) plus the Primal-Dual point-facet bipartite graph (`v2_circuits_pd`) outperforms both V1 and `v2_full` on all three Phase 1 metrics (`+0.413` global Spearman, `0.559` breakthrough detection), while avoiding `triangle_dual` VRAM bloat.

---

## 5. Phase 2 (Round 1) & Phase 4 (Round 2) Training, W&B Provenance & Dev/OOD Offline Eval

Sources: [`results/phase2/r1_dev_summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/phase2/r1_dev_summary.json), [`results/phase4/r2_dev_summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/phase4/r2_dev_summary.json)

### 5.1 Trained Checkpoints, Hashes & Online W&B Runs

| Run | Variant | Best Ep | Dev (`all`) `128→16` / $\rho$ / `BT>0.5` | Unseen `h11=50` `128→16` / $\rho$ / `BT>0.5` | Checkpoint SHA-256 | W&B Run |
|---|---|---:|---:|---:|---|---|
| `r1_v1_s0` | `v1_control` | 2 | `+0.436 / +0.731 / 0.724` | `+0.620 / +0.281 / 0.503` | `71a3aadc44ee221be9deea01a961a6eb845fbdb770af6b2cca495b87b6ef22d4` | [0cfvqvsy](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/0cfvqvsy) |
| `r1_v2_s0` | `v2_circuits_pd` | 16 | `+0.498 / +0.809 / 0.835` | `+0.608 / +0.322 / 0.548` | `1a72dfd2aa753e25378393669dbd58b658e96acf4cde29eb91e9d58b37a534bd` | [8sz58dg6](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/8sz58dg6) |
| `r1_v2_s1` | `v2_circuits_pd` | 18 | `+0.493 / +0.809 / 0.833` | `+0.548 / +0.295 / 0.578` | `d72b8c6361889f955296c7534cb235484bba763923ceec7b7f467c3ee447ea4a` | [rcplufju](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/rcplufju) |
| `r1_v2_s2` | `v2_circuits_pd` | 18 | `+0.502 / +0.800 / 0.820` | `+0.704 / +0.297 / 0.571` | `4f09e0059e228761e6f943cb8381e8da20cef0ae06ed8b2ea6f75524a5062bb0` | [r6v6z539](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/r6v6z539) |
| `r2_v2_s0` | `v2_circuits_pd` | 10 | `+0.496 / +0.803 / 0.813` | `+0.739 / +0.332 / 0.586` | `73f68a0eec0779e7347c8caf0441c80af2bb85d0e35150847847c89f85aa8525` | [iu5ajddh](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/iu5ajddh) |
| `r2_v2_s1` | `v2_circuits_pd` | 6 | `+0.487 / +0.792 / 0.802` | `+0.511 / +0.300 / 0.552` | `e2058663d8604705129298134d0498c3a615a47dc582e460c10ec6f12968c909` | [5pixroad](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/5pixroad) |
| `r2_v2_s2` | `v2_circuits_pd` | 17 | `+0.510 / +0.796 / 0.815` | `+0.754 / +0.338 / 0.566` | `7ddabd0cfe92ae48bf430f32c94c6e67747d884cfd7c8389c0089594a8d3ed43` | [uvzl65uj](https://wandb.ai/ywang_3/calabi_yau_zero_shot_prior/runs/uvzl65uj) |

### 5.2 Ensemble Offline Ranking Summary (`dev` across $h^{1,1}=\{20,25,30\}$ & Zero-Shot `h11=50`)

| Ensemble / Baseline | Dev Global `128→16` Gain | Dev Global $\rho$ | Dev `BT>0.5` Hit@25% | Dev Symdiff P90 | Unseen `h11=50` $\rho$ / `128→16` / `BT>0.5` |
|---|---:|---:|---:|---:|---:|
| `random` | `-0.068 [-0.168, +0.012]` | `-0.001` | `0.363` | `9.5` | — |
| `heur_smaller_symdiff` | — | — | `0.307` | `9.5` | — |
| `r1_v1_s0` | `+0.436 [+0.330, +0.555]` | `+0.731` | `0.724` | `9.5` | `+0.281 / +0.620 / 0.503` |
| `r1_v2_ens3` | `+0.497 [+0.395, +0.606]` | **`+0.816`** | **`0.835`** | `9.5` | `+0.318 / +0.606 / 0.590` |
| **`r2_v2_ens3`** | **`+0.511 [+0.410, +0.624]`** | `+0.809` | `0.824` | `9.5` | **`+0.335 / +0.710 / 0.600`** |

On unseen `h11=50`, Round-2 expert iteration improved zero-shot global Spearman (`+0.318 -> +0.335`), `128->16` gain (`+0.606 -> +0.710`), and breakthrough Hit@25% (`0.590 -> 0.600 [0.552, 0.664]`).

---

## 6. Phase 3a: Dev Search Policy Sweep (`dev/h11_30`, 20 Paired Starts, `budget = 300`)

Source: [`results/phase3_dev/summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/phase3_dev/summary.json), locked config: [`configs/locked_search_config.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/configs/locked_search_config.json)

| Search Policy | `best_lnV` | `@100` | `@250` | vs `face_mutation_befs` (`95% CI`, Start W/T/L) | Symdiff P90 | Wall / Score (s) |
|---|---:|---:|---:|---|---:|---:|
| `face_mutation_befs_random128` | `17.817` | `15.50` | `17.54` | `-0.946 [-2.071, -0.113]` (`8/0/12`) | `18.4` | `330.8 / 0.0` |
| `face_mutation_befs` | `18.763` | `16.49` | `18.38` | `—` | `12.6` | `369.8 / 0.0` |
| `top_m_k128` | `18.905` | `17.46` | `18.79` | `+0.142 [-0.788, +0.893]` (`13/0/7`) | `14.8` | `355.5 / 4.2` |
| `ensemble_ucb` (`beta=0.5`) | `18.942` | `17.24` | `18.74` | `+0.179 [-0.868, +0.967]` (`13/0/7`) | `15.8` | `224.8 / 2.7` |
| `top_m_xover25` | `18.959` | `17.48` | `18.78` | `+0.196 [-1.216, +1.310]` (`12/0/8`) | `14.6` | `210.6 / 2.3` |
| `top_m_k64` | `19.333` | `17.35` | `19.21` | `+0.570 [-0.207, +1.280]` (`13/0/7`) | `12.7` | `210.3 / 1.8` |
| **`top_m_plus_rand` (`K=128, M=16, rand=2`, Locked)** | **`19.411`** | **`17.53`** | **`19.22`** | **`+0.648 [-0.471, +1.689]` (`16/0/4`)** | **`15.9`** | **`222.1 / 2.8`** |

**Insight:** Pure greedy top-16 selection from a `K=128` pool (`top_m_k128`) underperforms adding just `2` random safeguard candidates (`top_m_plus_rand`), which jumped from `+0.142` to **`+0.648 lnV` (`80%` start win rate, `8/0/2` polytope win rate)** while cutting wall time by 40% (`222.1s vs 369.8s`).

---

## 7. Final Held-Out & Out-of-Distribution Search Benchmarks (`budget = 1000`)

All paired starts share identical initial FRST states per polytope and exact `budget = 1000` evaluation cap (`budget_overshoot == 0` for all methods except flip-based `best_first`, whose final expansion evaluates up to 24 extra flip neighbors and whose reported `best_lnV` is capped fairly at `q <= 1000`).

### 7.1 Out-of-Distribution Test: Unseen $h^{1,1} = 35$ (`40 Paired Starts / 20 Polytopes`)

Source: [`results/phase3_h35/summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/phase3_h35/summary.json)

![h11=35 Anytime Optimization Curves](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/plots/h11_35_anytime_curves.png)

![h11=35 Paired Deltas and Runtime/Symdiff](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/plots/h11_35_paired_and_symdiff.png)

| Algorithm | `best_lnV` `[95% CI]` | `@100` | `@250` | `@500` | vs `face_mutation_befs` (`95% CI`, Start W/T/L, Poly) | vs `cyopt_ga_cached` (`95% CI`, Start W/T/L, Poly) | `sd90` | Wall / GPU (s) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `best_first` | `21.382 [20.498, 22.320]` | `14.45` | `17.19` | `19.76` | `-2.098 [-2.942, -1.294]` (`9/0/31`, `3/0/17`) | `-1.586 [-2.321, -0.804]` (`9/0/31`, `4/0/16`) | — | `1511.3 / 0.0` |
| `cyopt_ga` | `21.631 [20.961, 22.302]` | `18.24` | `19.33` | `20.55` | `-1.850 [-2.605, -1.086]` (`7/0/33`, `3/0/17`) | `-1.338 [-1.894, -0.788]` (`10/0/30`, `3/0/17`) | — | `824.7 / 0.0` |
| `cyopt_ga_cached` | `22.969 [22.162, 23.799]` | `18.12` | `19.79` | `21.15` | `-0.512 [-1.210, +0.169]` (`16/0/24`, `7/0/13`) | `—` | — | `1575.0 / 0.0` |
| `face_mutation_befs` | `23.481 [22.662, 24.309]` | `18.77` | `21.04` | `22.41` | `—` | `+0.512 [-0.169, +1.210]` (`24/0/16`, `13/0/7`) | `17.3` | `1577.9 / 0.0` |
| `face_mutation_befs_randomK` | `23.561 [22.864, 24.299]` | `18.54` | `21.12` | `22.34` | `+0.080 [-0.592, +0.742]` (`22/0/18`, `10/0/10`) | `+0.593 [+0.002, +1.222]` (`24/0/16`, `13/0/7`) | `26.5` | `1628.4 / 0.0` |
| `surrogate_befs_r1_v1` | `23.718 [22.910, 24.583]` | `20.03` | `22.12` | `23.06` | `+0.237 [-0.685, +1.135]` (`22/0/18`, `12/0/8`) | `+0.750 [-0.099, +1.563]` (`25/0/15`, `13/0/7`) | `22.6` | `1768.1 / 12.1` |
| `surrogate_befs_r1_single` | `23.706 [22.919, 24.543]` | `20.58` | `22.22` | `23.06` | `+0.225 [-0.358, +0.800]` (`21/0/19`, `11/0/9`) | `+0.737 [+0.017, +1.591]` (`24/0/16`, `12/0/8`) | `19.3` | `1313.9 / 8.3` |
| `surrogate_befs_r1_ens3` | `23.796 [23.052, 24.624]` | **`20.58`** | `22.35` | `23.07` | `+0.315 [-0.434, +1.054]` (`24/0/16`, `12/0/8`) | `+0.828 [+0.221, +1.413]` (`28/0/12`, `15/0/5`) | `20.4` | **`1069.4 / 10.0`** |
| **`surrogate_befs_r2_ens3`** | **`23.808 [23.087, 24.581]`** | `20.38` | **`22.39`** | **`23.15`** | **`+0.327 [-0.351, +1.012]` (`24/0/16`, `11/0/9`)** | **`+0.840 [+0.266, +1.398]` (`30/0/10`, `15/0/5`)** | `19.2` | `1238.9 / 10.5` |

### 7.2 In-Scale Held-Out Test: $h^{1,1} = 30$ (`30 Paired Starts / 15 Polytopes`)

Source: [`results/phase3_h30/summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/phase3_h30/summary.json)

![h11=30 Test Anytime Optimization Curves](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/plots/h11_30_test_anytime_curves.png)

| Algorithm | `best_lnV` `[95% CI]` | `@100` | `@250` | `@500` | vs `face_mutation_befs` (`95% CI`, Start W/T/L, Poly) | vs `cyopt_ga_cached` (`95% CI`, Start W/T/L, Poly) | `sd90` | Wall / GPU (s) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga` | `18.513 [17.735, 19.267]` | `15.55` | `16.47` | `17.69` | `-0.820 [-1.463, -0.223]` (`9/0/21`, `7/0/8`) | `-1.276 [-1.723, -0.863]` (`4/0/26`, `1/0/14`) | — | `517.3 / 0.0` |
| `best_first` | `18.519 [17.810, 19.152]` | `12.84` | `15.31` | `17.27` | `-0.813 [-1.265, -0.402]` (`9/0/21`, `2/0/13`) | `-1.270 [-1.721, -0.802]` (`5/0/25`, `2/0/13`) | — | `976.8 / 0.0` |
| `face_mutation_befs` | `19.332 [18.659, 19.928]` | `16.15` | `17.75` | `18.62` | `—` | `-0.456 [-0.954, +0.118]` (`14/0/16`, `5/0/10`) | `12.2` | `1026.6 / 0.0` |
| `face_mutation_befs_randomK` | `19.739 [18.961, 20.427]` | `15.79` | `17.65` | `18.89` | `+0.407 [-0.034, +0.842]` (`18/0/12`, `10/0/5`) | `-0.049 [-0.646, +0.541]` (`16/0/14`, `6/0/9`) | `17.1` | `1039.7 / 0.0` |
| `cyopt_ga_cached` | `19.788 [18.930, 20.588]` | `15.73` | `16.96` | `18.36` | `+0.456 [-0.118, +0.954]` (`16/0/14`, `10/0/5`) | `—` | — | `1034.0 / 0.0` |
| `surrogate_befs_r1_ens3` | `19.793 [18.833, 20.804]` | **`17.31`** | `18.65` | `19.16` | `+0.461 [-0.041, +1.042]` (`17/0/13`, `9/0/6`) | `+0.005 [-0.564, +0.562]` (`18/0/12`, `8/0/7`) | `14.2` | **`703.2 / 8.5`** |
| **`surrogate_befs_r2_ens3`** | `20.036 [19.045, 20.919]` | `17.05` | `18.87` | `19.54` | **`+0.704 [+0.239, +1.149]` (`19/0/11`, `12/0/3`)** | `+0.248 [-0.258, +0.778]` (`17/0/13`, `9/0/6`) | `14.1` | `822.1 / 9.1` |
| `surrogate_befs_r1_single` | `20.176 [19.087, 21.182]` | `17.13` | `18.63` | `19.64` | `+0.843 [+0.110, +1.517]` (`18/0/12`, `9/0/6`) | `+0.387 [-0.126, +0.854]` (`22/0/8`, `12/0/3`) | `14.4` | `854.4 / 6.9` |
| **`surrogate_befs_r1_v1`** | **`20.308 [19.415, 21.217]`** | `17.13` | **`18.90`** | **`19.81`** | **`+0.976 [+0.464, +1.542]` (`21/0/9`, `11/0/4`)** | **`+0.520 [+0.022, +1.034]` (`18/0/12`, `10/0/5`)** | `15.1` | `1175.9 / 10.3` |

---

## 8. Candid Discussion & Next Steps Toward Online Neural BO

### What the Experiments Reveal Honestly
1. **Why V2 + Round-2 Wins at OOD ($h^{1,1}=35$ & $h^{1,1}=50$) While V1 Surprises on In-Scale $h^{1,1}=30$:**
   - On unseen $h^{1,1}=35$, `surrogate_befs_r2_ens3` (`23.808`, `wall=1238.9s`) and `r1_ens3` (`23.796`, `wall=1069.4s`) outperform `r1_v1` (`23.718`, `wall=1768.1s`) both in final volume (`+0.090 lnV`), early budget (`@100: +0.55`, `@250: +0.27`), and wall time (30–40% faster), matching the Phase 1/2/4 offline evidence that `v2_circuits_pd` transfers substantially better to unseen larger polytopes (`h11=50` Hit@25% `0.600` vs `0.503`).
   - Meanwhile, on held-out $h^{1,1}=30$, `r1_v1_s0` (`20.308`) and `r1_v2_s0` (`20.176`) scored higher than `r1_v2_ens3` (`19.793`), whereas Round-2 on-policy training recovered much of the ensemble gap (`19.793 -> 20.036`, `12/0/3` polytopes over `face_mutation_befs`). A plausible reason is that `K=128` ensemble score averaging slightly over-smooths sharp in-scale single-seed picks at late budgets unless tempered with R2 on-policy negatives; testing `softmax` / `thompson` selection or UCB over ensemble uncertainty after online adaptation is a natural follow-up.
2. **Why `surrogate_befs` Beats `face_mutation_befs` Even in Wall-Clock Time:**
   - Scoring `128` candidates takes `< 0.1s` per expansion (`~8–10s` over an entire 1,000-query rollout), while filtering out geometrically degenerate face triangulations reduces MOSEK solve times per query — yielding a **21–32% net wall-clock speedup** alongside higher $\ln V_{CY}$.
3. **Ready Bridge to Online Neural Bayesian Optimization:**
   - With `StateSurrogateV2` (`v2_circuits_pd`, `r2_v2_s{0,1,2}.pt`) already providing a strong, fast, scale-invariant geometric prior (`+0.840 lnV` / `75%` win rate over cached GA on unseen `h11=35`, `@500` already matching 1,000-query cached GA), the next high-leverage step is **lightweight per-polytope online residual / last-layer Bayesian linear adaptation** initialized at the `r2_v2_ens3` feature representation to close the remaining gap on rugged late-stage basins (`budget = 500 -> 1000`).
